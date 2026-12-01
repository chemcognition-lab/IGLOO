"""Fetch one MSA per distinct mutant sequence, batched.

Example:
    python fetch_msa_batch.py --fasta F --manifest M --out-dir D
    python fetch_msa_batch.py --fasta F --manifest M --out-dir D --batch-size 50 --dry-run
"""
import argparse
import csv
import hashlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_yamls import build  # same verified substitution path as YAML generation

from boltz.data.msa.mmseqs2 import run_mmseqs2

SHALLOW = 1000  # TEM-1 is very well represented; below this, treat as a failed search


def query_row(a3m: str) -> str:
    """Return an a3m's first record with insertion (lowercase) columns removed."""
    lines = a3m.splitlines()
    seq, started = [], False
    for line in lines:
        if line.startswith(">"):
            if started:
                break
            started = True
            continue
        if started and line.strip():
            seq.append(line.strip())
    return "".join(c for c in "".join(seq) if not c.islower() and c != "-")


def depth(a3m: str) -> int:
    return sum(1 for l in a3m.splitlines() if l.startswith(">"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--limit", type=int, help="only the first N mutations (timing test)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    wt = "".join(l.strip() for l in args.fasta.read_text().splitlines()
                 if l.strip() and not l.startswith(">"))
    if len(wt) != 263:
        sys.exit(f"expected 263 residues, got {len(wt)}")

    # Distinct mutations -> sequence. Built with the same assertion as the YAMLs.
    with args.manifest.open() as fh:
        seen = {}
        for r in csv.DictReader(fh):
            m = r["mutation_ambler"].strip()
            if m in seen:
                continue
            seen[m] = build(wt, int(r["position_boltz"]),
                            r["wt_aa"].strip(), r["mut_aa"].strip())
    muts = sorted(seen)
    if args.limit:
        muts = muts[: args.limit]

    msa_dir = args.out_dir
    msa_dir.mkdir(parents=True, exist_ok=True)
    # run_mmseqs2 appends "_env" to the prefix and creates it with os.mkdir, which
    # needs the parent to exist already.
    cache_root = msa_dir / "_cache"
    cache_root.mkdir(parents=True, exist_ok=True)

    # Resume: keep anything already on disk that passes the gate.
    todo = []
    kept = 0
    for m in muts:
        p = msa_dir / f"{m}.a3m"
        if p.exists() and query_row(p.read_text()) == seen[m]:
            kept += 1
        else:
            todo.append(m)

    print(f"WT                : {len(wt)} aa, {args.fasta}")
    print(f"distinct mutations: {len(seen)}" + (f"  (limited to {len(muts)})" if args.limit else ""))
    print(f"already valid     : {kept}")
    print(f"to fetch          : {len(todo)}  in batches of {args.batch_size}")
    if args.dry_run:
        print("\ndry run; nothing fetched")
        return
    if not todo:
        print("\nnothing to do")
        return

    batches = [todo[i:i + args.batch_size] for i in range(0, len(todo), args.batch_size)]
    fails, depths, t_start = [], {}, time.time()

    for bi, batch in enumerate(batches):
        # Content-addressed, NOT batch-indexed. run_mmseqs2 reuses <prefix>_env/out.tar.gz
        # whenever it exists, and reads records by position (101 + index within the
        # submitted list). A prefix keyed on batch number is reused across runs with
        # different batch sizes, so it returns alignments for whatever sequences the
        # PREVIOUS run put at those positions. Observed 2026-10-07: a batch-size-10
        # retry silently read a batch-size-50 cache and produced wrong-mutant
        # alignments; the row-0 gate caught it. Hashing the sequences makes a cache
        # hit possible only for an identical submission.
        digest = hashlib.sha256("\n".join(seen[m] for m in batch).encode()).hexdigest()[:16]
        prefix = cache_root / f"b_{digest}"
        t0 = time.time()
        print(f"\n--- batch {bi + 1}/{len(batches)}: {len(batch)} sequences")
        try:
            a3ms = run_mmseqs2([seen[m] for m in batch], prefix,
                               use_env=True, use_pairing=False)
        except Exception as e:  # noqa: BLE001
            fails.append(f"batch {bi}: run_mmseqs2 raised {type(e).__name__}: {e}")
            print(f"    FAILED: {e}")
            continue
        dt = time.time() - t0

        if len(a3ms) != len(batch):
            fails.append(f"batch {bi}: got {len(a3ms)} alignments for {len(batch)} sequences")
            continue

        for m, a3m in zip(batch, a3ms):
            row0 = query_row(a3m)
            if row0 != seen[m]:
                fails.append(f"{m}: a3m row 0 does not match the intended sequence")
                continue  # do NOT write a file that would fail the runtime check
            d = depth(a3m)
            if d < SHALLOW:
                fails.append(f"{m}: depth {d} < {SHALLOW}, treat as a failed search")
                continue
            (msa_dir / f"{m}.a3m").write_text(a3m)
            depths[m] = d

        print(f"    {dt:.1f}s  ({dt / len(batch):.1f}s per sequence)  "
              f"written {sum(1 for m in batch if m in depths)}/{len(batch)}")
        if bi + 1 < len(batches):
            time.sleep(3)  # be polite to a free shared service

    total = time.time() - t_start
    print(f"\nfetched {len(depths)} alignments in {total:.1f}s "
          f"({total / max(len(todo), 1):.1f}s per sequence)")
    if depths:
        ds = sorted(depths.values())
        print(f"depth: min {ds[0]}  median {ds[len(ds) // 2]}  max {ds[-1]}")
        print(f"disk : {sum((msa_dir / f'{m}.a3m').stat().st_size for m in depths) / 1e6:.1f} MB")
        remaining = len(seen) - kept - len(depths)
        if remaining > 0:
            print(f"\nextrapolated for the remaining {remaining}: "
                  f"{remaining * total / max(len(todo), 1) / 60:.1f} min")
    if fails:
        print(f"\nFAILED -- {len(fails)} problem(s):")
        for f in fails:
            print(f"  - {f}")
        sys.exit(1)
    print("\nall fetched alignments pass the row-0 gate")


if __name__ == "__main__":
    main()
