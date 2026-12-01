"""Generate one Boltz YAML per job, verifying every one after writing.

Example:
    python make_yamls.py --fasta F --ligands L --out DIR --msa-dir MSA --manifest CSV
    python make_yamls.py --fasta F --ligands L --out DIR --msa A3M --wt
"""
import argparse
import csv
import sys
from pathlib import Path

import yaml

SIGNAL_PEPTIDE_LEN = 23
# Panel role -> ligand. The ESBL alleles and the negative control are the cefotaxime
# readout; everything else is scored against ampicillin, the deepest dataset.
ROLE_LIGAND = {
    "esbl": "cefotaxime",
    "esbl+kinetics": "cefotaxime",
    "negative_control": "cefotaxime",
    "kinetics": "ampicillin",
}


def build(seq: str, pos_boltz: int | None, wt: str, mut: str) -> str:
    """Apply a single substitution, asserting the WT identity first."""
    if pos_boltz is None:
        return seq
    actual = seq[pos_boltz - 1]
    if actual != wt:
        msg = (f"refusing to substitute: wt_aa={wt} but mature[{pos_boltz}]={actual}")
        raise ValueError(msg)
    return seq[: pos_boltz - 1] + mut + seq[pos_boltz:]


def query_row(a3m_path: Path) -> str:
    """Return an a3m's first record with insertion and gap columns removed."""
    seq, started = [], False
    for line in a3m_path.read_text().splitlines():
        if line.startswith(">"):
            if started:
                break
            started = True
            continue
        if started and line.strip():
            seq.append(line.strip())
    return "".join(c for c in "".join(seq) if not c.islower() and c != "-")


def write_job(out: Path, job_id: str, seq: str, smiles: str, msa: Path) -> None:
    doc = {
        "version": 1,
        "sequences": [
            {"protein": {"id": "A", "sequence": seq, "msa": str(msa)}},
            {"ligand": {"id": "B", "smiles": smiles}},
        ],
        "properties": [{"affinity": {"binder": "B"}}],
    }
    path = out / f"{job_id}.yaml"
    with path.open("w") as fh:
        yaml.safe_dump(doc, fh, sort_keys=False, default_flow_style=False, width=10**6)


def verify(path: Path, wt_seq: str, expect: tuple[int, str] | None,
           smiles: str, msa: Path) -> list[str]:
    """Read the YAML back and confirm it says what it was meant to say."""
    fails = []
    doc = yaml.safe_load(path.read_text())
    prot = doc["sequences"][0]["protein"]
    lig = doc["sequences"][1]["ligand"]
    seq = prot["sequence"]

    if len(seq) != len(wt_seq):
        fails.append(f"{path.name}: sequence is {len(seq)} aa, expected {len(wt_seq)}")
    diffs = [i for i, (a, b) in enumerate(zip(wt_seq, seq), start=1) if a != b]
    if expect is None:
        if diffs:
            fails.append(f"{path.name}: WT job differs from WT at {diffs}")
    else:
        pos, mut = expect
        if diffs != [pos]:
            fails.append(f"{path.name}: differs from WT at {diffs}, expected only [{pos}]")
        elif seq[pos - 1] != mut:
            fails.append(f"{path.name}: position {pos} is {seq[pos-1]}, expected {mut}")
    if lig["smiles"] != smiles:
        fails.append(f"{path.name}: SMILES changed through YAML\n"
                     f"      wrote {smiles}\n      read  {lig['smiles']}")
    if prot["msa"] != str(msa):
        fails.append(f"{path.name}: msa path is {prot['msa']!r}")
    # THE GATE: the alignment's first row must equal this job's sequence exactly,
    # or Boltz will throw the alignment away at runtime and say so only in a warning.
    elif not Path(prot["msa"]).exists():
        fails.append(f"{path.name}: msa file does not exist: {prot['msa']}")
    else:
        row0 = query_row(Path(prot["msa"]))
        if row0 != seq:
            n = sum(1 for a, b in zip(row0, seq) if a != b) if len(row0) == len(seq) else -1
            fails.append(
                f"{path.name}: MSA row 0 != this job's sequence "
                f"({'length ' + str(len(row0)) + ' vs ' + str(len(seq)) if n < 0 else str(n) + ' mismatch(es)'})"
                f" -- Boltz would substitute a dummy MSA. msa={prot['msa']}")
    if doc["properties"][0]["affinity"]["binder"] != "B":
        fails.append(f"{path.name}: affinity binder is not the ligand chain B")
    return fails


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True, type=Path)
    ap.add_argument("--ligands", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    m = ap.add_mutually_exclusive_group(required=True)
    m.add_argument("--msa", type=Path, help="one alignment for every job (WT only)")
    m.add_argument("--msa-dir", type=Path,
                   help="per-mutation alignments, <dir>/<mutation_ambler>.a3m")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--manifest", type=Path)
    g.add_argument("--panel", type=Path)
    g.add_argument("--wt", action="store_true")
    args = ap.parse_args()

    wt_seq = "".join(l.strip() for l in args.fasta.read_text().splitlines()
                     if l.strip() and not l.startswith(">"))
    if len(wt_seq) != 263:
        sys.exit(f"expected 263 residues in {args.fasta}, got {len(wt_seq)}")
    if args.msa:
        shared_msa = args.msa.resolve()
        if not shared_msa.exists():
            sys.exit(f"MSA not found: {shared_msa}")
        if args.manifest or args.panel:
            print("NOTE: --msa gives every job the SAME alignment. Boltz only uses an\n"
                  "      alignment whose first row matches the chain sequence, so this is\n"
                  "      correct only if every job has that sequence. Use --msa-dir for\n"
                  "      mutants; per-job verification below will fail otherwise.")
    else:
        shared_msa = None
        if not args.msa_dir.is_dir():
            sys.exit(f"MSA directory not found: {args.msa_dir}")
        if args.wt:
            sys.exit("--msa-dir is for mutations; use --msa with --wt")
    with args.ligands.open() as fh:
        smiles_of = {r["ligand"].strip(): r["smiles"].strip()
                     for r in csv.DictReader(fh)}

    args.out.mkdir(parents=True, exist_ok=True)
    jobs = []  # (job_id, pos_boltz|None, wt_aa, mut_aa, ligand, mutation|None)

    if args.wt:
        for lig in sorted(smiles_of):
            jobs.append((f"WT_{lig}", None, "", "", lig, None))
    else:
        src = args.manifest or args.panel
        with src.open() as fh:
            for r in csv.DictReader(fh):
                if args.panel:
                    role = r["role"].strip()
                    if role not in ROLE_LIGAND:
                        sys.exit(f"unknown panel role {role!r} for {r['mutation_ambler']}")
                    lig = ROLE_LIGAND[role]
                    job_id = f"{r['mutation_ambler'].strip()}_{lig}"
                else:
                    lig = r["ligand"].strip()
                    job_id = r["job_id"].strip()
                jobs.append((job_id, int(r["position_boltz"]), r["wt_aa"].strip(),
                             r["mut_aa"].strip(), lig, r["mutation_ambler"].strip()))

    fails, by_ligand, missing_msa = [], {}, []
    for job_id, pos, wt, mut, lig, mutation in jobs:
        if lig not in smiles_of:
            fails.append(f"{job_id}: ligand {lig!r} not in {args.ligands}")
            continue
        if shared_msa is not None:
            msa = shared_msa
        else:
            msa = (args.msa_dir / f"{mutation}.a3m").resolve()
            if not msa.exists():
                missing_msa.append(mutation)
                continue
        seq = build(wt_seq, pos, wt, mut)
        write_job(args.out, job_id, seq, smiles_of[lig], msa)
        fails += verify(args.out / f"{job_id}.yaml", wt_seq,
                        None if pos is None else (pos, mut), smiles_of[lig], msa)
        by_ligand[lig] = by_ligand.get(lig, 0) + 1

    if missing_msa:
        uniq = sorted(set(missing_msa))
        fails.append(f"no alignment for {len(uniq)} mutation(s), "
                     f"{len(missing_msa)} job(s) not written: {uniq[:10]}"
                     + (" ..." if len(uniq) > 10 else ""))

    print(f"wrote {sum(by_ligand.values())} of {len(jobs)} YAMLs to {args.out}")
    print(f"  per ligand: {dict(sorted(by_ligand.items()))}")
    print(f"  msa       : {shared_msa if shared_msa else str(args.msa_dir) + '/<mutation>.a3m'}")
    if fails:
        print(f"\nVERIFICATION FAILED -- {len(fails)} problem(s):")
        for f in fails:
            print(f"  - {f}")
        sys.exit(1)
    print("  every YAML read back and verified")


if __name__ == "__main__":
    main()
