"""Collate Boltz affinity predictions into one tidy CSV.

Example:
    python collate.py --out CSV --manifest M --expect N \
        --logs 'logs/boltz_prod.12345_*.out' RUN_DIR...
"""
import argparse
import csv
import glob
import json
import re
import statistics
import sys
from pathlib import Path

# Boltz prints this and carries on when an alignment's first sequence does not match
# the chain sequence: it substitutes a single-row dummy and runs the job
# single-sequence (featurizerv2.py:253-301). It is a print, not a log record, and an
# errors-only check over stdout passes a run in which every mutant lost its MSA.
MSA_DUMMY_WARNING = "MSA does not match input sequence"


def check_logs(patterns: list[str]) -> tuple[list[str], int]:
    """Scan retained stdout for the dummy-MSA warning; returns (offenders, n_files)."""
    offenders, n = [], 0
    for pat in patterns:
        for path in sorted(glob.glob(pat)):
            n += 1
            try:
                text = Path(path).read_text(errors="replace")
            except OSError as e:  # noqa: PERF203
                offenders.append(f"{path}: unreadable ({e})")
                continue
            hits = text.count(MSA_DUMMY_WARNING)
            if hits:
                ids = sorted(set(re.findall(r"creating dummy\.\s+\d+\s+\[.*?\]\s+(\S+)", text)))
                offenders.append(f"{path}: {hits} warning(s)"
                                 + (f", affected ids include {ids[:5]}" if ids else ""))
    return offenders, n

# Exactly the columns requested, in order. Extras are appended after these.
CORE = ["job_id", "datasets", "class", "position_ref", "position_ambler",
        "position_boltz", "wt_aa", "mut_aa", "mutation_ambler", "ligand",
        "affinity_pred_value", "affinity_pred_value1", "affinity_pred_value2",
        "ensemble_disagreement", "affinity_probability_binary",
        "complex_plddt", "ligand_iptm", "confidence_score"]
EXTRA = ["affinity_probability_binary1", "affinity_probability_binary2",
         "run", "seed", "n_models"]
MANIFEST_COLS = ["datasets", "class", "position_ref", "position_ambler",
                 "position_boltz", "wt_aa", "mut_aa", "mutation_ambler", "ligand"]


def load_manifest(paths: list[Path]) -> dict[str, dict]:
    out = {}
    for p in paths:
        with p.open() as fh:
            for r in csv.DictReader(fh):
                jid = r.get("job_id", "").strip()
                if not jid:  # panel CSV has no job_id; it is keyed by mutation
                    continue
                out[jid] = r
    return out


def collect(run_dir: Path) -> tuple[list[dict], list[str]]:
    """Collect one row per complete prediction; returns (rows, incomplete names)."""
    rows, incomplete = [], []
    for results in sorted(run_dir.glob("boltz_results_*")):
        pred = results / "predictions"
        if not pred.is_dir():
            continue
        for d in sorted(p for p in pred.iterdir() if p.is_dir()):
            jid = d.name
            aff_p = d / f"affinity_{jid}.json"
            conf_p = d / f"confidence_{jid}_model_0.json"
            cif = d / f"{jid}_model_0.cif"
            if not (cif.exists() and cif.stat().st_size > 0 and aff_p.exists()):
                incomplete.append(f"{run_dir.name}/{jid}")
                continue
            try:
                aff = json.loads(aff_p.read_text())
                conf = json.loads(conf_p.read_text()) if conf_p.exists() else {}
            except json.JSONDecodeError as e:
                incomplete.append(f"{run_dir.name}/{jid} (bad JSON: {e})")
                continue
            v1, v2 = aff.get("affinity_pred_value1"), aff.get("affinity_pred_value2")
            rows.append({
                "job_id": jid,
                "affinity_pred_value": aff.get("affinity_pred_value"),
                "affinity_pred_value1": v1,
                "affinity_pred_value2": v2,
                "ensemble_disagreement": (abs(v1 - v2) if None not in (v1, v2) else None),
                "affinity_probability_binary": aff.get("affinity_probability_binary"),
                "affinity_probability_binary1": aff.get("affinity_probability_binary1"),
                "affinity_probability_binary2": aff.get("affinity_probability_binary2"),
                "complex_plddt": conf.get("complex_plddt"),
                "ligand_iptm": conf.get("ligand_iptm"),
                "confidence_score": conf.get("confidence_score"),
                "run": run_dir.name,
                "seed": run_dir.name.rsplit("seed", 1)[-1] if "seed" in run_dir.name else "",
                "n_models": len(list(d.glob(f"{jid}_model_*.cif"))),
            })
    return rows, incomplete


README = """# Boltz-2 TEM-1 affinity predictions

## Sign convention
`affinity_pred_value` is **log10(IC50 in uM)**. **LOWER = STRONGER binding.**

    pIC50 = 6 - affinity_pred_value          (unitless)
    dG    = (6 - affinity_pred_value) * 1.364  kcal/mol

The official Boltz docs conflate these two; they are not the same quantity.

## Two heads, never combined
`affinity_pred_value` (regression) and `affinity_probability_binary`
(classification) are trained on different data with different supervision.
Report them separately. Never average them or fold them into one score.

`affinity_pred_value1`/`2` are the two ensemble members;
`ensemble_disagreement` = |value1 - value2| and is a per-job confidence proxy.

## Columns
`position_ref` and `mut_aa` are the merge keys to the ThermoMPNN and Rosetta
tables and are named identically in all three.
`position_ref` is 1-286 (full length, includes the 23-residue signal peptide);
`position_ambler` is 26-290 with 239/253 unoccupied; `position_boltz` is 1-263
indexing the mature chain. position_boltz = position_ref - 23.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--manifest", type=Path, action="append", default=[])
    ap.add_argument("--expect", type=int)
    ap.add_argument("--logs", action="append", default=[], metavar="GLOB",
                    help="retained stdout to gate on, e.g. 'logs/boltz_prod.12345_*.out'")
    args = ap.parse_args()

    # Gate BEFORE writing anything: a tidy CSV from a run whose MSAs were silently
    # replaced is worse than no CSV, because it looks finished.
    if args.logs:
        offenders, n_files = check_logs(args.logs)
        # A gate over zero files has checked nothing, and must not say it passed.
        # The usual cause is a glob built from the wrong job name: stdout lands in
        # logs/%x.%A_%a.out, and a --job-name on the sbatch line overrides %x.
        if n_files == 0:
            print("REFUSING TO COLLATE -- --logs matched no files, so the dummy-MSA "
                  "check would pass without reading anything:")
            for pat in args.logs:
                print(f"  - {pat}")
            print("\nPoint --logs at the stdout the run actually wrote. Its name follows the\n"
                  "SUBMITTED job name, which a --job-name on the sbatch line overrides.")
            sys.exit(1)
        if offenders:
            print(f"REFUSING TO COLLATE -- dummy-MSA warning found in {len(offenders)} "
                  f"of {n_files} log file(s).")
            print("Those jobs ran SINGLE-SEQUENCE: their alignment was discarded because\n"
                  "its first row did not match the chain sequence. The affinity values are\n"
                  "not comparable to MSA-informed ones.")
            for o in offenders:
                print(f"  - {o}")
            print("\nFix the alignments (one per distinct sequence), regenerate the YAMLs,\n"
                  "and rerun. scripts/boltz/make_yamls.py now checks this before submission.")
            sys.exit(1)
        print(f"log gate: {n_files} file(s) checked, no dummy-MSA warning\n")
    else:
        print("WARNING: no --logs given, so the dummy-MSA check was SKIPPED.\n"
              "         Pass --logs 'logs/<jobname>.<jobid>_*.out' for production.\n")

    manifest = load_manifest(args.manifest)
    rows, incomplete = [], []
    for rd in args.run_dirs:
        r, inc = collect(rd)
        rows += r
        incomplete += inc

    for row in rows:
        src = manifest.get(row["job_id"], {})
        for c in MANIFEST_COLS:
            row.setdefault(c, src.get(c, ""))
            if not row[c]:
                row[c] = src.get(c, "")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CORE + EXTRA, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (args.out.parent / "README.md").write_text(README)

    print(f"wrote {args.out}  ({len(rows)} rows)")
    print(f"      {args.out.parent / 'README.md'}  (sign convention)")

    if incomplete:
        print(f"\nINCOMPLETE predictions ({len(incomplete)}) -- these have a directory "
              f"but no usable structure, so Phase 6 must DELETE them before any rerun:")
        for i in incomplete[:20]:
            print(f"  - {i}")
        if len(incomplete) > 20:
            print(f"  ... and {len(incomplete) - 20} more")

    if manifest:
        produced = {r["job_id"] for r in rows}
        missing = sorted(set(manifest) - produced)
        if missing:
            print(f"\nMISSING from the manifest ({len(missing)}): no prediction at all.")
            print("  Reconcile against the retained Phase 5 stdout before accepting.")
            for m in missing[:20]:
                print(f"  - {m}")
            if len(missing) > 20:
                print(f"  ... and {len(missing) - 20} more")

    vals = [r["affinity_pred_value"] for r in rows if r["affinity_pred_value"] is not None]
    if vals:
        print(f"\naffinity_pred_value: n={len(vals)} "
              f"min {min(vals):.3f}  median {statistics.median(vals):.3f}  max {max(vals):.3f}")
        print("  (log10 IC50 uM; lower = stronger binding)")

    if args.expect is not None and len(rows) != args.expect:
        print(f"\nROW COUNT MISMATCH: {len(rows)} rows, expected {args.expect}")
        sys.exit(1)


if __name__ == "__main__":
    main()
