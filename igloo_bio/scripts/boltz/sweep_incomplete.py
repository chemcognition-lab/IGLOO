"""Delete incomplete prediction directories before any resubmission.

Example:
    python sweep_incomplete.py RUN_DIR...
    python sweep_incomplete.py --delete RUN_DIR...
"""
import argparse
import json
import shutil
import sys
from pathlib import Path


def is_complete(d: Path) -> tuple[bool, str]:
    jid = d.name
    cif = d / f"{jid}_model_0.cif"
    aff = d / f"affinity_{jid}.json"
    if not cif.exists():
        return False, "no model_0.cif"
    if cif.stat().st_size == 0:
        return False, "model_0.cif is empty"
    if not aff.exists():
        return False, "no affinity JSON"
    try:
        data = json.loads(aff.read_text())
    except json.JSONDecodeError as e:
        return False, f"affinity JSON unparseable ({e})"
    if data.get("affinity_pred_value") is None:
        return False, "affinity JSON has no affinity_pred_value"
    return True, ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+", type=Path)
    ap.add_argument("--delete", action="store_true",
                    help="actually remove the directories (default: dry run)")
    args = ap.parse_args()

    bad, n_ok = [], 0
    for rd in args.run_dirs:
        for results in sorted(rd.glob("boltz_results_*")):
            pred = results / "predictions"
            if not pred.is_dir():
                continue
            for d in sorted(p for p in pred.iterdir() if p.is_dir()):
                ok, why = is_complete(d)
                if ok:
                    n_ok += 1
                else:
                    bad.append((d, why))

    print(f"scanned {len(args.run_dirs)} run dir(s): {n_ok} complete, {len(bad)} incomplete")
    if not bad:
        print("nothing to delete; resubmission is safe")
        return

    for d, why in bad:
        print(f"  {'DELETING' if args.delete else 'would delete'}  {d}  ({why})")
        if args.delete:
            shutil.rmtree(d)

    print(f"\n{'deleted' if args.delete else 'would delete'} {len(bad)} directory(ies)")
    if not args.delete:
        print("dry run only -- rerun with --delete to act, THEN resubmit the chunk")
        sys.exit(1)


if __name__ == "__main__":
    main()
