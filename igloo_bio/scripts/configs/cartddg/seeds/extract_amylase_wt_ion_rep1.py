"""Extract amylase_wt_ion_rep1's actual per-call ddG seeds into amylase_wt_ion_rep1.csv.

Example:
    python3 scripts/configs/cartddg/seeds/extract_amylase_wt_ion_rep1.py --check
    python3 scripts/configs/cartddg/seeds/extract_amylase_wt_ion_rep1.py --write
"""
import argparse
import csv
import io
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[4]
TREE = ROOT / "results/cartddg/amylase_wt_ion_rep1"
OUT = pathlib.Path(__file__).resolve().parent / "amylase_wt_ion_rep1.csv"
FIELDS = ["kind", "unit", "seed", "n_mutations", "mutations", "source", "note"]
REAL_SEED = re.compile(r"real_seed=(-?\d+)")


def log_seed(log: pathlib.Path) -> str:
    with open(log, errors="replace") as fh:
        for _, line in zip(range(50), fh):
            m = REAL_SEED.search(line)
            if m:
                return m.group(1)
    sys.exit(f"FATAL: no real_seed= line in {log}")


def build() -> str:
    rows = []
    for r in csv.DictReader(open(TREE / "03_run/runlog_units.csv")):
        att = TREE / "03_run" / r["attempt"]
        s_log = log_seed(att / "rosetta.log")
        s_txt = (att / "seed.txt").read_text().splitlines()[0]
        if not (s_log == s_txt == r["seed"]):
            sys.exit(f"FATAL: {r['unit']}: rosetta.log {s_log}, seed.txt {s_txt}, "
                     f"runlog {r['seed']} disagree")
        words = (att / "mutations.txt").read_text().split()
        if words[0] != f"unit={r['unit']}" or len(words) - 1 != int(r["n_mutations"]):
            sys.exit(f"FATAL: {att}/mutations.txt does not match the runlog row")
        muts = words[1:]
        rows.append({
            "kind": "call", "unit": r["unit"], "seed": s_log,
            "n_mutations": len(muts), "mutations": ";".join(muts),
            "source": f"03_run/{r['attempt']}/rosetta.log",
            "note": "" if len(muts) == 19 else
                    "original call ran 18: the 19th mutation came from the older runner (kind=single)",
        })

    # The older runner's results that are still the stored value: exactly the analysis
    # rows with no attempt. The other 18 entries in 03_run/runlog.csv were superseded by
    # grouped calls (their result dir carries a source.txt naming the call).
    table = TREE / "04_analysis/amylase_wt_ion_dms_ddg.csv"
    singles = [r["mutation_id"] for r in csv.DictReader(open(table)) if not r["attempt"]]
    if len(singles) != 8:
        sys.exit(f"FATAL: expected 8 older-runner results, found {len(singles)}")
    for mid in singles:
        rdir = TREE / "03_run/results" / mid
        if (rdir / "source.txt").exists():
            sys.exit(f"FATAL: {mid} has a source.txt, so it is not an older-runner result")
        rows.append({
            "kind": "single", "unit": mid, "seed": log_seed(rdir / "rosetta.log"),
            "n_mutations": 1, "mutations": mid,
            "source": f"03_run/results/{mid}/rosetta.log",
            "note": "older one-call-per-mutation runner, run with -ddg:optimize_proline on",
        })

    def key(r):
        return (r["kind"] != "call", int(re.match(r"[A-Z](\d+)", r["unit"]).group(1)), r["unit"])

    rows.sort(key=key)
    units = [r["unit"] for r in rows]
    if len(units) != len(set(units)):
        sys.exit("FATAL: duplicate unit ids")
    if sum(int(r["n_mutations"]) for r in rows) != 8075:
        sys.exit("FATAL: table does not cover 8075 mutations")
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=FIELDS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="rebuild in memory, compare to disk")
    g.add_argument("--write", action="store_true", help="rebuild and write the CSV")
    args = ap.parse_args()
    text = build()
    n = text.count("\n") - 1
    if args.write:
        OUT.write_text(text)
        print(f"wrote {OUT.relative_to(ROOT)} ({n} rows)")
    elif OUT.exists() and OUT.read_text() == text:
        print(f"OK {OUT.relative_to(ROOT)} matches rep1's logs ({n} rows)")
    else:
        sys.exit(f"MISMATCH: {OUT.relative_to(ROOT)} differs from what rep1's logs give")


if __name__ == "__main__":
    main()
