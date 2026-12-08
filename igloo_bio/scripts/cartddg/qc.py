"""Quality control over a parsed cartesian_ddg scan.

Example:
    python qc.py
    python qc.py --outlier 10.0 --manifest manifest.csv
"""
import argparse
import contextlib
import csv
import os
import statistics
import sys


class _Tee:
    """Write to several streams at once."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)

    def flush(self):
        for s in self.streams:
            s.flush()


def write_list(path, ids):
    """Write one id per line, removing an earlier run's list when there are none."""
    if ids:
        with open(path, "w") as fh:
            fh.write("\n".join(ids) + "\n")
    elif os.path.exists(path):
        os.remove(path)


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return float("nan")
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs) ** 0.5
    dy = sum((y - my) ** 2 for y in ys) ** 0.5
    return num / (dx * dy) if dx and dy else float("nan")


def report(rows, expected, outlier, target, analysis):
    def f(row, key):
        v = row.get(key, "")
        return float(v) if v not in ("", None) else None

    print("=" * 66)
    print(f"QC  --  {target}")
    print("=" * 66)

    # 1. completion ---------------------------------------------------------
    found = {r["mutation_id"] for r in rows}
    missing = [m for m in expected if m not in found]
    print(f"\n[1] completion")
    print(f"    expected {len(expected)}, found {len(found)}, missing {len(missing)}")
    out = os.path.join(analysis, f"{target}_qc_missing.txt")
    write_list(out, missing)
    if missing:
        print(f"    first 20 missing: {', '.join(missing[:20])}")
        print(f"    full list -> {out}")

    # 2. convergence --------------------------------------------------------
    # Rosetta 3.13 never stops early (see parse_ddg.py), so every state runs all
    # DDG_ITERATIONS rounds and this is the only convergence check there is.
    n_conv = os.environ.get("DDG_N_CONVERGED", "2")
    score_cut = os.environ.get("DDG_SCORE_CUTOFF", "1.0")
    unconverged = [r for r in rows if r.get("converged") == "0"]
    n_wt = sum(r.get("converged_wt") == "0" for r in rows)
    n_mut = sum(r.get("converged_mut") == "0" for r in rows)
    print(f"\n[2] convergence  (lowest {n_conv} within {score_cut} REU, per state)")
    print(f"    not converged: {len(unconverged)} "
          f"({100 * len(unconverged) / max(len(rows), 1):.1f}%)  -- WT {n_wt}, mutant {n_mut}")
    if unconverged:
        worst = sorted(unconverged, key=lambda r: -abs(f(r, "ddg_kcal_2.94") or 0))[:10]
        for r in worst:
            print(f"      {r['mutation_id']:>10s}  ddg={f(r,'ddg_kcal_2.94'):+7.2f} kcal/mol")
    write_list(os.path.join(analysis, f"{target}_qc_unconverged.txt"),
               [r["mutation_id"] for r in unconverged])

    # 3. outliers -----------------------------------------------------------
    outliers = [r for r in rows
                if (f(r, "ddg_kcal_2.94") or 0) and abs(f(r, "ddg_kcal_2.94")) > outlier]
    print(f"\n[3] outliers  (|ddG| > {outlier} kcal/mol)")
    print(f"    {len(outliers)} flagged for manual review")
    for r in sorted(outliers, key=lambda r: -abs(f(r, "ddg_kcal_2.94")))[:15]:
        print(f"      {r['mutation_id']:>10s}  ddg={f(r,'ddg_kcal_2.94'):+8.2f}  "
              f"rounds={r['rounds_wt']}/{r['rounds_mut']}  converged={r['converged']}")
    write_list(os.path.join(analysis, f"{target}_qc_outliers.txt"),
               [r["mutation_id"] for r in outliers])

    # 4. burial trend -------------------------------------------------------
    print(f"\n[4] burial trend")
    per_pos = {}
    for r in rows:
        v, s = f(r, "ddg_kcal_2.94"), f(r, "relative_sasa")
        if v is None or s is None:
            continue
        per_pos.setdefault((int(r["pdb_resnum"]), s), []).append(v)
    if len(per_pos) < 3:
        print("    not enough positions with SASA to assess")
    else:
        pos_med = {k: statistics.median(v) for k, v in per_pos.items()}
        sasas = [s for (_, s) in pos_med]
        meds = list(pos_med.values())
        rho = pearson(sasas, meds)
        print(f"    positions: {len(pos_med)}")
        print(f"    Pearson r(relative SASA, per-position median ddG) = {rho:+.3f}")
        print("    (expect clearly negative: buried positions less tolerant)")

        cut = float(os.environ.get("BURIAL_RSA_CUTOFF", 0.20))
        buried = [m for (_, s), m in pos_med.items() if s < cut]
        exposed = [m for (_, s), m in pos_med.items() if s >= cut]
        if buried and exposed:
            print(f"    buried  (rSASA < {cut}): n={len(buried):4d}  "
                  f"median {statistics.median(buried):+6.2f} kcal/mol")
            print(f"    exposed (rSASA >= {cut}): n={len(exposed):4d}  "
                  f"median {statistics.median(exposed):+6.2f} kcal/mol")
            delta = statistics.median(buried) - statistics.median(exposed)
            print(f"    difference: {delta:+.2f} kcal/mol")
            if delta <= 0:
                print("    ! WARNING: buried positions are NOT more destabilising.")
                print("      Check the numbering map and the relax step before trusting this scan.")

        print("\n    binned by relative SASA:")
        bins = [(0, .05), (.05, .1), (.1, .2), (.2, .3), (.3, .5), (.5, 1.01)]
        for lo, hi in bins:
            vals = [m for (_, s), m in pos_med.items() if lo <= s < hi]
            if vals:
                print(f"      {lo:.2f}-{hi:.2f}  n={len(vals):4d}  "
                      f"median {statistics.median(vals):+6.2f}")

    # class breakdown -------------------------------------------------------
    print(f"\n[5] classification")
    counts = {}
    for r in rows:
        counts[r["class"]] = counts.get(r["class"], 0) + 1
    for k in ("stabilizing", "neutral", "destabilizing"):
        n = counts.get(k, 0)
        print(f"    {k:14s} {n:6d}  ({100 * n / max(len(rows), 1):5.1f}%)")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outlier", type=float, default=10.0,
                    help="|ddG| kcal/mol above which to flag for manual review")
    ap.add_argument("--table", default=None)
    ap.add_argument("--manifest", default=os.environ.get("MANIFEST"))
    args = ap.parse_args()

    target = os.environ.get("TARGET", "target")
    analysis = os.environ.get("D_ANALYSIS", ".")
    table = args.table or os.path.join(analysis, f"{target}_dms_ddg.csv")
    if not os.path.exists(table):
        sys.exit(f"FATAL: {table} not found. Run parse_ddg.py first.")

    with open(table) as fh:
        rows = list(csv.DictReader(fh))
    with open(args.manifest) as fh:
        expected = [r["mutation_id"] for r in csv.DictReader(fh)]

    out = os.path.join(analysis, f"{target}_qc_report.txt")
    with open(out, "w") as fh, contextlib.redirect_stdout(_Tee(sys.stdout, fh)):
        report(rows, expected, args.outlier, target, analysis)
    print(f"report -> {out}")


if __name__ == "__main__":
    main()
