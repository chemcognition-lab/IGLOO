"""Extrapolate full-scan cost and SLURM settings from the calls that have finished.

Example:
    python estimate_runtime.py
    python estimate_runtime.py --cores 24 --target-hours 2.5 --headroom 1.3
"""
import argparse
import csv
import glob
import math
import os
import statistics
import sys

from ddg_runs import is_proline, plan_units, unit_class

AAS = "ACDEFGHIKLMNPQRSTVWY"
MAX_ARRAY = 1000   # this cluster's MaxArraySize is 1001, so indices 1..1000
# Killarney: CPU-only jobs land on gpubase_l40s_* by requested time (sinfo, 2026-10-03).
PARTITIONS = ((3, "b1, 168 nodes"), (12, "b2, 126 nodes"), (24, "b3, 84 nodes"),
              (72, "b4, 42 nodes"), (168, "b5, 17 nodes"))


def full_scan(numbering_map):
    """Return every mutation the full scan will run, in manifest order."""
    rows = []
    with open(numbering_map) as fh:
        for r in csv.DictReader(fh):
            if r["is_protein"] == "1" and r["is_target_chain"] == "1":
                rows += [{"wt_aa": r["wt_aa"], "pdb_resnum": r["pdb_resnum"],
                          "pose_resnum": r["pose_resnum"], "mut_aa": m}
                         for m in AAS if m != r["wt_aa"]]
    return rows


def stored_rounds(results_dir, mid):
    """Return WT rounds in the legacy runner's stored .ddg for `mid`, or None."""
    rdir = os.path.join(results_dir or "", mid)
    if os.path.exists(os.path.join(rdir, "source.txt")):
        return None
    for path in glob.glob(os.path.join(rdir, "*.ddg")):
        return sum(1 for ln in open(path)
                   if ln.startswith("COMPLEX:") and ln.split()[2].startswith("WT")) or None
    return None


def read_calls(runlog, legacy_runlog, results_dir, iters):
    """Read every cleanly finished call, scaling its time to `iters` rounds.

    Returns:
        ([(n_mutants, n_proline, seconds)], {"up": n, "down": n}).
    """
    calls, rescaled = [], {"up": 0, "down": 0}

    def note(ran):
        if ran < iters:
            rescaled["up"] += 1
        elif ran > iters:
            rescaled["down"] += 1
    if runlog and os.path.exists(runlog):
        with open(runlog) as fh:
            for r in csv.DictReader(fh):
                if r["status"] == "ok" and r["exit_code"] == "0":
                    ran = int(r.get("iterations") or iters)
                    note(ran)
                    calls.append((int(r["n_mutations"]), int(r["n_proline"]),
                                  float(r["seconds"]) * iters / ran))
    if legacy_runlog and os.path.exists(legacy_runlog):
        last = {}   # last row wins, so a re-run supersedes an earlier attempt
        with open(legacy_runlog) as fh:
            for r in csv.DictReader(fh):
                if r.get("exit_code") == "0":
                    last[r["mutation_id"]] = float(r["seconds"])
        for mid, t in last.items():
            ran = stored_rounds(results_dir, mid)
            if not ran:
                continue
            note(ran)
            calls.append((1, int(mid[0] == "P" or mid[-1] == "P"), t * iters / ran))
    return calls, rescaled


def hms(hours):
    """Format hours as a SLURM --time, rounded up to 15 min; D-HH:MM:SS from a day up."""
    total_min = int(math.ceil(hours * 60 / 15.0)) * 15
    days, rest = divmod(total_min, 24 * 60)
    hhmm = f"{rest // 60:02d}:{rest % 60:02d}:00"
    return f"{days}-{hhmm}" if days else hhmm


def partition(hours):
    for limit, name in PARTITIONS:
        if math.ceil(hours * 4) / 4 <= limit:
            return name
    return "over every partition's limit"


def unit_cost(muts, u, v):
    n_pro = sum(is_proline(m) for m in muts)
    return u * (1 + len(muts) - n_pro) + v * n_pro


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", type=int, default=int(os.environ.get("SMOKE_CORES", 24)),
                    help="cores you expect to run on concurrently")
    ap.add_argument("--target-hours", type=float, default=2.5,
                    help="desired worst-case wall time per SLURM array task")
    ap.add_argument("--headroom", type=float, default=1.3,
                    help="multiplier on the slowest unit when setting --time")
    ap.add_argument("--runlog", default=os.environ.get("RUNLOG"))
    ap.add_argument("--legacy-runlog", default=os.environ.get("LEGACY_RUNLOG"))
    ap.add_argument("--numbering-map", default=os.environ.get("NUMBERING_MAP"))
    args = ap.parse_args()

    if not args.numbering_map or not os.path.exists(args.numbering_map):
        sys.exit(f"FATAL: no numbering map at {args.numbering_map}; run make_mutfiles.py")
    iters = int(os.environ.get("DDG_ITERATIONS", 5))
    calls, rescaled = read_calls(args.runlog, args.legacy_runlog,
                                 os.environ.get("RESULTS_DIR"), iters)
    if not calls:
        sys.exit("FATAL: no finished cartesian_ddg call in either runlog; run the smoke test first")

    flags = []
    for way, effect in (("down", "understate"), ("up", "overstate")):
        if rescaled[way]:
            flags.append(f"{rescaled[way]} timing(s) scaled {way} to DDG_ITERATIONS={iters}; "
                         f"per-call setup is scaled too, so they slightly {effect}")
    sampled = os.environ.get("DDG_OPTIMIZE_PROLINE") == "true"
    if not sampled:
        # Every mutant, proline or not, is one ordinary relax: fit u from all calls.
        calls = [(n, 0, t) for n, _, t in calls]
        flags.append("optimize_proline is off: a proline-involved mutant costs u like any other")
    u_samples = [t / (1 + n) for n, p, t in calls if p == 0]
    if not u_samples:
        u_samples = [t / (1 + n) for n, p, t in calls]
        flags.append("no proline-free call measured: u pooled over all calls")
    u_med, u_hi = statistics.median(u_samples), max(u_samples)

    v_samples = [max(0.0, (t - u_med * (1 + n - p)) / p) for n, p, t in calls if p > 0]
    if v_samples:
        v_med, v_hi = statistics.median(v_samples), max(v_samples)
    else:
        v_med, v_hi = u_med, u_hi
        if sampled:
            flags.append("no proline call measured: v assumed equal to u")

    scan = full_scan(args.numbering_map)
    n_pro = sum(is_proline(m) for m in scan)
    n_pos = len({m["pdb_resnum"] for m in scan})

    print("=" * 66)
    print("RUNTIME EXTRAPOLATION")
    print("=" * 66)
    print(f"\nmeasured ({len(calls)} finished calls, at DDG_ITERATIONS={iters})")
    print(f"  u, WT or non-proline mutant : median {u_med / 60:6.1f} min  slowest {u_hi / 60:6.1f} min"
          f"  (n={len(u_samples)})")
    if sampled:
        print(f"  v, proline-involved mutant  : median {v_med / 60:6.1f} min  slowest {v_hi / 60:6.1f} min"
              f"  (n={len([1 for _, p, _ in calls if p > 0])})")
    else:
        print("  v, proline-involved mutant  : = u")
    for f in flags:
        print(f"  ! {f}")

    native_pro = [m for m in scan if m["wt_aa"] == "P"]
    n_pro_pos = len({m["pdb_resnum"] for m in native_pro})
    classes = (("ordinary", "MUTS_PER_RUN", n_pos - n_pro_pos, "positions"),
               ("proline", "MUTS_PER_RUN_PRO", n_pro_pos, "native prolines"))

    def report(per_run, per_run_pro):
        units = plan_units(scan, per_run, per_run_pro)
        cpu = sum(unit_cost(m, u_med, v_med) for _, _, m in units) / 3600
        cpu_hi = sum(unit_cost(m, u_hi, v_hi) for _, _, m in units) / 3600
        by_class = {c: [m for _, key, m in units if unit_class(key) == c] for c, *_ in classes}
        return units, cpu, cpu_hi, by_class

    # The plan env.sh configures: the one 03_ddg_array.sh will actually run.
    per_run = int(os.environ.get("MUTS_PER_RUN", 19))
    per_run_pro = int(os.environ.get("MUTS_PER_RUN_PRO", per_run))
    units, cpu, cpu_hi, by_class = report(per_run, per_run_pro)
    # The old layout: every mutation its own call with its own WT.
    cpu_single = (sum(u_med + (v_med if is_proline(m) else u_med) for m in scan)) / 3600

    print(f"\nfull scan: {len(scan)} mutations at {n_pos} positions "
          f"({len(scan) - n_pro} non-proline, {n_pro} proline)")
    print(f"\nplan in env.sh: MUTS_PER_RUN={per_run}, MUTS_PER_RUN_PRO={per_run_pro}, "
          f"{len(units)} units")
    print(f"  CPU time, at the medians   : {cpu:8.0f} CPU-hours")
    print(f"  CPU time, at the slowest   : {cpu_hi:8.0f} CPU-hours")
    saving = f"(shared WT saves {100 * (1 - cpu / cpu_single):.0f}%)" if cpu_single else ""
    print(f"  one mutation per call      : {cpu_single:8.0f} CPU-hours at the medians {saving}")
    print(f"  wall at {args.cores} concurrent tasks: {cpu / args.cores:6.1f} h"
          f"  ({cpu / args.cores / 24:.1f} days) at the medians")

    # Each class is its own array, with --time from its own slowest unit, so the
    # short ordinary units are not held to the native prolines' limit.
    print(f"\n  per class, costed at the slowest times (--time = slowest x {args.headroom:g}):")
    submit = []
    for cls, knob, n_cls, what in classes:
        muts = by_class[cls]
        if not muts:
            continue
        slowest = max(unit_cost(m, u_hi, v_hi) for m in muts) / 3600
        typical = statistics.median(unit_cost(m, u_med, v_med) for m in muts) / 3600
        limit = slowest * args.headroom
        print(f"  {cls:<9s} {len(muts):4d} units ({n_cls} {what}): typical {typical:5.2f} h, "
              f"slowest {slowest:5.2f} h -> --time={hms(limit)}  {partition(limit)}")
        for start in range(0, len(muts), MAX_ARRAY):
            size = min(MAX_ARRAY, len(muts) - start)
            offset = f" --offset {start}" if start else ""
            submit.append(f"    sbatch --account=$SLURM_ACCOUNT --array=1-{size} --time={hms(limit)} \\\n"
                          f"           scripts/cartddg/03_ddg_array.sh --class {cls}{offset}")
    print("\n  submit, from the repository root:")
    print("\n".join(submit))

    # For comparison: the largest split whose slowest unit fits --target-hours. Only
    # values that change how a 19-mutation position splits are worth trying: 10
    # through 18 all give 10 + 9, so 10 stands for them.
    candidates = sorted({math.ceil(19 / g) for g in range(1, 20)}, reverse=True)

    def fit(rows):
        worst = 0.0
        for k in candidates:
            worst = max(unit_cost(m, u_hi, v_hi) for _, _, m in plan_units(rows, k)) / 3600
            if worst <= args.target_hours:
                return k, worst
        return candidates[-1], worst

    fit_k, _ = fit([m for m in scan if m["wt_aa"] != "P"])
    fit_kp, _ = fit(native_pro) if native_pro else (fit_k, 0.0)
    if (fit_k, fit_kp) != (per_run, per_run_pro):
        f_units, f_cpu, _, _ = report(fit_k, fit_kp)
        print(f"\n  to keep every job under {args.target_hours:g} h instead: MUTS_PER_RUN={fit_k}, "
              f"MUTS_PER_RUN_PRO={fit_kp} -> {len(f_units)} units, {f_cpu:.0f} CPU-hours "
              f"at the medians")
    print("\n  A unit that times out keeps the mutants it finished; resubmitting the same")
    print("  command runs only the rest.")
    print()


if __name__ == "__main__":
    main()
