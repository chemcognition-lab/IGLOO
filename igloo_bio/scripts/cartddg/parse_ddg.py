"""Collect cartesian_ddg results into one tidy table.

Example:
    python parse_ddg.py                    # parse everything -> 04_analysis/
    python parse_ddg.py --validate <dir>   # exit 0 if that result is usable
"""
import argparse
import csv
import glob
import os
import re
import statistics
import sys

import run_settings

ROUND_RE = re.compile(r"Round(\d+):")


def parse_ddg_file(path):
    """Parse a .ddg into {"WT": [(round, total, terms)], "MUT": [...], "mut_tags": set}."""
    states = {"WT": [], "MUT": [], "mut_tags": set()}
    for line in open(path):
        if not line.startswith("COMPLEX:"):
            continue
        fields = line.split()
        m = ROUND_RE.search(fields[1]) if len(fields) > 1 else None
        if not m:
            continue
        rnd = int(m.group(1))
        label = fields[2].rstrip(":")
        state = "WT" if label.startswith("WT") else "MUT"
        try:
            total = float(fields[3])
        except (IndexError, ValueError):
            continue
        # Remaining fields are "term:" "value" pairs.
        terms, rest = {}, fields[4:]
        for i in range(0, len(rest) - 1, 2):
            if rest[i].endswith(":"):
                try:
                    terms[rest[i][:-1]] = float(rest[i + 1])
                except ValueError:
                    pass
        states[state].append((rnd, total, terms))
        if state == "MUT":
            states["mut_tags"].add(label)
    return states


def load_result(result_dir):
    """Load one result directory; returns (states, ddg_name) or (None, reason)."""
    ddgs = sorted(glob.glob(os.path.join(result_dir, "*.ddg")))
    if not ddgs:
        return None, "no .ddg"
    states = parse_ddg_file(ddgs[0])
    if not states["WT"] or not states["MUT"]:
        return None, "no WT/MUT rounds parsed"
    if len(states["mut_tags"]) != 1:
        # A raw multi-mutant .ddg from an attempt directory, not a split result.
        return None, f"{len(states['mut_tags'])} mutant tags, expected 1"
    return states, os.path.basename(ddgs[0])


def settings_problem(result_dir, fp):
    """Return why the result's settings stamp differs from `fp`, or None if it matches."""
    stamp = run_settings.read_stamp(result_dir)
    if stamp is None:
        return "no settings stamp"
    if stamp != fp:
        return f"settings changed: made under {stamp}, current are {fp}"
    return None


def validate(result_dir, min_wt_rounds=0, settings=None):
    """Return (ok, reason) for whether a stored result is complete and current."""
    states, why = load_result(result_dir)
    if states is None:
        return False, why
    nwt, nmut = len(states["WT"]), len(states["MUT"])
    if nwt < min_wt_rounds:
        return False, f"stale: {nwt} WT rounds, DDG_ITERATIONS is {min_wt_rounds}"
    if settings is not None:
        problem = settings_problem(result_dir, settings)
        if problem:
            return False, f"stale: {problem}"
    return True, f"{nwt} WT / {nmut} MUT rounds"


def read_source(result_dir):
    out = {}
    path = os.path.join(result_dir, "source.txt")
    if os.path.exists(path):
        for line in open(path):
            k, _, v = line.strip().partition("=")
            out[k] = v
    return out


def converged(scores, n_needed, cutoff):
    """Apply cartesian_ddg's MutationSet::is_converged rule after the fact."""
    if len(scores) < n_needed:
        return False
    best = min(scores)
    return sum(1 for s in scores if abs(s - best) < cutoff) >= n_needed


def classify(ddg_kcal, cutoff):
    if ddg_kcal <= -cutoff:
        return "stabilizing"
    if ddg_kcal >= cutoff:
        return "destabilizing"
    return "neutral"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", metavar="DIR",
                    help="check one result directory and exit")
    ap.add_argument("--results", default=os.environ.get("RESULTS_DIR"))
    ap.add_argument("--manifest", default=os.environ.get("MANIFEST"))
    ap.add_argument("--pdb", default=os.environ.get("RELAXED_PDB"))
    ap.add_argument("--chain", default=os.environ.get("CHAIN", "A"))
    ap.add_argument("--outdir", default=os.environ.get("D_ANALYSIS"))
    ap.add_argument("--no-harvest", action="store_true",
                    help="parse stored results only; do not split attempt directories first")
    args = ap.parse_args()

    if args.validate:
        ok, why = validate(args.validate, int(os.environ.get("DDG_ITERATIONS", 0)),
                           run_settings.current()[1])
        print(("OK: " if ok else "INVALID: ") + why)
        sys.exit(0 if ok else 1)

    cutoff = float(os.environ.get("DDG_CLASS_CUTOFF", 1.0))
    score_cutoff = float(os.environ.get("DDG_SCORE_CUTOFF", 1.0))
    n_converged = int(os.environ.get("DDG_N_CONVERGED", 2))
    max_iter = int(os.environ.get("DDG_ITERATIONS", 5))
    k_park = float(os.environ.get("REU_PER_KCAL_PARK", 2.94))
    k_cald = float(os.environ.get("REU_PER_KCAL_CALDARARU", 2.469))
    rsa_cut = float(os.environ.get("BURIAL_RSA_CUTOFF", 0.20))

    runs_dir = os.environ.get("RUNS_DIR")
    if not args.no_harvest and runs_dir and os.environ.get("NUMBERING_MAP"):
        import ddg_runs
        n = ddg_runs.harvest(runs_dir, args.results,
                             ddg_runs.load_pose_map(os.environ["NUMBERING_MAP"]), max_iter)
        if n:
            print(f"harvested {n} result(s) from attempt directories")

    with open(args.manifest) as fh:
        manifest = list(csv.DictReader(fh))

    rsa = {}
    if args.pdb and os.path.exists(args.pdb):
        from sasa import load_heavy_model, relative_sasa
        rsa = relative_sasa(load_heavy_model(args.pdb), args.chain)

    fp = run_settings.current()[1]
    rows, missing = [], []
    for m in manifest:
        mid = m["mutation_id"]
        rdir = os.path.join(args.results, mid)
        states, source = load_result(rdir) if os.path.isdir(rdir) else (None, "no directory")
        if states is None:
            missing.append((mid, source))
            continue
        if len(states["WT"]) < max_iter:
            # Computed under a smaller DDG_ITERATIONS; the scan recomputes it.
            missing.append((mid, f"stale: {len(states['WT'])} WT rounds < {max_iter}"))
            continue
        problem = settings_problem(rdir, fp)
        if problem:
            # Made under other settings; the scan recomputes it.
            missing.append((mid, f"stale: {problem}"))
            continue

        # Rounds beyond the current DDG_ITERATIONS (from an earlier, larger setting)
        # are left out, so every row is summarised over the same number of rounds.
        wt_rounds = [r for r in states["WT"] if r[0] <= max_iter] or states["WT"]
        mut_rounds = [r for r in states["MUT"] if r[0] <= max_iter] or states["MUT"]
        wt_totals = [t for _, t, _ in wt_rounds]
        mut_totals = [t for _, t, _ in mut_rounds]

        lowest = min(mut_totals) - min(wt_totals)
        mean_d = statistics.mean(mut_totals) - statistics.mean(wt_totals)
        conv_wt = converged(wt_totals, n_converged, score_cutoff)
        conv_mut = converged(mut_totals, n_converged, score_cutoff)

        # Per-iteration spread. Each cartesian_ddg round is an independent repeat,
        # so a round-matched ddG (MUT round i - WT round i) gives one ddG estimate
        # per iteration, and their SD says how reproducible the number is. Its mean
        # is exactly ddg_reu_mean, so the two belong together; neither is the
        # primary value, which stays ddg_reu_lowest (see README "How ddG is
        # reported"). Pairing by round index is arbitrary -- the WT and MUT rounds
        # are independent samples -- so read this as the scale of the run-to-run
        # noise, not as a standard error on ddg_reu_lowest.
        paired = min(len(wt_totals), len(mut_totals))
        per_round = [mut_totals[i] - wt_totals[i] for i in range(paired)]
        sd_rounds = statistics.stdev(per_round) if len(per_round) > 1 else 0.0

        # Per-term deltas, taken at the lowest-total round of each state so they
        # decompose ddg_reu_lowest rather than some other quantity.
        wt_best = min(wt_rounds, key=lambda r: r[1])[2]
        mut_best = min(mut_rounds, key=lambda r: r[1])[2]
        term_deltas = {f"d_{k}": round(mut_best.get(k, 0.0) - wt_best.get(k, 0.0), 4)
                       for k in sorted(set(wt_best) | set(mut_best))}

        pdb_resnum = int(m["pdb_resnum"])
        r = rsa.get(pdb_resnum)
        kcal_park = lowest / k_park
        rows.append({
            "mutation_id": mid,
            "pdb_resnum": pdb_resnum,
            "pose_resnum": int(m["pose_resnum"]),
            "wt_aa": m["wt_aa"],
            "mut_aa": m["mut_aa"],
            "ddg_reu_lowest": round(lowest, 4),
            "ddg_reu_mean": round(mean_d, 4),
            "ddg_reu_per_round_sd": round(sd_rounds, 4),
            "ddg_reu_per_round_min": round(min(per_round), 4),
            "ddg_reu_per_round_max": round(max(per_round), 4),
            "ddg_kcal_2.94": round(kcal_park, 4),
            "ddg_kcal_2.469": round(lowest / k_cald, 4),
            "class": classify(kcal_park, cutoff),
            "rounds_wt": len(wt_totals),
            "rounds_mut": len(mut_totals),
            "converged_wt": int(conv_wt),
            "converged_mut": int(conv_mut),
            "converged": int(conv_wt and conv_mut),
            "relative_sasa": round(r, 4) if r is not None else "",
            "burial": ("" if r is None else ("buried" if r < rsa_cut else "exposed")),
            "is_proline_involved": int(m.get("is_proline_involved", 0)),
            "is_cysteine_involved": int(m.get("is_cysteine_involved", 0)),
            # The WT residue here is a disulfide-bonded cysteine, so EVERY
            # substitution at this position breaks the bond. Rosetta is unreliable
            # on disulfide-breaking ddG, so this is carried through to the final
            # table as breaks_disulfide rather than left in the manifest.
            "is_disulfide_cysteine": int(m.get("is_disulfide_cysteine", 0)),
            "is_metal_ligand": int(m.get("is_metal_ligand", 0)),
            "attempt": read_source(rdir).get("attempt", ""),
            **term_deltas,
        })

    if not rows:
        sys.exit(f"FATAL: no parsable results under {args.results}")

    os.makedirs(args.outdir, exist_ok=True)
    target = os.environ.get("TARGET", "target")

    # Union of keys: term sets can differ if a run used a different weights file.
    fieldnames = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    tidy = os.path.join(args.outdir, f"{target}_dms_ddg.csv")
    with open(tidy, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, restval="")
        w.writeheader()
        w.writerows(rows)

    # Wide matrix for the heatmap: positions x 20 amino acids, WT cell left empty.
    wide = os.path.join(args.outdir, f"{target}_ddg_matrix.csv")
    aas = "ACDEFGHIKLMNPQRSTVWY"
    by_pos = {}
    for r in rows:
        by_pos.setdefault((r["pdb_resnum"], r["wt_aa"]), {})[r["mut_aa"]] = r["ddg_kcal_2.94"]
    with open(wide, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pdb_resnum", "wt_aa"] + list(aas))
        for (pos, wt) in sorted(by_pos):
            w.writerow([pos, wt] + [by_pos[(pos, wt)].get(a, "") for a in aas])

    print(f"parsed  : {len(rows)} mutations")
    print(f"missing : {len(missing)}")
    for mid, why in missing[:10]:
        print(f"   {mid}: {why}")
    if len(missing) > 10:
        print(f"   ... and {len(missing) - 10} more")
    print(f"tidy    : {tidy}")
    print(f"matrix  : {wide}")

    # Removed when nothing is missing, so a list from an earlier run cannot outlive it.
    missing_csv = os.path.join(args.outdir, f"{target}_missing.csv")
    if missing:
        with open(missing_csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["mutation_id", "reason"])
            w.writerows(missing)
    elif os.path.exists(missing_csv):
        os.remove(missing_csv)


if __name__ == "__main__":
    main()
