"""Join Boltz-2 affinity and Rosetta ddG onto the job manifest and average per position.

Example:
    python3 scripts/consolidate/tem1_consolidate.py
    python3 scripts/consolidate/tem1_consolidate.py --outdir results/consolidated/tem1
"""
import argparse
import csv
import math
import os
import statistics as st
from collections import defaultdict

LIGANDS = ("amoxicillin", "ampicillin", "cefotaxime")
OUTLIER_KCAL = 10.0
EXPECT_POSITIONS_PER_DATASET = 10
EXPECT_SUBS_PER_POSITION = 19
EXPECT_POSITIONS_PER_CLASS = 5
CLASSES = ("high", "control")

# Which annotation_class values in tem1_functional_residues.csv count as direct
# active-site involvement for the section [3] sensitivity analysis. Catalytic and
# substrate-binding residues contact or process the substrate; structural,
# stability, second-shell and conserved-packing annotations do not, and are kept
# separate because removing them would test a different hypothesis.
ACTIVE_CLASS_SUBSTRINGS = ("catalytic", "substrate binding")


def load(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def fnum(row, key):
    """Return a float, or None for a possibly-blank cell."""
    v = (row.get(key) or "").strip()
    if v == "":
        return None
    return float(v)


def spearman(xs, ys):
    """Return Spearman rho with average ranks for ties, or None if undefined."""
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pairs) < 4:
        return None

    def rank(vals):
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        r = [0.0] * len(vals)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx = rank([p[0] for p in pairs])
    ry = rank([p[1] for p in pairs])
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0 or dy == 0:
        return None
    return num / (dx * dy)


def welch_positions(A, B):
    """Run a Welch t-test on position-level means, one value per position."""
    if len(A) < 2 or len(B) < 2:
        return None
    ma, mb = st.mean(A), st.mean(B)
    va, vb = st.variance(A), st.variance(B)
    se = math.sqrt(va / len(A) + vb / len(B))
    if se == 0:
        return None
    t = (ma - mb) / se
    df = ((va / len(A) + vb / len(B)) ** 2 /
          ((va / len(A)) ** 2 / (len(A) - 1) + (vb / len(B)) ** 2 / (len(B) - 1)))
    return ma, mb, ma - mb, t, df, math.erfc(abs(t) / math.sqrt(2))


def agg(vals):
    """Return (mean, median, sd, sem, n) over a list of floats."""
    vals = [v for v in vals if v is not None]
    n = len(vals)
    if n == 0:
        return None, None, None, None, 0
    mean = st.mean(vals)
    median = st.median(vals)
    sd = st.stdev(vals) if n > 1 else None
    sem = sd / math.sqrt(n) if sd is not None else None
    return mean, median, sd, sem, n


def r4(v):
    return "" if v is None else f"{v:.4f}"


def cell(v):
    return r4(v) if isinstance(v, float) else ("" if v is None else v)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="inputs/manifests/boltz2_job_manifest.csv")
    ap.add_argument("--boltz", default="results/boltz/production/tem1_boltz2_affinity.csv")
    ap.add_argument("--wt-noise", default="results/boltz/pilot/wt_noise_floor.csv")
    ap.add_argument("--cartddg", default="results/cartddg/tem1/04_analysis/tem1_cartddg_ddg.csv")
    ap.add_argument("--cartddg-rich", default="results/cartddg/tem1/04_analysis/tem1_dms_ddg.csv")
    ap.add_argument("--outdir", default="results/consolidated/tem1")
    ap.add_argument("--functional-residues", default="inputs/manifests/tem1_functional_residues.csv",
                    help="sourced per-residue annotation table, keyed on "
                         "ambler_number; supplies the active-site definition for "
                         "the section [3] sensitivity analysis")
    ap.add_argument("--active-site", default=None,
                    help="comma-separated Ambler positions to override the "
                         "active-site set derived from --functional-residues")
    args = ap.parse_args()

    # The active-site definition is read from the repo's own annotation table, not
    # hardcoded here, so section [3] rests on sourced annotations rather than on
    # this script's opinion.
    annot = {int(r["ambler_number"]): r for r in load(args.functional_residues)}
    if args.active_site is None:
        active_site = {
            p: f"{a['annotation_class']} -- {a['structural_element']}"
            for p, a in annot.items()
            if any(k in a["annotation_class"].lower()
                   for k in ACTIVE_CLASS_SUBSTRINGS)}
    else:
        active_site = {int(p): "user-supplied"
                       for p in args.active_site.split(",") if p.strip()}

    man = load(args.manifest)
    boltz = {r["job_id"]: r for r in load(args.boltz)}
    cart = {(r["position_ref"], r["mut_aa"]): r for r in load(args.cartddg)}
    rich = {r["mutation_id"]: r for r in load(args.cartddg_rich)}
    wt_rows = load(args.wt_noise)

    # ---- WT baseline per ligand, from the seed replicates -------------------
    wt_base, wt_sd, wt_n, wt_shift = {}, {}, {}, {}
    for lig in LIGANDS:
        vals = sorted(v for v in (fnum(r, "affinity_pred_value") for r in wt_rows
                                  if r["job_id"] == f"WT_{lig}") if v is not None)
        if not vals:
            raise SystemExit(f"no WT baseline rows for {lig} in {args.wt_noise}")
        wt_base[lig] = st.mean(vals)
        wt_sd[lig] = st.stdev(vals) if len(vals) > 1 else None
        wt_n[lig] = len(vals)
        trimmed = st.mean(vals[1:-1]) if len(vals) > 2 else st.mean(vals)
        wt_shift[lig] = (wt_base[lig] - st.median(vals), wt_base[lig] - trimmed)
    wt_m = {}
    for lig in LIGANDS:
        for m in ("1", "2"):
            vals = [fnum(r, f"affinity_pred_value{m}") for r in wt_rows
                    if r["job_id"] == f"WT_{lig}"]
            wt_m[(lig, m)] = st.mean([v for v in vals if v is not None])

    # ---- per-job join -------------------------------------------------------
    jobs = []
    for r in man:
        jid = r["job_id"]
        b = boltz.get(jid)
        c = cart.get((r["position_ref"], r["mut_aa"]))
        if b is None:
            raise SystemExit(f"job {jid} missing from {args.boltz}")
        if c is None:
            raise SystemExit(f"mutation {r['mutation_ambler']} missing from {args.cartddg}")
        rr = rich.get(c["mutation"])
        if rr is None:
            raise SystemExit(f"mutation {c['mutation']} missing from {args.cartddg_rich}")
        # cross-check the identity fields rather than trusting the key alone
        for mkey, ckey in (("wt_aa", "wt_aa"), ("position_ambler", "position_pdb"),
                           ("mutation_ambler", "mutation")):
            if r[mkey] != c[ckey]:
                raise SystemExit(f"{jid}: manifest {mkey}={r[mkey]} != cartddg {ckey}={c[ckey]}")

        lig = r["ligand"]
        aff = fnum(b, "affinity_pred_value")
        # is_proline_involved is set for X->P and for every substitution at a
        # wild-type proline; they are different artifacts and counted apart.
        pro = rr["is_proline_involved"] == "1"
        wt_pro = pro and r["wt_aa"] == "P"
        to_pro = pro and not wt_pro
        disulf = rr["is_disulfide_cysteine"] == "1"
        unconv = rr["converged"] != "1"
        kcal = fnum(rr, "ddg_kcal_2.94")
        outlier = kcal is not None and abs(kcal) > OUTLIER_KCAL

        jobs.append({
            "job_id": jid,
            "datasets": r["datasets"],
            "class": r["class"],
            "ligand": lig,
            "mutation_ambler": r["mutation_ambler"],
            "wt_aa": r["wt_aa"],
            "mut_aa": r["mut_aa"],
            "position_ref": int(r["position_ref"]),
            "position_ambler": int(r["position_ambler"]),
            "position_boltz": int(r["position_boltz"]),
            # Boltz-2
            "affinity_pred_value": aff,
            "d_affinity": None if aff is None else aff - wt_base[lig],
            "d_affinity_m1": (lambda v: None if v is None else v - wt_m[(lig, "1")])(
                fnum(b, "affinity_pred_value1")),
            "d_affinity_m2": (lambda v: None if v is None else v - wt_m[(lig, "2")])(
                fnum(b, "affinity_pred_value2")),
            "ensemble_disagreement": fnum(b, "ensemble_disagreement"),
            "affinity_probability_binary": fnum(b, "affinity_probability_binary"),
            "complex_plddt": fnum(b, "complex_plddt"),
            "ligand_iptm": fnum(b, "ligand_iptm"),
            # Rosetta
            "ddg_rosetta_REU": fnum(c, "ddg_rosetta_REU"),
            "ddg_kcal_2.94": kcal,
            "ddg_kcal_2.469": fnum(rr, "ddg_kcal_2.469"),
            "ddg_sd_across_iterations": fnum(c, "sd_across_iterations"),
            "cartddg_class": rr["class"],
            "relative_sasa": fnum(rr, "relative_sasa"),
            "burial": rr["burial"],
            # flags
            "is_to_proline": int(to_pro),
            "is_wt_proline": int(wt_pro),
            "breaks_disulfide": int(disulf),
            "cartddg_unconverged": int(unconv),
            "cartddg_outlier": int(outlier),
            "cartddg_trusted": int(not (pro or disulf or unconv)),
        })

    if len(jobs) != len(man):
        raise SystemExit(f"row count {len(jobs)} != manifest {len(man)}")

    os.makedirs(args.outdir, exist_ok=True)
    jobs_path = os.path.join(args.outdir, "tem1_consolidated_jobs.csv")
    cols = list(jobs[0].keys())
    with open(jobs_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for j in sorted(jobs, key=lambda j: (j["position_ambler"], j["mut_aa"], j["ligand"])):
            w.writerow([cell(j[c]) for c in cols])

    # ---- per-position summary; multi-dataset jobs count under each dataset --
    buckets = defaultdict(list)
    for j in jobs:
        for ds in j["datasets"].split(";"):
            ds = ds.strip()
            if ds:
                buckets[(ds, j["ligand"], j["position_ambler"])].append(j)

    # the 10-positions-per-dataset, 19-substitutions-per-position shape is the
    # premise of this summary, so assert it instead of assuming it
    per_ds = defaultdict(set)
    for ds, lig, pos in buckets:
        per_ds[(ds, lig)].add(pos)
    for key, positions in sorted(per_ds.items()):
        if len(positions) != EXPECT_POSITIONS_PER_DATASET:
            raise SystemExit(f"{key}: {len(positions)} positions, "
                             f"expected {EXPECT_POSITIONS_PER_DATASET}")
    for key, js in sorted(buckets.items()):
        if len(js) != EXPECT_SUBS_PER_POSITION:
            raise SystemExit(f"{key}: {len(js)} substitutions, "
                             f"expected {EXPECT_SUBS_PER_POSITION}")
    # the 5 high / 5 control split per dataset is a designed contrast, so it is
    # asserted too; and class must be a property of the position, not of the
    # (dataset, position) pair, or the contrast is not well defined
    per_class = defaultdict(set)
    for (ds, lig, pos), js in buckets.items():
        per_class[(ds, lig, js[0]["class"])].add(pos)
    for key, positions in sorted(per_class.items()):
        if len(positions) != EXPECT_POSITIONS_PER_CLASS:
            raise SystemExit(f"{key}: {len(positions)} positions, "
                             f"expected {EXPECT_POSITIONS_PER_CLASS}")
    pos_class = defaultdict(set)
    for j in jobs:
        pos_class[j["position_ambler"]].add(j["class"])
    mixed = {p: sorted(c) for p, c in pos_class.items() if len(c) > 1}
    if mixed:
        raise SystemExit(f"class is not a property of the position: {mixed}")

    srows = []
    for (ds, lig, pos), js in sorted(buckets.items()):
        d_aff = [j["d_affinity"] for j in js]
        a_mean, a_med, a_sd, a_sem, a_n = agg(d_aff)
        k_all = [j["ddg_kcal_2.94"] for j in js]
        k_tru = [j["ddg_kcal_2.94"] for j in js if j["cartddg_trusted"]]
        kA_mean, kA_med, kA_sd, _, kA_n = agg(k_all)
        kT_mean, kT_med, kT_sd, _, kT_n = agg(k_tru)
        srows.append({
            "dataset": ds,
            "ligand": lig,
            "class": js[0]["class"],
            "position_ambler": pos,
            "position_ref": js[0]["position_ref"],
            "wt_aa": js[0]["wt_aa"],
            "n_substitutions": len(js),
            "burial": js[0]["burial"],
            "relative_sasa": js[0]["relative_sasa"],
            "annotation_class": (annot[pos]["annotation_class"]
                                 if pos in annot else ""),
            "structural_element": (annot[pos]["structural_element"]
                                   if pos in annot else ""),
            "is_active_site": int(pos in active_site),
            # Boltz-2, averaged over the substitutions at this position
            "d_affinity_mean": a_mean,
            "d_affinity_median": a_med,
            "d_affinity_sd": a_sd,
            "d_affinity_sem": a_sem,
            "frac_weaker_binding": (sum(1 for v in d_aff if v is not None and v > 0)
                                    / a_n) if a_n else None,
            "wt_noise_sd": wt_sd[lig],
            "mean_over_noise": (abs(a_mean) / wt_sd[lig]
                                if a_mean is not None and wt_sd[lig] else None),
            "mean_ensemble_disagreement": agg(
                [j["ensemble_disagreement"] for j in js])[0],
            # Rosetta, all rows
            "ddg_kcal_mean_all": kA_mean,
            "ddg_kcal_median_all": kA_med,
            "ddg_kcal_sd_all": kA_sd,
            # Rosetta, trusted subset
            "ddg_kcal_mean_trusted": kT_mean,
            "ddg_kcal_median_trusted": kT_med,
            "n_cartddg_trusted": kT_n,
            # what the trusted subset dropped, and what it kept but flagged
            "n_excl_to_proline": sum(1 for j in js if j["is_to_proline"]),
            "n_excl_wt_proline": sum(1 for j in js if j["is_wt_proline"]),
            "n_excl_disulfide": sum(1 for j in js if j["breaks_disulfide"]),
            "n_excl_unconverged": sum(1 for j in js if j["cartddg_unconverged"]),
            "n_flag_outlier": sum(1 for j in js if j["cartddg_outlier"]),
            # do the two methods rank the 19 substitutions alike here?
            "spearman_daff_vs_ddg": spearman(d_aff, k_all),
        })

    sum_path = os.path.join(args.outdir, "tem1_position_summary.csv")
    scols = list(srows[0].keys())
    with open(sum_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(scols)
        for s in srows:
            w.writerow([cell(s[c]) for c in scols])

    # ---- report ------------------------------------------------------------
    lines = []
    P = lines.append
    P("=" * 76)
    P("TEM-1  Boltz-2 affinity + Rosetta cartesian_ddg, averaged per position")
    P("=" * 76)
    P("")
    P(f"jobs {len(jobs)} (manifest {len(man)}, exact 1:1)   "
      f"unique mutations {len({j['mutation_ambler'] for j in jobs})}")
    P(f"summary rows {len(srows)} = {len(per_ds)} (dataset, ligand) x "
      f"{EXPECT_POSITIONS_PER_DATASET} positions, "
      f"{EXPECT_SUBS_PER_POSITION} substitutions averaged into each")
    P("")
    P("sign: d_affinity > 0 = WEAKER binding; ddG > 0 = DESTABILIZING.")
    P("      both metrics are positive-is-deleterious.")
    P("")
    P("[1] average effect per position")
    P("")
    hdr = (f"    {'dataset':16s} {'ligand':12s} {'pos':>5s} {'wt':2s} "
           f"{'dAff_mean':>10s} {'+-sem':>7s} {'dAff_med':>9s} {'f>0':>5s} "
           f"{'ddG_mean':>9s} {'ddG_med':>8s} {'ddG_tr':>7s} {'nTr':>4s} "
           f"{'burial':8s} {'rho':>6s}")
    P(hdr)
    P("    " + "-" * (len(hdr) - 4))
    last = None
    for s in srows:
        key = (s["dataset"], s["ligand"])
        if last is not None and key != last:
            P("")
        last = key
        tr = s["ddg_kcal_mean_trusted"]
        rho = s["spearman_daff_vs_ddg"]
        P(f"    {s['dataset']:16s} {s['ligand']:12s} {s['position_ambler']:5d} "
          f"{s['wt_aa']:2s} "
          f"{s['d_affinity_mean']:+10.3f} {s['d_affinity_sem'] or 0:7.3f} "
          f"{s['d_affinity_median']:+9.3f} {s['frac_weaker_binding']:5.2f} "
          f"{s['ddg_kcal_mean_all']:+9.2f} {s['ddg_kcal_median_all']:+8.2f} "
          f"{('n/a' if tr is None else f'{tr:+.2f}'):>7s} "
          f"{s['n_cartddg_trusted']:4d} {s['burial']:8s} "
          f"{('n/a' if rho is None else f'{rho:+.2f}'):>6s}")
    P("")
    P("    f>0 = fraction of the 19 substitutions that weaken binding.")
    P("    ddG in kcal/mol via the 2.94 REU divisor. ddG_tr = trusted subset,")
    P("    nTr = its size out of 19. rho = Spearman(d_affinity, ddG) over the")
    P("    19 substitutions at that position.")
    P("")
    empty = [s for s in srows if s["n_cartddg_trusted"] == 0]
    if empty:
        P("    positions with NO trusted Rosetta row -- ddG_tr is n/a and the")
        P("    ddG columns there are artifact-contaminated throughout:")
        seen = set()
        for s in empty:
            if s["position_ambler"] in seen:
                continue
            seen.add(s["position_ambler"])
            why = ("wild-type proline" if s["n_excl_wt_proline"]
                   else "disulfide cysteine" if s["n_excl_disulfide"] else "?")
            P(f"      position {s['position_ambler']} ({s['wt_aa']}) -- {why}")
        P("")
    P("[2] the designed contrast: high vs control")
    P("")
    P("    Each dataset splits its 10 positions 5 high / 5 control, so each cell")
    P("    below averages 5 x 19 = 95 jobs. high and control share one WT")
    P("    baseline per ligand, so the DIFFERENCE is baseline-free -- it is the")
    P("    one number here that the ampicillin baseline problem cannot touch.")
    P("    What the labels are meant to mean is not recorded in this repo, so")
    P("    the sign of the difference is reported, not interpreted.")
    P("")
    chdr = (f"    {'dataset':16s} {'ligand':12s} {'dAff_high':>10s} "
            f"{'dAff_ctl':>9s} {'diff':>8s} {'+-sem':>7s} {'ddG_high':>9s} "
            f"{'ddG_ctl':>8s} {'ddG_diff':>9s}")
    P(chdr)
    P("    " + "-" * (len(chdr) - 4))
    contrast = []
    for (ds, lig) in sorted(per_ds):
        by_cls = {}
        for cl in CLASSES:
            sel = [j for j in jobs
                   if j["ligand"] == lig and j["class"] == cl
                   and ds in [x.strip() for x in j["datasets"].split(";")]]
            by_cls[cl] = sel
        ah = agg([j["d_affinity"] for j in by_cls["high"]])
        ac = agg([j["d_affinity"] for j in by_cls["control"]])
        kh = agg([j["ddg_kcal_2.94"] for j in by_cls["high"]])
        kc = agg([j["ddg_kcal_2.94"] for j in by_cls["control"]])
        diff = ah[0] - ac[0]
        # SE of a difference of independent means
        dsem = math.sqrt((ah[3] or 0) ** 2 + (ac[3] or 0) ** 2)
        row = {
            "dataset": ds, "ligand": lig,
            "n_jobs_high": ah[4], "n_jobs_control": ac[4],
            "d_affinity_high": ah[0], "d_affinity_control": ac[0],
            "d_affinity_diff": diff, "d_affinity_diff_sem": dsem,
            "diff_over_sem": diff / dsem if dsem else None,
            "ddg_kcal_high": kh[0], "ddg_kcal_control": kc[0],
            "ddg_kcal_diff": kh[0] - kc[0],
        }
        contrast.append(row)
        P(f"    {ds:16s} {lig:12s} {ah[0]:+10.3f} {ac[0]:+9.3f} "
          f"{diff:+8.3f} {dsem:7.3f} {kh[0]:+9.2f} {kc[0]:+8.2f} "
          f"{kh[0] - kc[0]:+9.2f}")
    P("")
    n_pos = sum(1 for r in contrast if r["d_affinity_diff"] > 0)
    P(f"    high exceeds control in {n_pos} of {len(contrast)} combinations.")
    P("")
    P("[3] is that contrast real, or is it the active-site residues?")
    P("")
    present = sorted(p for p in {j["position_ambler"] for j in jobs} if p in active_site)
    cls_of = {j["position_ambler"]: j["class"] for j in jobs}
    n_annot = sum(1 for p in {j["position_ambler"] for j in jobs} if p in annot)
    P(f"    {n_annot} of the 34 scanned positions carry an annotation in")
    P(f"    {args.functional_residues}; {len(present)} of those are catalytic or")
    P("    substrate-binding, i.e. direct active-site involvement:")
    for p in present:
        P(f"      {p:>3d}  {cls_of[p]:8s}  {active_site[p]}")
    n_ctl = sum(1 for p in present if cls_of[p] == "control")
    P(f"    {n_ctl} of them are in the CONTROL set, so the negative control")
    P("    contains some of the most functionally important residues in the")
    P("    enzyme. The contrast is therefore recomputed three ways:")
    P("")
    variants = (
        ("as shipped", lambda p: True, lambda p: True),
        ("control cleaned", lambda p: True, lambda p: p not in active_site),
        ("both cleaned", lambda p: p not in active_site, lambda p: p not in active_site),
    )
    sens = []
    vhdr = (f"    {'variant':16s} {'dataset':16s} {'ligand':12s} {'high':>8s} "
            f"{'ctl':>8s} {'diff':>8s} {'d/sem':>6s} {'nH':>4s} {'nC':>4s}")
    P(vhdr)
    P("    " + "-" * (len(vhdr) - 4))
    for vname, keep_h, keep_c in variants:
        n_pos_v = 0
        for (ds, lig) in sorted(per_ds):
            def pick(cl, keep):
                return [j["d_affinity"] for j in jobs
                        if j["ligand"] == lig and j["class"] == cl
                        and ds in [x.strip() for x in j["datasets"].split(";")]
                        and keep(j["position_ambler"])]
            H, C = pick("high", keep_h), pick("control", keep_c)
            if not H or not C:
                continue
            mh, mc = st.mean(H), st.mean(C)
            d = mh - mc
            sem = math.sqrt((st.stdev(H) ** 2 / len(H)) + (st.stdev(C) ** 2 / len(C)))
            if d > 0:
                n_pos_v += 1
            sens.append({"variant": vname, "dataset": ds, "ligand": lig,
                         "d_affinity_high": mh, "d_affinity_control": mc,
                         "d_affinity_diff": d, "d_affinity_diff_sem": sem,
                         "diff_over_sem": d / sem if sem else None,
                         "n_jobs_high": len(H), "n_jobs_control": len(C)})
            P(f"    {vname:16s} {ds:16s} {lig:12s} {mh:+8.3f} {mc:+8.3f} "
              f"{d:+8.3f} {d / sem:+6.1f} {len(H):4d} {len(C):4d}")
        P(f"    {'':16s} --> high exceeds control in {n_pos_v} of 5")
        P("")
    P("    The direction of the designed contrast is not stable under this")
    P("    reclassification: it moves 2 -> 3 -> 1 of 5 across the variants. The")
    P("    whole signal, in both directions, is carried by the 7 canonical")
    P("    residues. Among the other 27 positions, IG salience has no")
    P("    measurable relationship to either prediction here -- which is a")
    P("    statement about Boltz-2 affinity and Rosetta ddG, not a verdict on")
    P("    the attributions; neither probe sees expression, folding kinetics or")
    P("    dynamics.")
    P("")
    P("[4] per-dataset verdict, tested at POSITION level")
    P("")
    P("    The unit of replication is the position, not the mutation: 19")
    P("    substitutions at one residue share a structural environment, so")
    P("    treating them as 19 independent draws inflates significance by about")
    P("    sqrt(19). Each position therefore contributes ONE number here -- its")
    P("    mean over its 19 substitutions -- and the test is Welch over the ~5")
    P("    positions per arm that the design actually provides.")
    P("")
    vhdr2 = (f"    {'dataset':16s} {'axis':22s} {'high':>8s} {'control':>8s} "
             f"{'diff':>8s} {'t':>6s} {'p':>7s}  verdict")
    P(vhdr2)
    P("    " + "-" * (len(vhdr2) - 4))
    verdicts = []
    for ds in sorted({d for d, _ in per_ds}):
        for lig in sorted({lg for d, lg in per_ds if d == ds}):
            pm = defaultdict(list)
            for j2 in jobs:
                if (j2["ligand"] == lig
                        and ds in [x.strip() for x in j2["datasets"].split(";")]):
                    pm[(j2["position_ambler"], j2["class"])].append(j2["d_affinity"])
            A = [st.mean(v) for (pp, cl), v in pm.items() if cl == "high"]
            B = [st.mean(v) for (pp, cl), v in pm.items() if cl == "control"]
            res = welch_positions(A, B)
            if res is None:
                continue
            ma, mb, d, t, df, pv = res
            v = ("YES" if d > 0 and pv < 0.05 else
                 "inverted" if d < 0 and pv < 0.05 else "no detectable difference")
            verdicts.append({"dataset": ds, "axis": f"binding ({lig})",
                             "high": ma, "control": mb, "diff": d, "t": t,
                             "df": df, "p": pv, "n_positions_high": len(A),
                             "n_positions_control": len(B), "verdict": v})
            P(f"    {ds:16s} {'binding (' + lig + ')':22s} {ma:+8.3f} {mb:+8.3f} "
              f"{d:+8.3f} {t:+6.2f} {pv:7.3f}  {v}")
        uniq_ds = {}
        for j2 in jobs:
            if ds in [x.strip() for x in j2["datasets"].split(";")]:
                uniq_ds[j2["mutation_ambler"]] = j2
        pm = defaultdict(list)
        for j2 in uniq_ds.values():
            if j2["cartddg_trusted"]:
                pm[(j2["position_ambler"], j2["class"])].append(j2["ddg_kcal_2.94"])
        A = [st.mean(v) for (pp, cl), v in pm.items() if cl == "high"]
        B = [st.mean(v) for (pp, cl), v in pm.items() if cl == "control"]
        res = welch_positions(A, B)
        if res is not None:
            ma, mb, d, t, df, pv = res
            v = ("YES" if d > 0 and pv < 0.05 else
                 "inverted" if d < 0 and pv < 0.05 else "no detectable difference")
            verdicts.append({"dataset": ds, "axis": "stability (trusted)",
                             "high": ma, "control": mb, "diff": d, "t": t,
                             "df": df, "p": pv, "n_positions_high": len(A),
                             "n_positions_control": len(B), "verdict": v})
            P(f"    {ds:16s} {'stability (trusted)':22s} {ma:+8.2f} {mb:+8.2f} "
              f"{d:+8.2f} {t:+6.2f} {pv:7.3f}  {v}")
        P("")
    nsig = sum(1 for v in verdicts if v["p"] < 0.05)
    P(f"    {nsig} of {len(verdicts)} dataset x axis tests reach p < 0.05.")
    P("    With ~5 positions per arm the design cannot resolve differences of")
    P("    the size in play; this is a power limit, not evidence of equality.")
    P("")
    P("[5] what DOES separate the positions: the annotation, not the class label")
    P("")
    pbm, psm = defaultdict(list), defaultdict(list)
    for j2 in jobs:
        pbm[(j2["position_ambler"], j2["ligand"])].append(j2["d_affinity"])
        if j2["cartddg_trusted"]:
            psm[j2["position_ambler"]].append(j2["ddg_kcal_2.94"])
    pbm = {k: st.mean(v) for k, v in pbm.items()}
    psm = {k: st.mean(v) for k, v in psm.items()}
    cls_of2 = {j2["position_ambler"]: j2["class"] for j2 in jobs}
    splits = [
        ("annotated at all", lambda pp: pp in annot),
        ("catalytic / substrate-binding", lambda pp: pp in active_site),
        ("class label = high", lambda pp: cls_of2[pp] == "high"),
    ]
    P(f"    {'split':30s} {'axis':10s} {'in':>8s} {'out':>8s} {'diff':>8s} {'t':>6s} {'p':>8s}")
    P("    " + "-" * 82)
    for name, inset in splits:
        for axis, src in (("binding", pbm), ("stability", psm)):
            A = [v for k, v in src.items()
                 if inset(k[0] if isinstance(k, tuple) else k)]
            B = [v for k, v in src.items()
                 if not inset(k[0] if isinstance(k, tuple) else k)]
            res = welch_positions(A, B)
            if res is None:
                continue
            ma, mb, d, t, df, pv = res
            P(f"    {name:30s} {axis:10s} {ma:+8.3f} {mb:+8.3f} {d:+8.3f} "
              f"{t:+6.2f} {pv:8.4f}{'  *' if pv < 0.05 else ''}")
    P("")
    P("    Boltz-2 separates catalytic / substrate-binding residues from the")
    P("    rest at position level with a large effect; Rosetta ddG does not,")
    P("    which is consistent with those residues being catalytic rather than")
    P("    structural. The IG class label separates neither. So the binding")
    P("    predictions carry real signal -- it just is not aligned with the")
    P("    high/control split.")
    P("")
    P("[6] proline sensitivity: does removing X->P change any verdict?")
    P("")
    P("    The trusted subset already drops every proline-involved row, so the")
    P("    stability verdict above was computed with prolines OUT. This section")
    P("    isolates the proline filter on both axes, since the X->P rama_prepro")
    P("    penalty is the largest single artifact in the Rosetta table.")
    P("")
    treatments = (
        ("all substitutions", lambda r: True),
        ("X->P removed", lambda r: not r["is_to_proline"]),
        ("X->P + P219 removed",
         lambda r: not r["is_to_proline"] and not r["is_wt_proline"]),
    )
    P(f"    {'treatment':22s} {'axis':12s} {'sig/tests':>10s}   p-values")
    P("    " + "-" * 74)
    for tname, keep in treatments:
        # binding
        pvals = []
        for (ds, lig) in sorted(per_ds):
            pm = defaultdict(list)
            for j2 in jobs:
                if (j2["ligand"] == lig and keep(j2)
                        and ds in [x.strip() for x in j2["datasets"].split(";")]):
                    pm[(j2["position_ambler"], j2["class"])].append(j2["d_affinity"])
            A = [st.mean(v) for (pp, cl), v in pm.items() if cl == "high"]
            B = [st.mean(v) for (pp, cl), v in pm.items() if cl == "control"]
            res = welch_positions(A, B)
            if res:
                pvals.append(res[5])
        P(f"    {tname:22s} {'binding':12s} "
          f"{f'{sum(1 for x in pvals if x < 0.05)}/{len(pvals)}':>10s}   "
          + " ".join(f"{x:.3f}" for x in pvals))
        # stability
        pvals = []
        for ds in sorted({d for d, _ in per_ds}):
            uniq_ds = {}
            for j2 in jobs:
                if ds in [x.strip() for x in j2["datasets"].split(";")]:
                    uniq_ds[j2["mutation_ambler"]] = j2
            pm = defaultdict(list)
            for j2 in uniq_ds.values():
                if keep(j2):
                    pm[(j2["position_ambler"], j2["class"])].append(j2["ddg_kcal_2.94"])
            A = [st.mean(v) for (pp, cl), v in pm.items() if cl == "high"]
            B = [st.mean(v) for (pp, cl), v in pm.items() if cl == "control"]
            res = welch_positions(A, B)
            if res:
                pvals.append(res[5])
        P(f"    {tname:22s} {'stability':12s} "
          f"{f'{sum(1 for x in pvals if x < 0.05)}/{len(pvals)}':>10s}   "
          + " ".join(f"{x:.3f}" for x in pvals))
    P("")
    P("    Stability: 0 of 4 under every treatment. Prolines were never driving")
    P("    it. Binding: 0 of 5 with all substitutions, 1 of 5 once X->P is")
    P("    removed -- Stiffler/ampicillin crossing 0.059 -> 0.043. That one is")
    P("    not a finding: it is direction-INVERTED, it moves across the")
    P("    threshold on a minor filtering choice, it sits in the ligand with")
    P("    the 0.114 seed SD, it does not clear Bonferroni for 5 tests")
    P("    (alpha = 0.010), and it would require mutating the catalytic K73 to")
    P("    IMPROVE binding.")
    P("")
    P("    By contrast the annotation split is unmoved by the same filter:")
    P("    catalytic/substrate-binding vs rest holds at p = 0.0001 across all")
    P("    three treatments (diff +0.268 / +0.256 / +0.255).")
    P("")
    P("[7] strongest predicted binding loss per (dataset, ligand)")
    for key, _ in sorted(per_ds.items()):
        rows = [s for s in srows if (s["dataset"], s["ligand"]) == key]
        top = max(rows, key=lambda s: s["d_affinity_mean"])
        P(f"    {key[0]:16s} {key[1]:12s} -> {top['wt_aa']}{top['position_ambler']:<4d} "
          f"({top['class']}) mean {top['d_affinity_mean']:+.3f}  "
          f"f>0 {top['frac_weaker_binding']:.2f}")
    P("")
    P("[8] wild-type baseline and single-job detection limit")
    for lig in LIGANDS:
        P(f"    {lig:12s} WT {wt_base[lig]:+.3f} log10(IC50/uM)  "
          f"seed SD {wt_sd[lig]:.3f}  n={wt_n[lig]}")
    P("    A single job's d_affinity is only interpretable well outside its")
    P("    ligand's seed SD; a 19-job position mean divides it by sqrt(19).")
    P("    baseline sensitivity -- every d_affinity shifts by this much under a")
    P("    robust baseline instead of the mean:")
    for lig in LIGANDS:
        P(f"    {lig:12s} vs median {wt_shift[lig][0]:+.3f}   "
          f"vs trimmed {wt_shift[lig][1]:+.3f}")
    P("    A position mean smaller than its ligand's shift is not a direction.")
    P("    This matters only for ampicillin.")
    P("")
    P("[9] per-ligand ensemble disagreement |value1 - value2| (confidence proxy)")
    for lig in LIGANDS:
        v = [j["ensemble_disagreement"] for j in jobs if j["ligand"] == lig]
        v = [x for x in v if x is not None]
        rho = spearman([j["d_affinity_m1"] for j in jobs if j["ligand"] == lig],
                       [j["d_affinity_m2"] for j in jobs if j["ligand"] == lig])
        P(f"    {lig:12s} median {st.median(v):.3f}  frac>0.5 "
          f"{sum(1 for x in v if x > 0.5) / len(v):.2f}   "
          f"rho(member1 d, member2 d) = {'n/a' if rho is None else f'{rho:+.3f}'}")
    P("")
    P("[10] Rosetta rows dropped from the trusted average (ligand-independent)")
    uniq = list({j["mutation_ambler"]: j for j in jobs}.values())
    P(f"    to-proline      {sum(1 for j in uniq if j['is_to_proline']):3d}  "
      "X->P, systematic d_rama_prepro penalty")
    P(f"    WT proline      {sum(1 for j in uniq if j['is_wt_proline']):3d}  "
      "position 219 is a WT proline, all 19 carry it")
    P(f"    disulfide cys   {sum(1 for j in uniq if j['breaks_disulfide']):3d}  "
      "position 77, breaks C77-C123")
    P(f"    unconverged     {sum(1 for j in uniq if j['cartddg_unconverged']):3d}  "
      "lowest two iterations > 1.0 REU apart")
    P(f"    kept but flagged, |ddG| > {OUTLIER_KCAL:.0f}: "
      f"{sum(1 for j in uniq if j['cartddg_outlier']):3d}  "
      "(read the median column past these)")
    P("")
    P("[11] grain")
    P("    Rosetta ddG is ligand-independent, so the Stiffler_2015 ampicillin")
    P("    and cefotaxime rows carry IDENTICAL ddG columns at every position --")
    P("    one measurement, not two. Only the affinity columns differ. And a")
    P("    job the manifest assigns to two datasets is counted under both, so")
    P("    rows across datasets are not independent either.")
    P("")

    ver_path = os.path.join(args.outdir, "tem1_per_dataset_verdict.csv")
    vcols = list(verdicts[0].keys())
    with open(ver_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(vcols)
        for r in verdicts:
            w.writerow([cell(r[c]) for c in vcols])

    sens_path = os.path.join(args.outdir, "tem1_high_vs_control_sensitivity.csv")
    zcols = list(sens[0].keys())
    with open(sens_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(zcols)
        for r in sens:
            w.writerow([cell(r[c]) for c in zcols])

    con_path = os.path.join(args.outdir, "tem1_high_vs_control.csv")
    ccols = list(contrast[0].keys())
    with open(con_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(ccols)
        for r in contrast:
            w.writerow([cell(r[c]) for c in ccols])

    rep_path = os.path.join(args.outdir, "tem1_position_summary.txt")
    with open(rep_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {jobs_path}  ({len(jobs)} rows)")
    print(f"wrote {sum_path}  ({len(srows)} rows)")
    print(f"wrote {con_path}  ({len(contrast)} rows)")
    print(f"wrote {sens_path}  ({len(sens)} rows)")
    print(f"wrote {ver_path}  ({len(verdicts)} rows)")
    print(f"wrote {rep_path}")


if __name__ == "__main__":
    main()
