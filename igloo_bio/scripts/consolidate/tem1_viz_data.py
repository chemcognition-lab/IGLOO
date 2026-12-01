"""Compute the JSON payload behind the TEM-1 charts.

Example:
    python3 scripts/consolidate/tem1_viz_data.py
"""
import csv
import json
import math
import os
import statistics as st
from collections import defaultdict

AAS = list("ACDEFGHIKLMNPQRSTVWY")
D80 = 2.02            # Cohen's d for 80% power at n=5/arm, alpha=0.05 two-sided
Z95 = 1.959963985     # normal quantile for a 95% interval
DATASETS = ("Deng_2012", "Firnberg_2014", "Jacquier_2013", "Stiffler_2015")


def load(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def welch(A, B):
    """Run a Welch t-test over position-level means; returns a dict or None."""
    if len(A) < 2 or len(B) < 2:
        return None
    ma, mb = st.mean(A), st.mean(B)
    va, vb = st.variance(A), st.variance(B)
    se = math.sqrt(va / len(A) + vb / len(B))
    if se == 0:
        return None
    t = (ma - mb) / se
    diff = ma - mb
    return {"a": ma, "b": mb, "diff": diff, "se": se, "t": t,
            "lo": diff - Z95 * se, "hi": diff + Z95 * se,
            "p": math.erfc(abs(t) / math.sqrt(2)),
            "na": len(A), "nb": len(B),
            "sd_pooled": math.sqrt((va + vb) / 2)}


def main():
    base = "results/consolidated/tem1"
    jobs = load(f"{base}/tem1_consolidated_jobs.csv")
    man = {r["job_id"]: r for r in load("inputs/manifests/boltz2_job_manifest.csv")}
    annot = {int(r["ambler_number"]): r for r in load("inputs/manifests/tem1_functional_residues.csv")}
    for j in jobs:
        j["class"] = man[j["job_id"]]["class"]
        j["pos"] = int(j["position_ambler"])
        j["daff"] = float(j["d_affinity"])
        j["ddg"] = float(j["ddg_kcal_2.94"])
        j["trusted"] = j["cartddg_trusted"] == "1"
        j["ds"] = [x.strip() for x in j["datasets"].split(";") if x.strip()]
    active = {p for p, a in annot.items()
              if any(k in a["annotation_class"].lower()
                     for k in ("catalytic", "substrate binding"))}

    meta = {}
    for j in jobs:
        meta[j["pos"]] = {
            "pos": j["pos"], "wt": j["wt_aa"], "cls": j["class"],
            "burial": j["burial"], "rsasa": float(j["relative_sasa"]),
            "annot": annot[j["pos"]]["annotation_class"] if j["pos"] in annot else "",
            "elem": (annot[j["pos"]]["structural_element"]
                     if j["pos"] in annot else ""),
            "active": j["pos"] in active,
        }

    # ---- heatmap 1: cartddg, ligand-independent ---------------------------
    by_mut = {j["mutation_ambler"]: j for j in jobs}
    cart = defaultdict(dict)
    for j in by_mut.values():
        cart[j["pos"]][j["mut_aa"]] = j
    heat_cart = []
    for p in sorted(cart):
        cells, flags = {}, {}
        for a, x in cart[p].items():
            cells[a] = round(x["ddg"], 3)
            f = []
            if int(x["is_to_proline"]):
                f.append("X->P rama_prepro artifact")
            if int(x["is_wt_proline"]):
                f.append("wild-type proline artifact")
            if int(x["breaks_disulfide"]):
                f.append("breaks C77-C123")
            if int(x["cartddg_unconverged"]):
                f.append("unconverged: upper bound only")
            if int(x["cartddg_outlier"]):
                f.append("|ddG| > 10 outlier")
            if f:
                flags[a] = f
        row = dict(meta[p])
        row["cells"] = cells
        row["flags"] = flags
        row["allBad"] = any(int(x["is_wt_proline"]) or int(x["breaks_disulfide"])
                            for x in cart[p].values())
        heat_cart.append(row)

    # ---- heatmap 2: boltz2, faceted by ligand ----------------------------
    pl = defaultdict(dict)
    for j in jobs:
        pl[(j["pos"], j["ligand"])][j["mut_aa"]] = j
    heat_boltz = defaultdict(list)
    for (p, lig) in sorted(pl, key=lambda k: (k[1], k[0])):
        cells = {a: round(x["daff"], 4) for a, x in pl[(p, lig)].items()}
        dis = st.mean([float(x["ensemble_disagreement"])
                       for x in pl[(p, lig)].values()])
        row = dict(meta[p])
        row["cells"] = cells
        row["disagree"] = round(dis, 3)
        heat_boltz[lig].append(row)

    # ---- per-position strip data, by dataset x ligand --------------------
    strip = []
    ddg_pos = {}
    for p in sorted(cart):
        v = [x["ddg"] for x in cart[p].values() if x["trusted"]]
        ddg_pos[p] = round(st.mean(v), 3) if v else None
    for ds in DATASETS:
        ligs = sorted({j["ligand"] for j in jobs if ds in j["ds"]})
        for lig in ligs:
            pm = defaultdict(list)
            for j in jobs:
                if ds in j["ds"] and j["ligand"] == lig:
                    pm[j["pos"]].append(j["daff"])
            for p, vals in sorted(pm.items()):
                strip.append({**meta[p], "ds": ds, "lig": lig,
                              "daff": round(st.mean(vals), 4),
                              "ddg": ddg_pos[p]})

    # ---- the headline: effect size by split, position level ---------------
    pb = defaultdict(list)
    psd = defaultdict(list)
    for j in jobs:
        pb[(j["pos"], j["ligand"])].append(j["daff"])
        if j["trusted"]:
            psd[j["pos"]].append(j["ddg"])
    pbm = {k: st.mean(v) for k, v in pb.items()}
    psm = {k: st.mean(v) for k, v in psd.items()}
    cls_of = {j["pos"]: j["class"] for j in jobs}
    splits = [
        ("Catalytic / substrate-binding", lambda p: p in active),
        ("Any functional annotation", lambda p: p in annot),
        ("IG class = high", lambda p: cls_of[p] == "high"),
    ]
    split_rows = []
    for name, inset in splits:
        for axis, src, key in (("binding", pbm, lambda k: k[0]),
                               ("stability", psm, lambda k: k)):
            A = [v for k, v in src.items() if inset(key(k))]
            B = [v for k, v in src.items() if not inset(key(k))]
            r = welch(A, B)
            if r:
                split_rows.append({"split": name, "axis": axis, **r})

    # ---- power: observed class gap vs minimum detectable effect ----------
    power = []
    for ds in DATASETS:
        for lig in sorted({j["ligand"] for j in jobs if ds in j["ds"]}):
            pm = defaultdict(list)
            for j in jobs:
                if ds in j["ds"] and j["ligand"] == lig:
                    pm[(j["pos"], j["class"])].append(j["daff"])
            A = [st.mean(v) for (p, c), v in pm.items() if c == "high"]
            B = [st.mean(v) for (p, c), v in pm.items() if c == "control"]
            r = welch(A, B)
            if r:
                mde = D80 * r["sd_pooled"]
                power.append({"ds": ds, "lig": lig, "axis": "binding",
                              "obs": abs(r["diff"]), "signed": r["diff"],
                              "mde": mde, "ratio": abs(r["diff"]) / mde,
                              "p": r["p"]})
        pm = defaultdict(list)
        for j in by_mut.values():
            if ds in j["ds"] and j["trusted"]:
                pm[(j["pos"], j["class"])].append(j["ddg"])
        A = [st.mean(v) for (p, c), v in pm.items() if c == "high"]
        B = [st.mean(v) for (p, c), v in pm.items() if c == "control"]
        r = welch(A, B)
        if r:
            mde = D80 * r["sd_pooled"]
            power.append({"ds": ds, "lig": None, "axis": "stability",
                          "obs": abs(r["diff"]), "signed": r["diff"],
                          "mde": mde, "ratio": abs(r["diff"]) / mde,
                          "p": r["p"]})

    n_sig = sum(1 for r in power if r["p"] < 0.05)
    payload = {
        "aas": AAS,
        "heatCart": heat_cart,
        "heatBoltz": heat_boltz,
        "strip": strip,
        "splits": split_rows,
        "power": power,
        "stats": {
            "jobs": len(jobs),
            "mutations": len(by_mut),
            "positions": len(meta),
            "classTests": len(power),
            "classTestsSig": n_sig,
            "annotated": len(set(annot) & set(meta)),
            "active": len(active & set(meta)),
            "bindingP": min(r["p"] for r in split_rows
                            if r["axis"] == "binding"
                            and r["split"] == "Catalytic / substrate-binding"),
        },
        "wtNoise": {"amoxicillin": 0.028, "ampicillin": 0.114, "cefotaxime": 0.012},
    }
    out = f"{base}/tem1_viz_data.json"
    os.makedirs(base, exist_ok=True)
    with open(out, "w") as fh:
        json.dump(payload, fh, separators=(",", ":"))
    print(f"wrote {out}  ({os.path.getsize(out)/1024:.0f} KB)")
    print(f"  heatCart {len(heat_cart)} rows   "
          f"heatBoltz {sum(len(v) for v in heat_boltz.values())} rows "
          f"({', '.join(f'{k}:{len(v)}' for k, v in heat_boltz.items())})")
    print(f"  strip {len(strip)}   splits {len(split_rows)}   power {len(power)}")
    print(f"  class tests significant: {n_sig} of {len(power)}")
    for r in split_rows:
        print(f"    {r['split']:30s} {r['axis']:10s} diff {r['diff']:+.3f} "
              f"[{r['lo']:+.3f},{r['hi']:+.3f}] p={r['p']:.4f}")


if __name__ == "__main__":
    main()
