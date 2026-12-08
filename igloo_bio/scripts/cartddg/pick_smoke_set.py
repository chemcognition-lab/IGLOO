"""Choose a small set of mutations with known expected direction, for the smoke test.

Example:
    python pick_smoke_set.py
    python pick_smoke_set.py --n-buried 2 --terminus-margin 10 --batch-partners 2
"""
import argparse
import csv
import os
import sys

from sasa import THREE_TO_ONE, load_heavy_model, relative_sasa

HYDROPHOBIC = set("VLIMFW")
SMALL = set("AS")
POLAR = set("STNQKRED")
BACKBONE = {"N", "CA", "C", "O"}
METAL_DIST = 3.2
BURIED_RSA = 0.05
EXPOSED_RSA = 0.50


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb", default=os.environ.get("RELAXED_PDB"))
    ap.add_argument("--chain", default=os.environ.get("CHAIN", "A"))
    ap.add_argument("--out", default=os.environ.get("SMOKE_SET"))
    ap.add_argument("--n-buried", type=int, default=2)
    ap.add_argument("--terminus-margin", type=int, default=10)
    ap.add_argument("--batch-partners", type=int, default=2,
                    help="extra substitutions sharing the first buried_charge run")
    args = ap.parse_args()

    pdb = args.pdb
    if not pdb or not os.path.exists(pdb):
        sys.exit(f"FATAL: structure '{pdb}' not found")
    out = args.out or os.path.join(os.environ.get("D_RUN", "."), "smoke_set.csv")

    model = load_heavy_model(pdb)
    rsa = relative_sasa(model, args.chain)

    residues = []
    for res in model[args.chain]:
        if res.id[0] != " ":
            continue
        aa = THREE_TO_ONE.get(res.get_resname())
        if not aa:
            continue
        residues.append({"num": res.id[1], "aa": aa, "rsa": rsa[res.id[1]], "res": res})
    first, last = residues[0]["num"], residues[-1]["num"]
    interior = [r for r in residues
                if first + args.terminus_margin <= r["num"] <= last - args.terminus_margin]

    # Side-chain metal ligands, ranked by how many of their atoms coordinate.
    metal_atoms = [a for ch in model for r in ch for a in r if r.id[0] != " "]
    sidechain_contacts = {}
    for r in residues:
        n = sum(1 for m in metal_atoms for a in r["res"]
                if a.get_id() not in BACKBONE and (m - a) < METAL_DIST)
        if n:
            sidechain_contacts[r["num"]] = n

    picks, used = [], []

    def spread(cands, prefer):
        """Return the candidate farthest from every earlier pick and both termini."""
        cands = [r for r in cands if r["num"] not in used]
        if not cands:
            return None
        anchors = used + [first, last]
        return max(cands, key=lambda r: (min(abs(r["num"] - a) for a in anchors),
                                         -prefer(r)))

    def add(kind, r, mut, direction, why):
        used.append(r["num"])
        picks.append({
            "mutation_id": f"{r['aa']}{r['num']}{mut}",
            "kind": kind, "expected": direction,
            "relative_sasa": round(r["rsa"], 3), "rationale": why,
        })

    def criterion(pool, test, fallback_key, n=1):
        """Return residues meeting `test`, or the n best by fallback_key if too few."""
        hits = [r for r in pool if test(r)]
        return hits if len(hits) >= n else sorted(pool, key=fallback_key)[:max(n, 5)]

    # Metal ligand first: its position is fixed by structure, and every later pick
    # is then kept away from the metal site so the controls stay independent.
    ligands = sorted((r for r in residues if r["num"] in sidechain_contacts and r["aa"] != "A"),
                     key=lambda r: (-sidechain_contacts[r["num"]], r["num"]))
    if ligands:
        add("metal_ligand", ligands[0], "A", "destabilizing",
            "side-chain Ca2+ ligand truncated; tests that the metal is seen")

    buried_hydrophobic = criterion(
        [r for r in interior if r["aa"] in HYDROPHOBIC],
        lambda r: r["rsa"] <= BURIED_RSA, lambda r: r["rsa"], args.n_buried)
    charge_picks = []
    for _ in range(args.n_buried):
        r = spread(buried_hydrophobic, lambda r: r["rsa"])
        if r:
            add("buried_charge", r, "D", "destabilizing",
                "buried hydrophobic replaced by a charge")
            charge_picks.append(r)

    buried_small = criterion(
        [r for r in interior if r["aa"] in SMALL],
        lambda r: r["rsa"] <= BURIED_RSA, lambda r: r["rsa"])
    r = spread(buried_small, lambda r: r["rsa"])
    if r:
        add("buried_bulk", r, "W", "destabilizing",
            "buried small residue replaced by the largest side chain")

    exposed_polar = criterion(
        [r for r in interior if r["aa"] in POLAR],
        lambda r: r["rsa"] >= EXPOSED_RSA, lambda r: -r["rsa"], 2)
    for _ in range(2):
        r = spread(exposed_polar, lambda r: -r["rsa"])
        if r:
            add("surface_mild", r, "A", "neutral",
                "fully exposed polar truncated to Ala")

    r = spread([x for x in interior if x["aa"] == "P"], lambda r: 0)
    if r:
        add("proline_from", r, "A", "either",
            "exercises mutation away from proline; direction not forced")

    buried_any = criterion(
        [r for r in interior if r["aa"] not in "PG"],
        lambda r: r["rsa"] <= BURIED_RSA, lambda r: r["rsa"])
    r = spread(buried_any, lambda r: r["rsa"])
    if r:
        add("proline_to", r, "P", "destabilizing",
            "proline introduced at a buried position: backbone disruption")

    # Added last and exempt from the one-pick-per-position rule: sharing a position
    # is the point. They run in the same cartesian_ddg call as the anchor.
    if charge_picks and args.batch_partners:
        anchor = charge_picks[0]
        anchor_id = f"{anchor['aa']}{anchor['num']}D"
        for mut in [a for a in "AVL" if a != anchor["aa"]][:args.batch_partners]:
            picks.append({
                "mutation_id": f"{anchor['aa']}{anchor['num']}{mut}",
                "kind": "batch_partner", "expected": "either",
                "relative_sasa": round(anchor["rsa"], 3),
                "rationale": f"shares one cartesian_ddg run and WT with {anchor_id}",
            })

    if not picks:
        sys.exit("FATAL: no smoke-test mutations could be chosen")

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(picks[0].keys()))
        w.writeheader()
        w.writerows(picks)

    print(f"{len(picks)} smoke-test mutations -> {out}\n")
    print(f"{'mutation':>10s}  {'kind':<14s} {'rSASA':>6s}  {'expected':<14s} rationale")
    for p in picks:
        print(f"{p['mutation_id']:>10s}  {p['kind']:<14s} {p['relative_sasa']:>6.3f}  "
              f"{p['expected']:<14s} {p['rationale']}")
    print("\nNOTE: no experimentally-known stabilising control exists for this target,")
    print("so this set can falsify the pipeline but cannot positively confirm that it")
    print("ranks stabilising mutations correctly.")
    print(",".join(p["mutation_id"] for p in picks))


if __name__ == "__main__":
    main()
