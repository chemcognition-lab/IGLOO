"""Build the pose<->PDB numbering map and one mutfile per point mutation.

Example:
    python make_mutfiles.py
    python make_mutfiles.py --positions 100-150,200 --manifest manifest_subset.csv
    python make_mutfiles.py --only D146A,T137A
"""
import argparse
import csv
import itertools
import os
import sys

from Bio.PDB import PDBParser

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
AAS = "ACDEFGHIKLMNPQRSTVWY"
SS_MAX_DIST = 2.5
METAL_LIGAND_DIST = 3.2


def parse_positions(spec):
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return out


def build_pose_map(pdb_path, chain_id):
    """Walk the structure in file order, which is Rosetta's pose numbering."""
    model = PDBParser(QUIET=True).get_structure("relaxed", pdb_path)[0]
    rows, pose = [], 0
    for chain in model:
        for res in chain:
            pose += 1
            het, resseq, icode = res.id
            rows.append({
                "pose_resnum": pose,
                "pdb_resnum": resseq,
                "icode": icode.strip(),
                "chain": chain.id,
                "resname": res.get_resname(),
                "wt_aa": THREE_TO_ONE.get(res.get_resname(), "X"),
                "is_protein": het == " " and res.get_resname() in THREE_TO_ONE,
                "is_target_chain": chain.id == chain_id,
                "_res": res,
            })
    return rows


def find_disulfides(rows):
    cys = [r for r in rows if r["resname"] == "CYS"]
    bonded = set()
    for a, b in itertools.combinations(cys, 2):
        ra, rb = a["_res"], b["_res"]
        if "SG" in ra and "SG" in rb and (ra["SG"] - rb["SG"]) < SS_MAX_DIST:
            bonded.update((a["pose_resnum"], b["pose_resnum"]))
    return bonded


def find_metal_ligands(rows):
    """Return pose numbers of protein residues coordinating a retained HETATM metal."""
    metals = [r for r in rows if not r["is_protein"]]
    ligands = set()
    for m in metals:
        for atom in m["_res"]:
            for r in rows:
                if not r["is_protein"]:
                    continue
                for a in r["_res"]:
                    if (atom - a) < METAL_LIGAND_DIST:
                        ligands.add(r["pose_resnum"])
                        break
    return ligands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb", default=os.environ.get("RELAXED_PDB"))
    ap.add_argument("--chain", default=os.environ.get("CHAIN", "A"))
    ap.add_argument("--outdir", default=os.environ.get("D_MUT"))
    ap.add_argument("--positions", help="PDB-numbered subset, e.g. '100-150,200'")
    ap.add_argument("--only", help="comma-separated mutation ids, e.g. 'D146A,T137A'")
    ap.add_argument("--manifest", help="manifest path (default: manifest.csv for a full "
                    "run, manifest_subset.csv when --only/--positions narrows it)")
    ap.add_argument("--expect", type=int, default=int(os.environ.get("EXPECTED_NRES", 0)),
                    help="expected residue count in the target chain; 0 disables")
    args = ap.parse_args()

    if not args.pdb or not os.path.exists(args.pdb):
        sys.exit(f"FATAL: structure '{args.pdb}' not found. Run the relax step first.")
    mutdir = os.path.join(args.outdir, "mutfiles")
    os.makedirs(mutdir, exist_ok=True)

    rows = build_pose_map(args.pdb, args.chain)
    disulfide_poses = find_disulfides(rows)
    metal_ligand_poses = find_metal_ligands(rows)

    targets = [r for r in rows if r["is_protein"] and r["is_target_chain"]]
    if not targets:
        sys.exit(f"FATAL: no protein residues in chain {args.chain} of {args.pdb}")
    if args.expect and len(targets) != args.expect:
        sys.exit(f"FATAL: chain {args.chain} has {len(targets)} residues, expected "
                 f"{args.expect}. The relaxed structure disagrees with the cleaned one.")

    # --- numbering map -----------------------------------------------------
    map_path = os.path.join(args.outdir, "numbering_map.csv")
    with open(map_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pose_resnum", "pdb_resnum", "icode", "chain", "wt_aa",
                    "wt_aa3", "is_protein", "is_target_chain"])
        for r in rows:
            w.writerow([r["pose_resnum"], r["pdb_resnum"], r["icode"], r["chain"],
                        r["wt_aa"], r["resname"], int(r["is_protein"]),
                        int(r["is_target_chain"])])

    offsets = {r["pose_resnum"] - r["pdb_resnum"] for r in targets}
    print(f"pose<->pdb offset across chain {args.chain}: "
          f"{'constant ' + str(offsets.pop()) if len(offsets) == 1 else 'VARIABLE (gaps present)'}")

    wanted = parse_positions(args.positions) if args.positions else None
    only = {m.strip() for m in args.only.split(",")} if args.only else None

    # A mutation id is f"{wt}{pdb_resnum}{mut}", so it is ambiguous whenever a bare
    # integer resnum does not identify one residue -- i.e. that residue carries an
    # insertion code, or another residue shares its number. That is fatal only for
    # a position actually being scanned. TEM-1/1XPB has exactly one such residue,
    # ASN 51A, which is outside every scanned set here; refusing the whole run
    # because the structure contains an insertion code somewhere would be wrong,
    # and renumbering to remove it would break the PDB == Ambler property the
    # reference mapping and its gate depend on (see tem1_numbering.py).
    ambiguous = {n for n in {r["pdb_resnum"] for r in targets}
                 if sum(1 for r in targets if r["pdb_resnum"] == n) > 1}

    # --- mutfiles ----------------------------------------------------------
    manifest = []
    for r in targets:
        if wanted and r["pdb_resnum"] not in wanted:
            continue
        wt = r["wt_aa"]
        for mut in AAS:
            if mut == wt:
                continue
            mid = f"{wt}{r['pdb_resnum']}{mut}"
            if only and mid not in only:
                continue
            # Checked here, where a mutation is actually about to be emitted,
            # rather than per residue: with --only (and no --positions) every
            # residue passes the filter above, so checking there would refuse the
            # whole run over an insertion code that contributes no mutation.
            if r["icode"] or r["pdb_resnum"] in ambiguous:
                sys.exit(
                    f"FATAL: selected position {r['pdb_resnum']}{r['icode']} is not "
                    "uniquely identified by its integer resnum "
                    f"({'insertion code' if r['icode'] else 'shared resnum'}), so "
                    f"mutation id '{mid}' would be ambiguous. Exclude it from "
                    "--positions/--only, or extend the mutation-id scheme to carry "
                    "the insertion code.")
            path = os.path.join(mutdir, mid + ".mut")
            with open(path, "w") as fh:
                fh.write(f"total 1\n1\n{wt} {r['pose_resnum']} {mut}\n")
            manifest.append({
                "mutfile_path": os.path.relpath(path, args.outdir),
                "pdb_resnum": r["pdb_resnum"],
                "pose_resnum": r["pose_resnum"],
                "wt_aa": wt,
                "mut_aa": mut,
                "mutation_id": mid,
                "is_proline_involved": int(wt == "P" or mut == "P"),
                "is_cysteine_involved": int(wt == "C" or mut == "C"),
                "is_disulfide_cysteine": int(r["pose_resnum"] in disulfide_poses),
                "is_metal_ligand": int(r["pose_resnum"] in metal_ligand_poses),
            })

    if not manifest:
        sys.exit("FATAL: no mutations selected; check --positions / --only")

    subset = bool(args.only or args.positions)
    man_path = args.manifest or os.path.join(
        args.outdir, "manifest_subset.csv" if subset else "manifest.csv")
    if subset and os.path.abspath(man_path) == os.path.abspath(
            os.path.join(args.outdir, "manifest.csv")):
        sys.exit("FATAL: a subset run must not write manifest.csv; it would replace "
                 "the full scan's manifest.")
    with open(man_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(manifest[0].keys()))
        w.writeheader()
        w.writerows(manifest)

    # --- verification ------------------------------------------------------
    # Re-parse the structure independently and re-read every mutfile from disk, so
    # this catches a bug in the numbering logic above as well as a bad write.
    # cartesian_ddg would otherwise reject each mismatch one job at a time.
    truth = {r["pose_resnum"]: r["wt_aa"]
             for r in build_pose_map(args.pdb, args.chain)}
    bad = []
    for m in manifest:
        with open(os.path.join(args.outdir, m["mutfile_path"])) as fh:
            lines = [ln.strip() for ln in fh if ln.strip()]
        if len(lines) != 3 or lines[0] != "total 1" or lines[1] != "1":
            bad.append((m["mutation_id"], f"malformed: {lines}"))
            continue
        wt, pose, mut = lines[2].split()
        if truth.get(int(pose)) != wt:
            bad.append((m["mutation_id"],
                        f"mutfile says {wt} at pose {pose}, structure has "
                        f"{truth.get(int(pose))}"))
        if wt != m["wt_aa"] or mut != m["mut_aa"] or int(pose) != m["pose_resnum"]:
            bad.append((m["mutation_id"], "mutfile disagrees with manifest row"))
    if bad:
        for mid, why in bad[:20]:
            print(f"  {mid}: {why}", file=sys.stderr)
        sys.exit(f"FATAL: {len(bad)} mutfile(s) inconsistent with the structure.")

    n_pos = len({m["pdb_resnum"] for m in manifest})
    print(f"verified {len(manifest)} mutfiles across {n_pos} positions -> {mutdir}")
    print(f"  numbering map : {map_path}")
    print(f"  manifest      : {man_path}")
    print(f"  proline-involved : {sum(m['is_proline_involved'] for m in manifest)}")
    print(f"  cysteine-involved: {sum(m['is_cysteine_involved'] for m in manifest)}"
          f" (of which at a disulfide: "
          f"{sum(m['is_disulfide_cysteine'] for m in manifest)})")
    print(f"  at a metal ligand: {sum(m['is_metal_ligand'] for m in manifest)}")


if __name__ == "__main__":
    main()
