"""Write the deliverable CSV and the run log for the TEM-1 scan.

Example:
    python tem1_final_table.py --ddg-table 04_analysis/tem1_dms_ddg.csv \
        --ref-map ref_numbering_map.csv --out tem1_cartddg_ddg.csv \
        --runlog tem1_run_log.txt --expect-positions 34
"""
import argparse
import csv
import glob
import hashlib
import os
import subprocess
import sys

COLUMNS = ["position_ref", "position_pdb", "pose_index", "wt_aa", "mut_aa",
           "mutation", "ddg_rosetta_REU", "n_iterations", "sd_across_iterations",
           "breaks_disulfide", "structure_id"]


def sha256(path, n=12):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def rosetta_version(prep_dir):
    """Return the version banner from a relax log, i.e. the build that actually ran."""
    for log in sorted(glob.glob(os.path.join(prep_dir, "models", "relax_*.log"))):
        with open(log, errors="replace") as fh:
            for line in fh:
                if "Rosetta version:" in line:
                    return line.split("Rosetta version:", 1)[1].strip()
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ddg-table", required=True, help="parse_ddg.py output")
    ap.add_argument("--ref-map", default=os.environ.get("REF_MAP"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--runlog", required=True)
    ap.add_argument("--structure-id", default=os.environ.get("STRUCTURE_ID", ""))
    ap.add_argument("--expect-positions", type=int, default=0,
                    help="assert this many distinct positions; 0 disables")
    ap.add_argument("--expect-per-position", type=int, default=19)
    ap.add_argument("--label", default="", help="free text for the run log header")
    args = ap.parse_args()

    for name, path in (("--ddg-table", args.ddg_table), ("--ref-map", args.ref_map)):
        if not path or not os.path.exists(path):
            sys.exit(f"FATAL: {name} '{path}' not found.")
    if not args.structure_id:
        sys.exit("FATAL: --structure-id (or $STRUCTURE_ID) is required; the "
                 "deliverable must say which structure every row came from.")

    # pdb_resnum -> (position_ref, pose_index, is_disulfide_cysteine)
    ref_by_pdb = {}
    with open(args.ref_map) as fh:
        for r in csv.DictReader(fh):
            if r["icode"]:
                continue   # not addressable by a bare integer; never scanned
            ref_by_pdb[int(r["position_pdb"])] = (
                int(r["position_ref"]), int(r["pose_index"]),
                r["is_disulfide_cysteine"] == "1")

    with open(args.ddg_table) as fh:
        ddg_rows = list(csv.DictReader(fh))
    if not ddg_rows:
        sys.exit(f"FATAL: {args.ddg_table} has no rows.")

    out_rows, problems = [], []
    for r in ddg_rows:
        pdb_num = int(r["pdb_resnum"])
        ref = ref_by_pdb.get(pdb_num)
        if ref is None:
            problems.append(f"{r['mutation_id']}: pdb_resnum {pdb_num} absent from "
                            f"the reference map")
            continue
        position_ref, pose_from_map, disulfide_from_map = ref

        # The pose index is derived twice, independently: by make_mutfiles.py from
        # the relaxed PDB (carried in the ddG table) and by tem1_numbering.py from
        # the same structure. They must agree, or the mutfiles addressed a
        # different residue than the map describes.
        if int(r["pose_resnum"]) != pose_from_map:
            problems.append(f"{r['mutation_id']}: pose {r['pose_resnum']} in the ddG "
                            f"table != {pose_from_map} in the reference map")
            continue

        rounds_wt, rounds_mut = int(r["rounds_wt"]), int(r["rounds_mut"])
        if rounds_wt != rounds_mut:
            problems.append(f"{r['mutation_id']}: {rounds_wt} WT rounds vs "
                            f"{rounds_mut} MUT rounds")
            continue

        # Either source flagging the disulfide is enough; disagreement is a bug.
        flagged = r.get("is_disulfide_cysteine", "0") == "1"
        if flagged != disulfide_from_map:
            problems.append(f"{r['mutation_id']}: disulfide flag disagrees "
                            f"(manifest {flagged}, reference map {disulfide_from_map})")
            continue

        out_rows.append({
            "position_ref": position_ref,
            "position_pdb": pdb_num,
            "pose_index": pose_from_map,
            "wt_aa": r["wt_aa"],
            "mut_aa": r["mut_aa"],
            "mutation": r["mutation_id"],
            "ddg_rosetta_REU": r["ddg_reu_lowest"],
            "n_iterations": rounds_mut,
            "sd_across_iterations": r.get("ddg_reu_per_round_sd", ""),
            "breaks_disulfide": disulfide_from_map,
            "structure_id": args.structure_id,
        })

    if problems:
        for p in problems[:20]:
            print(f"  {p}", file=sys.stderr)
        sys.exit(f"FATAL: {len(problems)} row(s) inconsistent between the ddG table "
                 "and the reference map. Nothing written.")

    out_rows.sort(key=lambda r: (r["position_ref"], r["mut_aa"]))

    positions = sorted({r["position_ref"] for r in out_rows})
    short = {p: sum(1 for r in out_rows if r["position_ref"] == p) for p in positions}
    incomplete = {p: n for p, n in short.items() if n != args.expect_per_position}
    if args.expect_positions and len(positions) != args.expect_positions:
        sys.exit(f"FATAL: {len(positions)} positions present, expected "
                 f"{args.expect_positions}. Nothing written -- a partial set must "
                 "not be delivered as if complete.")
    if incomplete:
        sys.exit(f"FATAL: {len(incomplete)} position(s) do not have "
                 f"{args.expect_per_position} substitutions: {incomplete}. "
                 "Nothing written.")

    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(out_rows)

    # ---------------------------------------------------------------- run log
    env = os.environ
    prep = env.get("D_PREP", "")
    ver = rosetta_version(prep)
    clean_log = os.path.join(env.get("D_INPUT", ""), "cleaning.log")
    gate = env.get("REF_GATE", "")
    relax_scores = os.path.join(prep, "relax_scores.txt")

    L = [
        "TEM-1 cartesian_ddg run log",
        f"label            : {args.label or '(none)'}",
        f"written          : {subprocess.run(['date', '-Is'], capture_output=True, text=True).stdout.strip()}",
        f"deliverable      : {args.out}  ({len(out_rows)} rows, "
        f"{len(positions)} positions x {args.expect_per_position})",
        f"rich table       : {args.ddg_table}",
        "",
        "-- Rosetta -------------------------------------------------------",
        f"version          : {ver or 'NOT FOUND in any relax log'}",
        f"modules          : {env.get('ROSETTA_MODULES', '?')}",
        f"ddG binary       : {env.get('BIN_DDG', '?')}",
        f"relax binary     : {env.get('BIN_RS', '?')}",
        "",
        "-- flags (unchanged from the validated amylase protocol) ---------",
        f"ddg flags        : {env.get('DDG_FLAGS', '?')}"
        + (f"  sha256:{sha256(env['DDG_FLAGS'])}" if env.get('DDG_FLAGS')
           and os.path.exists(env['DDG_FLAGS']) else ""),
        f"relax flags      : {env.get('RELAX_FLAGS', '?')}"
        + (f"  sha256:{sha256(env['RELAX_FLAGS'])}" if env.get('RELAX_FLAGS')
           and os.path.exists(env['RELAX_FLAGS']) else ""),
        f"relax protocol   : {env.get('RELAX_XML', '?')}"
        + (f"  sha256:{sha256(env['RELAX_XML'])}" if env.get('RELAX_XML')
           and os.path.exists(env['RELAX_XML']) else ""),
        f"weights          : {env.get('SCORE_WEIGHTS', '?')}",
        f"fa_max_dis       : {env.get('FA_MAX_DIS', '?')}",
        f"iterations       : {env.get('DDG_ITERATIONS', '?')}",
        f"bbnbrs           : {env.get('DDG_BBNBRS', '?')}",
        f"optimize_proline : {env.get('DDG_OPTIMIZE_PROLINE', '?')}",
        f"muts per call    : {env.get('MUTS_PER_RUN', '?')}  (one call per position, "
        "sharing one WT relax)",
        f"ddg seed         : DDG_SEED_BASE={env.get('DDG_SEED_BASE', '?')} + "
        "crc32(unit), per call, in each attempt's seed.txt and the runlog",
        "                   THIS SCAN ran before the seed flags were passed: each",
        "                   call seeded from /dev/urandom. The seeds were recovered",
        "                   from the rosetta.logs (real_seed=) and backfilled, so",
        "                   each call is replayable, but they were not prescribed.",
        "                   Single draw per mutation: no seed replicates.",
        "",
        "-- relax protocol ------------------------------------------------",
        "cartddg2020 prep: UNRESTRAINED Cartesian FastRelax, repeats=4, via",
        "rosetta_scripts. No coordinate restraints: removing them is the headline",
        "change of Frenz et al. 2020 vs the Park 2016 recipe. Confirmed with the",
        f"user 2026-10-07. nstruct={env.get('RELAX_NSTRUCT', '?')}, seeds "
        f"{env.get('RELAX_SEED_BASE', '?')}+N, lowest total_score wins.",
        "",
        "-- units and sign convention -------------------------------------",
        "ddg_rosetta_REU  : Rosetta Energy Units, min(MUT) - min(WT) over iterations",
        "                   POSITIVE = DESTABILIZING, negative = stabilizing",
        "                   REU != kcal/mol; factor contested (2.94 vs 2.469, ~19%)",
        "sd_across_iterations: SD of round-matched per-iteration ddG = run-to-run",
        "                   noise scale, NOT a standard error on the reported ddG",
        "",
        "-- structure and HETATM removal ----------------------------------",
        f"structure_id     : {args.structure_id}",
        f"input            : {env.get('INPUT_PDB', '?')}",
        f"cleaned          : {env.get('CLEAN_PDB', '?')}",
        f"keep_het         : {env.get('KEEP_METAL', '?')} (false = strip everything "
        "non-protein)",
    ]
    if os.path.exists(clean_log):
        L.append(f"cleaning log     : {clean_log}")
        with open(clean_log) as fh:
            keep = [ln.rstrip() for ln in fh
                    if ln.startswith(("HETATM", "waters", "residues", "disulfides",
                                      "free cysteines", "numbering gaps",
                                      "insertion codes", "chain breaks",
                                      "HETATM kept", "non-canonical"))]
        L += [f"  {k}" for k in keep]
    else:
        L.append("cleaning log     : MISSING")

    if os.path.exists(relax_scores):
        with open(relax_scores) as fh:
            tail = [ln.rstrip() for ln in fh if ln.startswith(("n=", "selected="))]
        L += ["", "-- relax ensemble ------------------------------------------------"] \
             + [f"  {t}" for t in tail]

    L += ["", "-- numbering: reference <-> PDB(Ambler) <-> pose -----------------"]
    if gate and os.path.exists(gate):
        with open(gate) as fh:
            text = fh.read()
        wanted = ("reference length", "structure length", "aligned columns",
                  "identical", "alignment score", "reference span mapped",
                  "pdb span", "sequence mismatches", "ref -> pdb  offset",
                  "pdb -> pose offset", "pdb numbers absent", "insertion codes",
                  "cysteines bonded", "assertions passed")
        # Prefix match for the labelled rows, plus a substring match for the
        # verdict line, which begins with the counts ("34/34 assertions passed").
        L += [f"  {ln.strip()}" for ln in text.splitlines()
              if ln.strip().startswith(wanted) or "assertions passed" in ln]
        L.append(f"  full gate report : {gate}")
        if "0 failed" not in text:
            L.append("  ! GATE DID NOT PASS CLEANLY -- see the report")
    else:
        L.append("  ! gate report MISSING")

    n_disulfide = sum(1 for r in out_rows if r["breaks_disulfide"])
    L += ["",
          "-- disulfide -----------------------------------------------------",
          f"C77-C123 detected by SG-SG distance and declared in the relaxed input.",
          f"rows flagged breaks_disulfide : {n_disulfide}",
          "Rosetta is unreliable on disulfide-breaking ddG; treat these as flagged,",
          "not as ordinary values.",
          "",
          "-- settings fingerprint ------------------------------------------"]
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import run_settings
        L.append(f"  {run_settings.current()[1]}")
    except Exception as exc:
        L.append(f"  unavailable ({exc})")
    L.append("")

    with open(args.runlog, "w") as fh:
        fh.write("\n".join(L))

    print(f"wrote {args.out}  ({len(out_rows)} rows, {len(positions)} positions)")
    print(f"wrote {args.runlog}")
    print(f"  breaks_disulfide : {n_disulfide} rows")
    print(f"  Rosetta          : {ver or 'NOT FOUND'}")


if __name__ == "__main__":
    main()
