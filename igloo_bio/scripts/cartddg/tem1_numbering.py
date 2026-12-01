"""Derive reference<->PDB<->pose numbering and gate the scan on a residue manifest.

Example:
    python tem1_numbering.py --pdb clean.pdb --ref-fasta ref.fasta \
        --manifest manifest.csv --out ref_numbering_map.csv --report gate.txt
    python tem1_numbering.py --positions-out
"""
import argparse
import csv
import itertools
import os
import sys

from Bio.Align import PairwiseAligner
from Bio.PDB import PDBParser

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
SS_MAX_DIST = 2.5   # SG-SG angstroms; a real disulfide is ~2.03


def read_reference(path):
    """Read a single-record FASTA into a sequence string, 1-indexed by position_ref."""
    seq, n_records = [], 0
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                n_records += 1
                continue
            seq.append(line.strip())
    if n_records != 1:
        sys.exit(f"FATAL: {path} holds {n_records} FASTA records; expected exactly 1.")
    s = "".join(seq).upper()
    if not s or set(s) - set(THREE_TO_ONE.values()):
        bad = sorted(set(s) - set(THREE_TO_ONE.values()))
        sys.exit(f"FATAL: reference sequence has non-standard residues {bad}")
    return s


def read_structure(pdb_path, chain_id):
    """Read residues of the target chain in file order, which is Rosetta's pose order."""
    model = PDBParser(QUIET=True).get_structure("s", pdb_path)[0]
    rows, pose = [], 0
    for chain in model:
        for res in chain:
            pose += 1
            het, resseq, icode = res.id
            rows.append({
                "pose_index": pose,
                "position_pdb": resseq,
                "icode": icode.strip(),
                "chain": chain.id,
                "resname": res.get_resname(),
                "aa": THREE_TO_ONE.get(res.get_resname(), "X"),
                "is_protein": het == " " and res.get_resname() in THREE_TO_ONE,
                "is_target": chain.id == chain_id and het == " "
                             and res.get_resname() in THREE_TO_ONE,
                "_res": res,
            })
    if not any(r["is_target"] for r in rows):
        sys.exit(f"FATAL: no protein residues in chain {chain_id} of {pdb_path}")
    return rows


def find_disulfides(rows):
    """Return {position_pdb: partner} for CYS pairs bonded by SG-SG distance."""
    cys = [r for r in rows if r["resname"] == "CYS" and r["is_target"]]
    pairs = {}
    for a, b in itertools.combinations(cys, 2):
        ra, rb = a["_res"], b["_res"]
        if "SG" in ra and "SG" in rb and (ra["SG"] - rb["SG"]) < SS_MAX_DIST:
            pairs[a["position_pdb"]] = b["position_pdb"]
            pairs[b["position_pdb"]] = a["position_pdb"]
    return pairs


def align(ref_seq, struct_rows):
    """Globally align ref to the structure sequence.

    Returns:
        (mapping, summary), where mapping is {position_ref: structure row}.
    """
    targets = [r for r in struct_rows if r["is_target"]]
    struct_seq = "".join(r["aa"] for r in targets)

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5
    # The structure is a fragment of the reference (no signal peptide), so gaps at
    # the ends must be free or the alignment will be dragged inward. end_gap_score
    # sets both ends on both sequences; the per-end attributes were renamed in
    # Biopython 1.86 and warn when used.
    aligner.end_gap_score = 0.0

    aln = aligner.align(ref_seq, struct_seq)[0]
    a_ref, a_str = aln[0], aln[1]

    mapping, mismatches = {}, []
    ri = si = 0
    for ca, cb in zip(a_ref, a_str):
        if ca != "-":
            ri += 1
        if cb != "-":
            si += 1
        if ca != "-" and cb != "-":
            row = targets[si - 1]
            mapping[ri] = row
            if ca != cb:
                mismatches.append((ri, ca, row["position_pdb"], row["icode"], cb))

    summary = {
        "ref_len": len(ref_seq),
        "struct_len": len(struct_seq),
        "aligned_columns": len(mapping),
        "identical": len(mapping) - len(mismatches),
        "mismatches": mismatches,
        "ref_span": (min(mapping), max(mapping)) if mapping else (None, None),
        "pdb_span": (targets[0]["position_pdb"], targets[-1]["position_pdb"]),
        "score": aln.score,
    }
    return mapping, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb", default=os.environ.get("CLEAN_PDB"),
                    help="the PDB Rosetta will actually read")
    ap.add_argument("--chain", default=os.environ.get("CHAIN", "A"))
    ap.add_argument("--ref-fasta", default=os.environ.get("REF_FASTA"))
    ap.add_argument("--manifest", default=os.environ.get("REF_MANIFEST"))
    ap.add_argument("--out", default=os.environ.get("REF_MAP"))
    ap.add_argument("--report", default=os.environ.get("REF_GATE"))
    ap.add_argument("--expect", type=int, default=int(os.environ.get("EXPECTED_NRES", 0)),
                    help="expected residue count in the target chain; 0 disables")
    ap.add_argument("--positions-out", action="store_true",
                    help="print only the comma-separated PDB positions of the "
                         "manifest rows, for make_mutfiles.py --positions")
    args = ap.parse_args()

    for name, path in (("--pdb", args.pdb), ("--ref-fasta", args.ref_fasta),
                       ("--manifest", args.manifest)):
        if not path or not os.path.exists(path):
            sys.exit(f"FATAL: {name} '{path}' not found.")

    ref_seq = read_reference(args.ref_fasta)
    rows = read_structure(args.pdb, args.chain)
    targets = [r for r in rows if r["is_target"]]
    if args.expect and len(targets) != args.expect:
        sys.exit(f"FATAL: chain {args.chain} of {args.pdb} has {len(targets)} residues, "
                 f"expected {args.expect}.")

    mapping, summary = align(ref_seq, rows)
    disulfides = find_disulfides(rows)

    # --- the gate -------------------------------------------------------------
    with open(args.manifest) as fh:
        manifest = list(csv.DictReader(fh))
    required = {"position_ref", "position_ambler", "wt_aa"}
    if not manifest or not required.issubset(manifest[0]):
        sys.exit(f"FATAL: {args.manifest} must have columns {sorted(required)}; "
                 f"found {sorted(manifest[0]) if manifest else 'nothing'}")

    checks, failed = [], 0
    for row in manifest:
        ref_pos = int(row["position_ref"])
        want_pdb = int(row["position_ambler"])
        want_aa = row["wt_aa"].strip().upper()
        got = mapping.get(ref_pos)

        if got is None:
            checks.append((ref_pos, want_pdb, want_aa, None, None, None,
                           "FAIL: position_ref not covered by the alignment"))
            failed += 1
            continue

        problems = []
        if got["position_pdb"] != want_pdb:
            problems.append(f"derived position_pdb {got['position_pdb']}{got['icode']} "
                            f"!= manifest position_ambler {want_pdb}")
        if got["aa"] != want_aa:
            problems.append(f"residue at pose {got['pose_index']} is {got['aa']} "
                            f"({got['resname']}), manifest says {want_aa}")
        if got["icode"]:
            # Mutation ids and mutfile names are built from a bare integer resnum,
            # so a target position carrying an insertion code would be ambiguous.
            problems.append(f"insertion code '{got['icode']}' on a target position")

        checks.append((ref_pos, want_pdb, want_aa, got["position_pdb"],
                       got["pose_index"], got["aa"],
                       "OK" if not problems else "FAIL: " + "; ".join(problems)))
        if problems:
            failed += 1

    # --- the full map ---------------------------------------------------------
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["position_ref", "position_pdb", "icode", "pose_index",
                        "ref_aa", "pdb_aa", "identical", "chain",
                        "is_disulfide_cysteine", "disulfide_partner_pdb"])
            for ref_pos in sorted(mapping):
                r = mapping[ref_pos]
                w.writerow([ref_pos, r["position_pdb"], r["icode"], r["pose_index"],
                            ref_seq[ref_pos - 1], r["aa"],
                            int(ref_seq[ref_pos - 1] == r["aa"]), r["chain"],
                            int(r["position_pdb"] in disulfides),
                            disulfides.get(r["position_pdb"], "")])

    # --- report ---------------------------------------------------------------
    out = [
        "reference <-> PDB <-> pose numbering, and the manifest gate",
        f"structure    : {args.pdb}  (chain {args.chain})",
        f"reference    : {args.ref_fasta}",
        f"manifest     : {args.manifest}",
        "",
        "-- alignment (ref -> pdb, derived, not hardcoded) --------------------",
        f"reference length      : {summary['ref_len']}",
        f"structure length      : {summary['struct_len']}",
        f"aligned columns       : {summary['aligned_columns']}",
        f"identical             : {summary['identical']}/{summary['aligned_columns']}",
        f"alignment score       : {summary['score']:.1f}",
        f"reference span mapped : {summary['ref_span'][0]}-{summary['ref_span'][1]}"
        f"  (ref 1-{summary['ref_span'][0] - 1} absent from the structure"
        f" = signal peptide)",
        f"pdb span              : {summary['pdb_span'][0]}-{summary['pdb_span'][1]}",
    ]
    if summary["mismatches"]:
        out.append(f"sequence mismatches   : {len(summary['mismatches'])}")
        for ri, ca, pdb, ic, cb in summary["mismatches"]:
            out.append(f"  ! ref{ri} {ca} -> pdb {pdb}{ic} {cb}")
    else:
        out.append("sequence mismatches   : none (structure matches the reference exactly)")

    # Offsets, to show explicitly that neither mapping is a constant.
    ref_offsets = {r["position_pdb"] - rp for rp, r in mapping.items()}
    pose_offsets = {r["pose_index"] - r["position_pdb"] for r in targets}
    icodes = [(r["position_pdb"], r["icode"]) for r in targets if r["icode"]]
    nums = [r["position_pdb"] for r in targets]
    absent = sorted(set(range(nums[0], nums[-1] + 1)) - set(nums))
    out += [
        "",
        "-- why no offset may be hardcoded -----------------------------------",
        f"ref -> pdb  offset : {'constant ' + str(ref_offsets.pop()) if len(ref_offsets) == 1 else f'VARIABLE, {len(ref_offsets)} distinct values'}",
        f"pdb -> pose offset : {'constant ' + str(pose_offsets.pop()) if len(pose_offsets) == 1 else f'VARIABLE, {len(pose_offsets)} distinct values'}",
        f"pdb numbers absent : {absent or 'none'}",
        f"insertion codes    : {icodes or 'none'}",
        "",
        "-- disulfides (SG-SG < %.1f A, found in this structure) --------------" % SS_MAX_DIST,
        f"cysteines bonded   : {sorted(set(disulfides)) or 'none'}",
        "",
        f"-- manifest gate: {len(manifest)} rows -------------------------------------",
        f"{'ref':>5} {'pdb':>5} {'wt':>3} | {'derived pdb':>11} {'pose':>5} {'aa':>3} | result",
    ]
    for ref_pos, want_pdb, want_aa, got_pdb, got_pose, got_aa, verdict in checks:
        out.append(f"{ref_pos:>5} {want_pdb:>5} {want_aa:>3} | "
                   f"{got_pdb if got_pdb is not None else '-':>11} "
                   f"{got_pose if got_pose is not None else '-':>5} "
                   f"{got_aa or '-':>3} | {verdict}")
    out += ["",
            f"{len(checks) - failed}/{len(checks)} assertions passed, {failed} failed",
            ""]

    text = "\n".join(out)
    if args.report:
        os.makedirs(os.path.dirname(args.report), exist_ok=True)
        with open(args.report, "w") as fh:
            fh.write(text)

    if args.positions_out:
        if failed:
            sys.exit(f"FATAL: {failed} gate assertion(s) failed; refusing to emit "
                     f"positions. See {args.report}")
        print(",".join(str(mapping[int(r['position_ref'])]["position_pdb"])
                       for r in manifest))
        return

    print(text)
    if failed:
        sys.exit(f"FATAL: {failed} of {len(checks)} manifest assertions failed. "
                 "The numbering map is wrong; nothing downstream may run.")
    print(f"OK: all {len(checks)} manifest assertions passed")
    if args.out:
        print(f"  map    : {args.out}")
    if args.report:
        print(f"  report : {args.report}")


if __name__ == "__main__":
    main()
