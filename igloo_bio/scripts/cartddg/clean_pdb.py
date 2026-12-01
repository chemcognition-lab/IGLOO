"""Clean a PDB for cartesian_ddg: one protein chain, no alternates, no hydrogens.

Example:
    python clean_pdb.py --in INPUT.pdb --out clean.pdb --log clean.log \
        --chain A --expect 425 --keep-het CA
"""
import argparse
import itertools
import sys

from Bio.PDB import PDBParser

CANONICAL = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}
WATERS = {"HOH", "WAT", "DOD", "H2O"}
DROP_RECORDS = ("ANISOU", "SIGATM", "SIGUIJ")
SS_MAX_DIST = 2.5   # SG-SG angstroms; a real disulfide is ~2.03
PEPTIDE_MAX = 1.5   # C(i)-N(i+1) angstroms; a real peptide bond is ~1.33


def is_hydrogen(line):
    element = line[76:78].strip()
    if element:
        return element == "H"
    # No element column: fall back to the atom name, remembering that the first
    # column of the name field is reserved and digits may lead (e.g. "1HB ").
    return line[12:16].strip().lstrip("0123456789").startswith("H")


def filter_lines(path, chain, keep_het):
    """Filter PDB lines textually, preserving formatting; returns (kept_lines, stats)."""
    kept, stats = [], {
        "dropped_other_chain": 0, "dropped_het": 0, "dropped_water": 0,
        "dropped_altloc": 0, "dropped_hydrogen": 0, "dropped_aniso": 0,
        "kept_het": [], "zero_occupancy": 0,
    }
    for line in open(path):
        rec = line[:6]
        if rec.startswith(DROP_RECORDS):
            stats["dropped_aniso"] += 1
            continue
        if rec.startswith(("ATOM  ", "HETATM")):
            resname, ch, altloc = line[17:20].strip(), line[21], line[16]
            if resname in WATERS:
                stats["dropped_water"] += 1
                continue
            if rec.startswith("HETATM"):
                if resname in keep_het:
                    stats["kept_het"].append(f"{resname} chain {ch} resseq {line[22:26].strip()}")
                    kept.append(line)
                else:
                    stats["dropped_het"] += 1
                continue
            if ch != chain:
                stats["dropped_other_chain"] += 1
                continue
            if altloc not in (" ", "A"):
                stats["dropped_altloc"] += 1
                continue
            if is_hydrogen(line):
                stats["dropped_hydrogen"] += 1
                continue
            try:
                if float(line[54:60]) == 0.0:
                    stats["zero_occupancy"] += 1
            except ValueError:
                pass
            kept.append(line[:16] + " " + line[17:])   # blank the altloc indicator
        elif rec.startswith(("TER", "END")):
            kept.append(line)
    return kept, stats


def describe(pdb_path, chain):
    """Report residues, breaks, icodes, disulfides and prolines for the cleaned file."""
    model = PDBParser(QUIET=True).get_structure("clean", pdb_path)[0]
    if chain not in model:
        sys.exit(f"FATAL: chain {chain} absent from cleaned structure")
    residues = [r for r in model[chain] if r.id[0] == " "]
    if not residues:
        sys.exit(f"FATAL: chain {chain} has no standard residues after cleaning")

    nums = [r.id[1] for r in residues]
    report = {
        "n_residues": len(residues),
        "first": nums[0],
        "last": nums[-1],
        "numbering_gaps": [(a, b) for a, b in zip(nums, nums[1:]) if b != a + 1],
        "insertion_codes": [f"{r.id[1]}{r.id[2]}" for r in residues if r.id[2] != " "],
        "noncanonical": [(r.id[1], r.get_resname()) for r in residues
                         if r.get_resname() not in CANONICAL],
        "prolines": [r.id[1] for r in residues if r.get_resname() == "PRO"],
    }

    # Chain breaks: a numbering gap is bookkeeping, a long C-N distance is real.
    breaks = []
    for a, b in zip(residues, residues[1:]):
        if "C" in a and "N" in b:
            d = a["C"] - b["N"]
            if d > PEPTIDE_MAX:
                breaks.append((a.id[1], b.id[1], round(float(d), 2)))
        else:
            breaks.append((a.id[1], b.id[1], None))   # backbone atom missing
    report["chain_breaks"] = breaks

    # Residues missing backbone or side-chain density.
    incomplete = [r.id[1] for r in residues
                  if not {"N", "CA", "C", "O"}.issubset({a.get_id() for a in r})]
    report["incomplete_backbone"] = incomplete

    cys = [r for r in residues if r.get_resname() == "CYS"]
    disulfides, bonded = [], set()
    for a, b in itertools.combinations(cys, 2):
        if "SG" in a and "SG" in b:
            d = a["SG"] - b["SG"]
            if d < SS_MAX_DIST:
                disulfides.append((a.id[1], b.id[1], round(float(d), 2)))
                bonded.update((a.id[1], b.id[1]))
    report["disulfides"] = disulfides
    report["free_cysteines"] = [r.id[1] for r in cys if r.id[1] not in bonded]
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--chain", required=True)
    ap.add_argument("--expect", type=int, required=True,
                    help="expected residue count; mismatch is fatal")
    ap.add_argument("--keep-het", default="", help="comma-separated HETATM resnames to keep")
    args = ap.parse_args()

    keep_het = {h.strip().upper() for h in args.keep_het.split(",") if h.strip()}
    kept, stats = filter_lines(args.inp, args.chain, keep_het)
    with open(args.out, "w") as fh:
        fh.writelines(kept)
    rep = describe(args.out, args.chain)

    lines = [
        "cartesian_ddg structure cleaning log",
        f"input   : {args.inp}",
        f"output  : {args.out}",
        f"chain   : {args.chain}",
        "",
        "-- removed ------------------------------------------------",
        f"other chains      : {stats['dropped_other_chain']} atoms",
        f"HETATM            : {stats['dropped_het']} atoms",
        f"waters            : {stats['dropped_water']} atoms",
        f"altloc != A       : {stats['dropped_altloc']} atoms",
        f"hydrogens         : {stats['dropped_hydrogen']} atoms",
        f"ANISOU/SIG*       : {stats['dropped_aniso']} records",
        "",
        "-- kept ---------------------------------------------------",
        f"residues          : {rep['n_residues']} ({rep['first']}-{rep['last']})",
        f"HETATM kept       : {stats['kept_het'] or 'none'}",
        f"zero occupancy    : {stats['zero_occupancy']} atoms"
        " (kept; -ignore_zero_occupancy false)",
        "",
        "-- structure ----------------------------------------------",
        f"numbering gaps    : {rep['numbering_gaps'] or 'none'}",
        f"insertion codes   : {rep['insertion_codes'] or 'none'}",
        f"chain breaks      : {rep['chain_breaks'] or 'none'}",
        f"incomplete bb     : {rep['incomplete_backbone'] or 'none'}",
        f"non-canonical     : {rep['noncanonical'] or 'none'}",
        f"disulfides        : {rep['disulfides'] or 'none'}",
        f"free cysteines    : {rep['free_cysteines'] or 'none'}",
        f"prolines          : {len(rep['prolines'])} at {rep['prolines'] or 'none'}",
        "",
    ]

    # Warnings worth surfacing rather than burying.
    warn = []
    if rep["chain_breaks"]:
        warn.append("chain breaks present: -missing_density_to_jump will insert a jump, "
                    "and ddGs near a break are unreliable")
    if rep["noncanonical"]:
        warn.append("non-canonical residues present: -ignore_unrecognized_res may drop them, "
                    "which would silently shift pose numbering")
    if rep["insertion_codes"]:
        warn.append("insertion codes present: filename<->pose mapping must not assume "
                    "an integer resnum is unique")
    if rep["disulfides"]:
        warn.append(f"{len(rep['disulfides'])} disulfide(s): mutating either partner breaks "
                    "the bond and Rosetta's disulfide detection may behave unexpectedly")
    if stats["kept_het"]:
        warn.append(f"HETATM retained ({', '.join(stats['kept_het'])}): this departs from a "
                    "strict apo-monomer ddG; see README")
    lines += ["-- warnings -----------------------------------------------"]
    lines += [f"! {w}" for w in warn] or ["none"]
    lines += [""]

    text = "\n".join(lines)
    with open(args.log, "w") as fh:
        fh.write(text)
    print(text)

    if rep["n_residues"] != args.expect:
        sys.exit(f"FATAL: expected {args.expect} residues, found {rep['n_residues']}. "
                 "Fix the structure or --expect before going further.")
    print(f"OK: {rep['n_residues']} residues, matches --expect")


if __name__ == "__main__":
    main()
