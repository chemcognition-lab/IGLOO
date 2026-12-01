"""Verify the manifest's four numbering systems against the mature sequence.

Example:
    python numbering_gate.py <wt.fasta> <manifest.csv> <ligands.csv> [panel.csv]
"""
import csv
import os
import sys
from collections import Counter
from pathlib import Path

# The 874-job production manifest. A later batch of positions is a different,
# equally exact number, so this is overridable -- but only by stating that number
# up front, which is still a gate: BOLTZ_GATE_EXPECTED_ROWS=171 for the
# 2026-10-09 batch. It is never derived from the manifest being checked.
EXPECTED_ROWS = int(os.environ.get("BOLTZ_GATE_EXPECTED_ROWS", 874))
SIGNAL_PEPTIDE_LEN = 23
AMBLER_FIRST, AMBLER_LAST = 26, 290
AMBLER_UNOCCUPIED = {239, 253}
AA = set("ACDEFGHIKLMNPQRSTVWY")
# ESBL alleles the pilot must resolve under cefotaxime, plus the flat control.
ESBL = ["E104K", "R164H", "R164S", "D179G", "D179N", "G238A", "G238S"]
FLAT_CONTROL = "M182T"


def mature_sequence(fasta: Path) -> str:
    seq = "".join(l.strip() for l in fasta.read_text().splitlines()
                  if l.strip() and not l.startswith(">"))
    if len(seq) != 263:
        msg = f"{fasta}: expected 263 residues, got {len(seq)}"
        raise ValueError(msg)
    return seq


def ambler_numbers() -> list[int]:
    nums = [n for n in range(AMBLER_FIRST, AMBLER_LAST + 1)
            if n not in AMBLER_UNOCCUPIED]
    if len(nums) != 263:
        msg = f"Ambler range yields {len(nums)} numbers, expected 263"
        raise ValueError(msg)
    return nums


def check_rows(rows: list[dict], seq: str, ambler: list[int],
               ligands: set[str], source: str) -> list[str]:
    fails = []

    def fail(row, msg):
        fails.append(f"{source} {row.get('job_id') or row.get('mutation_ambler')}: {msg}")

    for row in rows:
        try:
            p_boltz = int(row["position_boltz"])
            p_ref = int(row["position_ref"])
            p_amb = int(row["position_ambler"])
        except (KeyError, ValueError) as e:
            fail(row, f"unparseable position columns: {e}")
            continue
        wt, mut = row["wt_aa"].strip(), row["mut_aa"].strip()

        if not 1 <= p_boltz <= len(seq):
            fail(row, f"position_boltz {p_boltz} outside 1-{len(seq)}")
            continue

        # 1. the check that catches a silent off-by-N
        actual = seq[p_boltz - 1]
        if actual != wt:
            fail(row, f"SEQUENCE MISMATCH: wt_aa={wt} but mature[{p_boltz}]={actual} "
                      f"(ref {p_ref}, Ambler {p_amb})")

        # 2. the stated relation
        if p_boltz != p_ref - SIGNAL_PEPTIDE_LEN:
            fail(row, f"position_boltz {p_boltz} != position_ref {p_ref} - {SIGNAL_PEPTIDE_LEN}")

        # 3. Ambler from the gapped range, not an offset
        expected_amb = ambler[p_boltz - 1]
        if p_amb != expected_amb:
            fail(row, f"position_ambler {p_amb} but slot {p_boltz} of the gapped "
                      f"26-290 range is {expected_amb}")

        # 4-5. label and substitution sanity
        if row["mutation_ambler"].strip() != f"{wt}{p_amb}{mut}":
            fail(row, f"mutation_ambler={row['mutation_ambler']!r} != {wt}{p_amb}{mut}")
        if mut not in AA:
            fail(row, f"mut_aa {mut!r} is not a standard amino acid")
        if wt not in AA:
            fail(row, f"wt_aa {wt!r} is not a standard amino acid")
        if mut == wt:
            fail(row, f"mut_aa == wt_aa ({wt}): not a mutation")

        # 6-7. job bookkeeping (manifest only)
        if "ligand" in row:
            if row["ligand"].strip() not in ligands:
                fail(row, f"ligand {row['ligand']!r} not in the ligand CSV")
            expected_id = f"{row['mutation_ambler'].strip()}_{row['ligand'].strip()}"
            if row["job_id"].strip() != expected_id:
                fail(row, f"job_id != {expected_id}")
    return fails


def main() -> None:
    fasta, manifest_p, ligands_p = (Path(a) for a in sys.argv[1:4])
    panel_p = Path(sys.argv[4]) if len(sys.argv) > 4 else None

    seq = mature_sequence(fasta)
    ambler = ambler_numbers()
    with ligands_p.open() as fh:
        ligands = {r["ligand"].strip() for r in csv.DictReader(fh)}
    with manifest_p.open() as fh:
        rows = list(csv.DictReader(fh))

    print(f"mature sequence : {len(seq)} aa, {fasta}")
    print(f"Ambler numbering: {AMBLER_FIRST}-{AMBLER_LAST} minus "
          f"{sorted(AMBLER_UNOCCUPIED)} = {len(ambler)} slots")
    print(f"manifest        : {len(rows)} rows, {manifest_p}")
    print(f"ligands         : {sorted(ligands)}\n")

    fails = check_rows(rows, seq, ambler, ligands, "manifest")

    if len(rows) != EXPECTED_ROWS:
        fails.append(f"manifest has {len(rows)} rows, expected {EXPECTED_ROWS}")
    dupes = [j for j, n in Counter(r["job_id"].strip() for r in rows).items() if n > 1]
    if dupes:
        fails.append(f"duplicate job_id(s): {dupes[:10]}")

    per_ligand = Counter(r["ligand"].strip() for r in rows)
    print("jobs per ligand :", dict(per_ligand))
    print("jobs per class  :", dict(Counter(r["class"].strip() for r in rows)))
    n_pos = len({int(r["position_boltz"]) for r in rows})
    print(f"distinct positions: {n_pos}")

    # The pilot's readout depends on these specific rows existing under cefotaxime.
    cefo = {r["mutation_ambler"].strip() for r in rows
            if r["ligand"].strip() == "cefotaxime"}
    missing = [m for m in ESBL + [FLAT_CONTROL] if m not in cefo]
    print(f"ESBL panel under cefotaxime: {len(ESBL + [FLAT_CONTROL]) - len(missing)}"
          f"/{len(ESBL) + 1} present" + (f"  MISSING {missing}" if missing else ""))

    if panel_p:
        with panel_p.open() as fh:
            panel = list(csv.DictReader(fh))
        print(f"\ncalibration panel: {len(panel)} rows, {panel_p}")
        fails += check_rows(panel, seq, ambler, ligands, "panel")
        manifest_muts = {r["mutation_ambler"].strip() for r in rows}
        absent = [p["mutation_ambler"].strip() for p in panel
                  if p["mutation_ambler"].strip() not in manifest_muts]
        if absent:
            fails.append(f"panel mutants absent from the manifest: {absent}")
        else:
            print("every panel mutant appears in the manifest")

    print()
    if fails:
        print(f"GATE FAILED -- {len(fails)} problem(s):")
        for f in fails:
            print(f"  - {f}")
        sys.exit(1)
    print(f"GATE PASSED -- {len(rows)} rows verified against the mature sequence")


if __name__ == "__main__":
    main()
