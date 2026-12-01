"""Verify boltz2_ligands.csv against RDKit and a pinned reference before generating YAMLs.

Example:
    python ligand_gate.py inputs/ligands/boltz2_ligands.csv
    python ligand_gate.py inputs/ligands/boltz2_ligands.csv --online
"""
import argparse
import json
import sys
import urllib.request

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdCIPLabeler, rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey

from boltz.data.parse.schema import compute_3d_conformer, standardize

RDLogger.DisableLog("rdApp.*")

# External reference, fetched from PubChem 2026-10-07 and pinned so the gate is
# deterministic and runs on compute nodes. Re-verify with --online.
#   ampicillin  CID 6249     amoxicillin CID 33613    cefotaxime CID 5742673
REFERENCE = {
    "ampicillin": ("AVKUERGKIZMTKX-NJBDSQKTSA-N", 6249),
    "amoxicillin": ("LSQZJLSUYDQPKJ-NJBDSQKTSA-N", 33613),
    "cefotaxime": ("GPRBEKHLDVQUJE-QSWIMTSFSA-N", 5742673),
}
# 4-membered ring, N bonded to a carbonyl C: the beta-lactam. Ring size is pinned
# with the R-size query so a hydrolysed (ring-opened) amide cannot match.
BETA_LACTAM = Chem.MolFromSmarts("[NX3r4][CX3r4](=[OX1])")
AFFINITY_HARD_LIMIT, AFFINITY_WARN = 128, 56


def pubchem_inchikey(cid: int) -> str:
    url = (f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}"
           f"/property/InChIKey/JSON")
    with urllib.request.urlopen(url, timeout=30) as r:  # noqa: S310
        return json.load(r)["PropertyTable"]["Properties"][0]["InChIKey"]


def cip(mol: Chem.Mol) -> tuple[str, str]:
    """Return CIP labels for stereocentres and double bonds via the accurate labeller."""
    m = Chem.MolFromSmiles(Chem.MolToSmiles(mol))
    rdCIPLabeler.AssignCIPLabels(m)
    centres = "".join(c for _, c in Chem.FindMolChiralCenters(m, useLegacyImplementation=False))
    bonds = []
    for b in m.GetBonds():
        if b.GetStereo() != Chem.BondStereo.STEREONONE:
            bonds.append(b.GetPropsAsDict().get("_CIPCode", str(b.GetStereo())))
    return centres, ",".join(bonds) or "-"


def check(row: dict, online: bool) -> list[str]:
    name, smiles = row["ligand"], row["smiles"]
    fails, notes = [], []

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return [f"{name}: SMILES does not parse"]

    # --- 1. the CSV's own claims, recomputed from the SMILES
    formula = rdMolDescriptors.CalcMolFormula(mol)
    inchikey = MolToInchiKey(mol)
    centres, bonds = cip(mol)
    n_centres = len(Chem.FindMolChiralCenters(mol, useLegacyImplementation=False))
    claims = {
        "formula": (row["formula"], formula),
        "mw": (row["mw"], f"{Descriptors.MolWt(mol):.2f}"),
        "n_stereocentres": (row["n_stereocentres"], str(n_centres)),
        "parent_inchikey": (row["parent_inchikey"], inchikey),
    }
    for field, (claimed, actual) in claims.items():
        if claimed.strip() != actual.strip():
            fails.append(f"{name}: CSV {field}={claimed!r} but SMILES gives {actual!r}")
    # cip_codes is order-dependent; compare as a multiset
    if sorted(row["cip_codes"]) != sorted(centres):
        fails.append(f"{name}: CSV cip_codes={row['cip_codes']!r} but SMILES gives {centres!r}")

    # --- 2. identity against the external reference (full key: stereo included)
    ref_key, cid = REFERENCE[name]
    if online:
        live = pubchem_inchikey(cid)
        if live != ref_key:
            fails.append(f"{name}: pinned reference {ref_key} != PubChem CID {cid} {live}")
        ref_key = live
    if inchikey != ref_key:
        same_skeleton = inchikey.split("-")[0] == ref_key.split("-")[0]
        kind = "STEREOISOMER of" if same_skeleton else "a different compound from"
        fails.append(f"{name}: is {kind} the reference. "
                     f"got {inchikey}, reference (PubChem CID {cid}) {ref_key}")

    # --- 3. Boltz's real standardize()
    canonical = Chem.MolToSmiles(mol)
    try:
        std = standardize(smiles)
    except Exception as e:  # noqa: BLE001 - mirrors what main.py swallows
        fails.append(f"{name}: boltz standardize() raised {type(e).__name__}: {e}")
        std = None
    if std is not None:
        if std != canonical:
            fails.append(f"{name}: standardize() is NOT a no-op\n"
                         f"      in  {canonical}\n      out {std}")
        if row["standardize_is_noop"].strip().lower() != str(std == canonical).lower():
            fails.append(f"{name}: CSV standardize_is_noop="
                         f"{row['standardize_is_noop']!r} is wrong")

    # --- 4/5/6 operate on the standardized molecule, as Boltz does
    target = std or canonical
    std_mol = Chem.MolFromSmiles(target)
    with_h = AllChem.AddHs(std_mol)
    n_boltz = AllChem.RemoveHs(with_h, sanitize=False).GetNumAtoms()
    if n_boltz != int(row["heavy_atoms"]):
        fails.append(f"{name}: CSV heavy_atoms={row['heavy_atoms']} but Boltz counts {n_boltz}")
    if n_boltz > AFFINITY_HARD_LIMIT:
        fails.append(f"{name}: {n_boltz} atoms exceeds the {AFFINITY_HARD_LIMIT}-atom affinity limit")
    elif n_boltz > AFFINITY_WARN:
        notes.append(f"{name}: {n_boltz} atoms > {AFFINITY_WARN}; Boltz will warn about accuracy")

    rings = std_mol.GetSubstructMatches(BETA_LACTAM)
    if len(rings) != int(row["beta_lactam_rings"]):
        fails.append(f"{name}: CSV beta_lactam_rings={row['beta_lactam_rings']} "
                     f"but found {len(rings)}")
    if not rings:
        fails.append(f"{name}: NO intact beta-lactam ring (ring-opened/hydrolysed?)")

    if not compute_3d_conformer(AllChem.AddHs(Chem.MolFromSmiles(target))):
        fails.append(f"{name}: compute_3d_conformer() failed (would be silently dropped)")

    status = "FAIL" if fails else "ok"
    print(f"[{status}] {name:12s} {formula:14s} MW {Descriptors.MolWt(std_mol):7.2f}  "
          f"boltz_atoms {n_boltz:3d}  centres {centres or '-'}  bond_stereo {bonds}")
    print(f"       InChIKey {inchikey}   beta-lactam rings {len(rings)}")
    for n in notes:
        print(f"       note: {n}")
    return fails


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--online", action="store_true",
                    help="re-fetch reference InChIKeys from PubChem")
    args = ap.parse_args()

    import csv as _csv
    with open(args.csv) as fh:
        rows = list(_csv.DictReader(fh))

    print(f"ligand gate: {args.csv}  ({len(rows)} rows)  "
          f"reference={'PubChem live' if args.online else 'pinned'}\n")
    fails = [f for row in rows for f in check(row, args.online)]

    # Does Boltz neutralize a charged input? Reading standardize() suggests not
    # (LargestFragmentChooser + standardize_mol, no explicit charge parent), but
    # chembl's standardize_mol DOES neutralize. Verified 2026-10-07, so the CSV's
    # protonation_note is right. Demonstrate it rather than reasoning about it.
    anion = "CC1(C)S[C@@H]2[C@H](NC(=O)[C@H](N)c3ccccc3)C(=O)N2[C@H]1C(=O)[O-]"
    try:
        out = standardize(anion)
        verdict = "NEUTRALIZED" if "[O-]" not in out else "LEFT ANIONIC"
    except Exception as e:  # noqa: BLE001
        verdict = f"raised {type(e).__name__}"
    print(f"\nanion probe: ampicillin carboxylate through standardize() -> {verdict}")
    print("  (expected NEUTRALIZED: chembl standardize_mol applies a charge parent)")

    print()
    if fails:
        print(f"GATE FAILED -- {len(fails)} problem(s):")
        for f in fails:
            print(f"  - {f}")
        sys.exit(1)
    print("GATE PASSED -- all ligands verified")


if __name__ == "__main__":
    main()
