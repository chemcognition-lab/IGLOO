"""Convert an mmCIF model to PDB format, keeping the B-factor column as deposited.

Example:
    python cif_to_pdb.py input.cif output.pdb
"""
import sys

from Bio.PDB import MMCIFParser, PDBIO


def main(cif_path, pdb_path):
    structure = MMCIFParser(QUIET=True).get_structure("model", cif_path)
    io = PDBIO()
    io.set_structure(structure)
    io.save(pdb_path)

    chains = list(structure[0])
    for chain in chains:
        residues = list(chain)
        nums = [r.id[1] for r in residues]
        print(f"chain {chain.id}: {len(residues)} residues, numbered {nums[0]}-{nums[-1]}")


if __name__ == "__main__":
    main(*sys.argv[1:3])