"""Relative SASA, computed one way for the whole pipeline.

Example:
    from sasa import load_heavy_model, relative_sasa
    rsa = relative_sasa(load_heavy_model("relaxed.pdb"), "A")
"""
from Bio.PDB import PDBParser
from Bio.PDB.SASA import ShrakeRupley

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

# Tien et al. 2013, theoretical maximum accessible surface area per residue (A^2).
MAX_ASA = {
    "A": 129, "R": 274, "N": 195, "D": 193, "C": 167, "Q": 225, "E": 223,
    "G": 104, "H": 224, "I": 197, "L": 201, "K": 236, "M": 224, "F": 240,
    "P": 159, "S": 155, "T": 172, "W": 285, "Y": 263, "V": 174,
}


def load_heavy_model(pdb_path):
    """First model of the structure, with every hydrogen removed."""
    model = PDBParser(QUIET=True).get_structure("s", pdb_path)[0]
    for chain in model:
        for res in chain:
            for atom in [a for a in res if a.element == "H"]:
                res.detach_child(atom.get_id())
    return model


def relative_sasa(model, chain):
    """Return {PDB resnum: relative SASA} for the canonical residues of `chain`."""
    ShrakeRupley().compute(model, level="R")
    out = {}
    for res in model[chain]:
        aa = THREE_TO_ONE.get(res.get_resname())
        if res.id[0] == " " and aa:
            out[res.id[1]] = res.sasa / MAX_ASA[aa]
    return out
