"""Score the Boltz-2 smoke test against the 181L crystal structure.

Example:
    python smoke_check.py <ref.cif> kernels=<dir> no_kernels=<dir>
"""
import json
import sys
from pathlib import Path

import gemmi
import numpy as np
from scipy.optimize import linear_sum_assignment

STEM = "t4l_l99a_bnz"
CA_PASS, LIG_PASS = 2.0, 2.0  # Angstrom


def load(path, ca_chain, lig_chain, lig_name=None):
    st = gemmi.read_structure(str(path))
    st.remove_hydrogens()
    m = st[0]
    ca = {r.seqid.num: (r.name, np.array(r["CA"][0].pos.tolist()))
          for r in m[ca_chain] if r.het_flag == "A" and r.find_atom("CA", "*")}
    lig = np.array([a.pos.tolist() for r in m[lig_chain]
                    if lig_name is None or r.name == lig_name for a in r])
    return ca, lig


def kabsch(P, Q):
    """Return (R, t) minimising |(P @ R.T + t) - Q|."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, qc - pc @ R.T


def rmsd(A, B):
    return float(np.sqrt(((A - B) ** 2).sum(1).mean()))


def compare(ca_a, lig_a, ca_b, lig_b):
    common = sorted(set(ca_a) & set(ca_b))
    bad = [n for n in common if ca_a[n][0] != ca_b[n][0]]
    assert not bad, f"residue name mismatch at {bad[:5]}"
    P = np.array([ca_a[n][1] for n in common])
    Q = np.array([ca_b[n][1] for n in common])
    R, t = kabsch(P, Q)
    assert len(lig_a) == len(lig_b), (len(lig_a), len(lig_b))
    L = lig_a @ R.T + t
    D = ((L[:, None] - lig_b[None]) ** 2).sum(-1)
    i, j = linear_sum_assignment(D)
    return (len(common), rmsd(P @ R.T + t, Q), rmsd(L[i], lig_b[j]),
            float(np.linalg.norm(L.mean(0) - lig_b.mean(0))))


def main():
    ref = sys.argv[1]
    runs = dict(a.split("=", 1) for a in sys.argv[2:])
    # 181L: protein chain A, benzene is its own subchain; select it by name.
    ref_ca, ref_lig = load(ref, "A", "A", "BNZ")
    assert len(ref_lig) == 6, f"expected one BNZ (6 C), got {len(ref_lig)} atoms"
    print(f"reference {ref}: {len(ref_ca)} CA, BNZ {len(ref_lig)} heavy atoms\n")

    preds, ok = {}, True
    for name, d in runs.items():
        p = Path(d) / "predictions" / STEM
        preds[name] = load(p / f"{STEM}_model_0.cif", "A", "B")
        n, ca, lig, cen = compare(*preds[name], ref_ca, ref_lig)
        conf = json.loads((p / f"confidence_{STEM}_model_0.json").read_text())
        aff = json.loads((p / f"affinity_{STEM}.json").read_text())
        passed = ca < CA_PASS and lig < LIG_PASS
        ok &= passed
        print(f"[{name}] vs 181L over {n} CA: CA RMSD {ca:.2f} A | "
              f"BNZ RMSD {lig:.2f} A, centroid {cen:.2f} A -> "
              f"{'PASS' if passed else 'FAIL'}")
        print(f"    confidence {conf['confidence_score']:.3f}  pTM {conf['ptm']:.3f}  "
              f"ipTM {conf['iptm']:.3f}  complex pLDDT {conf['complex_plddt']:.3f}  "
              f"ligand ipTM {conf['ligand_iptm']:.3f}")
        print(f"    affinity_pred_value {aff['affinity_pred_value']:.3f} "
              f"(log10 IC50/uM)  P(binder) {aff['affinity_probability_binary']:.3f}")

    if len(preds) == 2:
        (a, A), (b, B) = preds.items()
        n, ca, lig, cen = compare(*A, *B)
        print(f"\n[{a} vs {b}] CA RMSD {ca:.2f} A | BNZ RMSD {lig:.2f} A, "
              f"centroid {cen:.2f} A")

    print("\nSMOKE TEST", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
