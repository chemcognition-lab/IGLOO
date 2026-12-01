"""Build the MSA-confound diagnostic: 4 sequences x 3 MSA conditions, one ligand.

Example:
    python make_diagnostic.py <ligands.csv> <out_root>
"""
import csv
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "results/boltz/pilot"
DIAG_MSA = ROOT / "results/boltz/diagnostic/msa"
WT_MSA = ROOT / "results/boltz/msa/wt_tem1.a3m"
LIGAND = "cefotaxime"

# name -> the already-verified pilot YAML to lift the sequence from (None = WT)
SEQ_SOURCE = {
    "WT": None,
    "M182T": PILOT / "inputs_panel/M182T_cefotaxime.yaml",
    "G238S": PILOT / "inputs_panel/G238S_cefotaxime.yaml",
    "N276R": PILOT / "inputs_panel/N276R_ampicillin.yaml",
}


def seq_of(path: Path | None) -> str:
    src = path or (PILOT / "inputs_wt/WT_cefotaxime.yaml")
    return yaml.safe_load(src.read_text())["sequences"][0]["protein"]["sequence"]


def main() -> None:
    ligands_csv, out_root = Path(sys.argv[1]), Path(sys.argv[2])
    with ligands_csv.open() as fh:
        smiles = {r["ligand"]: r["smiles"] for r in csv.DictReader(fh)}[LIGAND]

    seqs = {name: seq_of(src) for name, src in SEQ_SOURCE.items()}
    wt = seqs["WT"]

    conditions = {
        "wt_msa": lambda name: str(WT_MSA),
        "empty_msa": lambda name: "empty",
        "own_msa": lambda name: (str(WT_MSA) if name == "WT"
                                 else str(DIAG_MSA / name / f"{name}.a3m")),
    }

    fails, n = [], 0
    for cond, msa_for in conditions.items():
        out = out_root / f"inputs_{cond}"
        out.mkdir(parents=True, exist_ok=True)
        for name, seq in seqs.items():
            msa = msa_for(name)
            if msa != "empty" and not Path(msa).exists():
                fails.append(f"{cond}/{name}: MSA missing: {msa}")
                continue
            doc = {
                "version": 1,
                "sequences": [
                    {"protein": {"id": "A", "sequence": seq, "msa": msa}},
                    {"ligand": {"id": "B", "smiles": smiles}},
                ],
                "properties": [{"affinity": {"binder": "B"}}],
            }
            path = out / f"{name}_{LIGAND}.yaml"
            with path.open("w") as fh:
                yaml.safe_dump(doc, fh, sort_keys=False, default_flow_style=False,
                               width=10**6)
            n += 1

            # read back: sequence, SMILES and MSA must survive YAML round-trip
            back = yaml.safe_load(path.read_text())
            p, lg = back["sequences"][0]["protein"], back["sequences"][1]["ligand"]
            diffs = [i for i, (a, b) in enumerate(zip(wt, p["sequence"]), 1) if a != b]
            expect = 0 if name == "WT" else 1
            if len(diffs) != expect:
                fails.append(f"{path.name} ({cond}): {len(diffs)} diffs from WT, "
                             f"expected {expect} ({diffs})")
            if lg["smiles"] != smiles:
                fails.append(f"{path.name} ({cond}): SMILES mangled by YAML")
            if p["msa"] != msa:
                fails.append(f"{path.name} ({cond}): msa is {p['msa']!r}, expected {msa!r}")

    print(f"wrote {n} YAMLs under {out_root}")
    for cond in conditions:
        files = sorted(p.name for p in (out_root / f"inputs_{cond}").glob("*.yaml"))
        print(f"  {cond:10s} {len(files)} jobs: {', '.join(f.split('_')[0] for f in files)}")
    print(f"  ligand: {LIGAND}")
    if fails:
        print(f"\nVERIFICATION FAILED -- {len(fails)}:")
        for f in fails:
            print(f"  - {f}")
        sys.exit(1)
    print("  every YAML read back and verified")


if __name__ == "__main__":
    main()
