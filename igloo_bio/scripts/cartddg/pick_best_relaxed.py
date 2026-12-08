"""Pick the lowest-scoring relaxed model as the single input for the whole scan.

Example:
    python pick_best_relaxed.py
    python pick_best_relaxed.py --warn-spread 10.0 --require 20
"""
import argparse
import glob
import os
import shutil
import sys

LIGAND_DIST = 3.2     # A; what counts as a ligand in the input
DRIFT_WARN = 3.0      # A; a ligand farther than this in the model has let go


def metal_report(clean_pdb, model_pdb, chain):
    """Return [(ion, ligand, input distance, model distance)] per ion-ligand pair."""
    from Bio.PDB import PDBParser
    parser = PDBParser(QUIET=True)
    before = parser.get_structure("in", clean_pdb)[0]
    after = parser.get_structure("out", model_pdb)[0]

    def ions(model):
        return {(ch.id, r.id[1]): r for ch in model for r in ch if r.id[0] != " "}

    def closest(ion, res):
        atom = ion.child_list[0]
        return min(atom - a for a in res)

    rows = []
    ions_after = ions(after)
    for key, ion in ions(before).items():
        if key not in ions_after:
            rows.append((f"{ion.get_resname()} {key[0]}{key[1]}", "ION MISSING", None, None))
            continue
        for res in before[chain]:
            if res.id[0] != " ":
                continue
            d_in = closest(ion, res)
            if d_in < LIGAND_DIST:
                d_out = closest(ions_after[key], after[chain][res.id[1]])
                rows.append((f"{ion.get_resname()} {key[0]}{key[1]}",
                             f"{res.get_resname()}{res.id[1]}", d_in, d_out))
    return rows


def read_scores(models_dir):
    """Return {model description: total_score} from every score_*.sc in the directory."""
    scores = {}
    for sc in sorted(glob.glob(os.path.join(models_dir, "score*.sc"))):
        header = None
        for line in open(sc):
            if not line.startswith("SCORE:"):
                continue
            fields = line.split()
            if fields[1] == "total_score":        # header row repeats per file
                header = fields
                continue
            if header is None:
                continue
            row = dict(zip(header, fields))
            try:
                scores[row["description"]] = float(row["total_score"])
            except (KeyError, ValueError):
                continue
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warn-spread", type=float, default=10.0,
                    help="REU spread above which to warn (default 10)")
    ap.add_argument("--require", type=int, default=int(os.environ.get("RELAX_NSTRUCT", 20)),
                    help="fail if fewer than this many models are found")
    args = ap.parse_args()

    prep = os.environ["D_PREP"]
    models_dir = os.path.join(prep, "models")
    out_pdb = os.environ["RELAXED_PDB"]

    scores = read_scores(models_dir)
    if not scores:
        sys.exit(f"FATAL: no relax scores in {models_dir}. Did 01_relax.sh run?")
    if len(scores) < args.require:
        sys.exit(f"FATAL: found {len(scores)} relaxed models, expected {args.require}. "
                 "Resubmit the missing array tasks before continuing.")

    ranked = sorted(scores.items(), key=lambda kv: kv[1])
    for desc, score in ranked:
        print(f"  {desc:50s} {score:12.3f}")

    best_desc, best_score = ranked[0]
    worst_score = ranked[-1][1]
    spread = worst_score - best_score
    median = ranked[len(ranked) // 2][1]

    print(f"\n{len(scores)} models")
    print(f"  best   {best_score:12.3f} REU  ({best_desc})")
    print(f"  median {median:12.3f} REU")
    print(f"  worst  {worst_score:12.3f} REU")
    print(f"  spread {spread:12.3f} REU")

    src = os.path.join(models_dir, best_desc + ".pdb")
    if not os.path.exists(src):
        sys.exit(f"FATAL: score file names model '{best_desc}' but {src} does not exist")
    shutil.copy(src, out_pdb)
    print(f"\nwrote {out_pdb}")

    with open(os.path.join(prep, "relax_scores.txt"), "w") as fh:
        for desc, score in ranked:
            fh.write(f"{desc}\t{score:.3f}\n")
        fh.write(f"\nn={len(scores)} best={best_score:.3f} median={median:.3f} "
                 f"worst={worst_score:.3f} spread={spread:.3f}\n")
        fh.write(f"selected={best_desc}\n")

    if spread > args.warn_spread:
        print(f"\n! WARNING: spread {spread:.1f} REU exceeds {args.warn_spread} REU.")
        print("  That is comparable to the ddG signal itself, so the choice of starting")
        print("  model is doing real work. Consider more relax models, or averaging ddGs")
        print("  over several starting structures, before trusting absolute values.")

    clean_pdb = os.environ.get("CLEAN_PDB")
    if os.environ.get("KEEP_METAL") == "true" and clean_pdb and os.path.exists(clean_pdb):
        rows = metal_report(clean_pdb, out_pdb, os.environ.get("CHAIN", "A"))
        print("\nmetal coordination, input -> selected model (closest atom):")
        drifted = []
        for ion, lig, d_in, d_out in rows:
            if d_out is None:
                print(f"  {ion}: {lig}")
                drifted.append(lig)
                continue
            flag = "" if d_out <= DRIFT_WARN else "   <-- let go"
            print(f"  {ion} - {lig:7s} {d_in:5.2f} -> {d_out:5.2f} A{flag}")
            if d_out > DRIFT_WARN:
                drifted.append(lig)
        if not rows:
            print("  no ion found in the cleaned input")
        if drifted and len(drifted) * 2 >= len(rows):
            print(f"\n! WARNING: {', '.join(drifted)} no longer within {DRIFT_WARN} A of the ion.")
            print("  The free Ca2+ has left its site during relax, so metal-site ddGs from")
            print("  this model will not reflect a bound ion. Inspect the model before going on.")
        elif drifted:
            print(f"\n! NOTE: {', '.join(drifted)} loosened past {DRIFT_WARN} A; the other ligands hold.")
            print("  Mutations at those positions will under-count their metal contact.")
            print("  On this target the free ion shifts toward D146 in every relaxed model,")
            print("  so this is the energy function, not a bad pick. See README \"The calcium\".")


if __name__ == "__main__":
    main()
