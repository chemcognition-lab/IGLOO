"""Stamp the exact build, weights, MSA, ligands and settings into one JSON.

Example:
    python write_run_config.py <out.json>
"""
import csv
import hashlib
import importlib.metadata as md
import json
import os
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ver(name: str) -> str | None:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def depth(p: Path) -> int:
    return sum(1 for line in p.read_text().splitlines() if line.startswith(">"))


def msa_section(wt: Path, mutants_dir: Path) -> dict:
    """Describe the WT and per-mutation alignments, writing a manifest CSV for the set."""
    out = {
        "source": "https://api.colabfold.com via boltz run_mmseqs2 (batched)",
        "use_env": True,
        "use_pairing": False,
        "policy": ("one alignment per DISTINCT sequence; a shared alignment is "
                   "silently replaced by a dummy for any sequence it does not match"),
        "wt": {"path": str(wt), "sha256": sha256(wt), "depth": depth(wt)}
        if wt.exists() else None,
    }
    a3ms = sorted(mutants_dir.glob("*.a3m")) if mutants_dir.is_dir() else []
    if not a3ms:
        out["mutants"] = None
        out["mutants_note"] = f"no per-mutation alignments found in {mutants_dir}"
        return out

    manifest = mutants_dir.parent / "msa_manifest.csv"
    rows, depths = [], []
    for p in a3ms:
        d = depth(p)
        depths.append(d)
        rows.append({"mutation": p.stem, "sha256": sha256(p),
                     "depth": d, "bytes": p.stat().st_size})
    with manifest.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["mutation", "sha256", "depth", "bytes"])
        w.writeheader()
        w.writerows(rows)

    depths.sort()
    out["mutants"] = {
        "dir": str(mutants_dir),
        "n_alignments": len(a3ms),
        "manifest": str(manifest),
        "manifest_sha256": sha256(manifest),
        "depth_min": depths[0],
        "depth_median": depths[len(depths) // 2],
        "depth_max": depths[-1],
        "bytes_total": sum(r["bytes"] for r in rows),
    }
    return out


def main() -> None:
    out = Path(sys.argv[1])
    cache = ROOT / "tools/boltz/cache"
    msa = ROOT / "results/boltz/msa/wt_tem1.a3m"
    ligands = ROOT / "inputs/ligands/boltz2_ligands.csv"

    with ligands.open() as fh:
        lig_rows = {r["ligand"]: r for r in csv.DictReader(fh)}

    record = Path(md.distribution("boltz")._path) / "RECORD"
    flags = (ROOT / "scripts/configs/boltz/predict.flags").read_text()
    flag_list = [t for line in flags.splitlines()
                 if line.strip().startswith("--")
                 for t in line.split("#")[0].split()]

    cfg = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "generated_on": socket.gethostname(),
        "software": {
            "boltz_version": ver("boltz"),
            "boltz_commit": None,
            "boltz_commit_note": (
                "No commit available: installed from an Alliance-rebuilt wheel "
                "(Generator: wheelfile), not a git checkout. The build is pinned by "
                "boltz_record_sha256 instead, which covers the installed bytes."
            ),
            "boltz_record_sha256": sha256(record),
            "torch": ver("torch"),
            "cuequivariance_torch": ver("cuequivariance_torch"),
            "cuequivariance_ops_torch_cu13": ver("cuequivariance_ops_torch_cu13"),
            "triton": ver("triton"),
            "pytorch_lightning": ver("pytorch_lightning"),
            "rdkit_source": "module rdkit/2024.09.6 (not in the venv)",
            "python": sys.version.split()[0],
            "modules": ["StdEnv/2023", "python/3.12.4", "rdkit/2024.09.6"],
            "venv": str(ROOT / "tools/envs/boltz"),
        },
        "model_cache": {
            "BOLTZ_CACHE": str(cache),
            "verified_against": "Hugging Face LFS sha256 (cache/SHA256SUMS)",
            "files": {
                n: {"sha256": sha256(cache / n), "bytes": (cache / n).stat().st_size}
                for n in ("boltz2_conf.ckpt", "boltz2_aff.ckpt", "mols.tar")
            },
            "mols_extracted_files": len(list((cache / "mols").iterdir())),
        },
        "msa": msa_section(msa, ROOT / "results/boltz/msa/mutants"),
        "ligands": {
            "csv": str(ligands),
            "csv_sha256": sha256(ligands),
            "entries": {
                name: {
                    "smiles": r["smiles"],
                    "inchikey": r["parent_inchikey"],
                    "boltz_atoms": int(r["heavy_atoms"]),
                    "n_jobs": int(r["n_jobs"]),
                }
                for name, r in lig_rows.items()
            },
            "note": (
                "cefotaxime was corrected from the E (anti) oxime to the Z (syn) "
                "isomer on 2026-10-07; the original is kept at "
                "inputs/ligands/boltz2_ligands.csv.orig-E-isomer"
            ),
        },
        "inputs": {
            n: sha256(ROOT / n)
            for n in ("inputs/reference/boltz2_tem1.fasta", "inputs/manifests/boltz2_job_manifest.csv",
                      "inputs/manifests/boltz2_calibration_panel.csv")
        },
        "settings": {
            "flags": flag_list,
            "source": "scripts/configs/boltz/predict.flags",
            "not_passed": ["--subsample_msa", "--num_subsampled_msa",
                           "--affinity_mw_correction", "--use_potentials",
                           "--override", "--max_parallel_samples"],
            "seed": {
                "value": int(os.environ.get("BOLTZ_SEED", 0)),
                "flag": "--seed",
                "source": ("per-invocation, so absent from predict.flags; "
                           "BOLTZ_SEED in the run scripts, default 0, echoed into "
                           "the retained stdout and written to <chunk>/seed.txt"),
                "granularity": (
                    "ONE SEED PER BOLTZ PROCESS (seed_everything, main.py:1101), and "
                    "one array task runs one `boltz predict` over a whole chunk. So a "
                    "chunk is reproducible as a unit; the individual jobs in it share "
                    "that RNG stream and their draws depend on dataloader order. A "
                    "per-job seed would need one invocation per job."
                ),
                "replicates": (
                    "the 874 and batch 2 are a SINGLE draw at seed 0. The only "
                    "seed-to-seed measurement in this study is the pilot's WT at "
                    "seeds 0-4 (results/boltz/pilot/wt_noise_floor.csv), 3 sequences."
                ),
                "unseeded_default_warning": (
                    "`boltz predict` without --seed does not seed at all "
                    "(--seed default None); run_boltz.sh supplies one so that "
                    "cannot happen silently."
                ),
            },
        },
        "sign_convention": {
            "affinity_pred_value": "log10(IC50 in uM); LOWER = STRONGER binding",
            "pIC50": "6 - affinity_pred_value",
            "dG_kcal_per_mol": "(6 - affinity_pred_value) * 1.364",
            "affinity_probability_binary": (
                "separate classification head, different training data and "
                "supervision; report separately, never combine with the regression"
            ),
        },
    }
    try:
        cfg["software"]["gpu"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10
        ).stdout.strip().splitlines()[:1] or None
    except Exception:  # noqa: BLE001
        cfg["software"]["gpu"] = None

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"wrote {out}")
    print(f"  boltz {cfg['software']['boltz_version']}  "
          f"RECORD sha256 {cfg['software']['boltz_record_sha256'][:16]}...")
    m = cfg["msa"]
    mut = m.get("mutants")
    print(f"  MSA: WT depth {m['wt']['depth'] if m.get('wt') else '-'}"
          + (f", {mut['n_alignments']} per-mutation alignments "
             f"(depth {mut['depth_min']}-{mut['depth_max']})" if mut else ", no mutant alignments"))
    print(f"  flags {' '.join(flag_list)}")


if __name__ == "__main__":
    main()
