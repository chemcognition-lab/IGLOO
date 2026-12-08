#!/bin/bash
#SBATCH --job-name=dms_relax
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=logs/%x.%A_%a.out
# cartddg2020 prep: unrestrained Cartesian FastRelax, one model per array task.
# Body in { } so bash reads the file before running it (NFS edits mid-run -> ESTALE).
#
# Example:
#     sbatch --account=aip-bensl --array=1-20 scripts/cartddg/01_relax.sh
#     bash scripts/cartddg/01_relax.sh --local 8
{
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# Under sbatch this file runs from a copy in SLURM's spool directory, so fall back
# to the submission directory (README: always submit from the repository root).
[[ -f "$HERE/../configs/cartddg/env.sh" ]] || HERE="${SLURM_SUBMIT_DIR:-.}/scripts/cartddg"
source "$HERE/../configs/cartddg/env.sh"

[[ -f "$CLEAN_PDB" ]] || { echo "FATAL: $CLEAN_PDB missing. Run 00_clean.sh first." >&2; exit 1; }
[[ -f "$RELAX_XML" ]] || { echo "FATAL: $RELAX_XML missing." >&2; exit 1; }

if [[ "${1:-}" == "--local" ]]; then
  NJOBS=${2:-$(nproc)}
  echo "local mode: $RELAX_NSTRUCT models across $NJOBS workers"
  seq 1 "$RELAX_NSTRUCT" | parallel -j "$NJOBS" --halt soon,fail=1 \
      bash "$HERE/_relax_one.sh" {}
else
  bash "$HERE/_relax_one.sh" "${SLURM_ARRAY_TASK_ID:-1}"
fi
exit
}
