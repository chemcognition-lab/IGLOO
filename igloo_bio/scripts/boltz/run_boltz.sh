#!/bin/bash
#SBATCH --job-name=boltz
#SBATCH --account=aip-bensl
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --exclude=kn001,kn092
#SBATCH --output=logs/%x.%j.out
# Run boltz predict on a YAML/FASTA input (or a directory) and record provenance.
#
# Example:
#     sbatch scripts/boltz/run_boltz.sh <input.yaml|dir> <run_name> [boltz args...]
set -euo pipefail

INPUT=$(realpath "${1:?usage: run_boltz.sh <input.yaml|dir> <run_name> [boltz args...]}")
NAME=${2:?missing run_name}
shift 2

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# Under sbatch, BASH_SOURCE is the spooled copy; fall back to the submit dir.
[[ -f "$HERE/../configs/boltz/env.sh" ]] || HERE="${SLURM_SUBMIT_DIR:-.}/scripts/boltz"
source "$HERE/../configs/boltz/env.sh"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

OUT=$D_RESULTS/$NAME
LOG=$OUT/run_log.txt
mkdir -p "$OUT"

# `boltz predict` defaults to --seed None, which means NO seeding at all
# (main.py:1101 only calls seed_everything when a seed is given) -- the run is then
# unreproducible and nothing records that it was. So supply BOLTZ_SEED (default 0)
# unless the caller passed --seed explicitly, and record which of the two happened.
SEED_ARG=()
SEED_NOTE="--seed passed by the caller (see 'args' above)"
if [[ " $* " != *" --seed "* ]]; then
  SEED_ARG=(--seed "${BOLTZ_SEED:-0}")
  SEED_NOTE="--seed ${BOLTZ_SEED:-0} (default; boltz would otherwise not seed at all)"
fi

{
echo "=== boltz predict: $NAME ==="
echo "date      : $(date -Is)"
echo "host      : $(hostname)   slurm job: ${SLURM_JOB_ID:-interactive}"
echo "gpu       : $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "input     : $INPUT"
echo "args      : $*"
echo "seed      : $SEED_NOTE"
python -c "import torch,importlib.metadata as md;print(f\"boltz     : {md.version('boltz')}   torch {torch.__version__}\")"
echo "cache     : $BOLTZ_CACHE"
echo
} | tee "$LOG"

# kn092 once granted a GPU that nvidia-smi could not see (job 5996618); boltz then
# dies deep in Lightning with "No supported gpu backend found!". Say so up front.
python -c "import torch,sys;sys.exit(not torch.cuda.is_available())" \
  || { echo "ERROR: no usable GPU on $(hostname); resubmit with --exclude=$(hostname)" | tee -a "$LOG"; exit 1; }

# Snapshot the inputs: a later edit to the YAML must not orphan these results.
cp -r "$INPUT" "$OUT/"

boltz predict "$INPUT" --out_dir "$OUT" "$@" "${SEED_ARG[@]}" 2>&1 | tee -a "$LOG"
