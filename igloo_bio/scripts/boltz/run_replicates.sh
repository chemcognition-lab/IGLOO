#!/bin/bash
#SBATCH --job-name=boltz_rep
#SBATCH --array=1-20
#SBATCH --account=aip-bensl
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
# kn001,kn092 are persistently bad. kn036 added 2026-11-30: it advertised an L40S
# but CUDA was unusable on it and it killed 2 seeds mid-array. That is a transient
# hardware fault, not a property of the node -- drop it once the node is fixed.
# Excluding nodes changes no result: the seed is per process, not per host.
#SBATCH --exclude=kn001,kn092,kn036
#SBATCH --output=logs/%x.%A_%a.out
# Independent seed replicates of one fixed job set; one array task = one seed.
#
# Example:
#     sbatch scripts/boltz/run_replicates.sh
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
[[ -f "$HERE/../configs/boltz/env.sh" ]] || HERE="${SLURM_SUBMIT_DIR:-.}/scripts/boltz"
source "$HERE/../configs/boltz/env.sh"
source "$BOLTZ_HOME/predict.flags"

REP=$D_RESULTS/replicates
IN=$REP/inputs
BOLTZ_SEED=$((100 + ${SLURM_ARRAY_TASK_ID:-1}))
OUT=$REP/seed$(printf '%03d' "$BOLTZ_SEED")
mkdir -p "$OUT"

echo "=== Boltz-2 replicate: seed $BOLTZ_SEED ==="
echo "date   : $(date -Is)"
echo "host   : $(hostname)   job ${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-}"
echo "gpu    : $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "inputs : $IN  ($(ls "$IN"/*.yaml | wc -l) YAMLs)"
echo "flags  : ${BOLTZ_FLAGS[*]}"
echo "seed   : $BOLTZ_SEED  (per boltz process, i.e. this whole task)"
echo "cache  : $BOLTZ_CACHE"
python -c "import torch,importlib.metadata as md;print(f'boltz  : {md.version(\"boltz\")}  torch {torch.__version__}')"
(cd "$BOLTZ_CACHE" && sha256sum -c --quiet SHA256SUMS) && echo "weights: sha256 OK"
python -c "import torch,sys;sys.exit(not torch.cuda.is_available())" \
  || { echo "ERROR: no usable GPU on $(hostname)"; exit 1; }
echo

printf '%s\n# boltz predict --seed for this replicate; flags: %s\n' \
  "$BOLTZ_SEED" "${BOLTZ_FLAGS[*]}" > "$OUT/seed.txt"

t0=$SECONDS
boltz predict "$IN" --out_dir "$OUT" --cache "$BOLTZ_CACHE" \
  "${BOLTZ_FLAGS[@]}" --num_workers "${SLURM_CPUS_PER_TASK:-8}" --seed "$BOLTZ_SEED"
ELAPSED=$((SECONDS - t0))

N=$(ls "$IN"/*.yaml | wc -l)
DONE=$(find "$OUT" -name "affinity_*.json" | wc -l)
echo
echo "seed $BOLTZ_SEED wall: ${ELAPSED}s for $N jobs (~$((ELAPSED / N))s each)"
echo "seed $BOLTZ_SEED affinity JSONs: $DONE / $N"
echo "seed $BOLTZ_SEED disk: $(du -sh "$OUT" | cut -f1)"
[[ $DONE -eq $N ]] || echo "seed $BOLTZ_SEED INCOMPLETE -- $((N - DONE)) job(s) produced no affinity JSON"
