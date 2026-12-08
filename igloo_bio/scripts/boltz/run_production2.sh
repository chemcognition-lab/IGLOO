#!/bin/bash
#SBATCH --job-name=boltz_prod2
#SBATCH --array=0-5
#SBATCH --account=aip-bensl
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --exclude=kn001,kn092
#SBATCH --output=logs/%x.%A_%a.out
# Batch 2: the 171 jobs for the positions requested 2026-10-09, one task per chunk.
#
# Example:
#     sbatch scripts/boltz/run_production2.sh
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
[[ -f "$HERE/../configs/boltz/env.sh" ]] || HERE="${SLURM_SUBMIT_DIR:-.}/scripts/boltz"
source "$HERE/../configs/boltz/env.sh"
source "$BOLTZ_HOME/predict.flags"

PROD=$D_RESULTS/production2
WIDTH=1
# See run_production.sh: a variable so the seed is echoed and recorded rather than
# living only as a literal here. Default is the value batch 2 actually ran under.
BOLTZ_SEED=${BOLTZ_SEED:-0}
CHUNK=$(printf "chunk_%0${WIDTH}d" "${SLURM_ARRAY_TASK_ID:-0}")
IN=$PROD/chunks/$CHUNK
OUT=$PROD/$CHUNK
mkdir -p "$OUT"

echo "=== Boltz-2 production batch 2: $CHUNK ==="
echo "date   : $(date -Is)"
echo "host   : $(hostname)   job ${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-}"
echo "gpu    : $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "inputs : $IN  ($(ls "$IN"/*.yaml | wc -l) YAMLs)"
echo "flags  : ${BOLTZ_FLAGS[*]}"
echo "seed   : $BOLTZ_SEED  (per boltz process, i.e. per chunk)"
echo "cache  : $BOLTZ_CACHE"
python -c "import torch,importlib.metadata as md;print(f'boltz  : {md.version(\"boltz\")}  torch {torch.__version__}')"
(cd "$BOLTZ_CACHE" && sha256sum -c --quiet SHA256SUMS) && echo "weights: sha256 OK"
python -c "import torch,sys;sys.exit(not torch.cuda.is_available())" \
  || { echo "ERROR: no usable GPU on $(hostname)"; exit 1; }
echo

t0=$SECONDS
printf '%s\n# boltz predict --seed, one process per chunk; flags: %s\n' \
  "$BOLTZ_SEED" "${BOLTZ_FLAGS[*]}" > "$OUT/seed.txt"
boltz predict "$IN" --out_dir "$OUT" --cache "$BOLTZ_CACHE" \
  "${BOLTZ_FLAGS[@]}" --num_workers "${SLURM_CPUS_PER_TASK:-8}" --seed "$BOLTZ_SEED"
ELAPSED=$((SECONDS - t0))

N=$(ls "$IN"/*.yaml | wc -l)
DONE=$(find "$OUT" -name "affinity_*.json" | wc -l)
echo
echo "$CHUNK wall: ${ELAPSED}s for $N jobs (~$((ELAPSED / N))s each)"
echo "$CHUNK affinity JSONs: $DONE / $N"
echo "$CHUNK disk: $(du -sh "$OUT" | cut -f1)"
[[ $DONE -eq $N ]] || echo "$CHUNK INCOMPLETE -- $((N - DONE)) job(s) produced no affinity JSON"
