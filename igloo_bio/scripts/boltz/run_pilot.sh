#!/bin/bash
#SBATCH --job-name=boltz_pilot
#SBATCH --account=aip-bensl
#SBATCH --array=0-5
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --exclude=kn001,kn092
#SBATCH --output=logs/%x.%A_%a.out
# Pilot: tasks 0-4 are WT x 3 ligands at seeds 0-4, task 5 the calibration panel.
#
# Example:
#     sbatch scripts/boltz/run_pilot.sh
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
[[ -f "$HERE/../configs/boltz/env.sh" ]] || HERE="${SLURM_SUBMIT_DIR:-.}/scripts/boltz"
source "$HERE/../configs/boltz/env.sh"

PILOT=$D_RESULTS/pilot
T=${SLURM_ARRAY_TASK_ID:-0}
if [[ $T -lt 5 ]]; then
  IN=$PILOT/inputs_wt;    OUT=$PILOT/wt_seed$T;  SEED=$T;  LABEL="WT x 3 ligands, seed $T"
else
  IN=$PILOT/inputs_panel; OUT=$PILOT/panel;      SEED=0;   LABEL="21 calibration mutants, seed 0"
fi
mkdir -p "$OUT"

echo "=== Boltz-2 pilot task $T: $LABEL ==="
echo "date   : $(date -Is)"
echo "host   : $(hostname)   job ${SLURM_ARRAY_JOB_ID:-}_${T}"
echo "gpu    : $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "inputs : $IN  ($(ls "$IN"/*.yaml | wc -l) YAMLs)"
echo "cache  : $BOLTZ_CACHE"
python -c "import torch,importlib.metadata as md;print(f'boltz  : {md.version(\"boltz\")}  torch {torch.__version__}')"
(cd "$BOLTZ_CACHE" && sha256sum -c --quiet SHA256SUMS) && echo "weights: sha256 OK"

# Peak GPU memory, sampled through the run; reported at the end.
PEAK=$OUT/gpu_peak_mib.txt
( m=0; while :; do
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 || echo 0)
    [[ ${u:-0} -gt $m ]] && { m=$u; echo "$m" > "$PEAK"; }
    sleep 5
  done ) & MONPID=$!
trap 'kill $MONPID 2>/dev/null || true' EXIT

t0=$SECONDS
boltz predict "$IN" \
  --out_dir "$OUT" \
  --cache "$BOLTZ_CACHE" \
  --recycling_steps 3 \
  --sampling_steps 200 \
  --diffusion_samples 5 \
  --sampling_steps_affinity 200 \
  --diffusion_samples_affinity 5 \
  --max_msa_seqs 8192 \
  --output_format mmcif \
  --num_workers "${SLURM_CPUS_PER_TASK:-8}" \
  --seed "$SEED"
ELAPSED=$((SECONDS - t0))

N=$(ls "$IN"/*.yaml | wc -l)
echo
echo "task $T wall: ${ELAPSED}s for $N jobs  (~$((ELAPSED / N))s per job)"
echo "task $T peak GPU: $(cat "$PEAK" 2>/dev/null || echo '?') MiB"
echo "task $T disk    : $(du -sh "$OUT" | cut -f1)"
