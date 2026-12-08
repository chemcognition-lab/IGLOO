#!/bin/bash
#SBATCH --job-name=boltz_diag
#SBATCH --array=0-2
#SBATCH --account=aip-bensl
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --exclude=kn001,kn092
#SBATCH --output=logs/%x.%A_%a.out
# MSA-confound diagnostic: one array task per MSA condition, cefotaxime only.
#
# Example:
#     sbatch scripts/boltz/run_diagnostic.sh
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
[[ -f "$HERE/../configs/boltz/env.sh" ]] || HERE="${SLURM_SUBMIT_DIR:-.}/scripts/boltz"
source "$HERE/../configs/boltz/env.sh"
source "$BOLTZ_HOME/predict.flags"

CONDS=(wt_msa empty_msa own_msa)
COND=${CONDS[${SLURM_ARRAY_TASK_ID:-0}]}
DIAG=$D_RESULTS/diagnostic
IN=$DIAG/inputs_$COND
OUT=$DIAG/$COND
mkdir -p "$OUT"

echo "=== Boltz-2 MSA diagnostic: $COND ==="
echo "date   : $(date -Is)"
echo "host   : $(hostname)   job ${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-}"
echo "inputs : $IN ($(ls "$IN"/*.yaml | wc -l) jobs)"
echo "flags  : ${BOLTZ_FLAGS[*]}"
grep -h "    msa:" "$IN"/*.yaml | sort -u | sed 's/^/  msa used: /'
echo

t0=$SECONDS
boltz predict "$IN" --out_dir "$OUT" --cache "$BOLTZ_CACHE" \
  "${BOLTZ_FLAGS[@]}" --num_workers "${SLURM_CPUS_PER_TASK:-8}" --seed 0
echo
echo "$COND wall: $((SECONDS - t0))s"
echo "$COND affinity JSONs: $(find "$OUT" -name 'affinity_*.json' | wc -l) / $(ls "$IN"/*.yaml | wc -l)"
