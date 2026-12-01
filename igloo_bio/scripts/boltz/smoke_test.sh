#!/bin/bash
#SBATCH --job-name=boltz_smoke
#SBATCH --account=aip-bensl
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --exclude=kn001,kn092
#SBATCH --output=logs/%x.%j.out
# End-to-end install check: T4L L99A + benzene, with and without cuequivariance kernels.
#
# Example:
#     sbatch scripts/boltz/smoke_test.sh
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# Under sbatch, BASH_SOURCE is the spooled copy; fall back to the submit dir.
[[ -f "$HERE/../configs/boltz/env.sh" ]] || HERE="${SLURM_SUBMIT_DIR:-.}/scripts/boltz"
source "$HERE/../configs/boltz/env.sh"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

IN=$PROJ_ROOT/tools/boltz/smoke/t4l_l99a_bnz.yaml
OUT=$D_RESULTS/smoke
mkdir -p "$OUT"

echo "=== Boltz-2 smoke test ==="
echo "date      : $(date -Is)"
echo "host      : $(hostname)   slurm job: ${SLURM_JOB_ID:-interactive}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
python - <<'EOF'
import torch, boltz, importlib.metadata as md
print(f"torch     : {torch.__version__}  cuda {torch.version.cuda}  available {torch.cuda.is_available()}")
print(f"boltz     : {md.version('boltz')}   cuequivariance_torch {md.version('cuequivariance_torch')}")
EOF
echo "cache     : $BOLTZ_CACHE"
(cd "$BOLTZ_CACHE" && sha256sum -c --quiet SHA256SUMS) && echo "weights   : sha256 OK"
echo -n "internet  : "
curl -s -o /dev/null -m 10 -w "api.colabfold.com HTTP %{http_code}\n" https://api.colabfold.com/ \
  || echo "api.colabfold.com unreachable"
echo

for mode in kernels no_kernels; do
  extra=(); [[ $mode == no_kernels ]] && extra=(--no_kernels)
  echo "--- boltz predict ($mode) ---"
  t0=$SECONDS
  boltz predict "$IN" --out_dir "$OUT/$mode" --seed 0 --diffusion_samples 1 \
    --num_workers 2 --override "${extra[@]}"
  echo "wall: $((SECONDS - t0)) s"
  echo
done

echo "--- scoring vs 181L ---"
python "$D_SCRIPTS/smoke_check.py" "$PROJ_ROOT/inputs/structures/181L.cif" \
  kernels="$OUT/kernels/boltz_results_t4l_l99a_bnz" \
  no_kernels="$OUT/no_kernels/boltz_results_t4l_l99a_bnz"
