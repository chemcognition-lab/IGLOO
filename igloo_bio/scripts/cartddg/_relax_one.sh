#!/bin/bash
# Produce a single relaxed model; called by 01_relax.sh in SLURM and local mode.
# Body in { } so bash reads the file before running it (NFS edits mid-run -> ESTALE).
#
# Example:
#     bash _relax_one.sh <task_number>
{
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../configs/cartddg/env.sh"
load_rosetta

TASK=${1:?usage: _relax_one.sh <task_number>}
TAG=$(printf '%02d' "$TASK")
OUT="$D_PREP/models"
mkdir -p "$OUT"

# Idempotent: a finished model is left alone so a timed-out array can be resubmitted.
if [[ -s "$OUT/score_$TAG.sc" ]] && compgen -G "$OUT/*_${TAG}_0001.pdb" >/dev/null; then
  echo "model $TAG already present, skipping"
  exit 0
fi

# -run:jran is ignored unless -run:constant_seed is also given; without it Rosetta
# seeds from /dev/urandom and the model cannot be reproduced.
"$BIN_RS" @"$RELAX_FLAGS" \
    -s "$CLEAN_PDB" \
    -parser:protocol "$RELAX_XML" \
    -parser:script_vars weights="$SCORE_WEIGHTS" \
    -score:fa_max_dis "$FA_MAX_DIS" \
    -out:nstruct 1 \
    -out:suffix "_$TAG" \
    -out:path:all "$OUT" \
    -out:file:scorefile "score_$TAG.sc" \
    -run:constant_seed \
    -run:jran $((RELAX_SEED_BASE + TASK)) \
    > "$OUT/relax_$TAG.log" 2>&1

echo "model $TAG done"
exit
}
