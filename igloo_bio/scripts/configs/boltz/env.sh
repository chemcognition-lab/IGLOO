#!/bin/bash
# Boltz-2 environment. Every Boltz script sources this file.
#
# Example:
#     source scripts/configs/boltz/env.sh

# ---------------------------------------------------------------- paths
# Derived from this file's own location; no absolute path is hardcoded.
BOLTZ_HOME=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJ_ROOT=$(cd -- "$BOLTZ_HOME/../../.." && pwd)
export BOLTZ_HOME PROJ_ROOT

export D_SCRIPTS="$PROJ_ROOT/scripts/boltz"
export D_RESULTS="$PROJ_ROOT/results/boltz"
export D_LOGS="$PROJ_ROOT/logs"

# ---------------------------------------------------------------- software
# rdkit is NOT in the venv: the Alliance wheelhouse only carries a placeholder
# wheel, so it comes from the module. The module also drags in scipy-stack/2026a
# (pandas 3, numpy 2); Alliance's sitecustomize appends those AFTER the venv's
# site-packages, so the venv's pins (numpy 1.26.4, pandas 2.2.3, scipy 1.13.1)
# win. pandas was pinned into the venv explicitly for that reason -- boltz only
# asks for pandas>=2.2.2, which scipy-stack's 3.0.0 satisfied, so pip had skipped
# it. Verified 2026-10-07.
module load StdEnv/2023 python/3.12.4 rdkit/2024.09.6
source "$PROJ_ROOT/tools/envs/boltz/bin/activate"

# ---------------------------------------------------------------- weights
# boltz downloads into $BOLTZ_CACHE (default ~/.boltz) any file that is MISSING,
# and never checks the integrity of one that is present. The cache here was
# verified against Hugging Face's LFS sha256 (cache/SHA256SUMS); re-check with
#   (cd "$BOLTZ_CACHE" && sha256sum -c SHA256SUMS)
# Killarney compute nodes DO have internet (verified job 5996433), so a run that
# misses this variable does not fail: it silently re-downloads 6 GB into
# ~/.boltz (home quota). Always source this file rather than activating the venv.
export BOLTZ_CACHE="$PROJ_ROOT/tools/boltz/cache"
