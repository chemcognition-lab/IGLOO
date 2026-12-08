#!/bin/bash
# Clean the input structure for the scan; arguments come from env.sh.
#
# Example:
#     bash scripts/cartddg/00_clean.sh
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../configs/cartddg/env.sh"

KEEP_ARG=""
[[ "$KEEP_METAL" == true ]] && KEEP_ARG="CA"

"$PY" "$D_SCRIPTS/clean_pdb.py" \
    --in "$INPUT_PDB" \
    --out "$CLEAN_PDB" \
    --log "$D_INPUT/cleaning.log" \
    --chain "$CHAIN" \
    --expect "$EXPECTED_NRES" \
    --keep-het "$KEEP_ARG"
