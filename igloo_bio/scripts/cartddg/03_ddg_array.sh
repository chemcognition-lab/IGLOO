#!/bin/bash
#SBATCH --job-name=dms_ddg
#SBATCH --time=11:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=logs/%x.%A_%a.out
# Run one unit of the scan per array task; see ddg_runs.py for how units are planned.
# Body in { } so bash reads the file before running it (NFS edits mid-run -> ESTALE).
#
# Example:
#     bash scripts/cartddg/03_ddg_array.sh --ntasks
#     sbatch --account=aip-bensl --array=1-425 scripts/cartddg/03_ddg_array.sh
#     sbatch --account=aip-bensl --array=1-100 scripts/cartddg/03_ddg_array.sh \
#         --class proline --offset 1000 --manifest manifest_ssm40.csv
{
set -uo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# Under sbatch this file runs from a copy in SLURM's spool directory, so fall back
# to the submission directory (README: always submit from the repository root).
[[ -f "$HERE/../configs/cartddg/env.sh" ]] || HERE="${SLURM_SUBMIT_DIR:-.}/scripts/cartddg"
source "$HERE/../configs/cartddg/env.sh" || exit 1

# The manifest is checked after the arguments are parsed, since --manifest may
# replace $MANIFEST.

MODE=run
OFFSET=0
CLASS=all
while [[ $# -gt 0 ]]; do
  case "$1" in
    --ntasks) MODE=ntasks; shift ;;
    --count)  MODE=count; shift ;;
    --offset) OFFSET=${2:?--offset needs a number}; shift 2 ;;
    --class)  CLASS=${2:?--class needs ordinary, proline or all}; shift 2 ;;
    # Plan from a manifest other than $MANIFEST, as 03_ddg_local.sh already
    # allows. Needed whenever the scan is a subset of the chain: make_mutfiles.py
    # refuses to write manifest.csv from a --positions run (so a subset can never
    # masquerade as a full scan), which would otherwise leave the array with no
    # way to address that manifest. Every task must be given the SAME --manifest,
    # or they will plan different unit lists for the same array indices.
    --manifest) MANIFEST=${2:?--manifest needs a path}; shift 2 ;;
    *)        echo "FATAL: unknown argument '$1'" >&2; exit 1 ;;
  esac
done
[[ -f "$MANIFEST" ]] || { echo "FATAL: manifest $MANIFEST missing. Run make_mutfiles.py." >&2; exit 1; }
[[ "$CLASS" =~ ^(all|ordinary|proline)$ ]] || { echo "FATAL: --class $CLASS" >&2; exit 1; }

# The same plan every task computes, from the manifest, MUTS_PER_RUN(_PRO) and --class.
UNIT_LIST=$("$PY" "$D_SCRIPTS/ddg_runs.py" units --manifest "$MANIFEST" --class "$CLASS") \
  || { echo "FATAL: could not plan units from $MANIFEST" >&2; exit 1; }
UNITS=()
[[ -n "$UNIT_LIST" ]] && mapfile -t UNITS <<< "$UNIT_LIST"
TOTAL=${#UNITS[@]}

if [[ $MODE == ntasks ]]; then echo "$TOTAL"; exit 0; fi
if [[ $MODE == count ]]; then
  "$PY" "$D_SCRIPTS/ddg_runs.py" summary --manifest "$MANIFEST" --class "$CLASS"; exit 0
fi

TASK=${SLURM_ARRAY_TASK_ID:-1}
IDX=$(( OFFSET + TASK - 1 ))
(( IDX < TOTAL )) || { echo "task $TASK (offset $OFFSET, class $CLASS) beyond the plan ($TOTAL units); nothing to do"; exit 0; }

UNIT=${UNITS[$IDX]}
echo "task $TASK (offset $OFFSET, class $CLASS): unit $UNIT, $((IDX + 1)) of $TOTAL"
bash "$HERE/_ddg_run.sh" "$UNIT" "$MANIFEST" || echo "unit $UNIT incomplete -- see $RUNLOG"
exit 0   # an incomplete unit is recorded in the runlog, not escalated to SLURM
}
