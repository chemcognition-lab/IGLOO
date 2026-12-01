#!/bin/bash
# GNU-parallel fallback: run the whole scan on one machine, N units at a time.
# Body in { } so bash reads the file before running it (NFS edits mid-run -> ESTALE).
#
# Example:
#     bash scripts/cartddg/03_ddg_local.sh [njobs]
#     bash scripts/cartddg/03_ddg_local.sh 8 --only D146A,T137A
#     bash scripts/cartddg/03_ddg_local.sh 8 --manifest "$SMOKE_MANIFEST"
{
set -uo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../configs/cartddg/env.sh"

NJOBS=$(nproc)
if [[ "${1:-}" =~ ^[0-9]+$ ]]; then NJOBS=$1; shift; fi

ONLY=""
LIST_FROM="$MANIFEST"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --only)     ONLY=${2:?--only needs a comma-separated list}; shift 2 ;;
    --manifest) LIST_FROM=${2:?--manifest needs a path}; shift 2 ;;
    *)          echo "FATAL: unknown argument '$1'" >&2; exit 1 ;;
  esac
done

[[ -f "$LIST_FROM" ]] || { echo "FATAL: $LIST_FROM missing. Run make_mutfiles.py." >&2; exit 1; }
command -v parallel >/dev/null || { echo "FATAL: GNU parallel not on PATH." >&2; exit 1; }

RUN_MANIFEST="$LIST_FROM"
if [[ -n "$ONLY" ]]; then
  RUN_MANIFEST=$(mktemp --suffix=.csv)
  trap 'rm -f "$RUN_MANIFEST"' EXIT
  "$PY" - "$LIST_FROM" "$ONLY" > "$RUN_MANIFEST" <<'PY'
import csv, sys
path, only = sys.argv[1], sys.argv[2]
keep = {m.strip() for m in only.split(",") if m.strip()}
with open(path) as fh:
    rd = csv.DictReader(fh)
    w = csv.DictWriter(sys.stdout, fieldnames=rd.fieldnames, lineterminator="\n")
    w.writeheader()
    w.writerows(row for row in rd if row["mutation_id"] in keep)
PY
fi

"$PY" "$D_SCRIPTS/ddg_runs.py" summary --manifest "$RUN_MANIFEST"
UNIT_LIST=$("$PY" "$D_SCRIPTS/ddg_runs.py" units --manifest "$RUN_MANIFEST") \
  || { echo "FATAL: could not plan units" >&2; exit 1; }
[[ -n "$UNIT_LIST" ]] || { echo "nothing selected"; exit 0; }
echo "running across $NJOBS workers; attempts -> $RUNS_DIR, results -> $RESULTS_DIR"

# No --bar: it draws on /dev/tty, which a batch job lacks, and filled the smoke and
# timing logs with thousands of "/dev/tty: No such device" lines.
parallel -j "$NJOBS" --joblog "$D_RUN/parallel.joblog" \
         bash "$HERE/_ddg_run.sh" {} "$RUN_MANIFEST" <<< "$UNIT_LIST"

echo "done -- see $RUNLOG for per-call status and timing"
exit
}
