#!/bin/bash
# Run one unit with cartesian_ddg: the remaining mutations at one position, one call.
# Body in { } so bash reads the file before running it (NFS edits mid-run -> ESTALE).
#
# Example:
#     bash _ddg_run.sh <unit_id> [manifest]
{
set -uo pipefail   # not -e: a Rosetta failure must be recorded, not abort the chunk

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../configs/cartddg/env.sh"
load_rosetta || exit 1

UNIT=${1:?usage: _ddg_run.sh <unit_id> [manifest]}
MAN=${2:-$MANIFEST}

[[ -f "$MAN" ]] || { echo "FATAL: no manifest $MAN" >&2; exit 1; }
[[ -f "$RELAXED_PDB" ]] || { echo "FATAL: no relaxed structure $RELAXED_PDB" >&2; exit 1; }

# Harvests earlier attempts at this position, then writes unit.mut for what is left.
PREP=$("$PY" "$D_SCRIPTS/ddg_runs.py" prepare --unit "$UNIT" --manifest "$MAN") \
  || { echo "FATAL: could not prepare unit $UNIT" >&2; exit 1; }
read -r ATTEMPT N NPRO SEED <<< "$PREP"
if [[ "$N" -eq 0 ]]; then
  echo "$UNIT already complete, skipping"
  exit 0
fi

# No metal flag: a retained Ca2+ (KEEP_METAL=true) is read as a free ion, which
# needs nothing extra. See README "The calcium".
PRO_FLAG=()
[[ "$DDG_OPTIMIZE_PROLINE" == true ]] && PRO_FLAG=(-ddg:optimize_proline)

# -run:jran is ignored unless -run:constant_seed is also given; without both,
# Rosetta seeds from /dev/urandom and the call cannot be replayed (it prints the
# seed it drew, which is how the pre-2026-10-11 runs were recovered). The seed is
# ddg_runs.seed_for(unit), recorded in the attempt's seed.txt and the runlog.
#
# This makes a CALL replayable, not a mutation: the RNG stream is consumed
# sequentially (WT rounds, then each mutant in mutfile order), so replaying a
# mutant's numbers needs the same seed AND the same mutfile. A retry that harvests
# finished mutants runs a shorter mutfile, so its mutants land at different stream
# positions than they would have in the first attempt.
#
# Deliberately passed here and NOT in ddg.flags: run_settings.py hashes ddg.flags
# into the settings fingerprint, so a flag added there would mark every stored
# result stale and force the whole scan to be recomputed. The seed is provenance,
# not a setting -- see seed_for's docstring.
SEED_FLAG=(-run:constant_seed -run:jran "$SEED")

START=$(date +%s)
(
  cd "$ATTEMPT" || exit 1
  "$BIN_DDG" @"$DDG_FLAGS" \
      -s "$RELAXED_PDB" \
      -ddg:mut_file unit.mut \
      -score:weights "$SCORE_WEIGHTS" \
      -score:fa_max_dis "$FA_MAX_DIS" \
      -ddg:iterations "$DDG_ITERATIONS" \
      -ddg:score_cutoff "$DDG_SCORE_CUTOFF" \
      -ddg:n_converged "$DDG_N_CONVERGED" \
      -ddg:bbnbrs "$DDG_BBNBRS" \
      -ddg:frag_nbrs "$DDG_FRAG_NBRS" \
      "${PRO_FLAG[@]}" \
      "${SEED_FLAG[@]}" \
      > rosetta.log 2>&1
)
RC=$?
ELAPSED=$(( $(date +%s) - START ))
# Its presence tells a later harvest that the call returned rather than being killed.
echo "$RC" > "$ATTEMPT/exit_code"

NDONE=$("$PY" "$D_SCRIPTS/ddg_runs.py" split --attempt "$ATTEMPT") || NDONE=0
if [[ $RC -eq 0 && $NDONE -eq $N ]]; then
  STATUS=ok
elif [[ $NDONE -gt 0 ]]; then
  STATUS=partial
else
  STATUS=failed
fi

# One row per call. Concurrent appends of a short line are atomic enough on this
# filesystem. estimate_runtime.py times only rows with status ok.
[[ -f "$RUNLOG" ]] || echo "unit,attempt,n_mutations,n_proline,iterations,n_complete,status,exit_code,seconds,host,finished,seed" > "$RUNLOG"
echo "$UNIT,${ATTEMPT#"$D_RUN/"},$N,$NPRO,$DDG_ITERATIONS,$NDONE,$STATUS,$RC,$ELAPSED,$(hostname -s),$(date -Is),$SEED" >> "$RUNLOG"

echo "$UNIT $STATUS $NDONE/$N mutants rc=$RC ${ELAPSED}s"
[[ $STATUS == ok ]]
exit
}
