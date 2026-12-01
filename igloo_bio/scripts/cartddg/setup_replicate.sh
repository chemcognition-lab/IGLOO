#!/bin/bash
# Prepare an independent-replicate output tree for the ddG stage.
# Body in { } so bash reads the file before running it (NFS edits mid-run -> ESTALE).
#
# Example:
#     DDG_REPLICATE=2 bash scripts/cartddg/setup_replicate.sh <manifest>
#     DDG_REPLICATE=2 bash scripts/cartddg/setup_replicate.sh --own-relax <manifest>
#     DDG_REPLICATE=6 bash scripts/cartddg/setup_replicate.sh --own-relax \
#         --base results/cartddg/tem1_rep1 <manifest>   # base tree is not results/cartddg/$TARGET
{
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

OWN_RELAX=false
BASE_IN=""
ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --own-relax) OWN_RELAX=true; shift ;;
    --base) BASE_IN=${2:?--base needs a tree directory}; shift 2 ;;
    # An unknown flag used to fall through to ARGS and be read as the manifest path,
    # so a typo surfaced as "FATAL: no manifest .../--whatever".
    -*) echo "FATAL: unknown option '$1' (expected --own-relax, --base <tree>)" >&2; exit 1 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
set -- "${ARGS[@]}"

MAN_IN=${1:?usage: DDG_REPLICATE=<N> bash setup_replicate.sh [--own-relax] [--base <tree>] <manifest>}
MAN_IN=$(cd -- "$(dirname -- "$MAN_IN")" && pwd)/$(basename -- "$MAN_IN")
[[ -f "$MAN_IN" ]] || { echo "FATAL: no manifest $MAN_IN" >&2; exit 1; }

[[ -n "${DDG_REPLICATE:-}" ]] || { echo "FATAL: export DDG_REPLICATE=<N> first" >&2; exit 1; }
[[ "$DDG_REPLICATE" =~ ^[0-9]+$ ]] || { echo "FATAL: DDG_REPLICATE must be a number" >&2; exit 1; }

# The base tree. Without --base, it is what env.sh resolves with DDG_REPLICATE
# cleared. Note that reading it that way SOURCES env.sh, whose mkdir -p then creates
# that path empty -- which is why a failed run used to leave an empty
# results/cartddg/$TARGET behind, looking like a base tree. With --base the subshell
# is skipped, so nothing is created.
if [[ -n "$BASE_IN" ]]; then
  [[ -d "$BASE_IN" ]] || { echo "FATAL: --base $BASE_IN is not a directory" >&2; exit 1; }
  BASE_OUT=$(cd -- "$BASE_IN" && pwd)
else
  BASE_OUT=$(DDG_REPLICATE= bash -c "source '$HERE/../configs/cartddg/env.sh' >/dev/null 2>&1; echo \$D_OUT")
fi
source "$HERE/../configs/cartddg/env.sh"

[[ "$D_OUT" != "$BASE_OUT" ]] || { echo "FATAL: base tree and replicate tree are the same directory ($D_OUT)" >&2; exit 1; }

mkdir -p "$D_INPUT" "$D_PREP" "$D_MUT" "$D_RUN" "$D_ANALYSIS"

if [[ "$OWN_RELAX" == true ]]; then
  # Share only the cleaned input; this replicate relaxes it itself.
  BASE_CLEAN="$BASE_OUT/00_input/${TARGET}_clean.pdb"
  [[ -f "$BASE_CLEAN" ]] || { echo "FATAL: no base cleaned input $BASE_CLEAN" >&2; exit 1; }
  ln -sfn "$BASE_CLEAN" "$CLEAN_PDB"
  # A stale relaxed model from a previous shared-model setup must not survive: the
  # ddG step would score against it and the replicate would not be independent.
  rm -f "$RELAXED_PDB"
else
  BASE_RELAXED="$BASE_OUT/01_prep/${TARGET}_relaxed.pdb"
  [[ -f "$BASE_RELAXED" ]] || { echo "FATAL: no base relaxed model $BASE_RELAXED" >&2; exit 1; }
  ln -sfn "$BASE_RELAXED" "$RELAXED_PDB"
fi

ln -sfn "$BASE_OUT/02_mutfiles/mutfiles"       "$D_MUT/mutfiles"
ln -sfn "$BASE_OUT/02_mutfiles/numbering_map.csv" "$NUMBERING_MAP"
[[ -f "$BASE_OUT/02_mutfiles/ref_numbering_map.csv" ]] \
  && ln -sfn "$BASE_OUT/02_mutfiles/ref_numbering_map.csv" "$REF_MAP"

MAN_OUT="$D_MUT/$(basename "$MAN_IN")"
cp -f "$MAN_IN" "$MAN_OUT"

if [[ "$OWN_RELAX" == true ]]; then
  MODE_LINES="mode           : --own-relax, an INDEPENDENT run of the whole protocol
relax          : this tree runs its own $RELAX_NSTRUCT models, seeds $((RELAX_SEED_BASE + 1))-$((RELAX_SEED_BASE + RELAX_NSTRUCT)),
                 then pick_best_relaxed.py selects the lowest-scoring one
shared         : cleaned input only (deterministic), plus mutfiles and numbering map
fingerprint    : WILL DIFFER from the base scan and from other replicates, because
                 each has its own relaxed model. That is the point, not a problem."
else
  MODE_LINES="mode           : shared relaxed model (only ddG-stage sampling differs)
relaxed model  : symlink -> $BASE_OUT/01_prep/${TARGET}_relaxed.pdb
shared         : relaxed model, mutfiles, numbering map"
fi
if [[ -n "$DDG_SEED_TABLE" ]]; then
  SEED_LINES="ddg seed base  : $DDG_SEED_BASE   (UNUSED: per-call seeds come from the table below)
ddg seed table : $DDG_SEED_TABLE"
else
  SEED_LINES="ddg seed base  : $DDG_SEED_BASE   (per-call seed = base + crc32(unit), ddg_runs.seed_for)"
fi
cat > "$D_OUT/REPLICATE.txt" <<EOF
replicate      : $DDG_REPLICATE
seed index     : $SEED_INDEX   (env.sh; the seed bases are functions of this)
base tree      : $BASE_OUT${BASE_IN:+   (given with --base)}
$MODE_LINES
$SEED_LINES
relax seed base: $RELAX_SEED_BASE
manifest       : $MAN_OUT
created        : $(date -Is)
EOF

echo "replicate $DDG_REPLICATE ready  (own-relax: $OWN_RELAX)"
echo "  tree       : $D_OUT"
echo "  base tree  : $BASE_OUT${BASE_IN:+   (--base)}"
echo "  seed index : $SEED_INDEX"
if [[ -n "$DDG_SEED_TABLE" ]]; then
  echo "  ddg seeds  : table $DDG_SEED_TABLE"
else
  echo "  ddg seeds  : base $DDG_SEED_BASE"
fi
echo "  relax seeds: $((RELAX_SEED_BASE + 1))-$((RELAX_SEED_BASE + RELAX_NSTRUCT))"
echo "  manifest   : $MAN_OUT ($(($(wc -l < "$MAN_OUT") - 1)) mutations)"
echo "  units      : $("$PY" "$D_SCRIPTS/ddg_runs.py" units --manifest "$MAN_OUT" | wc -l)"
exit
}
