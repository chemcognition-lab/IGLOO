#!/bin/bash
# Single source of truth for the cartesian_ddg deep mutational scan.
#
# Example:
#     export TARGET=tem1     # must be exported, not prefixed to `source`
#     source scripts/configs/cartddg/env.sh

# ---------------------------------------------------------------- paths
# Derived from this file's own location; no absolute path is hardcoded.
CARTDDG_HOME=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJ_ROOT=$(cd -- "$CARTDDG_HOME/../../.." && pwd)
export CARTDDG_HOME PROJ_ROOT

export D_SCRIPTS="$PROJ_ROOT/scripts/cartddg"
export D_LOGS="$PROJ_ROOT/logs"

# ---------------------------------------------------------------- target
export TARGET="${TARGET:-amylase_wt_ion}"

# Per-target seed mapping, set in the case block below and used under "seed index".
# Reset on EVERY source, so one target's values can never leak into the next when
# this file is sourced for several targets in one shell.
SEED_INDEX_OFFSET=0
SEED_TABLE_INDEX0=""

case "$TARGET" in
  amylase_wt_ion)
    export INPUT_PDB="$PROJ_ROOT/inputs/structures/amylase_wt_ion.pdb"
    export CHAIN="A"
    # Asserted hard by clean_pdb.py. 425 residues, numbered 1-425, gap-free.
    export EXPECTED_NRES=425
    # This structure carries a single structural Ca2+ (chain B) coordinated by
    # N101, T137, D146, H180 (verified by distance, every ligand < 2.7 A).
    # KEEP_METAL=true  -> Ca2+ retained as a free, non-bonded ion
    # KEEP_METAL=false -> Ca2+ stripped as an ordinary HETATM
    # -in:auto_setup_metals is never used: in this build it blocks mutation of the
    # ligand residues and breaks cart_bonded. See README "The calcium".
    export KEEP_METAL="${KEEP_METAL:-true}"
    # Seeds. The trees were renumbered 2026-11-17 so that the ORIGINAL scan is
    # amylase_wt_ion_rep1; every replicate moved up one directory number but kept
    # the seeds it ran with. So amylase_wt_ion_rep<N> ran under seed index N-1,
    # and this offset makes DDG_REPLICATE=N derive exactly those seeds:
    #   rep1 index 0  relax 1001-1020  ddG: per-unit table (see below)
    #   rep2 index 1  relax 1101-1120  ddG base 1002000
    #   ...
    #   rep5 index 4  relax 1401-1420  ddG base 4002000
    # Verified against every stored seed.txt and relax log, 2026-11-17.
    SEED_INDEX_OFFSET=-1
    # Index 0 (rep1) ran its ddG stage before the seed flags existed, so every call
    # drew its seed from /dev/urandom and no base + crc32(unit) reproduces them.
    # Their ACTUAL seeds, recovered from each call's rosetta.log, are in this table
    # (built and checked by seeds/extract_amylase_wt_ion_rep1.py).
    SEED_TABLE_INDEX0="$CARTDDG_HOME/seeds/amylase_wt_ion_rep1.csv"
    ;;
  amylase_wt)
    export INPUT_PDB="$PROJ_ROOT/inputs/structures/amylase_wt.pdb"
    export CHAIN="A"
    export EXPECTED_NRES=425
    export KEEP_METAL="false"
    ;;
  tem1)
    # TEM-1 beta-lactamase, PDB 1XPB (1.90 A), converted from blat_wt.cif by
    # scripts/cif_to_pdb.py. A FOLDING ddG: no substrate, ligand or partner.
    #
    # Why 1XPB and not 1BTL (1.80 A): 1XPB matches the reference sequence
    # (UniProt P62593, BLAT_ECOLX) at 263/263 residues, while 1BTL carries V84I
    # and A184V. For a folding ddG the WT background has to be the real WT, which
    # outweighs 0.1 A of resolution. Decision 2026-10-07.
    # NOT 1FQG: that is the acyl-enzyme with penicillin G on Ser70.
    export INPUT_PDB="$PROJ_ROOT/inputs/structures/tem1.pdb"
    export CHAIN="A"
    # 263 modeled residues, PDB-numbered 26-290 in Ambler numbering. Asserted hard
    # by clean_pdb.py. The numbering is NOT contiguous and NOT offset-constant:
    #   - 57, 239, 253 are absent      (Ambler bookkeeping gaps, not missing density)
    #   - ASN 51A carries an insertion code
    # 265 numbers - 3 absent + 1 insertion = 263. Nothing here may assume that a
    # bare integer resnum is unique, or that pose - pdb is a constant.
    export EXPECTED_NRES=263
    # TEM-1 is a serine beta-lactamase with no metal cofactor. The only HETATMs in
    # 1XPB are one SO4 (resseq 291, catalytic cleft) and 135 waters; all are
    # stripped, so KEEP_METAL is false and --keep-het is empty.
    export KEEP_METAL="false"
    # The mature protein's two cysteines, C77 and C123, form a disulfide (1XPB
    # carries a disulf struct_conn record; clean_pdb.py re-finds it by SG-SG
    # distance). Rosetta's default -detect_disulf declares it in the relaxed input.
    # Rosetta is unreliable on disulfide-breaking ddG, so every mutation at PDB 77
    # is flagged breaks_disulfide rather than reported as an ordinary value.
    export DISULFIDE_PDB_RESNUMS="77,123"
    # Reference numbering: position_ref 1-286 is full-length P62593, whose residues
    # 1-23 are the signal peptide and absent from every TEM-1 structure. ref->pdb is
    # derived by alignment (scripts/cartddg/tem1_numbering.py), never hardcoded.
    export REF_FASTA="$PROJ_ROOT/inputs/structures/tem1_ref_P62593.fasta"
    export REF_MANIFEST="$PROJ_ROOT/inputs/manifests/tem1_ssm_residue_manifest.csv"
    export STRUCTURE_ID="1XPB"
    ;;
  *)
    echo "env.sh: unknown TARGET '$TARGET'. Add a case block for it." >&2
    return 1 2>/dev/null || exit 1
    ;;
esac

# ---------------------------------------------------------------- outputs
# Everything generated lives under results/cartddg/$TARGET/, so a second target
# never collides with this one and the whole scan can be deleted in one rm.
#
# DDG_REPLICATE puts an independent replicate of the same scan in its own tree,
# results/cartddg/${TARGET}_rep<N>/. It MUST be a separate tree: results are keyed
# by mutation_id alone (03_run/results/<mutation_id>/), so a second replicate in
# the same tree would find every mutation already done and run nothing, and the
# settings fingerprint deliberately excludes the seed so it cannot tell replicates
# apart either. Set up a replicate tree with scripts/cartddg/setup_replicate.sh,
# which shares the relaxed model and mutfiles so only the ddG sampling differs.
export DDG_REPLICATE="${DDG_REPLICATE:-}"
export D_OUT="$PROJ_ROOT/results/cartddg/$TARGET${DDG_REPLICATE:+_rep$DDG_REPLICATE}"

# Seed index: WHICH replicate's seeds this tree runs with. RELAX_SEED_BASE,
# DDG_SEED_BASE and DDG_SEED_TABLE below are all functions of it, never of the
# directory number directly. It equals DDG_REPLICATE unless the target's trees were
# renumbered after they ran (SEED_INDEX_OFFSET, in its case block). Unset
# DDG_REPLICATE is index 0, the original scan's seeds.
if [[ -n "$DDG_REPLICATE" ]]; then
  SEED_INDEX=$(( DDG_REPLICATE + SEED_INDEX_OFFSET ))
else
  SEED_INDEX=0
fi
if (( SEED_INDEX < 0 )); then
  echo "env.sh: $TARGET replicates are numbered from $(( -SEED_INDEX_OFFSET )); DDG_REPLICATE=$DDG_REPLICATE has no seeds." >&2
  return 1 2>/dev/null || exit 1
fi
export SEED_INDEX
export D_INPUT="$D_OUT/00_input"
export D_PREP="$D_OUT/01_prep"
export D_MUT="$D_OUT/02_mutfiles"
export D_RUN="$D_OUT/03_run"
export D_ANALYSIS="$D_OUT/04_analysis"

export CLEAN_PDB="$D_INPUT/${TARGET}_clean.pdb"
export RELAXED_PDB="$D_PREP/${TARGET}_relaxed.pdb"
export MANIFEST="$D_MUT/manifest.csv"
export NUMBERING_MAP="$D_MUT/numbering_map.csv"
# Reference(1-286) <-> PDB(Ambler) <-> pose, for targets that have a reference
# numbering distinct from the PDB's. Written by tem1_numbering.py; absent for
# targets whose PDB numbering already is the reference numbering.
export REF_MAP="$D_MUT/ref_numbering_map.csv"
export REF_GATE="$D_MUT/ref_gate_report.txt"
export RESULTS_DIR="$D_RUN/results"           # one directory per mutation
export RUNS_DIR="$D_RUN/runs"                  # one directory per cartesian_ddg call
export RUNLOG="$D_RUN/runlog_units.csv"        # one row per call (_ddg_run.sh)
# Per-mutation rows from the earlier one-mutation-per-call runner. Nothing writes
# to it any more; estimate_runtime.py still reads its timings.
export LEGACY_RUNLOG="$D_RUN/runlog.csv"

# Smoke-test artifacts are named apart from the full scan's, so running the smoke
# test never overwrites manifest.csv or the 04_analysis tables.
export SMOKE_SET="$D_RUN/smoke_set.csv"
export SMOKE_MANIFEST="$D_MUT/manifest_smoke.csv"
export SMOKE_ANALYSIS="$D_RUN/smoke_analysis"

# ---------------------------------------------------------------- rosetta
# Verified on this build 2026-10-02:
#   rosetta.source.release-280 r280 2021.16+release.8ee4f02
#   commit 8ee4f02ac5768a8a339ffada74cb0ff5f778b3e6  (2021-04-20)
# The binary suffix on this cluster is .mpi.linuxiccrelease (Intel MPI build),
# NOT .linuxgccrelease / .static.linuxgccrelease. Do not change without rechecking.
export ROSETTA_MODULES="StdEnv/2020 intel/2020.1.217 openmpi/4.0.3 rosetta/3.13"
export ROSETTA_SUFFIX=".mpi.linuxiccrelease"
export BIN_DDG="cartesian_ddg${ROSETTA_SUFFIX}"
export BIN_RS="rosetta_scripts${ROSETTA_SUFFIX}"   # runs the cartddg2020 relax.xml

# load_rosetta: idempotent module load. ROSETTA3_DB is set by the module itself.
load_rosetta() {
  module load $ROSETTA_MODULES >/dev/null 2>&1
  export ROSETTA_ROOT="${EBROOTROSETTA:?rosetta module did not set EBROOTROSETTA}"
  command -v "$BIN_DDG" >/dev/null || { echo "missing $BIN_DDG" >&2; return 1; }
  command -v "$BIN_RS"  >/dev/null || { echo "missing $BIN_RS" >&2; return 1; }
}

# ---------------------------------------------------------------- scoring
# FA_MAX_DIS and SCORE_WEIGHTS are the knobs the relax step and the ddG step MUST
# agree on. They are deliberately absent from both .flags files and appended on the
# command line by each runner, so there is exactly one place either can be set.
export FA_MAX_DIS=9.0
export SCORE_WEIGHTS=ref2015_cart

# ---------------------------------------------------------------- relax stage
# cartddg2020 prep: FastRelax cartesian="1" repeats="4" (relax.xml) via rosetta_scripts.
export RELAX_NSTRUCT=20
export RELAX_XML="$CARTDDG_HOME/relax.xml"
export RELAX_FLAGS="$CARTDDG_HOME/relax.flags"
# Model N is run with -run:constant_seed -run:jran $((RELAX_SEED_BASE + N)).
#
# Derived from SEED_INDEX (see "outputs"), and RECOMPUTED on every source, for the
# same reason as DDG_SEED_BASE below: this is exported, so an inherited value would
# silently give two replicates the same relax ensemble. Index 0, the original scan,
# keeps 1000 (seeds 1001-1020); index N gets 1000+100N, none overlapping. For TEM-1
# that is rep1 1101-1120 ... rep5 1501-1520; for amylase, whose index is one below
# its directory number, rep1 1001-1020 ... rep5 1401-1420. Override with
# RELAX_SEED_BASE_FORCE.
#
# A replicate that runs its OWN relax ensemble (setup_replicate.sh --own-relax) is
# an independent run of the whole protocol: 20 fresh models, pick the lowest, then
# score the mutations against it. Its relaxed model therefore differs from the base
# scan's, so its settings fingerprint differs too -- correct, since a different
# starting structure IS a different setting, and the stamp machinery keeps the
# replicates from being pooled by accident.
export RELAX_SEED_BASE="${RELAX_SEED_BASE_FORCE:-$((1000 + 100 * SEED_INDEX))}"

# ---------------------------------------------------------------- ddG stage
# The DDG_* values below are passed to cartesian_ddg on the command line by
# _ddg_run.sh, and read back by parse_ddg.py / qc.py to judge convergence. They are
# deliberately absent from ddg.flags so the run and the analysis cannot disagree.
#
# Rosetta 3.13 never stops early: a by-value bug discards each round's score before
# the convergence check (fixed upstream in 2022, PR #6057), so every state runs all
# DDG_ITERATIONS rounds. DDG_SCORE_CUTOFF and DDG_N_CONVERGED are still passed --
# they are right for a fixed build -- and parse_ddg.py applies the same rule after
# the fact as a quality flag.
export DDG_FLAGS="$CARTDDG_HOME/ddg.flags"
# 5 rounds, the documented cartddg2020 value (kept at 5 by decision, 2026-10-03).
# On 3.13 the early stop never fires (force_iterations false has no effect), so
# every mutation runs exactly this many WT and MUT rounds and cost scales with it.
# The first 10 mutations suggested 3 rounds would do; the full scan says not: using
# only rounds 1-3 moves 68 of 8075 ddGs by >1 REU and flips 16 classes. A result
# whose WT ran fewer rounds than this is stale and is recomputed (parse_ddg.validate).
export DDG_ITERATIONS=5
export DDG_SCORE_CUTOFF=1.0
export DDG_N_CONVERGED=2
export DDG_BBNBRS=1
export DDG_FRAG_NBRS=2
# This build exposes -ddg:optimize_proline (default false). Its help text says it is
# what *triggers* fragment/cartesian sampling around prolines; -ddg:frag_nbrs only
# sizes the fragment window. See README "optimize_proline".
# OFF by decision, 2026-10-04. In 3.13 only the mutant gets the sampler, never the
# WT. Whenever its pose was accepted, the mutant's rounds spread by 15-40 REU
# (P41C: +30.1 REU on, +6.2 off). With it off, every state reproduced within 0.3 REU
# (A/B test, job 5920075; numbers in README "optimize_proline"). The scan recomputed
# every result made with it on, and the old results and test outputs were deleted
# 2026-10-04.
export DDG_OPTIMIZE_PROLINE=false

# RNG seed for the ddG stage. Each call runs under
# `-run:constant_seed -run:jran $(ddg_runs.seed_for <unit>)`, which is
# DDG_SEED_BASE + crc32(unit) clamped to Rosetta's positive int range. Recorded in
# every attempt's seed.txt and in the runlog's `seed` column.
#
# Before 2026-10-11 neither flag was passed, so every call seeded itself from
# /dev/urandom. Those runs ARE still recoverable: Rosetta prints the seed it drew
# ("real_seed=") at the top of each rosetta.log, and all 468 were backfilled into
# the attempt directories' seed.txt (ddg_runs.py backfill-seeds).
#
# CHANGING THIS GIVES AN INDEPENDENT REPLICATE of the whole scan: every call is
# reseeded, so rerunning with a new base samples the same mutations again. It is
# deliberately not part of the settings fingerprint (run_settings.py), so a change
# does NOT mark stored results stale -- which also means results from two bases
# would silently share one table. Use DDG_REPLICATE, which gives each replicate
# its own output tree AND its own seed base.
#
# The base is DERIVED FROM SEED_INDEX (itself from DDG_REPLICATE), and is RECOMPUTED
# every time this file is sourced -- deliberately NOT `${DDG_SEED_BASE:-...}`.
#
# Why not honour an inherited value: env.sh gets sourced repeatedly in one shell
# when several replicates are set up or submitted in a loop, and because this
# variable is exported, the second and later sources would reuse the FIRST
# replicate's base. Every replicate would then run identical seeds and return
# bit-identical numbers -- which reads as a real finding of zero sampling variance,
# not as a mistake. Hit exactly this in a 5-replicate loop on 2026-10-12, which is
# also why it must not be reintroduced: a stale export in the submitting shell
# propagates to every job through `sbatch --export=ALL`.
#
# To override deliberately, set DDG_SEED_BASE_FORCE.
export DDG_SEED_BASE="${DDG_SEED_BASE_FORCE:-$((2000 + 1000000 * SEED_INDEX))}"

# Per-unit seed table, for a seed index whose calls were never formula-seeded --
# only amylase rep1 (see its case block). When set, ddg_runs.seed_for() returns each
# unit's ACTUAL recorded seed instead of DDG_SEED_BASE + crc32(unit), and refuses a
# unit the table does not hold rather than quietly sampling afresh. Recomputed on
# every source like the bases; DDG_SEED_BASE_FORCE switches it off, since a forced
# base is a deliberate fresh sample.
export DDG_SEED_TABLE=""
if [[ -z "${DDG_SEED_BASE_FORCE:-}" && $SEED_INDEX -eq 0 && -n "$SEED_TABLE_INDEX0" ]]; then
  DDG_SEED_TABLE="$SEED_TABLE_INDEX0"
fi

# Every mutation at a position runs in ONE cartesian_ddg call that shares a single
# WT relax (scripts/cartddg/ddg_runs.py), and each call is one SLURM array task. A
# position with more than MUTS_PER_RUN mutations is split into near-equal calls,
# each with its own WT. 19 = one call per position. See README "Runtime".
#
# 19 / 19: all mutations of a residue in one call (decision, 2026-10-03). One WT
# relax per residue, the fewest possible. Measured on the 2026-10-04 scan: 425
# calls, ~1,450 CPU-h, median call 3.2 h, slowest 8.7 h (R174), so one array at
# --time 11:30:00 (b2). Native prolines took no longer than other positions (median
# 2.3 h) now that optimize_proline is off, so they need no separate array.
# estimate_runtime.py prints the sbatch lines. To keep every job under 3 h (b1)
# instead: 4 / 4 -> 2125 tasks, ~1,620 CPU-h.
export MUTS_PER_RUN="${MUTS_PER_RUN:-19}"
# The same limit, for native-proline positions only. It differed from MUTS_PER_RUN
# only while optimize_proline made their mutants ~2x slower.
export MUTS_PER_RUN_PRO="${MUTS_PER_RUN_PRO:-19}"

# ---------------------------------------------------------------- analysis
# REU -> kcal/mol. Both are reported; neither is authoritative. See README.
export REU_PER_KCAL_PARK=2.94       # Park et al. 2016, used by the Rosetta docs
export REU_PER_KCAL_CALDARARU=2.469 # Caldararu et al. 2022 recalibration
export BURIAL_RSA_CUTOFF=0.20       # relative SASA below this = "buried"
export DDG_CLASS_CUTOFF=1.0         # kcal/mol; <= -1 stabilizing, >= +1 destabilizing

# ---------------------------------------------------------------- python
export PY="$PROJ_ROOT/tools/envs/cartddg/bin/python"

# ---------------------------------------------------------------- scheduler
export SLURM_ACCOUNT="${SLURM_ACCOUNT:-aip-bensl}"

mkdir -p "$D_INPUT" "$D_PREP" "$D_MUT" "$D_RUN" "$D_ANALYSIS" "$D_LOGS"
