#!/bin/bash
# End-to-end rehearsal on ~10 mutations, before anything scales.
# Body in { } so bash reads the file before running it (NFS edits mid-run -> ESTALE).
#
# Example:
#     bash scripts/cartddg/smoke_test.sh [njobs]
#     sbatch --account=$SLURM_ACCOUNT --cpus-per-task=8 --mem=16G --time=03:00:00 \
#         --wrap "bash scripts/cartddg/smoke_test.sh 8"
{
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../configs/cartddg/env.sh"

NJOBS=${1:-8}

[[ -f "$RELAXED_PDB" ]] || {
  echo "FATAL: $RELAXED_PDB missing." >&2
  echo "Run 01_relax.sh and pick_best_relaxed.py first." >&2
  exit 1; }

echo "### 1/5  choosing the test set"
SMOKE=$("$PY" "$D_SCRIPTS/pick_smoke_set.py" --out "$SMOKE_SET" | tee /dev/stderr | tail -1)

echo
echo "### 2/5  generating just those mutfiles"
"$PY" "$D_SCRIPTS/make_mutfiles.py" --only "$SMOKE" --manifest "$SMOKE_MANIFEST" \
      --expect "$EXPECTED_NRES"

echo
echo "### 3/5  running them ($NJOBS at a time)"
bash "$HERE/03_ddg_local.sh" "$NJOBS" --manifest "$SMOKE_MANIFEST"

echo
echo "### 4/5  parsing"
"$PY" "$D_SCRIPTS/parse_ddg.py" --manifest "$SMOKE_MANIFEST" --outdir "$SMOKE_ANALYSIS"

echo
echo "### 5/5  directional check"
# A failed check must not hide the runtime numbers, so its status is held until the end.
CHECK=0
"$PY" - <<'PY' || CHECK=$?
import csv, os, sys

target = os.environ.get("TARGET", "target")
tidy = os.path.join(os.environ["SMOKE_ANALYSIS"], f"{target}_dms_ddg.csv")
smoke = os.environ["SMOKE_SET"]

ddg = {r["mutation_id"]: r for r in csv.DictReader(open(tidy))}
expect = {r["mutation_id"]: r for r in csv.DictReader(open(smoke))}

# Wall time of the call each result came from. Mutants that shared a call show the
# same time: it is the call's, not theirs alone.
call_secs, legacy_secs = {}, {}
if os.path.exists(os.environ["RUNLOG"]):
    for r in csv.DictReader(open(os.environ["RUNLOG"])):
        if r["exit_code"] == "0":
            call_secs[r["attempt"]] = float(r["seconds"])
legacy = os.environ.get("LEGACY_RUNLOG", "")
if legacy and os.path.exists(legacy):
    for r in csv.DictReader(open(legacy)):
        if r.get("exit_code") == "0":
            legacy_secs[r["mutation_id"]] = float(r["seconds"])

hdr = (f"{'mutation':>10s} {'kind':<14s} {'ddG':>8s} {'class':<14s} {'expected':<14s} "
       f"{'rounds':>6s} {'conv':>5s} {'call':>6s}  verdict")
print(hdr)
print("-" * len(hdr))

fails = 0
for mid, e in expect.items():
    r = ddg.get(mid)
    if not r:
        print(f"{mid:>10s} {e['kind']:<14s} {'--':>8s} {'MISSING':<14s}")
        fails += 1
        continue
    val = float(r["ddg_kcal_2.94"])
    cls = r["class"]
    exp = e["expected"]
    if exp == "either":
        verdict = "n/a"
    elif exp == cls:
        verdict = "ok"
    elif exp == "neutral" and abs(val) < 2.0:
        verdict = "ok-ish"
    else:
        verdict = "UNEXPECTED"
        fails += 1
    secs = call_secs.get(r.get("attempt", ""), legacy_secs.get(mid, float("nan")))
    rounds = f"{r['rounds_wt']}/{r['rounds_mut']}"
    print(f"{mid:>10s} {e['kind']:<14s} {val:+8.2f} {cls:<14s} {exp:<14s} "
          f"{rounds:>6s} {r['converged']:>5s} {secs / 60:6.1f}  {verdict}")

# The batch partners must have come out of one call, i.e. shared one WT. Their
# anchor may have run earlier on its own, so only the partners are required.
partners = [m for m, e in expect.items() if e["kind"] == "batch_partner"]
if partners:
    attempts = {ddg[m].get("attempt", "") for m in partners if m in ddg}
    print()
    if len(attempts) == 1 and "" not in attempts and all(m in ddg for m in partners):
        print(f"shared WT: {', '.join(partners)} came out of one cartesian_ddg call "
              f"({next(iter(attempts))})")
    else:
        print(f"!! shared WT: {', '.join(partners)} did not come out of one call: "
              f"{sorted(attempts)}")
        fails += 1

print()
if fails:
    print(f"!! {fails} check(s) failed.")
    print("   Before scaling up, check in this order:")
    print("     - numbering_map.csv: does pose_resnum address the intended residue?")
    print("     - the relax step: is the starting model actually relaxed?")
    print("     - the metal_ligand row: a ddG of exactly 0 means the mutation was never")
    print("       applied -- look for 'built 0 rotamers at 0 positions' in the rosetta.log")
    print("       of its call, 03_run/runs/<position>/<attempt>/")
    sys.exit(1)
print("all directional checks passed")
PY

echo
echo "### runtime extrapolation"
"$PY" "$D_SCRIPTS/estimate_runtime.py" --cores "${SMOKE_CORES:-24}"
exit "$CHECK"
}
