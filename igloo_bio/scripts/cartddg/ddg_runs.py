"""Group mutations into cartesian_ddg calls, one position per call, and split each
call's output back into one result per mutation.

Example:
    python ddg_runs.py units   --manifest M [--class C]
    python ddg_runs.py summary --manifest M [--class C]
    python ddg_runs.py prepare --unit U --manifest M
    python ddg_runs.py split   --attempt DIR
    python ddg_runs.py harvest
    python ddg_runs.py backfill-seeds [--dry-run]
    python ddg_runs.py stamp [--note TEXT]
"""
import argparse
import csv
import functools
import math
import os
import re
import sys
import tempfile
import time
import zlib

import parse_ddg
import run_settings

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
# cartesian_ddg tags a mutant by POSE number and three-letter code: MUT_146ALA.
MUT_TAG = re.compile(r"^MUT_(\d+)([A-Z]{3})$")
MUTFILE = "unit.mut"
SEEDFILE = "seed.txt"


def seed_for(unit_id, base=None):
    """Return the deterministic RNG seed a call at `unit_id` runs under."""
    if base is None:
        entry = seed_table_entry(unit_id)
        if entry is not None:
            return entry[0]
        base = int(os.environ.get("DDG_SEED_BASE", 2000))
    return (base + zlib.crc32(unit_id.encode())) % 2147483647 or 1


@functools.lru_cache(maxsize=None)
def load_seed_table(path):
    """Load DDG_SEED_TABLE into {unit: (seed, [mutation ids in original call order])}."""
    with open(path) as fh:
        return {r["unit"]: (int(r["seed"]), r["mutations"].split(";"))
                for r in csv.DictReader(fh) if r["kind"] == "call"}


def seed_table_entry(unit_id):
    """Return the DDG_SEED_TABLE row for `unit_id`, or None if no table is in force."""
    table = os.environ.get("DDG_SEED_TABLE")
    if not table:
        return None
    rows = load_seed_table(table)
    if unit_id not in rows:
        sys.exit(f"FATAL: unit '{unit_id}' is not in DDG_SEED_TABLE={table}, which holds "
                 f"the {len(rows)} calls this tree actually ran (one per position, "
                 f"MUTS_PER_RUN=19). There is no original call to replay. For a fresh "
                 f"sample instead, set DDG_SEED_BASE_FORCE.")
    return rows[unit_id]


def is_proline(row):
    return row["wt_aa"] == "P" or row["mut_aa"] == "P"


def unit_class(pos_key):
    """Return "proline" for a native-proline position, else "ordinary"."""
    return "proline" if pos_key.startswith("P") else "ordinary"


def read_manifest(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def plan_units(rows, per_run, per_run_pro=None):
    """Group manifest rows into [(unit_id, pos_key, rows)], one position per unit."""
    per_run_pro = per_run if per_run_pro is None else per_run_pro
    if per_run < 1 or per_run_pro < 1:
        raise ValueError(f"MUTS_PER_RUN / MUTS_PER_RUN_PRO must be >= 1, "
                         f"got {per_run} / {per_run_pro}")
    by_pos, order = {}, []
    for r in rows:
        key = f"{r['wt_aa']}{r['pdb_resnum']}"
        if key not in by_pos:
            by_pos[key] = []
            order.append(key)
        by_pos[key].append(r)
    units = []
    for key in order:
        muts = by_pos[key]
        limit = per_run_pro if unit_class(key) == "proline" else per_run
        n_units = math.ceil(len(muts) / limit)
        base, extra = divmod(len(muts), n_units)
        start = 0
        for i in range(n_units):
            size = base + (1 if i < extra else 0)
            uid = key if n_units == 1 else f"{key}-{i + 1}"
            units.append((uid, key, muts[start:start + size]))
            start += size
    return units


def load_pose_map(numbering_map):
    """Return {pose_resnum: (wt_aa, pdb_resnum)} for the target chain's residues."""
    out = {}
    with open(numbering_map) as fh:
        for r in csv.DictReader(fh):
            if r["is_protein"] == "1" and r["is_target_chain"] == "1":
                out[int(r["pose_resnum"])] = (r["wt_aa"], int(r["pdb_resnum"]))
    return out


def read_blocks(ddg_path):
    """Return [(tag, lines)] for runs of consecutive COMPLEX: lines sharing a tag."""
    blocks = []
    with open(ddg_path) as fh:
        for line in fh:
            if not line.startswith("COMPLEX:") or not line.endswith("\n"):
                continue
            fields = line.split()
            if len(fields) < 4:
                continue
            try:
                float(fields[3])
            except ValueError:
                continue
            tag = fields[2].rstrip(":")
            if blocks and blocks[-1][0] == tag:
                blocks[-1][1].append(line)
            else:
                blocks.append((tag, [line]))
    return blocks


def write_result(dest, mid, lines, attempt, rc, fp):
    """Write one mutation's .ddg and settings stamp, stamping last so partials are invalid."""
    os.makedirs(dest, exist_ok=True)
    stamp = os.path.join(dest, run_settings.STAMP)
    if os.path.exists(stamp):
        os.remove(stamp)
    run_dir = os.path.dirname(os.path.dirname(os.path.abspath(dest)))
    with open(os.path.join(dest, "source.txt"), "w") as fh:
        fh.write(f"attempt={os.path.relpath(attempt, run_dir)}\n")
        fh.write(f"exit_code={'' if rc is None else rc}\n")
    tmp = os.path.join(dest, f".{mid}.ddg.tmp")
    with open(tmp, "w") as fh:
        fh.writelines(lines)
    os.replace(tmp, os.path.join(dest, f"{mid}.ddg"))
    run_settings.write_stamp(dest, fp)


def attempt_is_current(attempt):
    return run_settings.read_attempt(attempt) == run_settings.current()[1]


def split_attempt(attempt, pose_map, results_dir, max_iter):
    """Write a result for every complete mutant in `attempt` that lacks a valid one.

    Returns:
        (complete mutation ids found, number newly written).
    """
    ddg = os.path.join(attempt, os.path.splitext(MUTFILE)[0] + ".ddg")
    if not os.path.exists(ddg):
        return [], 0
    fp = run_settings.current()[1]
    if not attempt_is_current(attempt):
        print(f"WARNING: {attempt}: made under settings "
              f"{run_settings.read_attempt(attempt) or '(none recorded)'}, current are {fp}; "
              "not harvested", file=sys.stderr)
        return [], 0
    blocks = read_blocks(ddg)
    rc = None
    rc_path = os.path.join(attempt, "exit_code")
    if os.path.exists(rc_path):
        try:
            rc = int(open(rc_path).read().strip())
        except ValueError:
            rc = None

    def complete(i):
        return rc == 0 or i < len(blocks) - 1 or len(blocks[i][1]) >= max_iter

    wt = [i for i, (tag, _) in enumerate(blocks) if tag.startswith("WT")]
    # The WT never stops early, so a complete one has all max_iter rounds.
    if not wt or len(blocks[wt[0]][1]) < max_iter:
        return [], 0
    wt_lines = blocks[wt[0]][1]

    found, written = [], 0
    for i, (tag, lines) in enumerate(blocks):
        if tag.startswith("WT") or not complete(i):
            continue
        m = MUT_TAG.match(tag)
        if not m or int(m.group(1)) not in pose_map or m.group(2) not in THREE_TO_ONE:
            print(f"WARNING: {attempt}: cannot map tag '{tag}' to a mutation", file=sys.stderr)
            continue
        wt_aa, pdb = pose_map[int(m.group(1))]
        mid = f"{wt_aa}{pdb}{THREE_TO_ONE[m.group(2)]}"
        found.append(mid)
        dest = os.path.join(results_dir, mid)
        if parse_ddg.validate(dest, max_iter, fp)[0]:
            continue
        write_result(dest, mid, wt_lines + lines, attempt, rc, fp)
        written += 1
    return found, written


def attempts_for(runs_dir, pos_key):
    pos_dir = os.path.join(runs_dir, pos_key)
    if not os.path.isdir(pos_dir):
        return []
    return sorted(os.path.join(pos_dir, d) for d in os.listdir(pos_dir)
                  if os.path.isdir(os.path.join(pos_dir, d)))


def harvest(runs_dir, results_dir, pose_map, max_iter, pos_keys=None):
    """Split every attempt made under the current settings; returns results written."""
    if not os.path.isdir(runs_dir):
        return 0
    keys = pos_keys if pos_keys is not None else sorted(os.listdir(runs_dir))
    written, skipped = 0, 0
    for key in keys:
        for attempt in attempts_for(runs_dir, key):
            if not attempt_is_current(attempt):
                skipped += 1
                continue
            written += split_attempt(attempt, pose_map, results_dir, max_iter)[1]
    if skipped:
        print(f"WARNING: {skipped} attempt(s) made under other settings were not harvested "
              f"(current: {run_settings.current()[1]}; see run_settings.py)", file=sys.stderr)
    return written


def stamp_existing(runs_dir, results_dir, note=None):
    """Stamp unstamped attempts and results with the current settings (one-off migration).

    Returns:
        (attempts stamped, results stamped).
    """
    fp = run_settings.current()[1]
    n_att = n_res = 0
    for key in sorted(os.listdir(runs_dir)) if os.path.isdir(runs_dir) else []:
        for attempt in attempts_for(runs_dir, key):
            if run_settings.read_attempt(attempt) is None:
                run_settings.write_attempt(attempt)
                n_att += 1
    for mid in sorted(os.listdir(results_dir)) if os.path.isdir(results_dir) else []:
        dest = os.path.join(results_dir, mid)
        if os.path.isdir(dest) and run_settings.read_stamp(dest) is None:
            run_settings.write_stamp(dest, fp, note)
            n_res += 1
    return n_att, n_res


def prepare(unit_id, rows, per_run, per_run_pro, mut_dir, runs_dir, results_dir,
            pose_map, max_iter):
    """Harvest earlier attempts at the unit's position, then write a mutfile for the rest.

    Returns:
        (attempt dir or None, mutation rows still to run).
    """
    units = {uid: (key, muts) for uid, key, muts in plan_units(rows, per_run, per_run_pro)}
    if unit_id not in units:
        sys.exit(f"FATAL: unit '{unit_id}' is not in this manifest's plan "
                 f"(MUTS_PER_RUN={per_run}, MUTS_PER_RUN_PRO={per_run_pro})")
    key, muts = units[unit_id]
    if len({m["pose_resnum"] for m in muts}) != 1:
        sys.exit(f"FATAL: unit {unit_id} spans more than one pose position")
    # Before anything is written: a unit a seed table lacks is fatal, and must not
    # leave a half-made attempt directory behind.
    entry = seed_table_entry(unit_id)

    harvest(runs_dir, results_dir, pose_map, max_iter, pos_keys=[key])
    fp = run_settings.current()[1]
    todo = [m for m in muts
            if not parse_ddg.validate(os.path.join(results_dir, m["mutation_id"]),
                                      max_iter, fp)[0]]
    if not todo:
        return None, []

    blocks = []
    for m in todo:
        with open(os.path.join(mut_dir, m["mutfile_path"])) as fh:
            lines = [ln.strip() for ln in fh if ln.strip()]
        expect = f"{m['wt_aa']} {m['pose_resnum']} {m['mut_aa']}"
        if lines[:2] != ["total 1", "1"] or len(lines) != 3 or lines[2] != expect:
            sys.exit(f"FATAL: {m['mutfile_path']} is not the single mutation '{expect}'")
        blocks += ["1", lines[2]]

    pos_dir = os.path.join(runs_dir, key)
    os.makedirs(pos_dir, exist_ok=True)
    attempt = tempfile.mkdtemp(prefix=time.strftime("%Y%m%dT%H%M%S_"), dir=pos_dir)
    os.chmod(attempt, 0o2750)
    run_settings.write_attempt(attempt)
    with open(os.path.join(attempt, MUTFILE), "w") as fh:
        fh.write("\n".join([f"total {len(todo)}"] + blocks) + "\n")
    with open(os.path.join(attempt, "mutations.txt"), "w") as fh:
        fh.write(f"unit={unit_id}\n" + "\n".join(m["mutation_id"] for m in todo) + "\n")
    # The seed this call will be run under, recorded before it runs so the record
    # survives a call that is killed at its time limit. Line 1 is the seed; readers
    # take only that line.
    with open(os.path.join(attempt, SEEDFILE), "w") as fh:
        if entry is None:
            fh.write(f"{seed_for(unit_id)}\n"
                     f"# -run:constant_seed -run:jran, from DDG_SEED_BASE="
                     f"{os.environ.get('DDG_SEED_BASE', 2000)} and unit {unit_id}\n")
        else:
            seed, original = entry
            ran = [m["mutation_id"] for m in todo]
            fh.write(f"{seed}\n"
                     f"# -run:constant_seed -run:jran, the ACTUAL seed of unit "
                     f"{unit_id}'s original call, from DDG_SEED_TABLE="
                     f"{os.environ['DDG_SEED_TABLE']}\n")
            if ran != original:
                # The .ddg consumes the RNG stream in mutfile order, so the same seed
                # with a different mutation list replays the WT rounds but puts every
                # mutant from the first difference on at another stream position.
                note = (f"NOT AN EXACT REPLAY of unit {unit_id}: the original call ran "
                        f"{len(original)} mutation(s) ({';'.join(original)}), this one "
                        f"runs {len(ran)} ({';'.join(ran)}). Same seed, but mutants from "
                        f"the first difference on sit at other RNG stream positions.")
                fh.write(f"# {note}\n")
                print(f"WARNING: {note}", file=sys.stderr)
    return attempt, todo


SEED_LOG_RE = re.compile(r"real_seed=(-?\d+)")
SEED_LOG_MAX_LINES = 50


def backfill_seeds(runs_dir, dry_run=False):
    """Recover each pre-flag attempt's seed from its rosetta.log into seed.txt.

    Returns:
        (written, skipped, no_seed).
    """
    written, skipped, no_seed = 0, 0, []
    for pos in sorted(os.listdir(runs_dir)):
        pos_dir = os.path.join(runs_dir, pos)
        if not os.path.isdir(pos_dir):
            continue
        for att in sorted(os.listdir(pos_dir)):
            attempt = os.path.join(pos_dir, att)
            if not os.path.isdir(attempt):
                continue
            if os.path.exists(os.path.join(attempt, SEEDFILE)):
                skipped += 1
                continue
            log = os.path.join(attempt, "rosetta.log")
            seed = None
            try:
                # Rosetta logs the seed while initialising, at line 4 in every log
                # here. Bounded so this reads a few KB rather than all 2 MB.
                with open(log, errors="replace") as fh:
                    for _, line in zip(range(SEED_LOG_MAX_LINES), fh):
                        m = SEED_LOG_RE.search(line)
                        if m:
                            seed = m.group(1)
                            break
            except FileNotFoundError:
                pass
            if seed is None:
                no_seed.append(os.path.relpath(attempt, runs_dir))
                continue
            if not dry_run:
                with open(os.path.join(attempt, SEEDFILE), "w") as fh:
                    fh.write(f"{seed}\n# recovered from rosetta.log: this call ran "
                             f"before -run:constant_seed/-run:jran were passed and "
                             f"seeded itself from /dev/urandom\n")
            written += 1
    return written, skipped, no_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command",
                    choices=["units", "summary", "prepare", "split", "harvest", "stamp",
                             "backfill-seeds"])
    ap.add_argument("--manifest", default=os.environ.get("MANIFEST"))
    ap.add_argument("--unit")
    ap.add_argument("--attempt")
    ap.add_argument("--note", help="stamp: a comment stored with each result's stamp")
    ap.add_argument("--dry-run", action="store_true",
                    help="backfill-seeds: report what would be written, write nothing")
    ap.add_argument("--per-run", type=int, default=int(os.environ.get("MUTS_PER_RUN", 19)))
    ap.add_argument("--class", dest="klass", choices=["all", "ordinary", "proline"],
                    default="all", help="units/summary: only this class of position")
    ap.add_argument("--per-run-pro", type=int,
                    default=int(os.environ.get("MUTS_PER_RUN_PRO",
                                               os.environ.get("MUTS_PER_RUN", 19))))
    args = ap.parse_args()

    max_iter = int(os.environ.get("DDG_ITERATIONS", 5))
    runs_dir = os.environ.get("RUNS_DIR")
    results_dir = os.environ.get("RESULTS_DIR")

    if args.command in ("units", "summary"):
        units = plan_units(read_manifest(args.manifest), args.per_run, args.per_run_pro)
        if args.klass != "all":
            units = [u for u in units if unit_class(u[1]) == args.klass]
        if not units:
            return
        if args.command == "units":
            print("\n".join(uid for uid, _, _ in units))
        else:
            sizes = [len(m) for _, _, m in units]
            label = "" if args.klass == "all" else f"{args.klass} "
            print(f"{len(units)} {label}units, {sum(sizes)} mutations, "
                  f"{min(sizes)}-{max(sizes)} per unit (MUTS_PER_RUN={args.per_run}, "
                  f"MUTS_PER_RUN_PRO={args.per_run_pro})")
        return

    if args.command == "backfill-seeds":
        written, skipped, no_seed = backfill_seeds(runs_dir, args.dry_run)
        print(f"{'would write' if args.dry_run else 'wrote'} {written} seed.txt, "
              f"skipped {skipped} that already had one")
        if no_seed:
            print(f"NO SEED FOUND in {len(no_seed)} attempt(s) -- these ran before the "
                  f"flags existed AND have no 'real_seed=' line, so their seed is lost:")
            for a in no_seed[:20]:
                print(f"  - {a}")
            if len(no_seed) > 20:
                print(f"  ... and {len(no_seed) - 20} more")
        return

    if args.command == "stamp":
        n_att, n_res = stamp_existing(runs_dir, results_dir, args.note)
        print(f"stamped {n_att} attempt(s) and {n_res} result(s) with settings "
              f"{run_settings.current()[1]}")
        return

    pose_map = load_pose_map(os.environ["NUMBERING_MAP"])

    if args.command == "prepare":
        attempt, todo = prepare(args.unit, read_manifest(args.manifest), args.per_run,
                                args.per_run_pro, os.environ["D_MUT"], runs_dir,
                                results_dir, pose_map, max_iter)
        n_pro = sum(is_proline(m) for m in todo)
        print(f"{attempt or '-'} {len(todo)} {n_pro} {seed_for(args.unit)}")
    elif args.command == "split":
        found, _ = split_attempt(args.attempt, pose_map, results_dir, max_iter)
        print(len(found))
    else:
        print(f"harvested {harvest(runs_dir, results_dir, pose_map, max_iter)} new result(s)")


if __name__ == "__main__":
    main()
