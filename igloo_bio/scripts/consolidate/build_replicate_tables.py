#!/usr/bin/env python3
"""Rebuild the replicate long-form and summary tables from the per-replicate stages.

Example:
    python3 scripts/consolidate/build_replicate_tables.py --check
    python3 scripts/consolidate/build_replicate_tables.py --write amylase-cartddg
    python3 scripts/consolidate/build_replicate_tables.py --write --out-dir /tmp/x
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import re
import statistics
import sys
from io import StringIO
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

TARGETS = ("tem1-cartddg", "amylase-cartddg", "tem1-boltz")

# Columns that CANNOT match on a re-run, because they name where the work happened
# rather than what it computed. `attempt` is a path like
# runs/V31/20261013T104318_vfhyjcdv -- a timestamp plus a random suffix, minted per
# call. Blanking it lets --check answer "are the VALUES the same" in a fresh tree.
PROVENANCE_COLUMNS = ("attempt",)

# Deliberately NOT in PROVENANCE_COLUMNS, though it is tempting to group them.
# relaxed_model_sha256_12 is a CONTENT hash of 01_prep/<target>_relaxed.pdb: one
# value per tree, and FastRelax is seed-pinned, so a correct replay reproduces it
# exactly (verified atom-for-atom, 2026-11-18). It is the only column that proves
# the starting structure was reproduced, and the relax stage is where essentially
# all of this pipeline's run-to-run spread lives -- blanking it by default would
# turn the single most consequential drift into a silent pass. Opt in separately,
# and only when you already know why the model differs.
RELAX_MODEL_COLUMNS = ("relaxed_model_sha256_12",)

# Line terminator each shipped table was written with. Kept so --check can be a
# byte comparison; see --normalize.
LF = "\n"
CRLF = "\r\n"


# ---------------------------------------------------------------- helpers


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def blank_columns(payload: bytes, columns: tuple[str, ...]) -> bytes:
    """Blank the named columns of a rendered CSV, keeping the line terminator.

    Applied to BOTH sides of a --check comparison, so it stays a fair test: it
    re-renders through csv, which normalizes field quoting, and that normalization
    hits the shipped bytes and the rebuilt bytes identically. The comparison is
    therefore content-level for quoting and still exact for every value. A column
    this does not name is never touched.
    """
    if not payload:
        return payload
    text = payload.decode()
    term = CRLF if CRLF in text else LF
    rows = list(csv.reader(StringIO(text)))
    if not rows:
        return payload
    header = rows[0]
    idx = [i for i, name in enumerate(header) if name in columns]
    if not idx:
        return payload
    for row in rows[1:]:
        for i in idx:
            if i < len(row):
                row[i] = ""
    buf = StringIO()
    csv.writer(buf, lineterminator=term).writerows(rows)
    return buf.getvalue().encode()


def r4(x: float) -> float:
    """Round to 4 dp as the TEM-1 and Boltz tables do, collapsing trailing zeros."""
    return round(x, 4)


def f4(x: float) -> str:
    """Format to exactly 4 decimal places as the amylase tables do."""
    return f"{x:.4f}"


def sd(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def majority(labels: list[str]) -> tuple[str, int, bool]:
    """Return (modal label, unanimity flag, tie flag); ties go to the greatest label."""
    counts = collections.Counter(labels)
    best = max(counts.items(), key=lambda kv: (kv[1], kv[0]))
    tied = sum(1 for n in counts.values() if n == best[1]) > 1
    return best[0], int(len(counts) == 1), tied


def sha12(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def parse_replicate_txt(path: Path) -> dict:
    """Pull the seed bases and the pre-rename name out of a tree's REPLICATE.txt."""
    text = path.read_text()
    out = {}
    for key, pattern in (
        ("ddg_seed_base", r"^ddg seed base\s*:\s*(\d+)"),
        ("relax_seed_base", r"^relax seed base\s*:\s*(\d+)"),
    ):
        hits = re.findall(pattern, text, re.MULTILINE)
        if len(hits) != 1:
            raise SystemExit(
                f"{path}: expected exactly one '{key}' line, found {len(hits)}. "
                "REPLICATE.txt changed shape; fix the parser rather than guessing."
            )
        out[key] = hits[0]
    was = re.search(r"this tree was `([^`]+)`", text)
    out["was"] = was.group(1) if was else None
    return out


def seed_lookup(tree: Path, runlog: list[dict]):
    """Build attempt -> per-call ddG seed, falling back to seed.txt then to unit."""
    by_attempt, by_unit = {}, {}
    for row in runlog:
        by_attempt.setdefault(row["attempt"], row["seed"])
        by_unit.setdefault(row["unit"], row["seed"])

    def lookup(attempt: str) -> str:
        if not attempt:
            return ""  # amylase rep1: 8 rows parse_ddg.py recorded no attempt for
        if attempt in by_attempt:
            return by_attempt[attempt]
        seed_file = tree / "03_run" / attempt / "seed.txt"
        if seed_file.is_file():
            first = seed_file.read_text().splitlines()
            if first and first[0].strip():
                return first[0].strip()  # line 2 is a provenance comment
        unit = attempt.split("/")[1] if "/" in attempt else ""
        if unit in by_unit:
            return by_unit[unit]
        raise SystemExit(
            f"{tree.name}: no seed for attempt {attempt} -- not in "
            "runlog_units.csv by attempt or unit, and no seed.txt in the "
            "attempt directory."
        )

    return lookup


def render(header: list[str], rows: list[list], terminator: str) -> bytes:
    buf = StringIO()
    writer = csv.writer(buf, lineterminator=terminator)
    writer.writerow(header)
    writer.writerows(rows)
    return buf.getvalue().encode()


# ---------------------------------------------------------------- tem1 cartddg

TEM1_LONG_HEADER = [
    "mutation_ref", "position_ref", "mutation_id", "datasets", "replicate",
    "ddg_seed", "relax_seed_base", "relaxed_model_sha256_12", "pdb_resnum",
    "pose_resnum", "wt_aa", "mut_aa", "ddg_reu_lowest", "ddg_reu_mean",
    "ddg_reu_per_round_sd", "ddg_reu_per_round_min", "ddg_reu_per_round_max",
    "ddg_kcal_2.94", "ddg_kcal_2.469", "class", "converged", "relative_sasa",
    "burial", "is_proline_involved", "is_disulfide_cysteine", "attempt",
]

TEM1_SUMMARY_HEADER = [
    "mutation_ref", "position_ref", "mutation_id", "datasets", "n_replicates",
    "ddg_reu_mean_of_reps", "ddg_reu_sd_of_reps", "ddg_reu_min", "ddg_reu_max",
    "n_distinct_values", "ddg_kcal294_mean_of_reps", "ddg_kcal294_sd_of_reps",
    "class_majority", "class_unanimous", "ddg_seeds",
]


def build_tem1_cartddg(opts) -> dict[str, bytes]:
    trees = [REPO / "results/cartddg" / f"tem1_rep{i}" for i in range(1, 6)]

    # `datasets` is per MUTATION (A237K is Deng_2012 even though the Boltz job
    # manifest lists it as Deng_2012;Stiffler_2015), and requested_jobs.csv is
    # the only per-mutation record of it in the repo.
    requested = read_csv(REPO / "results/boltz/replicates/requested_jobs.csv")
    datasets, ref_name = {}, {}
    for row in requested:
        amb = row["mutation_ambler"]
        for store, key in ((datasets, "dataset"), (ref_name, "mutation_ref")):
            prev = store.setdefault(amb, row[key])
            if prev != row[key]:
                raise SystemExit(f"requested_jobs.csv disagrees on {amb} {key}")

    # Ambler/PDB residue number -> reference (P62593) numbering.
    refmap = {}
    for row in read_csv(trees[0] / "02_mutfiles/ref_numbering_map.csv"):
        refmap[(row["position_pdb"], row["icode"])] = row["position_ref"]

    long_rows, by_mut = [], collections.OrderedDict()
    for replicate, tree in enumerate(trees, start=1):
        meta = parse_replicate_txt(tree / "REPLICATE.txt")
        model = sha12(tree / "01_prep/tem1_relaxed.pdb")
        lookup = seed_lookup(tree, read_csv(tree / "03_run/runlog_units.csv"))

        for rec in read_csv(tree / "04_analysis/tem1_dms_ddg.csv"):
            amb = rec["mutation_id"]
            pos_ref = refmap[(rec["pdb_resnum"], "")]
            mut_ref = f"{rec['wt_aa']}{pos_ref}{rec['mut_aa']}"
            if amb in ref_name and ref_name[amb] != mut_ref:
                raise SystemExit(
                    f"{mut_ref}: ref_numbering_map disagrees with "
                    f"requested_jobs.csv ({ref_name[amb]}) for {amb}"
                )
            seed = lookup(rec["attempt"])
            long_rows.append([
                mut_ref, pos_ref, amb, datasets[amb], replicate,
                seed, meta["relax_seed_base"], model, rec["pdb_resnum"],
                rec["pose_resnum"], rec["wt_aa"], rec["mut_aa"],
                rec["ddg_reu_lowest"], rec["ddg_reu_mean"],
                rec["ddg_reu_per_round_sd"], rec["ddg_reu_per_round_min"],
                rec["ddg_reu_per_round_max"], rec["ddg_kcal_2.94"],
                rec["ddg_kcal_2.469"], rec["class"], rec["converged"],
                rec["relative_sasa"], rec["burial"], rec["is_proline_involved"],
                rec["is_disulfide_cysteine"], rec["attempt"],
            ])
            by_mut.setdefault(mut_ref, []).append((replicate, amb, pos_ref, rec, seed))

    summary_rows, ties = [], []
    for mut_ref, entries in by_mut.items():
        entries.sort(key=lambda e: e[0])
        _, amb, pos_ref, _, _ = entries[0]
        reu = [float(e[3]["ddg_reu_lowest"]) for e in entries]
        kcal = [float(e[3]["ddg_kcal_2.94"]) for e in entries]
        cls, unanimous, tied = majority([e[3]["class"] for e in entries])
        if tied:
            ties.append(mut_ref)
        mut_id = amb if opts.fix_summary_mutation_id else mut_ref
        summary_rows.append([
            mut_ref, pos_ref, mut_id, datasets[amb], len(entries),
            r4(statistics.mean(reu)), r4(sd(reu)), r4(min(reu)), r4(max(reu)),
            len({e[3]["ddg_reu_lowest"] for e in entries}),
            r4(statistics.mean(kcal)), r4(sd(kcal)),
            cls, unanimous, ";".join(e[4] for e in entries),
        ])
    report_ties("tem1-cartddg", ties)

    return {
        "tem1_cartddg_replicates.csv": render(TEM1_LONG_HEADER, long_rows, LF),
        "tem1_cartddg_replicate_summary.csv": render(
            TEM1_SUMMARY_HEADER, summary_rows, LF),
    }


# ------------------------------------------------------------- amylase cartddg

AMYLASE_LONG_HEADER = [
    "mutation_id", "pdb_resnum", "wt_aa", "mut_aa", "replicate", "origin",
    "ddg_seed_base", "relax_seed_base", "seed", "ddg_reu_lowest",
    "ddg_kcal_2.94", "class", "converged", "relative_sasa", "burial",
]

AMYLASE_SUMMARY_HEADER = [
    "mutation_id", "pdb_resnum", "wt_aa", "mut_aa", "n_replicates",
    "ddg_kcal_mean", "ddg_kcal_sd", "ddg_kcal_min", "ddg_kcal_max",
    "ddg_kcal_range", "n_distinct_values", "class_majority", "class_unanimous",
    "stabilizing_in_all", "stabilizing_in_any", "relative_sasa", "burial",
]


def amylase_origin(meta: dict, replicate: int) -> str:
    """Return the pre-rename directory name for the `origin` column, from REPLICATE.txt."""
    was = meta["was"]
    if was is None:
        raise SystemExit(
            f"amylase rep{replicate}: REPLICATE.txt has no 'this tree was `X`' "
            "line, so the pre-rename name cannot be recovered."
        )
    name = was.rsplit("/", 1)[-1]
    if name == "amylase_wt_ion":
        return "original scan (was amylase_wt_ion)"
    return "was " + name.replace("amylase_wt_ion_", "")


def build_amylase_cartddg(opts) -> dict[str, bytes]:
    trees = [REPO / "results/cartddg" / f"amylase_wt_ion_rep{i}" for i in range(1, 6)]

    per_rep = []
    for replicate, tree in enumerate(trees, start=1):
        meta = parse_replicate_txt(tree / "REPLICATE.txt")
        lookup = seed_lookup(tree, read_csv(tree / "03_run/runlog_units.csv"))
        recs = read_csv(tree / "04_analysis/amylase_wt_ion_dms_ddg.csv")
        per_rep.append({
            "replicate": replicate,
            "origin": amylase_origin(meta, replicate),
            "ddg_seed_base": meta["ddg_seed_base"],
            "relax_seed_base": meta["relax_seed_base"],
            "recs": {r["mutation_id"]: r for r in recs},
            "order": [r["mutation_id"] for r in recs],
            "lookup": lookup,
        })

    order = per_rep[0]["order"]
    for rep in per_rep[1:]:
        if set(rep["order"]) != set(order):
            missing = set(order) ^ set(rep["order"])
            raise SystemExit(
                f"amylase rep{rep['replicate']}: mutation set differs from rep1 "
                f"({len(missing)} differing, e.g. {sorted(missing)[:5]})"
            )

    long_rows, summary_rows, ties = [], [], []
    for mut in order:
        group = []
        for rep in per_rep:
            rec = rep["recs"][mut]
            seed = rep["lookup"](rec["attempt"])
            long_rows.append([
                mut, rec["pdb_resnum"], rec["wt_aa"], rec["mut_aa"],
                rep["replicate"], rep["origin"], rep["ddg_seed_base"],
                rep["relax_seed_base"], seed, rec["ddg_reu_lowest"],
                rec["ddg_kcal_2.94"], rec["class"], rec["converged"],
                rec["relative_sasa"], rec["burial"],
            ])
            group.append(rec)

        kcal = [float(r["ddg_kcal_2.94"]) for r in group]
        classes = [r["class"] for r in group]
        cls, unanimous, tied = majority(classes)
        if tied:
            ties.append(mut)
        first = group[0]
        fmt = r4 if opts.normalize else f4
        summary_rows.append([
            mut, first["pdb_resnum"], first["wt_aa"], first["mut_aa"], len(group),
            fmt(statistics.mean(kcal)), fmt(sd(kcal)), fmt(min(kcal)),
            fmt(max(kcal)), fmt(max(kcal) - min(kcal)),
            len({r["ddg_kcal_2.94"] for r in group}),
            cls, unanimous,
            int(all(c == "stabilizing" for c in classes)),
            int(any(c == "stabilizing" for c in classes)),
            first["relative_sasa"], first["burial"],
        ])
    report_ties("amylase-cartddg", ties)

    term = LF if opts.normalize else CRLF
    return {
        "amylase_cartddg_replicates.csv": render(AMYLASE_LONG_HEADER, long_rows, term),
        "amylase_cartddg_replicate_summary.csv": render(
            AMYLASE_SUMMARY_HEADER, summary_rows, term),
    }


# ---------------------------------------------------------------- tem1 boltz

BOLTZ_SUMMARY_HEADER = [
    "job_id", "datasets", "position_ref", "wt_aa", "mut_aa", "mutation_ambler",
    "ligand", "n_replicates", "affinity_mean", "affinity_sd", "affinity_min",
    "affinity_max", "pIC50_mean", "prob_binary_mean", "prob_binary_sd",
    "ensemble_disagreement_mean", "complex_plddt_mean", "ligand_iptm_mean",
    "seeds",
]


def build_tem1_boltz(opts) -> dict[str, bytes]:
    rows = read_csv(REPO / "results/boltz/replicates/tem1_boltz2_replicates.csv")
    by_job = collections.defaultdict(list)
    for row in rows:
        by_job[row["job_id"]].append(row)

    out = []
    for job_id in sorted(by_job):
        reps = sorted(by_job[job_id], key=lambda r: int(r["seed"]))
        first = reps[0]
        for field in ("datasets", "position_ref", "wt_aa", "mut_aa",
                      "mutation_ambler", "ligand"):
            if len({r[field] for r in reps}) != 1:
                raise SystemExit(f"{job_id}: seeds disagree on {field}")

        affinity = [float(r["affinity_pred_value"]) for r in reps]
        prob = [float(r["affinity_probability_binary"]) for r in reps]
        gap = [float(r["ensemble_disagreement"]) for r in reps]
        plddt = [float(r["complex_plddt"]) for r in reps]
        iptm = [float(r["ligand_iptm"]) for r in reps]

        out.append([
            job_id, first["datasets"], first["position_ref"], first["wt_aa"],
            first["mut_aa"], first["mutation_ambler"], first["ligand"], len(reps),
            r4(statistics.mean(affinity)), r4(sd(affinity)),
            r4(min(affinity)), r4(max(affinity)),
            # pIC50 = 6 - log10(IC50 / uM); the regression head only.
            r4(6 - statistics.mean(affinity)),
            r4(statistics.mean(prob)), r4(sd(prob)),
            r4(statistics.mean(gap)), r4(statistics.mean(plddt)),
            r4(statistics.mean(iptm)),
            ";".join(r["seed"] for r in reps),
        ])

    return {"tem1_boltz2_replicate_summary.csv":
            render(BOLTZ_SUMMARY_HEADER, out, LF)}


# ---------------------------------------------------------------- driver

BUILDERS = {
    "tem1-cartddg": (build_tem1_cartddg, "results/cartddg/tem1_replicates"),
    "amylase-cartddg": (build_amylase_cartddg,
                        "results/cartddg/amylase_wt_ion_replicates"),
    "tem1-boltz": (build_tem1_boltz, "results/boltz/replicates"),
}


def report_ties(target: str, ties: list[str]) -> None:
    if ties:
        shown = ", ".join(ties[:10]) + ("..." if len(ties) > 10 else "")
        print(f"  note [{target}]: {len(ties)} mutation(s) have a tied class "
              f"majority, resolved to the lexicographically greatest label "
              f"(see majority()): {shown}", file=sys.stderr)


def preflight(target: str) -> int:
    """Count the stored mutations that a clean re-run cannot recompute.

    Two distinct populations, reported separately because they have different
    causes and are easy to conflate:

    no-attempt   rows written by the older one-call-per-mutation runner, before
                 attempt directories were recorded at all.
    retry-parsed rows whose value was parsed from a RETRY. Harvest shortens a
                 retry's mutfile to the mutants the killed attempt had not
                 finished, and the .ddg is mutation-set-outer, so those values
                 sit at RNG stream positions fixed by how far the first attempt
                 got -- which nothing records. Replay works (each attempt's
                 unit.mut is kept); recompute does not.

    Counted two ways, because the numbers differ and both get quoted: mutation
    INSTANCES (rows, summed over trees) and DISTINCT mutations.
    """
    prefix = {"amylase-cartddg": "amylase_wt_ion", "tem1-cartddg": "tem1"}.get(target)
    if not prefix:
        print(f"[{target}] no per-tree run records to preflight")
        return 0

    # `_rep*` also matches the `_replicates` aggregate directory, which is not a tree.
    trees = sorted(p for p in (REPO / "results/cartddg").glob(f"{prefix}_rep*")
                   if p.name.removeprefix(f"{prefix}_rep").isdigit())
    if not trees:
        print(f"[{target}] no {prefix}_rep* trees on disk")
        return 0

    print(f"[{target}] replay-only mutations, counted from the trees on disk\n")
    print(f"  {'tree':<28} {'rows':>7} {'no-attempt':>11} {'retry-parsed':>13}")
    inst = 0
    distinct: set[str] = set()
    no_att = 0
    for tree in trees:
        table = tree / "04_analysis" / f"{prefix}_dms_ddg.csv"
        if not table.is_file():
            print(f"  {tree.name:<28} {'-':>7} {'-':>11} {'-':>13}  (no analysis table)")
            continue
        rows = read_csv(table)
        firsts = set()
        by_unit: dict[str, list[str]] = {}
        for mut in (tree / "03_run/runs").glob("*/*/mutations.txt"):
            lines = [l.strip() for l in
                     mut.read_text(errors="replace").splitlines() if l.strip()]
            if lines and lines[0].startswith("unit="):
                by_unit.setdefault(lines[0][5:], []).append(mut.parent.name)
        for attempts in by_unit.values():
            firsts.add(sorted(attempts)[0])
        blank = [r for r in rows if not r.get("attempt")]
        retried = [r for r in rows
                   if r.get("attempt") and Path(r["attempt"]).name not in firsts]
        no_att += len(blank)
        inst += len(retried)
        distinct |= {r["mutation_id"] for r in retried}
        print(f"  {tree.name:<28} {len(rows):>7} {len(blank):>11} {len(retried):>13}")

    print(f"\n  retry-parsed : {inst} mutation instance(s) across the trees, "
          f"{len(distinct)} distinct mutation(s)")
    print(f"  no-attempt   : {no_att} row(s) from the older single-mutation runner")
    print("\n  These reproduce on REPLAY (same seed, same mutfile) but not on a clean\n"
          "  recompute, so --check may flag them. That is the documented limit, not\n"
          "  a script bug -- see \"Known limits on reproducibility\" in REPRODUCE.md.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("targets", nargs="*", metavar="TARGET",
                    help="which tables to build: " + ", ".join(TARGETS)
                         + ", or all (default: all)")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true",
                      help="rebuild in memory and compare bytes against the "
                           "files on disk; write nothing")
    mode.add_argument("--write", action="store_true",
                      help="write the rebuilt tables")
    mode.add_argument("--preflight", action="store_true",
                      help="report which stored mutations can be REPLAYED but not "
                           "recomputed, counted from the trees on disk; write nothing")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="write/compare against this directory instead of the "
                         "canonical results directory")
    ap.add_argument("--normalize", action="store_true",
                    help="LF line endings and round(x, 4) everywhere, instead "
                         "of each shipped file's own convention. Content is "
                         "equivalent but NOT byte-identical for amylase.")
    ap.add_argument("--fix-summary-mutation-id", action="store_true",
                    help="write the Ambler name in the TEM-1 summary's "
                         "mutation_id column (the shipped file duplicates "
                         "mutation_ref there). Breaks byte-identity.")
    ap.add_argument("--ignore-provenance", action="store_true",
                    help="--check only: blank " + ", ".join(PROVENANCE_COLUMNS)
                         + " on both sides before comparing. Those name the "
                           "attempt directory (timestamp + random suffix), which "
                           "no re-run can match. Compares every value as usual.")
    ap.add_argument("--ignore-relax-model", action="store_true",
                    help="--check only: ALSO blank "
                         + ", ".join(RELAX_MODEL_COLUMNS)
                         + ". This hides relax-stage drift, which is where nearly "
                           "all run-to-run spread lives -- only pass it when you "
                           "already know why the starting model differs.")
    opts = ap.parse_args(argv)

    for flag, name in ((opts.ignore_provenance, "--ignore-provenance"),
                       (opts.ignore_relax_model, "--ignore-relax-model")):
        if flag and not opts.check:
            ap.error(f"{name} applies to --check only")

    blanked = (PROVENANCE_COLUMNS if opts.ignore_provenance else ())
    blanked += (RELAX_MODEL_COLUMNS if opts.ignore_relax_model else ())

    targets = opts.targets or ["all"]
    unknown = [t for t in targets if t not in TARGETS and t != "all"]
    if unknown:
        ap.error("unknown target(s): " + ", ".join(unknown)
                 + "\nchoose from: " + ", ".join(TARGETS) + ", all")
    if "all" in targets:
        targets = list(TARGETS)

    if opts.preflight:
        rc = 0
        for target in targets:
            rc |= preflight(target)
            print()
        return rc

    failures = 0
    for target in targets:
        builder, default_dir = BUILDERS[target]
        out_dir = opts.out_dir or (REPO / default_dir)
        print(f"[{target}] -> {out_dir}")
        tables = builder(opts)
        for name, payload in tables.items():
            path = out_dir / name
            n_rows = payload.count(b"\n") - 1
            if opts.check:
                if not path.exists():
                    print(f"  MISSING  {name}")
                    failures += 1
                    continue
                shipped = path.read_bytes()
                if blanked:
                    # Both sides, so this relaxes WHAT is compared, never who wins.
                    shipped = blank_columns(shipped, blanked)
                    payload = blank_columns(payload, blanked)
                if shipped == payload:
                    note = f", ignoring {', '.join(blanked)}" if blanked else ""
                    print(f"  OK       {name}  ({n_rows} rows, "
                          f"sha256 {hashlib.sha256(payload).hexdigest()[:12]}{note})")
                else:
                    print(f"  MISMATCH {name}  rebuilt {len(payload)} B / "
                          f"{n_rows} rows vs shipped {len(shipped)} B / "
                          f"{shipped.count(chr(10).encode()) - 1} rows")
                    diff_report(shipped, payload)
                    failures += 1
            else:
                out_dir.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
                print(f"  wrote    {name}  ({n_rows} rows, "
                      f"sha256 {hashlib.sha256(payload).hexdigest()[:12]})")

    if opts.check:
        print("\nall tables reproduce bit-for-bit" if not failures
              else f"\n{failures} table(s) did not reproduce")
    return 1 if failures else 0


def diff_report(shipped: bytes, rebuilt: bytes, limit: int = 5) -> None:
    a = shipped.decode().replace("\r\n", "\n").rstrip("\n").split("\n")
    b = rebuilt.decode().replace("\r\n", "\n").rstrip("\n").split("\n")
    if a == b:
        print("      (identical apart from line endings)")
        return
    shown = 0
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            print(f"      line {i + 1}:\n        shipped {x}\n        rebuilt {y}")
            shown += 1
            if shown >= limit:
                break
    if len(a) != len(b):
        print(f"      row count differs: shipped {len(a)}, rebuilt {len(b)}")


if __name__ == "__main__":
    sys.exit(main())
