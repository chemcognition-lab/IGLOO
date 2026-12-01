"""Build the 3-sheet TEM-1 workbook from the job manifest plus both result sets.

Example:
    python3 scripts/consolidate/tem1_workbook.py
    python3 scripts/consolidate/tem1_workbook.py --out results/consolidated/tem1/x.xlsx
"""
import argparse
import csv
import os
import statistics as st
import zipfile
from collections import defaultdict
from xml.sax.saxutils import escape

AAS = list("ACDEFGHIKLMNPQRSTVWY")
EXPECT_CARTDDG = 646
EXPECT_BOLTZ = 874


def load(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def col_letter(i):
    """Convert a 0-based column index to spreadsheet letter(s)."""
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def sheet_xml(rows):
    """Render rows of str|float|None into worksheet XML."""
    out = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
           '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
           '<sheetData>']
    for r, row in enumerate(rows, start=1):
        out.append(f'<row r="{r}">')
        for c, val in enumerate(row):
            ref = f"{col_letter(c)}{r}"
            if val is None or val == "":
                continue
            if isinstance(val, (int, float)):
                out.append(f'<c r="{ref}"><v>{val}</v></c>')
            else:
                out.append(f'<c r="{ref}" t="inlineStr"><is><t xml:space="preserve">'
                           f'{escape(str(val))}</t></is></c>')
        out.append('</row>')
    out.append('</sheetData></worksheet>')
    return "".join(out)


def write_xlsx(path, sheets):
    """Write a minimal valid .xlsx from a list of (name, rows)."""
    ct = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
          '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
          '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
          '<Default Extension="xml" ContentType="application/xml"/>'
          '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>']
    for i in range(len(sheets)):
        ct.append(f'<Override PartName="/xl/worksheets/sheet{i+1}.xml" '
                  'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>')
    ct.append('</Types>')

    wb = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
          '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
          'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
          '<sheets>']
    rels = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">']
    for i, (name, _) in enumerate(sheets, start=1):
        wb.append(f'<sheet name="{escape(name)}" sheetId="{i}" r:id="rId{i}"/>')
        rels.append(f'<Relationship Id="rId{i}" '
                    'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
                    f'Target="worksheets/sheet{i}.xml"/>')
    wb.append('</sheets></workbook>')
    rels.append('</Relationships>')

    root_rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                 '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                 '<Relationship Id="rId1" '
                 'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
                 'Target="xl/workbook.xml"/></Relationships>')

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", "".join(ct))
        z.writestr("_rels/.rels", root_rels)
        z.writestr("xl/workbook.xml", "".join(wb))
        z.writestr("xl/_rels/workbook.xml.rels", "".join(rels))
        for i, (_, rows) in enumerate(sheets, start=1):
            z.writestr(f"xl/worksheets/sheet{i}.xml", sheet_xml(rows))


def rnd(v, n):
    return None if v is None or v == "" else round(float(v), n)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", default="results/consolidated/tem1/tem1_consolidated_jobs.csv")
    ap.add_argument("--summary", default="results/consolidated/tem1/tem1_position_summary.csv")
    ap.add_argument("--manifest", default="inputs/manifests/boltz2_job_manifest.csv")
    ap.add_argument("--functional-residues", default="inputs/manifests/tem1_functional_residues.csv")
    ap.add_argument("--out", default="results/consolidated/tem1/tem1_consolidated.xlsx")
    args = ap.parse_args()

    jobs = load(args.jobs)
    summary = load(args.summary)
    man = load(args.manifest)
    annot = {int(r["ambler_number"]): r for r in load(args.functional_residues)}
    cls_of = {r["job_id"]: r["class"] for r in man}
    for j in jobs:
        j["class"] = cls_of[j["job_id"]]

    if len(jobs) != len(man):
        raise SystemExit(f"jobs {len(jobs)} != manifest {len(man)}")

    # ---- sheet 1: cartddg, ligand-independent, one row per position ---------
    by_mut = {}
    for j in jobs:
        by_mut[j["mutation_ambler"]] = j
    if len(by_mut) != EXPECT_CARTDDG:
        raise SystemExit(f"{len(by_mut)} unique mutations, expected {EXPECT_CARTDDG}")

    pos_rows = defaultdict(dict)
    pos_meta = {}
    for j in by_mut.values():
        p = int(j["position_ambler"])
        pos_rows[p][j["mut_aa"]] = j
        pos_meta[p] = j

    s1_head = (["position_ambler", "position_ref", "wt_aa", "class", "datasets",
                "burial", "relative_sasa", "annotation_class"] + AAS + ["qc_note"])
    s1 = [s1_head]
    for p in sorted(pos_rows):
        m = pos_meta[p]
        if len(pos_rows[p]) != 19:
            raise SystemExit(f"position {p}: {len(pos_rows[p])} substitutions, expected 19")
        notes = []
        if any(int(x["is_wt_proline"]) for x in pos_rows[p].values()):
            notes.append("ALL 19 artifact-contaminated: wild-type proline, "
                         "every substitution carries the X->P rama_prepro penalty")
        if any(int(x["breaks_disulfide"]) for x in pos_rows[p].values()):
            notes.append("ALL 19 artifact-contaminated: disulfide cysteine, "
                         "every substitution breaks C77-C123")
        topro = [a for a, x in pos_rows[p].items() if int(x["is_to_proline"])]
        if topro:
            notes.append(f"X->P artifact in column {','.join(topro)}")
        unc = [a for a, x in pos_rows[p].items() if int(x["cartddg_unconverged"])]
        if unc:
            notes.append(f"unconverged (upper bound only): {','.join(sorted(unc))}")
        out = [a for a, x in pos_rows[p].items() if int(x["cartddg_outlier"])]
        if out:
            notes.append(f"|ddG|>10 outlier: {','.join(sorted(out))}")
        row = [p, int(m["position_ref"]), m["wt_aa"], m["class"], m["datasets"],
               m["burial"], rnd(m["relative_sasa"], 4),
               annot[p]["annotation_class"] if p in annot else ""]
        for a in AAS:
            row.append(rnd(pos_rows[p][a]["ddg_kcal_2.94"], 3) if a in pos_rows[p] else None)
        row.append("; ".join(notes))
        s1.append(row)

    # ---- sheet 2: boltz2, one row per (position, ligand) --------------------
    pl_rows = defaultdict(dict)
    pl_meta = {}
    for j in jobs:
        k = (int(j["position_ambler"]), j["ligand"])
        pl_rows[k][j["mut_aa"]] = j
        pl_meta[k] = j
    n_cells = sum(len(v) for v in pl_rows.values())
    if n_cells != EXPECT_BOLTZ:
        raise SystemExit(f"{n_cells} boltz cells, expected {EXPECT_BOLTZ}")

    s2_head = (["position_ambler", "ligand", "position_ref", "position_boltz",
                "wt_aa", "class", "datasets", "annotation_class"] + AAS
               + ["mean_ensemble_disagreement", "qc_note"])
    s2 = [s2_head]
    for (p, lig) in sorted(pl_rows, key=lambda k: (k[0], k[1])):
        m = pl_meta[(p, lig)]
        cells = pl_rows[(p, lig)]
        if len(cells) != 19:
            raise SystemExit(f"{p}/{lig}: {len(cells)} substitutions, expected 19")
        dis = st.mean([float(x["ensemble_disagreement"]) for x in cells.values()])
        notes = []
        if lig == "cefotaxime":
            notes.append("cefotaxime: ensemble heads disagree >1 log unit on ~all "
                         "jobs; ranking usable, absolute affinity not")
        if lig == "ampicillin":
            notes.append("ampicillin: WT seed SD 0.114 and baseline shifts 0.028 "
                         "under a trimmed estimator; |value| below ~0.03 is not a direction")
        row = [p, lig, int(m["position_ref"]), int(m["position_boltz"]),
               m["wt_aa"], m["class"], m["datasets"],
               annot[p]["annotation_class"] if p in annot else ""]
        for a in AAS:
            row.append(rnd(cells[a]["d_affinity"], 4) if a in cells else None)
        row.append(round(dis, 4))
        row.append("; ".join(notes))
        s2.append(row)

    # ---- sheet 3: per-position averages, manifest grain --------------------
    keep = ["dataset", "ligand", "class", "position_ambler", "position_ref",
            "wt_aa", "n_substitutions", "burial", "relative_sasa",
            "annotation_class", "structural_element", "is_active_site",
            "d_affinity_mean", "d_affinity_median", "d_affinity_sd",
            "d_affinity_sem", "frac_weaker_binding", "wt_noise_sd",
            "mean_ensemble_disagreement",
            "ddg_kcal_mean_all", "ddg_kcal_median_all",
            "ddg_kcal_mean_trusted", "ddg_kcal_median_trusted",
            "n_cartddg_trusted", "n_excl_to_proline", "n_excl_wt_proline",
            "n_excl_disulfide", "n_excl_unconverged", "n_flag_outlier",
            "spearman_daff_vs_ddg"]
    missing = [c for c in keep if c not in summary[0]]
    if missing:
        raise SystemExit(f"summary is missing columns: {missing}")
    numeric = {"position_ambler", "position_ref", "n_substitutions",
               "is_active_site", "n_cartddg_trusted", "n_excl_to_proline",
               "n_excl_wt_proline", "n_excl_disulfide", "n_excl_unconverged",
               "n_flag_outlier"}
    s3 = [keep]
    for r in summary:
        row = []
        for c in keep:
            v = r[c]
            if v == "":
                row.append(None)
            elif c in numeric:
                row.append(int(float(v)))
            else:
                try:
                    row.append(round(float(v), 4))
                except ValueError:
                    row.append(v)
        s3.append(row)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    write_xlsx(args.out, [("cartddg", s1), ("boltz2", s2), ("per_position", s3)])
    print(f"wrote {args.out}")
    print(f"  sheet 1  cartddg       {len(s1)-1} positions x 19 substitutions "
          f"= {sum(1 for p in pos_rows for _ in pos_rows[p])} values")
    print(f"  sheet 2  boltz2        {len(s2)-1} (position, ligand) x 19 "
          f"= {n_cells} values")
    print(f"  sheet 3  per_position  {len(s3)-1} rows x {len(keep)} columns")


if __name__ == "__main__":
    main()
