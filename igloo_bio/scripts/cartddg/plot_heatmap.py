"""Heatmap of the scan: sequence position x amino acid, wild type marked.

Example:
    python plot_heatmap.py
    python plot_heatmap.py --vmax 5 --per-panel 85 --out heatmap.png
"""
import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# Grouped by side-chain chemistry; the group boundaries are drawn as separators.
AA_GROUPS = [
    ("hydrophobic", "AVLIMFWY"),
    ("special",     "GPC"),
    ("polar",       "STNQ"),
    ("acidic",      "DE"),
    ("basic",       "KRH"),
]
AA_ORDER = "".join(g[1] for g in AA_GROUPS)

# Diverging ramp: cool -> neutral grey -> warm.
DIVERGING = LinearSegmentedColormap.from_list("ddg_div", [
    "#1b4b8f",   # strongly stabilising
    "#5d8fc4",
    "#aebfd4",
    "#d9d9d9",   # neutral grey midpoint -- deliberately not white
    "#e8b4a4",
    "#c4704f",
    "#8f2f1b",   # strongly destabilising
])
NO_DATA = "#ffffff"


def load_matrix(path):
    rows = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            pos = int(r["pdb_resnum"])
            rows[pos] = {"wt": r["wt_aa"],
                         "vals": {a: (float(r[a]) if r.get(a) not in ("", None) else None)
                                  for a in AA_ORDER if a in r}}
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--vmax", type=float, default=5.0,
                    help="colour scale limit in kcal/mol; values beyond are clipped")
    ap.add_argument("--per-panel", type=int, default=85)
    args = ap.parse_args()

    target = os.environ.get("TARGET", "target")
    analysis = os.environ.get("D_ANALYSIS", ".")
    matrix_path = args.matrix or os.path.join(analysis, f"{target}_ddg_matrix.csv")
    out_path = args.out or os.path.join(analysis, f"{target}_ddg_heatmap.png")
    if not os.path.exists(matrix_path):
        sys.exit(f"FATAL: {matrix_path} not found. Run parse_ddg.py first.")

    data = load_matrix(matrix_path)
    if not data:
        sys.exit(f"FATAL: no rows in {matrix_path}")
    positions = sorted(data)

    panels = [positions[i:i + args.per_panel]
              for i in range(0, len(positions), args.per_panel)]
    n_panels = len(panels)

    fig_h = 2.05 * n_panels + 1.1
    fig_w = max(9.0, 0.145 * args.per_panel + 2.2)
    fig, axes = plt.subplots(n_panels, 1, figsize=(fig_w, fig_h), squeeze=False)
    axes = axes.ravel()
    # Margins in inches, not matplotlib's fractional defaults: those leave ~12% of
    # the height empty under the title.
    fig.subplots_adjust(top=1 - 0.45 / fig_h, bottom=0.35 / fig_h)

    mesh = None
    for ax, chunk in zip(axes, panels):
        grid = np.full((len(AA_ORDER), len(chunk)), np.nan)
        for j, pos in enumerate(chunk):
            for i, aa in enumerate(AA_ORDER):
                v = data[pos]["vals"].get(aa)
                if v is not None:
                    grid[i, j] = v

        cmap = DIVERGING.copy()
        cmap.set_bad(NO_DATA)
        mesh = ax.pcolormesh(np.ma.masked_invalid(grid), cmap=cmap,
                             vmin=-args.vmax, vmax=args.vmax,
                             edgecolors="#ffffff", linewidth=0.3)

        # Wild-type cell: a dot, so it reads as "not a measurement" rather than
        # as an extreme value.
        for j, pos in enumerate(chunk):
            wt = data[pos]["wt"]
            if wt in AA_ORDER:
                ax.plot(j + 0.5, AA_ORDER.index(wt) + 0.5, marker="o",
                        markersize=2.0, color="#333333", zorder=3)

        ax.set_yticks(np.arange(len(AA_ORDER)) + 0.5)
        ax.set_yticklabels(list(AA_ORDER), fontsize=6, family="monospace")
        ax.invert_yaxis()

        # Separators between chemistry groups.
        edge = 0
        for _, group in AA_GROUPS[:-1]:
            edge += len(group)
            ax.axhline(edge, color="#555555", linewidth=0.6)

        step = 10 if len(chunk) > 40 else 5
        ticks = [j + 0.5 for j, p in enumerate(chunk) if p % step == 0]
        labels = [str(p) for p in chunk if p % step == 0]
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels, fontsize=6, rotation=90)
        ax.tick_params(length=2, pad=1.5)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlim(0, len(chunk))

    fig.suptitle(f"{target}  --  Rosetta cartesian_ddg saturation scan",
                 fontsize=11, y=0.995)
    axes[-1].set_xlabel("residue number (PDB numbering)", fontsize=8)

    cbar = fig.colorbar(mesh, ax=axes.tolist(), orientation="horizontal",
                        fraction=0.018, pad=0.045, extend="both")
    cbar.set_label(f"predicted ddG (kcal/mol, REU / "
                   f"{os.environ.get('REU_PER_KCAL_PARK', '2.94')})   "
                   f"blue = stabilising, red = destabilising\n"
                   f"dot = wild-type residue    white = not computed", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"wrote {out_path}  ({len(positions)} positions, {n_panels} panels)")


if __name__ == "__main__":
    main()
