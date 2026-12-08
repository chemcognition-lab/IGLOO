"""Rank every scanned position by tolerance on both effect axes, within its dataset.

Example:
    python3 scripts/consolidate/tem1_per_residue_ranked.py
"""
import csv, statistics as st
from collections import defaultdict

j = list(csv.DictReader(open('results/consolidated/tem1/tem1_consolidated_jobs.csv')))
man = {r['job_id']: r for r in csv.DictReader(open('inputs/manifests/boltz2_job_manifest.csv'))}
for r in j:
    r['class'] = man[r['job_id']]['class']
ann = {int(r['ambler_number']): r for r in csv.DictReader(open('inputs/manifests/tem1_functional_residues.csv'))}
DS = ('Deng_2012', 'Firnberg_2014', 'Jacquier_2013', 'Stiffler_2015')
inds = lambda r, ds: ds in [x.strip() for x in r['datasets'].split(';')]

rows = []
for ds in DS:
    ligs = sorted({r['ligand'] for r in j if inds(r, ds)})
    # stability: ligand-independent, dedupe to one row per mutation
    uniq = {}
    for r in j:
        if inds(r, ds):
            uniq[r['mutation_ambler']] = r
    stab = {}
    for p in {int(r['position_ambler']) for r in uniq.values()}:
        v = [float(r['ddg_kcal_2.94']) for r in uniq.values()
             if int(r['position_ambler']) == p and r['cartddg_trusted'] == '1']
        stab[p] = st.mean(v) if v else None
    ranked_s = sorted([p for p in stab if stab[p] is not None], key=lambda p: stab[p])
    srank = {p: i + 1 for i, p in enumerate(ranked_s)}
    for lig in ligs:
        bind = {}
        for p in {int(r['position_ambler']) for r in j if inds(r, ds) and r['ligand'] == lig}:
            bind[p] = st.mean([float(r['d_affinity']) for r in j
                               if inds(r, ds) and r['ligand'] == lig
                               and int(r['position_ambler']) == p])
        brank = {p: i + 1 for i, p in enumerate(sorted(bind, key=lambda p: bind[p]))}
        for p in sorted(bind, key=lambda p: bind[p]):
            one = next(r for r in j if inds(r, ds) and r['ligand'] == lig
                       and int(r['position_ambler']) == p)
            a = ann.get(p)
            rows.append({
                'dataset': ds, 'ligand': lig, 'position_ambler': p,
                'wt_aa': one['wt_aa'], 'class': one['class'],
                'd_affinity_mean': bind[p], 'binding_rank': brank[p],
                'ddg_kcal_mean_trusted': stab[p],
                'stability_rank': srank.get(p),
                'n_rankable_stability': len(ranked_s),
                'tolerant_half_binding': int(brank[p] <= 5),
                'tolerant_half_stability': (int(srank[p] <= len(ranked_s) / 2)
                                            if p in srank else None),
                'annotation_class': a['annotation_class'] if a else '',
                'structural_element': a['structural_element'] if a else '',
            })

out = 'results/consolidated/tem1/tem1_per_residue_ranked.csv'
cols = list(rows[0].keys())
with open(out, 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(cols)
    for r in rows:
        w.writerow(['' if r[c] is None else (f"{r[c]:.4f}" if isinstance(r[c], float) else r[c])
                    for c in cols])

L = []
P = L.append
P("=" * 100)
P("TEM-1 per-residue tolerance: which positions are LESS affected, high or control?")
P("=" * 100)
P("")
P("rank 1 = MOST TOLERANT (least negative effect). dAff > 0 = weaker binding;")
P("ddG > 0 = destabilising. Stability is ligand-independent and uses the trusted")
P("subset, so P219 and C77 are n/a rather than ranked on artifact values.")
P("")
for ds in DS:
    for lig in sorted({r['ligand'] for r in rows if r['dataset'] == ds}):
        sub = [r for r in rows if r['dataset'] == ds and r['ligand'] == lig]
        P(f"{ds}  /  {lig}")
        P(f"  {'rk':>2s} {'pos':>4s} {'wt':2s} {'class':8s} {'dAff':>8s} "
          f"{'ddG':>7s} {'ddGrk':>6s}  {'annotation'}")
        P("  " + "-" * 86)
        for r in sub:
            dd = ('    n/a' if r['ddg_kcal_mean_trusted'] is None
                  else f"{r['ddg_kcal_mean_trusted']:+7.2f}")
            sr = ' n/a' if r['stability_rank'] is None else f"{r['stability_rank']:>2d}/{r['n_rankable_stability']}"
            note = r['annotation_class'] or ''
            if r['structural_element'] and r['structural_element'] != '-':
                note = f"{note} -- {r['structural_element']}"
            P(f"  {r['binding_rank']:>2d} {r['position_ambler']:>4d} {r['wt_aa']:2s} "
              f"{r['class']:8s} {r['d_affinity_mean']:+8.3f} {dd} {sr:>6s}  {note[:46]}")
        tol_hi = sum(1 for r in sub if r['binding_rank'] <= 5 and r['class'] == 'high')
        P(f"  --> binding, 5 most tolerant: {tol_hi} high / {5 - tol_hi} control")
        sr_ok = [r for r in sub if r['stability_rank'] is not None]
        half = len(sr_ok) / 2
        s_hi = sum(1 for r in sr_ok if r['stability_rank'] <= half and r['class'] == 'high')
        s_n = sum(1 for r in sr_ok if r['stability_rank'] <= half)
        P(f"  --> stability, {s_n} most tolerant: {s_hi} high / {s_n - s_hi} control")
        P("")
P("SUMMARY -- counts of high/control in the tolerant half, per axis")
P("")
P(f"  {'dataset':16s} {'ligand':12s} {'binding tolerant half':>24s} {'stability tolerant half':>26s}")
for ds in DS:
    for lig in sorted({r['ligand'] for r in rows if r['dataset'] == ds}):
        sub = [r for r in rows if r['dataset'] == ds and r['ligand'] == lig]
        th = sum(1 for r in sub if r['binding_rank'] <= 5 and r['class'] == 'high')
        sr_ok = [r for r in sub if r['stability_rank'] is not None]
        half = len(sr_ok) / 2
        sh = sum(1 for r in sr_ok if r['stability_rank'] <= half and r['class'] == 'high')
        sn = sum(1 for r in sr_ok if r['stability_rank'] <= half)
        P(f"  {ds:16s} {lig:12s} {f'{th} high / {5-th} control':>24s} "
          f"{f'{sh} high / {sn-sh} control':>26s}")
P("")
P("  A tolerant half that is mostly `control` is the design working as intended")
P("  (control positions absorb mutation better). Mostly `high` is the inversion.")
P("")
rep = 'results/consolidated/tem1/tem1_per_residue_ranked.txt'
open(rep, 'w').write("\n".join(L) + "\n")
print("\n".join(L))
print(f"wrote {out} ({len(rows)} rows)")
print(f"wrote {rep}")
