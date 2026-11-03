"""
PACKAGE 10 - Regime-dependent Reconstruction Reliability Index.

The published confidence score assigns a single R2 = 0.554 to every imputed
cell. Package 1/8 shows that the ensemble's Log-R2 ranges from 0.005 in the
lowest gravity quintile to 0.549 in the highest, and that 96% of the pairs in
the lowest quintile are unobserved. A flat value therefore overstates the
reliability of exactly the cells that are hardest to predict.

New scheme:
  observed  -> 1.000                      (unchanged)
  reverse   -> 0.795                      (unchanged)
  imputed   -> Log-R2 of the ENSEMBLE in that cell's gravity quintile,
               taken from pkg8_stratified_error_measures.csv, with the quintile
               edges computed over all 6320 pairs.

C = sum_s p_s * R2_s is recomputed over the resulting per-cell values, i.e.
C = mean(reliability) over the 6320 cells.

Also updates the `reliability` column of results/od_matrix_80x80.csv and the
corresponding section of results/data_dictionary.md. Superseded by
pkg12_error_intervals.py, which replaces the index by error factors; it is
kept because it adds the gravity_quintile column that pkg12 relies on.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import RESULTS, add_modules_to_path
add_modules_to_path()

NQ = 5
FLAT = {'observed': 1.000, 'reverse': 0.795, 'imputed': 0.554}


def main():
    print("=" * 78)
    print("PACKAGE 10 - REGIME-DEPENDENT RELIABILITY INDEX")
    print("=" * 78)
    import data_splitter_extended as splitter
    _, _, full = splitter.prepare_splits(train_size=1.0, random_state=42)
    full = full.copy()
    full['pop_product'] = full.population_origin * full.population_dest
    full['gravity'] = full.pop_product / full.distance_km

    pub = pd.read_csv(RESULTS / 'od_matrix_80x80.csv')
    assert len(pub) == len(full) == 6320

    key = dict(zip(zip(full.origin_city, full.destination_city), full.gravity))
    pub['gravity'] = [key[(o, d)] for o, d in
                      zip(pub.origin_city, pub.destination_city)]

    edges = np.quantile(full.gravity.values, np.linspace(0, 1, NQ + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    pub['gravity_quintile'] = pd.cut(pub.gravity, bins=edges,
                                     labels=range(1, NQ + 1),
                                     include_lowest=True).astype(int)

    pkg8 = pd.read_csv(RESULTS / 'pkg8_stratified_error_measures.csv')
    ens = pkg8[(pkg8.model == 'Ensemble') & (pkg8.feature == 'gravity')
               & (pkg8.scheme == 'quintile')]
    r2_by_q = dict(zip(ens.bin.astype(int), ens.R2_log))
    print("\nEnsemble Log-R2 per gravity quintile (from package 8):")
    for q in range(1, NQ + 1):
        print(f"  Q{q}: {r2_by_q[q]:+.4f}")

    old = pub.source.map(FLAT).values
    new = np.where(pub.source == 'observed', FLAT['observed'],
                   np.where(pub.source == 'reverse', FLAT['reverse'],
                            pub.gravity_quintile.map(r2_by_q).values))
    pub['reliability_flat'] = old
    pub['reliability'] = new

    C_old = float(np.mean(old))
    C_new = float(np.mean(new))

    print(f"\n{'=' * 78}\nCOMPOSITION\n{'=' * 78}")
    print(f"{'source':10s} {'quintile':>9s} {'n':>6s} {'share':>8s} "
          f"{'R2 flat':>9s} {'R2 new':>9s} {'contrib flat':>13s} "
          f"{'contrib new':>12s}")
    rows = []
    for src in ('observed', 'reverse', 'imputed'):
        sub = pub[pub.source == src]
        if src == 'imputed':
            for q in range(1, NQ + 1):
                s2 = sub[sub.gravity_quintile == q]
                if len(s2) == 0:
                    continue
                p = len(s2) / len(pub)
                rows.append({'source': src, 'gravity_quintile': q, 'n': len(s2),
                             'share': p, 'reliability_flat': FLAT[src],
                             'reliability_new': r2_by_q[q],
                             'contribution_flat': p * FLAT[src],
                             'contribution_new': p * r2_by_q[q]})
                print(f"{src:10s} {q:9d} {len(s2):6d} {p:8.1%} "
                      f"{FLAT[src]:9.3f} {r2_by_q[q]:9.4f} "
                      f"{p * FLAT[src]:13.4f} {p * r2_by_q[q]:12.4f}")
        else:
            p = len(sub) / len(pub)
            rows.append({'source': src, 'gravity_quintile': np.nan, 'n': len(sub),
                         'share': p, 'reliability_flat': FLAT[src],
                         'reliability_new': FLAT[src],
                         'contribution_flat': p * FLAT[src],
                         'contribution_new': p * FLAT[src]})
            print(f"{src:10s} {'-':>9s} {len(sub):6d} {p:8.1%} "
                  f"{FLAT[src]:9.3f} {FLAT[src]:9.4f} "
                  f"{p * FLAT[src]:13.4f} {p * FLAT[src]:12.4f}")

    print("-" * 78)
    print(f"{'TOTAL C':10s} {'':>9s} {len(pub):6d} {1.0:8.1%} {'':>9s} {'':>9s} "
          f"{C_old:13.4f} {C_new:12.4f}")
    print(f"\n  old C (flat 0.554 for all imputed cells) = {C_old:.4f}")
    print(f"  new C (regime-dependent)                 = {C_new:.4f}")
    print(f"  change                                   = {C_new - C_old:+.4f}")

    pd.DataFrame(rows).to_csv(RESULTS / 'pkg10_reliability_index.csv',
                              index=False)

    out = pub[['origin_city', 'destination_city', 'distance_km', 'demand',
               'source', 'reliability', 'gravity_quintile', 'mid_count_class']]
    out.to_csv(RESULTS / 'od_matrix_80x80.csv', index=False)
    print(f"\nUpdated -> od_matrix_80x80.csv "
          f"(reliability is now regime-dependent; gravity_quintile added)")

    # ---- update the data dictionary section -------------------------------
    dd_path = RESULTS / 'data_dictionary.md'
    dd = dd_path.read_text(encoding='utf-8')
    start = dd.index('## `reliability`')
    end = dd.index('## Deliberate omissions')
    q_tbl = '\n'.join(
        f"| `imputed` | {q} | {r2_by_q[q]:.4f} | "
        f"{int((pub.source.eq('imputed') & pub.gravity_quintile.eq(q)).sum())} |"
        for q in range(1, NQ + 1))
    new_sec = f"""## `reliability`

The Reconstruction Reliability Index is a **regime-dependent** cross-validated
Log-R^2. Observed and reverse-inferred cells carry a class-level value; imputed
cells carry the ensemble's Log-R^2 in their own gravity quintile, because
performance varies by more than a factor of 100 across those quintiles.

| `source` | gravity quintile | `reliability` | n |
|---|---|---|---|
| `observed` | - | 1.0000 | {int(pub.source.eq('observed').sum())} |
| `reverse` | - | 0.7950 | {int(pub.source.eq('reverse').sum())} |
{q_tbl}

`gravity_quintile` gives the stratum of each row; quintile edges are computed
over all 6320 directed pairs on `gravity = m_i * m_j / d_ij`.

The global confidence score is `C = mean(reliability)` over all 6320 cells:
**C = {C_new:.4f}**. Under the earlier flat scheme, which gave every imputed
cell 0.554, it was C = {C_old:.4f}.

"""
    dd_path.write_text(dd[:start] + new_sec + dd[end:], encoding='utf-8')
    print(f"Updated -> data_dictionary.md")


if __name__ == '__main__':
    main()
