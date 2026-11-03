"""
PACKAGE 4 - Plausibility check of the imputed flows against
accessibility proxies.

Spearman rank correlation of the reconstructed demand against
  - car travel time   (hours)   data/car_travel_time_matrix_hours.csv
  - train travel time (hours)   data/train_travel_time_matrix_hours.csv
  - min(car, train)             best available ground travel time
  - straight-line distance      (reference, from od_pairs.csv)

Computed SEPARATELY for observed and for imputed pairs. If the imputed flows
reproduce the same accessibility pattern as the observed ones, the two columns
of coefficients should be close. A systematically stronger correlation on the
imputed side indicates the model is reproducing its own distance decay rather
than independent structure.

Demand definition:
  observed pairs (mid_count > 0) : weighted_sum from od_pairs.csv
  all other pairs                : predicted_flow from the ensemble, i.e.
                                   results/final_imputed_matrix.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATA, RESULTS, add_modules_to_path
add_modules_to_path()


def load_tt(path):
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str).str.strip()
    df.columns = df.columns.astype(str).str.strip()
    return df


def main():
    import data_splitter_extended as splitter
    _, _, full = splitter.prepare_splits(train_size=1.0, random_state=42)
    full = full.copy()

    imp = pd.read_csv(RESULTS / 'final_imputed_matrix.csv')
    imp_map = dict(zip(zip(imp.origin_city, imp.destination_city), imp.predicted_flow))

    full['observed'] = full['mid_count'] > 0
    full['demand'] = [
        ws if obs else imp_map.get((o, d), np.nan)
        for ws, obs, o, d in zip(full.weighted_sum, full.observed,
                                 full.origin_city, full.destination_city)]

    car = load_tt(DATA / 'car_travel_time_matrix_hours.csv')
    trn = load_tt(DATA / 'train_travel_time_matrix_hours.csv')

    cities = set(full.origin_city) | set(full.destination_city)
    miss_car = cities - set(car.index)
    miss_trn = cities - set(trn.index)
    print("=" * 78)
    print("PACKAGE 4 - PLAUSIBILITY vs ACCESSIBILITY PROXIES")
    print("=" * 78)
    print(f"cities: {len(cities)} | missing in car matrix: {len(miss_car)} "
          f"| missing in train matrix: {len(miss_trn)}")
    if miss_car or miss_trn:
        print(f"  missing car  : {sorted(miss_car)}")
        print(f"  missing train: {sorted(miss_trn)}")

    def lookup(m, o, d):
        try:
            v = m.at[o, d]
            return float(v) if pd.notna(v) else np.nan
        except KeyError:
            return np.nan

    full['car_h'] = [lookup(car, o, d) for o, d in
                     zip(full.origin_city, full.destination_city)]
    full['train_h'] = [lookup(trn, o, d) for o, d in
                       zip(full.origin_city, full.destination_city)]
    full['min_h'] = full[['car_h', 'train_h']].min(axis=1)

    print(f"\nrows: {len(full)} | demand NaN: {int(full.demand.isna().sum())} "
          f"| car NaN: {int(full.car_h.isna().sum())} "
          f"| train NaN: {int(full.train_h.isna().sum())}")
    print(f"observed: {int(full.observed.sum())} | "
          f"imputed: {int((~full.observed).sum())}")

    proxies = [('car_h', 'car travel time (h)'),
               ('train_h', 'train travel time (h)'),
               ('min_h', 'min(car, train) (h)'),
               ('distance_km', 'straight-line distance (km)')]

    rows = []
    print("\n" + "=" * 78)
    print("SPEARMAN RANK CORRELATION  rho(demand, proxy)")
    print("=" * 78)
    print(f"{'proxy':32s} {'observed':>12s} {'imputed':>12s} {'difference':>12s}")
    print("-" * 72)
    for col, label in proxies:
        res = {}
        for gname, g in (('observed', full[full.observed]),
                         ('imputed', full[~full.observed])):
            sub = g[['demand', col]].dropna()
            rho, p = spearmanr(sub['demand'], sub[col])
            res[gname] = rho
            rows.append({'proxy': col, 'group': gname, 'spearman_rho': rho,
                         'p_value': p, 'n': len(sub)})
        print(f"{label:32s} {res['observed']:12.4f} {res['imputed']:12.4f} "
              f"{res['imputed'] - res['observed']:+12.4f}")

    # also: correlation with population product, as a non-accessibility control
    full['pop_product'] = full.population_origin * full.population_dest
    print("-" * 72)
    for gname, g in (('observed', full[full.observed]),
                     ('imputed', full[~full.observed])):
        sub = g[['demand', 'pop_product']].dropna()
        rho, p = spearmanr(sub['demand'], sub['pop_product'])
        rows.append({'proxy': 'pop_product', 'group': gname,
                     'spearman_rho': rho, 'p_value': p, 'n': len(sub)})
    o = [r for r in rows if r['proxy'] == 'pop_product' and r['group'] == 'observed'][0]
    i = [r for r in rows if r['proxy'] == 'pop_product' and r['group'] == 'imputed'][0]
    print(f"{'population product (control)':32s} {o['spearman_rho']:12.4f} "
          f"{i['spearman_rho']:12.4f} {i['spearman_rho'] - o['spearman_rho']:+12.4f}")

    pd.DataFrame(rows).to_csv(RESULTS / 'pkg4_plausibility.csv', index=False)
    full[['origin_city', 'destination_city', 'distance_km', 'observed', 'demand',
          'car_h', 'train_h', 'min_h']].to_csv(
        RESULTS / 'pkg4_demand_with_accessibility.csv', index=False)
    print(f"\nWrote -> pkg4_plausibility.csv, pkg4_demand_with_accessibility.csv")


if __name__ == '__main__':
    main()
