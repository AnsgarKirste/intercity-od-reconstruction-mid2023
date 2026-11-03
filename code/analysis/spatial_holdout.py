"""
PACKAGE 5 - Spatial / city-level holdout instead of random folds.

Protocol
--------
The 80 cities are partitioned into 10 groups. For group g, EVERY pair that has
at least one endpoint in g is withheld; the training set consists only of pairs
whose BOTH endpoints lie outside g. This removes the city-level information
leakage that random pair-wise folds permit.

Two partitions:
  random      : np.random.RandomState(42).permutation of the 80 cities, split
                into 10 contiguous blocks of 8.
  geographic  : KMeans(n_clusters=10, random_state=42, n_init=10) on the
                (lat, lon) coordinates from city_features.csv.

Everything else is identical to the ensemble experiment: same five models, same
weight strategies ('none' for the gravity models and the GP, 'log' for XGBoost
and Random Forest), same target (weighted_sum), same Log-R2 definition, and the
same reverse-flow enrichment with mask_prob=0.93 on both sides.

NOTE on reverse flow: for a held-out pair (i,j) the reverse pair (j,i) also has
an endpoint in g and is therefore withheld as well. The lookup against the
training fold consequently returns 0 for every test row. The spatial holdout
thus eliminates the reverse-flow shortcut by construction; this is measured and
reported, not corrected.

The global numpy RNG is seeded explicitly (np.random.seed(42)) because
add_reverse_flow_feature draws its dropout mask from it.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATA, RESULTS, add_modules_to_path
add_modules_to_path()

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

import data_splitter_extended as splitter
import gravity_model_extended
import gravity_model_interactions
import xgboost_model
import random_forest_model
import gaussian_process_model
from main_extended import add_reverse_flow_feature

EPS = 1e-6
N_GROUPS = 10
SEED = 42

MODELS = [
    ('Gravity_extended', gravity_model_extended, 'none'),
    ('Gravity Interaction', gravity_model_interactions, 'none'),
    ('XGBoost', xgboost_model, 'log'),
    ('Random Forest', random_forest_model, 'log'),
    ('Gaussian Process', gaussian_process_model, 'none'),
]
# weights from the pinned reproduction run
PINNED_W = {'Gravity_extended': 0.0988, 'Gravity Interaction': 0.1198,
            'XGBoost': 0.4385, 'Random Forest': 0.3129, 'Gaussian Process': 0.0301}


def calc_log_r2(y_t, y_p):
    log_t = np.log(y_t + EPS)
    log_p = np.log(np.maximum(y_p, EPS))
    ss_res = np.sum((log_t - log_p) ** 2)
    ss_tot = np.sum((log_t - np.mean(log_t)) ** 2)
    return 1 - (ss_res / ss_tot)


def make_partitions(city_features):
    cities = sorted(city_features['city'].unique())
    rs = np.random.RandomState(SEED)
    perm = rs.permutation(len(cities))
    rand_grp = {}
    for g, block in enumerate(np.array_split(perm, N_GROUPS)):
        for k in block:
            rand_grp[cities[k]] = g

    cf = city_features.set_index('city').loc[cities]
    coords = cf[['lat', 'lon']].values
    km = KMeans(n_clusters=N_GROUPS, random_state=SEED, n_init=10).fit(coords)
    geo_grp = {c: int(l) for c, l in zip(cities, km.labels_)}
    return {'random': rand_grp, 'geographic': geo_grp}


def run_partition(name, grp, obs, out_rows, pred_rows):
    print(f"\n{'=' * 70}\nPARTITION: {name}\n{'=' * 70}")
    o_grp = obs['origin_city'].map(grp).values
    d_grp = obs['destination_city'].map(grp).values

    for g in range(N_GROUPS):
        test_mask = (o_grp == g) | (d_grp == g)
        train_mask = ~test_mask
        tr = obs[train_mask].reset_index(drop=True)
        te = obs[test_mask].reset_index(drop=True)
        n_cities = sum(1 for v in grp.values() if v == g)
        if len(te) == 0 or len(tr) < 50:
            print(f"  group {g}: skipped (train={len(tr)}, test={len(te)})")
            continue

        tr_e = add_reverse_flow_feature(tr, tr, mask_prob=0.93)
        te_e = add_reverse_flow_feature(te, tr, mask_prob=0.93)
        rev_avail = float((te_e['reverse_flow'] > 0).mean())

        y = te_e['weighted_sum'].values
        preds = {}
        for mname, mod, strat in MODELS:
            m = mod.fit(tr_e, weight_strategy=strat)
            preds[mname] = mod.predict(m, te_e)

        ens = sum(preds[m] * w for m, w in PINNED_W.items())
        rec = {'partition': name, 'group': g, 'n_cities': n_cities,
               'n_train': len(tr), 'n_test': len(te),
               'reverse_flow_available_frac': rev_avail}
        for mname in preds:
            rec[f'log_r2_{mname}'] = calc_log_r2(y, preds[mname])
        rec['log_r2_Ensemble'] = calc_log_r2(y, ens)
        out_rows.append(rec)

        for i in range(len(te_e)):
            row = {'partition': name, 'group': g,
                   'origin_city': te_e['origin_city'].iloc[i],
                   'destination_city': te_e['destination_city'].iloc[i],
                   'True_Flow': y[i], 'Pred_Ensemble': ens[i]}
            for mname in preds:
                row[f'Pred_{mname}'] = preds[mname][i]
            pred_rows.append(row)

        print(f"  group {g}: {n_cities} cities, train={len(tr)}, test={len(te)}, "
              f"rev_avail={rev_avail:.3f} | Ensemble Log-R2={rec['log_r2_Ensemble']:.4f}")


def main():
    t0 = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    print("=" * 70)
    print("PACKAGE 5 - SPATIAL HOLDOUT")
    print("=" * 70)
    print(__doc__.split('Protocol')[1].split('The global numpy')[0].strip())

    np.random.seed(SEED)

    city_features = pd.read_csv(DATA / 'city_features.csv')
    _, _, full_df = splitter.prepare_splits(train_size=1.0, random_state=SEED)
    obs = full_df[full_df['mid_count'] > 0].reset_index(drop=True)
    np.random.seed(SEED)  # re-seed: prepare_splits consumed the stream

    parts = make_partitions(city_features)
    sizes = {k: pd.Series(list(v.values())).value_counts().sort_index().tolist()
             for k, v in parts.items()}
    print(f"\nGroup sizes (cities): random={sizes['random']}  "
          f"geographic={sizes['geographic']}")

    out_rows, pred_rows = [], []
    for name, grp in parts.items():
        run_partition(name, grp, obs, out_rows, pred_rows)

    folds = pd.DataFrame(out_rows)
    folds.to_csv(RESULTS / 'spatial_holdout_groups.csv', index=False)
    pd.DataFrame(pred_rows).to_csv(
        RESULTS / 'spatial_holdout_predictions.csv', index=False)

    # ---- comparison against the random pair-wise 10-fold CV -----------------
    oof = pd.read_csv(RESULTS / 'oof_predictions.csv')
    rand_ref = {}
    for mname, _, _ in MODELS:
        per = [calc_log_r2(g['True_Flow'].values, g[f'Pred_{mname}'].values)
               for _, g in oof.groupby('split_index')]
        rand_ref[mname] = float(np.mean(per))
    ens_oof = sum(oof[f'Pred_{m}'] * w for m, w in PINNED_W.items())
    oof = oof.assign(_ens=ens_oof)
    rand_ref['Ensemble'] = float(np.mean(
        [calc_log_r2(g['True_Flow'].values, g['_ens'].values)
         for _, g in oof.groupby('split_index')]))

    print("\n" + "=" * 94)
    print("COMPARISON - mean Log-R2 over groups/folds")
    print("=" * 94)
    names = [m for m, _, _ in MODELS] + ['Ensemble']
    print(f"{'Model':24s} {'random 10-fold':>15s} {'spatial random':>15s} "
          f"{'spatial geo':>13s} {'d(sp.rand)':>12s} {'d(sp.geo)':>11s}")
    print("-" * 94)
    summary = []
    for m in names:
        a = rand_ref[m]
        b = folds[folds.partition == 'random'][f'log_r2_{m}'].mean()
        c = folds[folds.partition == 'geographic'][f'log_r2_{m}'].mean()
        summary.append({'model': m, 'random_10fold': a,
                        'spatial_random': b, 'spatial_geographic': c,
                        'delta_spatial_random': b - a,
                        'delta_spatial_geographic': c - a,
                        'sd_spatial_random':
                            folds[folds.partition == 'random'][f'log_r2_{m}'].std(ddof=1),
                        'sd_spatial_geographic':
                            folds[folds.partition == 'geographic'][f'log_r2_{m}'].std(ddof=1)})
        print(f"{m:24s} {a:15.4f} {b:15.4f} {c:13.4f} {b - a:+12.4f} {c - a:+11.4f}")

    pd.DataFrame(summary).to_csv(
        RESULTS / 'spatial_holdout_summary.csv', index=False)

    print("\nReverse-flow availability in the test sets:")
    for p in ('random', 'geographic'):
        s = folds[folds.partition == p]['reverse_flow_available_frac']
        print(f"  spatial {p:12s}: mean {s.mean():.4f}  max {s.max():.4f}")
    print("  (random 10-fold CV, for reference: see pkg12_error_intervals.py)")

    print(f"\nWrote -> spatial_holdout_groups.csv, spatial_holdout_summary.csv, "
          f"spatial_holdout_predictions.csv")
    print(f"Runtime: {(time.time() - t0) / 60:.1f} min")


if __name__ == '__main__':
    main()
