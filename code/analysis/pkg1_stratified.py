"""
PACKAGE 1 - Stratified evaluation + distribution shift.

Part A: Log-R2 per model and for the ensemble, stratified by terciles and
        quintiles of gravity, distance_km and the population product.
        Bin edges are computed on ALL 6320 directed pairs (observed AND
        unobserved), not on the observed subset. That way each stratum can be
        annotated with the share of unobserved pairs it contains, which shows
        directly how the models perform in the region where imputation happens.

Part B: Distribution comparison observed vs unobserved for gravity,
        distance_km and the population product: median, quartiles, and the
        overlap coefficient
            OVL = sum_bins min( p_observed(bin), p_unobserved(bin) )
        with p normalised to 1 over a common binning (60 bins; log-spaced for
        the heavy-tailed gravity and population product, linear for distance).
        OVL = 1 means identical distributions, 0 means disjoint support.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import RESULTS, add_modules_to_path
add_modules_to_path()

import numpy as np
import pandas as pd

EPS = 1e-6
MODELS = ['Gravity_extended', 'Gravity Interaction', 'XGBoost', 'Random Forest',
          'Gaussian Process', 'UO', 'Radiation']
PINNED_W = {'Gravity_extended': 0.0988, 'Gravity Interaction': 0.1198,
            'XGBoost': 0.4385, 'Random Forest': 0.3129, 'Gaussian Process': 0.0301}
FEATURES = ['gravity', 'distance_km', 'pop_product']


def calc_log_r2(y_t, y_p):
    log_t = np.log(y_t + EPS)
    log_p = np.log(np.maximum(y_p, EPS))
    ss_res = np.sum((log_t - log_p) ** 2)
    ss_tot = np.sum((log_t - np.mean(log_t)) ** 2)
    return 1 - (ss_res / ss_tot)


def overlap_coefficient(a, b, log_scale, n_bins=60):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if log_scale:
        a, b = np.log10(a), np.log10(b)
    lo = min(a.min(), b.min())
    hi = max(a.max(), b.max())
    edges = np.linspace(lo, hi, n_bins + 1)
    pa, _ = np.histogram(a, bins=edges)
    pb, _ = np.histogram(b, bins=edges)
    pa = pa / pa.sum()
    pb = pb / pb.sum()
    return float(np.minimum(pa, pb).sum())


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    print("=" * 78)
    print("PACKAGE 1 - STRATIFIED EVALUATION AND DISTRIBUTION SHIFT")
    print("=" * 78)

    # ---- full universe of 6320 pairs ---------------------------------------
    import data_splitter_extended as splitter
    _, _, full = splitter.prepare_splits(train_size=1.0, random_state=42)
    full = full.copy()
    full['pop_product'] = full['population_origin'] * full['population_dest']
    full['gravity'] = full['pop_product'] / full['distance_km']
    full['observed'] = full['mid_count'] > 0

    # ---- OOF rows -----------------------------------------------------------
    oof = pd.read_csv(RESULTS / 'oof_predictions.csv')
    oof = oof.copy()
    oof['pop_product'] = oof['population_i'] * oof['population_j']
    oof['Pred_Ensemble'] = sum(oof[f'Pred_{m}'] * w for m, w in PINNED_W.items())
    cols = [f'Pred_{m}' for m in MODELS] + ['Pred_Ensemble']

    # ======================= PART B: distribution shift =====================
    print("\n" + "=" * 78)
    print("PART B - DISTRIBUTION OBSERVED vs UNOBSERVED")
    print("=" * 78)
    obs = full[full.observed]
    mis = full[~full.observed]
    print(f"observed: {len(obs)}  unobserved: {len(mis)}  "
          f"({len(mis) / len(full):.1%} of {len(full)})\n")

    shift_rows = []
    print(f"{'feature':14s} {'group':12s} {'Q1':>13s} {'median':>13s} "
          f"{'Q3':>13s} {'OVL':>7s}")
    print("-" * 78)
    for f in FEATURES:
        log_scale = f in ('gravity', 'pop_product')
        ovl = overlap_coefficient(obs[f].values, mis[f].values, log_scale)
        for gname, g in (('observed', obs), ('unobserved', mis)):
            q1, med, q3 = np.percentile(g[f].values, [25, 50, 75])
            shift_rows.append({'feature': f, 'group': gname, 'q1': q1,
                               'median': med, 'q3': q3, 'n': len(g),
                               'overlap_coefficient': ovl,
                               'ovl_binning': 'log10' if log_scale else 'linear'})
            print(f"{f:14s} {gname:12s} {q1:13.4g} {med:13.4g} {q3:13.4g} "
                  f"{ovl if gname == 'observed' else float('nan'):7.4f}")
        print("-" * 78)
    pd.DataFrame(shift_rows).to_csv(
        RESULTS / 'pkg1_distribution_shift.csv', index=False)

    # share of unobserved pairs below the observed median
    print("\nMass of the unobserved set relative to the observed distribution:")
    for f in FEATURES:
        med_obs = np.median(obs[f].values)
        below = float((mis[f].values < med_obs).mean())
        p05_obs = np.percentile(obs[f].values, 5)
        under = float((mis[f].values < p05_obs).mean())
        print(f"  {f:14s}: {below:6.1%} of unobserved pairs lie below the observed "
              f"median; {under:5.1%} below the observed 5th percentile")

    # ======================= PART A: stratified Log-R2 ======================
    strat_rows = []
    for f in FEATURES:
        for nq, qname in ((3, 'tercile'), (5, 'quintile')):
            edges = np.quantile(full[f].values, np.linspace(0, 1, nq + 1))
            edges[0], edges[-1] = -np.inf, np.inf
            full_bin = pd.cut(full[f], bins=edges, labels=range(1, nq + 1),
                              include_lowest=True)
            oof_bin = pd.cut(oof[f], bins=edges, labels=range(1, nq + 1),
                             include_lowest=True)

            print("\n" + "=" * 78)
            print(f"PART A - {qname.upper()}S OF {f}  (edges on all 6320 pairs)")
            print("=" * 78)
            hdr = (f"{'bin':4s} {'range':>26s} {'n_obs':>7s} {'n_unobs':>8s} "
                   f"{'%unobs':>7s} " + ' '.join(f"{m[:11]:>11s}" for m in
                                                 ['XGBoost', 'Random Fore',
                                                  'Gravity_ext', 'Ensemble']))
            print(hdr)
            print("-" * len(hdr))
            for b in range(1, nq + 1):
                sub_full = full[full_bin == b]
                sub_oof = oof[oof_bin == b]
                n_obs = int(sub_full.observed.sum())
                n_un = int((~sub_full.observed).sum())
                lo = sub_full[f].min()
                hi = sub_full[f].max()
                rec = {'feature': f, 'scheme': qname, 'bin': b,
                       'lo': lo, 'hi': hi, 'n_observed': n_obs,
                       'n_unobserved': n_un,
                       'frac_unobserved': n_un / max(n_obs + n_un, 1),
                       'n_oof_rows': len(sub_oof)}
                for c in cols:
                    rec[f'log_r2_{c[5:]}'] = (
                        calc_log_r2(sub_oof['True_Flow'].values, sub_oof[c].values)
                        if len(sub_oof) > 10 else np.nan)
                strat_rows.append(rec)
                print(f"{b:<4d} {lo:12.3g}-{hi:<12.3g} {n_obs:7d} {n_un:8d} "
                      f"{n_un / max(n_obs + n_un, 1):6.1%} "
                      f"{rec['log_r2_XGBoost']:11.4f} "
                      f"{rec['log_r2_Random Forest']:11.4f} "
                      f"{rec['log_r2_Gravity_extended']:11.4f} "
                      f"{rec['log_r2_Ensemble']:11.4f}")

    pd.DataFrame(strat_rows).to_csv(
        RESULTS / 'pkg1_stratified_log_r2.csv', index=False)
    print(f"\nWrote -> pkg1_stratified_log_r2.csv, pkg1_distribution_shift.csv")


if __name__ == '__main__':
    main()
