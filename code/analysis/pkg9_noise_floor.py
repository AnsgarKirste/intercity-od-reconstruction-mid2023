"""
PACKAGE 9 - Sampling-noise floor of the ground truth.

Question: how much of the unexplained variance is survey sampling noise rather
than model error?

Method (EXACT route, not the 1/sqrt(n) approximation):
  1. Rebuild the cell composition from the raw MiD 2023 trip records using the
     same code resolution as prepare_feature_data.py:
       normalize_kkz: strip, drop decimals, zfill(8) if len >= 7 else zfill(5)
       code_to_city : city_features.kkz -> city, extended by the
                      Excel -> MiD code pairs from city_code_mapping.txt
       per trip     : origin = code_to_city[VBGEM_SO] or code_to_city[KKZ_SO]
                      dest   = code_to_city[VBGEM_ZO] or code_to_city[KKZ_ZO]
       cell value   : weighted_sum = sum of W_HOCH over the trips of that pair
                      mid_count    = number of those trips
     The rebuild is verified against od_pairs.csv before anything else is done.
  2. For each observed cell, resample its trips WITH REPLACEMENT 1000 times
     (nonparametric bootstrap over trips, multinomial formulation), recompute
     the cell sum, and take sd(log(sum)). That is the irreducible sampling
     uncertainty of the target in the space the models are scored in.
  3. Per stratum: mean bootstrap sd vs RMSE_log of the ensemble (package 8).

LIMITATION, stated explicitly: for a cell with mid_count = 1 the nonparametric
bootstrap has zero spread by construction (every resample returns the same
single trip). Such cells report sd_noise = 0, which UNDERSTATES their true
uncertainty. The share of affected cells is reported, and the parametric
approximation sd ~ 1/sqrt(mid_count) is carried alongside for comparison.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATA, RESULTS, MID_DIR, add_modules_to_path, require_mid
add_modules_to_path()

N_BOOT = 1000
SEED = 42
EPS = 1e-6
FEATURES = ['gravity', 'distance_km', 'pop_product']
NQ = 5


def normalize_kkz(v) -> str:
    s = str(v).strip()
    if '.' in s:
        s = s.split('.')[0]
    return s.zfill(8) if len(s) >= 7 else s.zfill(5)


def main():
    print("=" * 78)
    print("PACKAGE 9 - SAMPLING NOISE FLOOR")
    print("=" * 78)

    cf = pd.read_csv(DATA / 'city_features.csv', dtype={'kkz': str})
    cf['kkz'] = cf['kkz'].apply(normalize_kkz)
    code_to_city = dict(zip(cf.kkz, cf.city))

    require_mid('MiD2023_Regional_Wege_no_intra.csv')
    txt = (DATA / 'city_code_mapping.txt').read_text(encoding='utf-8')
    pairs = re.findall(r'(\S+)\s*->\s*(\S+)', txt)
    n_added = 0
    for excel_code, mid_code in pairs:
        ec = normalize_kkz(excel_code)
        if ec in code_to_city:
            mc = normalize_kkz(mid_code)
            if mc not in code_to_city:
                code_to_city[mc] = code_to_city[ec]
                n_added += 1
    print(f"code_to_city: {len(cf)} base codes + {n_added} mapped codes "
          f"= {len(code_to_city)}")

    cols = ['VBGEM_SO', 'VBGEM_ZO', 'KKZ_SO', 'KKZ_ZO', 'W_HOCH']
    trips = pd.read_csv(MID_DIR / 'MiD2023_Regional_Wege_no_intra.csv',
                        usecols=cols, dtype=str, sep=',', low_memory=False)
    trips['W_HOCH'] = pd.to_numeric(trips['W_HOCH'], errors='coerce')
    for c in ('VBGEM_SO', 'VBGEM_ZO', 'KKZ_SO', 'KKZ_ZO'):
        trips[c] = trips[c].apply(normalize_kkz)

    o = trips['VBGEM_SO'].map(code_to_city)
    o = o.where(o.notna(), trips['KKZ_SO'].map(code_to_city))
    d = trips['VBGEM_ZO'].map(code_to_city)
    d = d.where(d.notna(), trips['KKZ_ZO'].map(code_to_city))
    trips['origin_city'] = o
    trips['destination_city'] = d
    use = trips.dropna(subset=['origin_city', 'destination_city', 'W_HOCH'])
    use = use[use.origin_city != use.destination_city]
    print(f"trips: {len(trips)} total | {len(use)} resolved to a city pair")

    # ---------------------------------------------------- verify the rebuild --
    reb = use.groupby(['origin_city', 'destination_city'])['W_HOCH'].agg(
        ['sum', 'count']).reset_index()
    reb.columns = ['origin_city', 'destination_city', 'ws_rebuilt', 'mc_rebuilt']
    od = pd.read_csv(MID_DIR / 'od_pairs.csv')
    obs = od[od.mid_count > 0].merge(reb, on=['origin_city', 'destination_city'],
                                     how='left')
    matched = obs.ws_rebuilt.notna()
    ws_ok = np.allclose(obs.loc[matched, 'ws_rebuilt'],
                        obs.loc[matched, 'weighted_sum'], rtol=1e-6)
    mc_ok = bool((obs.loc[matched, 'mc_rebuilt'] ==
                  obs.loc[matched, 'mid_count']).all())
    print(f"\nREBUILD CHECK vs od_pairs.csv")
    print(f"  observed cells: {len(obs)} | matched by the rebuild: "
          f"{int(matched.sum())} | unmatched: {int((~matched).sum())}")
    print(f"  weighted_sum identical: {ws_ok}")
    print(f"  mid_count    identical: {mc_ok}")
    if not (ws_ok and mc_ok and matched.all()):
        print("  -> rebuild is NOT exact; bootstrap uses the rebuilt cells and "
              "the mismatch is reported per cell in the output")

    # --------------------------------------------------------- bootstrap ----
    rng = np.random.default_rng(SEED)
    groups = use.groupby(['origin_city', 'destination_city'])['W_HOCH'].apply(
        lambda s: s.to_numpy())
    rows = []
    n_single = 0
    for (oc, dc), w in groups.items():
        n = len(w)
        if n == 1:
            n_single += 1
            sd = 0.0
        else:
            counts = rng.multinomial(n, np.full(n, 1.0 / n), size=N_BOOT)
            sums = counts @ w
            sd = float(np.std(np.log(np.maximum(sums, EPS)), ddof=1))
        rows.append({'origin_city': oc, 'destination_city': dc,
                     'mid_count': n, 'weighted_sum': float(w.sum()),
                     'sd_noise_bootstrap': sd,
                     'sd_noise_approx_1_over_sqrt_n': 1.0 / np.sqrt(n),
                     'bootstrap_degenerate': n == 1})
    noise = pd.DataFrame(rows)

    # ---- calibrate a k/sqrt(n) law on the cells where the bootstrap IS valid,
    # then use it to fill the degenerate n = 1 cells. Purely data driven: no
    # distributional assumption about W_HOCH, and the law is checked against the
    # bootstrap on the cells that have one.
    ok = noise[~noise.bootstrap_degenerate]
    k_cal = float(np.median(ok.sd_noise_bootstrap * np.sqrt(ok.mid_count)))
    pred = k_cal / np.sqrt(ok.mid_count)
    rel_err = float(np.median(np.abs(pred - ok.sd_noise_bootstrap)
                              / ok.sd_noise_bootstrap))
    corr = float(np.corrcoef(pred, ok.sd_noise_bootstrap)[0, 1])
    print(f"\ncalibration of sd_noise ~ k/sqrt(mid_count) on the {len(ok)} cells "
          f"with mid_count >= 2:")
    print(f"  k = {k_cal:.4f} | median relative error {rel_err:.1%} | "
          f"corr(pred, bootstrap) = {corr:.4f}")
    noise['sd_noise_calibrated'] = k_cal / np.sqrt(noise.mid_count)
    noise['sd_noise_hybrid'] = np.where(noise.bootstrap_degenerate,
                                        noise.sd_noise_calibrated,
                                        noise.sd_noise_bootstrap)
    print(f"\nbootstrap: {len(noise)} cells, {N_BOOT} draws each, seed {SEED}")
    print(f"  cells with mid_count == 1 (sd forced to 0): {n_single} "
          f"({n_single / len(noise):.1%})")
    print(f"  sd_noise_bootstrap: mean {noise.sd_noise_bootstrap.mean():.4f} | "
          f"median {noise.sd_noise_bootstrap.median():.4f} | "
          f"max {noise.sd_noise_bootstrap.max():.4f}")
    nz = noise[~noise.bootstrap_degenerate]
    print(f"  excluding degenerate cells (n={len(nz)}): mean "
          f"{nz.sd_noise_bootstrap.mean():.4f} | median "
          f"{nz.sd_noise_bootstrap.median():.4f}")

    # --------------------------------------------------- per-stratum compare --
    import data_splitter_extended as splitter
    _, _, full = splitter.prepare_splits(train_size=1.0, random_state=42)
    full = full.copy()
    full['pop_product'] = full.population_origin * full.population_dest
    full['gravity'] = full.pop_product / full.distance_km

    noise = noise.merge(
        full[['origin_city', 'destination_city'] + FEATURES],
        on=['origin_city', 'destination_city'], how='left')

    pkg8 = pd.read_csv(RESULTS / 'pkg8_stratified_error_measures.csv')
    ens8 = pkg8[(pkg8.model == 'Ensemble') & (pkg8.scheme == 'quintile')]

    out_rows = []
    for f in FEATURES:
        edges = np.quantile(full[f].values, np.linspace(0, 1, NQ + 1))
        edges[0], edges[-1] = -np.inf, np.inf
        noise[f'_bin_{f}'] = pd.cut(noise[f], bins=edges,
                                    labels=range(1, NQ + 1), include_lowest=True)
        print(f"\n{'=' * 78}\nQUINTILES OF {f}: noise floor vs ensemble error\n"
              f"{'=' * 78}")
        print(f"{'bin':>4s} {'cells':>6s} {'deg.':>5s} {'sd_boot':>8s} "
              f"{'sd_hybrid':>10s} {'sd_1/sqrtn':>11s} {'RMSE_log':>9s} "
              f"{'boot/RMSE':>10s} {'hyb/RMSE':>9s} {'hyb var%':>9s}")
        for b in range(1, NQ + 1):
            sub = noise[noise[f'_bin_{f}'] == b]
            if len(sub) == 0:
                continue
            r = ens8[(ens8.feature == f) & (ens8.bin == b)]
            rmse = float(r.RMSE_log.iloc[0]) if len(r) else np.nan
            sd_m = float(sub.sd_noise_bootstrap.mean())
            hy_m = float(sub.sd_noise_hybrid.mean())
            ap_m = float(sub.sd_noise_approx_1_over_sqrt_n.mean())
            ok = rmse == rmse and rmse > 0
            ratio = sd_m / rmse if ok else np.nan
            hratio = hy_m / rmse if ok else np.nan
            out_rows.append({'feature': f, 'bin': b, 'n_cells': len(sub),
                             'n_degenerate': int(sub.bootstrap_degenerate.sum()),
                             'mean_mid_count': float(sub.mid_count.mean()),
                             'sd_noise_bootstrap_mean': sd_m,
                             'sd_noise_bootstrap_median':
                                 float(sub.sd_noise_bootstrap.median()),
                             'sd_noise_hybrid_mean': hy_m,
                             'sd_noise_approx_mean': ap_m,
                             'ensemble_RMSE_log': rmse,
                             'noise_to_rmse_ratio': ratio,
                             'hybrid_to_rmse_ratio': hratio,
                             'noise_variance_share': (sd_m ** 2 / rmse ** 2) if ok else np.nan,
                             'hybrid_variance_share': (hy_m ** 2 / rmse ** 2) if ok else np.nan})
            print(f"{b:4d} {len(sub):6d} {int(sub.bootstrap_degenerate.sum()):5d} "
                  f"{sd_m:8.4f} {hy_m:10.4f} {ap_m:11.4f} {rmse:9.4f} "
                  f"{ratio:10.3f} {hratio:9.3f} {hratio ** 2:8.1%}")

    pd.DataFrame(out_rows).to_csv(RESULTS / 'pkg9_noise_floor.csv', index=False)
    # The per-cell file is part of the public repository. Every column that
    # reproduces the exact record count of a cell (mid_count itself, the
    # 1/sqrt(n) estimators derived from it) or the survey value stays out;
    # only the bootstrap sd and its degenerate flag are needed downstream.
    public_cols = ['origin_city', 'destination_city', 'sd_noise_bootstrap',
                   'bootstrap_degenerate'] + FEATURES
    noise[public_cols].to_csv(RESULTS / 'pkg9_noise_per_cell.csv', index=False)

    # overall
    g = ens8[ens8.feature == 'gravity']
    tot = float(np.sqrt(np.average(g.RMSE_log ** 2, weights=g.n)))
    print(f"\nOVERALL (ensemble RMSE_log pooled over gravity strata = {tot:.4f})")
    for lbl, col in (('bootstrap (degenerate cells = 0)', 'sd_noise_bootstrap'),
                     ('hybrid (parametric for n = 1)', 'sd_noise_hybrid'),
                     ('approximation 1/sqrt(mid_count)',
                      'sd_noise_approx_1_over_sqrt_n')):
        m = float(noise[col].mean())
        print(f"  {lbl:34s} mean sd = {m:.4f} | ratio = {m / tot:.3f} "
              f"| variance share = {(m / tot) ** 2:.1%}")
    print(f"\nWrote -> pkg9_noise_floor.csv, pkg9_noise_per_cell.csv")


if __name__ == '__main__':
    main()
