"""
PACKAGE 7 - Publication dataset: results/od_matrix_80x80.csv

All 6320 directed city pairs with:
  origin_city, destination_city, distance_km,
  demand           final reconstructed demand
  source           observed / reverse / imputed
  reliability      Reconstruction Reliability Index per cell
  mid_count_class  0 / 1-4 / 5-9 / >=10

Deliberately EXCLUDED to avoid re-identification of thin survey cells:
exact mid_count values and average_weight.

source / reliability follow the confidence-score framework of the submitted
version of the article (since withdrawn; see pkg12_error_intervals.py):
  observed  both directions available in the survey  -> R2 = 1.000
  reverse   only the reverse direction observed      -> R2 = 0.795
  imputed   neither direction observed               -> R2 = 0.554
The global confidence score C = sum_s p_s * R2_s is recomputed here and
checked against the published value C = 0.68.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import RESULTS, add_modules_to_path
add_modules_to_path()

RELIABILITY = {'observed': 1.000, 'reverse': 0.795, 'imputed': 0.554}


def mid_count_class(n):
    if n <= 0:
        return '0'
    if n <= 4:
        return '1-4'
    if n <= 9:
        return '5-9'
    return '>=10'


def main():
    import data_splitter_extended as splitter
    _, _, full = splitter.prepare_splits(train_size=1.0, random_state=42)
    full = full.copy()

    imp = pd.read_csv(RESULTS / 'final_imputed_matrix.csv')
    imp_map = dict(zip(zip(imp.origin_city, imp.destination_city), imp.predicted_flow))

    observed_set = set(zip(full.loc[full.mid_count > 0, 'origin_city'],
                           full.loc[full.mid_count > 0, 'destination_city']))

    src, dem = [], []
    for o, d, mc, ws in zip(full.origin_city, full.destination_city,
                            full.mid_count, full.weighted_sum):
        if mc > 0:
            src.append('observed')
            dem.append(float(ws))
        else:
            src.append('reverse' if (d, o) in observed_set else 'imputed')
            dem.append(float(imp_map.get((o, d), np.nan)))

    out = pd.DataFrame({
        'origin_city': full.origin_city.values,
        'destination_city': full.destination_city.values,
        'distance_km': full.distance_km.values,
        'demand': dem,
        'source': src,
        'reliability': [RELIABILITY[s] for s in src],
        'mid_count_class': [mid_count_class(n) for n in full.mid_count],
    })

    print("=" * 70)
    print("PACKAGE 7 - PUBLICATION DATASET")
    print("=" * 70)
    assert out.demand.notna().all(), "missing demand values"
    assert len(out) == 6320, f"expected 6320 rows, got {len(out)}"
    assert 'mid_count' not in out.columns and 'average_weight' not in out.columns

    print(f"rows: {len(out)}  columns: {list(out.columns)}\n")
    shares = out.source.value_counts()
    print(f"{'source':10s} {'n':>6s} {'share':>8s} {'reliability':>12s} "
          f"{'paper share':>12s}")
    paper = {'observed': 0.261, 'reverse': 0.050, 'imputed': 0.689}
    for s in ('observed', 'reverse', 'imputed'):
        p = shares[s] / len(out)
        print(f"{s:10s} {shares[s]:6d} {p:8.1%} {RELIABILITY[s]:12.3f} "
              f"{paper[s]:12.1%}")

    C = sum(shares[s] / len(out) * RELIABILITY[s] for s in RELIABILITY)
    print(f"\nGlobal confidence score C = {C:.4f}   (paper: 0.68)")

    print(f"\nmid_count_class distribution:")
    for k, v in out.mid_count_class.value_counts().reindex(
            ['0', '1-4', '5-9', '>=10']).items():
        print(f"  {k:5s} {v:6d}  ({v / len(out):5.1%})")

    print(f"\ndemand summary by source:")
    print(out.groupby('source')['demand'].describe()[
        ['count', 'min', '25%', '50%', '75%', 'max']].to_string())

    p = RESULTS / 'od_matrix_80x80.csv'
    out.to_csv(p, index=False)
    print(f"\nWrote -> {p}")

    # ---------------------------------------------------------- dictionary --
    dd = f"""# Data dictionary - `od_matrix_80x80.csv`

Reconstructed intercity origin-destination demand matrix for 80 German cities,
derived from the *Mobilitaet in Deutschland* (MiD) 2023 household travel survey
and a weighted model ensemble.

One row per **directed** city pair. 80 cities x 79 destinations = **6320 rows**.
Intra-city pairs (i = j) are not part of the matrix.

| Column | Type | Unit | Description |
|---|---|---|---|
| `origin_city` | string | - | Name of the origin city. |
| `destination_city` | string | - | Name of the destination city. |
| `distance_km` | float | kilometres | Great-circle distance between the two city centroids. |
| `demand` | float | trips per day | Reconstructed daily travel volume from origin to destination. For `source = observed` this is the survey-weighted trip count; otherwise it is the ensemble prediction. |
| `source` | category | - | Provenance of `demand`; see below. |
| `reliability` | float | R^2, range 0-1 | Reconstruction Reliability Index of this cell; see below. |
| `mid_count_class` | category | survey records | Binned number of underlying MiD survey records: `0`, `1-4`, `5-9`, `>=10`. |

## `source`

| Value | n | Share | Meaning |
|---|---|---|---|
| `observed` | {shares['observed']} | {shares['observed'] / len(out):.1%} | The pair appears in the survey; `demand` is the survey-weighted value. |
| `reverse` | {shares['reverse']} | {shares['reverse'] / len(out):.1%} | The pair itself is unobserved, but the opposite direction is observed. `demand` is still the ensemble prediction; only the reliability differs. |
| `imputed` | {shares['imputed']} | {shares['imputed'] / len(out):.1%} | Neither direction observed; `demand` is entirely model-based. |

## `reliability`

The Reconstruction Reliability Index is the cross-validated Log-R^2 associated
with the provenance class, not a per-cell uncertainty estimate. Every cell of a
class carries the same value:

| `source` | `reliability` | Origin of the value |
|---|---|---|
| `observed` | 1.000 | Survey measurement, taken as reference. |
| `reverse` | 0.795 | Log-R^2 of the models on validation pairs whose reverse flow is known. |
| `imputed` | 0.554 | Cross-validated Log-R^2 of the weighted ensemble. |

The global confidence score aggregates them as `C = sum_s p_s * R2_s`, where
`p_s` is the share of pairs in class `s`. For this matrix **C = {C:.3f}**.

Caveat for downstream use: `reliability` is a class-level average. Performance
is not uniform within a class - see `pkg1_stratified_log_r2.csv`, where Log-R^2
of the ensemble falls to near zero in the lowest gravity quintile, which is
precisely where most `imputed` pairs lie.

## Deliberate omissions

Exact `mid_count` values and `average_weight` are **not** published. Cells based
on very few survey records could otherwise narrow down individual respondents.
`mid_count_class` retains the information needed to judge data density without
exposing exact counts.

## Units

`demand` is in trips per day in the same weighting as the MiD 2023 survey
expansion factors. `distance_km` is in kilometres. `reliability` is a
dimensionless R^2-type quantity in [0, 1].
"""
    dp = RESULTS / 'data_dictionary.md'
    dp.write_text(dd, encoding='utf-8')
    print(f"Wrote -> {dp}")


if __name__ == '__main__':
    main()
