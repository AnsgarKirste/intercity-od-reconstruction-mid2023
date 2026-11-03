"""
PACKAGE 3 - Residual analysis in log space.

Residual definition (same space in which the models are fitted and scored):

    r = log(y + 1e-6) - log(max(yhat, 1e-6))

r > 0 means the model UNDER-predicts the observed flow, r < 0 means it
OVER-predicts. Residuals are binned into deciles of four covariates
(distance_km, gravity, population product, and the model's own predicted
value) and the bin mean, standard deviation and count are reported.

Outputs: pkg3_residual_bins.csv and pkg3_residuals.png
Figure style follows render_heatmaps_etrr.py (serif/Computer Modern,
axis labels 18pt, ticks 15pt, 300 dpi).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import RESULTS, FIGURES, add_modules_to_path
add_modules_to_path()

EPS = 1e-6
MODELS = ['Gravity_extended', 'Gravity Interaction', 'XGBoost', 'Random Forest',
          'Gaussian Process', 'UO', 'Radiation']
PINNED_W = {'Gravity_extended': 0.0988, 'Gravity Interaction': 0.1198,
            'XGBoost': 0.4385, 'Random Forest': 0.3129, 'Gaussian Process': 0.0301}
# Line styling. A fixed categorical palette; viridis is deliberately avoided
# here because it is the sequential scale for magnitudes elsewhere in the
# article (heatmaps, scatter) and separates poorly as a categorical palette.
# Each model also gets its own marker so the figure survives greyscale printing.
# The ensemble is the statement of the figure and is drawn heavier.
PLOT_STYLE = [
    # key                  label                 colour     marker  lw   ms  z
    ('Gravity_extended',  'Gravity, extended',  '#00549F',  's',   1.2,  5, 2),
    ('XGBoost',           'XGBoost',            '#CC071E',  '^',   1.2,  5, 2),
    ('Random Forest',     'Random Forest',      '#F6A800',  'D',   1.2,  4.5, 2),
    ('Gaussian Process',  'Gaussian Process',   '#006165',  'v',   1.2,  5, 2),
    ('Ensemble',          'Ensemble',           '#000000',  'o',   2.2,  7, 5),
]
PLOT_MODELS = [k for k, *_ in PLOT_STYLE]

COVARIATES = [('distance_km', 'Distance (km)', False),
              ('gravity', r'Gravity $m_i m_j / d_{ij}$', True),
              ('pop_product', r'Population product $m_i m_j$', True),
              ('predicted', 'Predicted flow', True)]

FS_AXIS_LABEL, FS_TICK_LABEL, FS_LEGEND, DPI = 18, 15, 15, 300
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "cm",
    "axes.unicode_minus": False,
})


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RESULTS / 'oof_predictions.csv')
    df['Pred_Ensemble'] = sum(df[f'Pred_{m}'] * w for m, w in PINNED_W.items())
    df['pop_product'] = df['population_i'] * df['population_j']
    names = MODELS + ['Ensemble']

    print("=" * 78)
    print("PACKAGE 3 - LOG-SPACE RESIDUAL ANALYSIS")
    print("=" * 78)
    print("r = log(y + 1e-6) - log(max(yhat, 1e-6));  r > 0 = under-prediction\n")

    log_y = np.log(df['True_Flow'].values + EPS)
    rows = []
    for m in names:
        pred = df[f'Pred_{m}'].values
        r = log_y - np.log(np.maximum(pred, EPS))
        df[f'res_{m}'] = r
        print(f"{m:22s} mean {r.mean():+.4f}  sd {r.std(ddof=1):.4f}  "
              f"median {np.median(r):+.4f}")

        for cov, _, _ in COVARIATES:
            x = pred if cov == 'predicted' else df[cov].values
            edges = np.quantile(x, np.linspace(0, 1, 11))
            edges[0], edges[-1] = -np.inf, np.inf
            b = pd.cut(x, bins=edges, labels=range(1, 11), include_lowest=True)
            for k in range(1, 11):
                sel = (b == k)
                if sel.sum() == 0:
                    continue
                rows.append({'model': m, 'covariate': cov, 'bin': k,
                             'x_lo': float(np.min(x[sel])),
                             'x_hi': float(np.max(x[sel])),
                             'x_mid': float(np.median(x[sel])),
                             'n': int(sel.sum()),
                             'residual_mean': float(r[sel].mean()),
                             'residual_sd': float(r[sel].std(ddof=1)),
                             'residual_median': float(np.median(r[sel]))})

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / 'pkg3_residual_bins.csv', index=False)

    # ------------------------------------------------------------- figure --
    fig, axes = plt.subplots(2, 2, figsize=(15, 11.0), dpi=150)
    handles, labels = [], []
    for ax, (cov, label, logx) in zip(axes.ravel(), COVARIATES):
        ax.axhline(0, color='0.3', linestyle='--', linewidth=1.2, zorder=1)
        for key, leg, colour, marker, lw, ms, z in PLOT_STYLE:
            s = out[(out.model == key) & (out.covariate == cov)]
            ln, = ax.plot(s.x_mid, s.residual_mean, linestyle='-',
                          color=colour, marker=marker, label=leg,
                          linewidth=lw, markersize=ms,
                          markerfacecolor=colour, markeredgecolor=colour,
                          zorder=z)
            if ax is axes[0, 0]:
                handles.append(ln)
                labels.append(leg)
        ax.set_xlabel(label, fontsize=FS_AXIS_LABEL)
        ax.set_ylabel('Mean log residual', fontsize=FS_AXIS_LABEL)
        ax.tick_params(axis='both', labelsize=FS_TICK_LABEL)
        if logx:
            ax.set_xscale('log')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5, zorder=0)

    # one-row legend underneath the whole figure
    fig.legend(handles, labels, fontsize=FS_LEGEND, ncol=len(PLOT_STYLE),
               loc='lower center', bbox_to_anchor=(0.5, 0.0),
               frameon=False, handlelength=2.6, columnspacing=2.0)
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    p = FIGURES / 'pkg3_residuals.png'
    plt.savefig(p, dpi=DPI, bbox_inches='tight')
    plt.close()

    print(f"\nEnsemble residual mean by distance decile:")
    s = out[(out.model == 'Ensemble') & (out.covariate == 'distance_km')]
    for _, q in s.iterrows():
        print(f"  decile {int(q['bin']):2d}  {q['x_lo']:6.1f}-{q['x_hi']:6.1f} km  "
              f"n={int(q['n']):4d}  mean residual {q['residual_mean']:+.4f}")

    print(f"\nWrote -> pkg3_residual_bins.csv, {p}")


if __name__ == '__main__':
    main()
