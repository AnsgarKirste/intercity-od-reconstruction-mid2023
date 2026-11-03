"""
PACKAGE 6b - Figure 7 (bias_correction_scatter) rebuilt as TWO panels.

The published figure overlays survey observations (dots) and model imputations
(crosses) in a single panel, which makes the two populations hard to separate.
This version splits them into two panels that share identical axis limits and
an identical colour scale, so the regions each population occupies can be read
off directly.

  x = distance_km
  y = population product m_i * m_j
  colour = daily travel volume (log10 scale, shared normalisation)

The figure is built from the published matrix data/od_matrix_80x80.csv and
the population column of data/city_features.csv.

Style follows render_heatmaps_etrr.py: serif / Computer Modern, axis labels
18pt, ticks 15pt, colorbar label 17pt / ticks 14pt, PNG at 300 dpi.
"""
import sys
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATA, FIGURES, add_modules_to_path
add_modules_to_path()

FS_AXIS_LABEL, FS_TICK_LABEL = 18, 15
FS_CBAR_LABEL, FS_CBAR_TICK = 17, 14
FS_PANEL = 18
DPI = 300

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "cm",
    "axes.unicode_minus": False,
})


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    pub = pd.read_csv(DATA / 'od_matrix_80x80.csv')

    cf = pd.read_csv(DATA / 'city_features.csv')
    pop = dict(zip(cf.city, cf.population))
    pub['pop_product'] = [pop[o] * pop[d] for o, d in
                          zip(pub.origin_city, pub.destination_city)]

    obs = pub[pub.source == 'observed']
    imp = pub[pub.source != 'observed']

    print("=" * 70)
    print("PACKAGE 6b - BIAS CORRECTION SCATTER, TWO PANELS")
    print("=" * 70)
    print(f"observed: {len(obs)}   imputed (incl. reverse): {len(imp)}")

    vmin = max(min(obs.demand.min(), imp.demand.min()), 1e-2)
    vmax = max(obs.demand.max(), imp.demand.max())
    norm = LogNorm(vmin=vmin, vmax=vmax)
    xlim = (pub.distance_km.min() * 0.9, pub.distance_km.max() * 1.05)
    ylim = (pub.pop_product.min() * 0.8, pub.pop_product.max() * 1.25)
    print(f"shared colour scale: {vmin:.3g} .. {vmax:.3g} trips/day (log)")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.8), dpi=150, sharey=True)
    panels = [(axes[0], obs, 'o', '(a) Observed (survey)'),
              (axes[1], imp, 'X', '(b) Imputed (model)')]
    for ax, d, marker, title in panels:
        sc = ax.scatter(d.distance_km, d.pop_product, c=d.demand, norm=norm,
                        cmap='viridis', marker=marker, s=22,
                        linewidths=0.3, edgecolors='none', alpha=0.85)
        ax.set_yscale('log')
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel('Distance (km)', fontsize=FS_AXIS_LABEL)
        ax.tick_params(axis='both', labelsize=FS_TICK_LABEL)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax.set_title(title, fontsize=FS_PANEL, pad=10)
    axes[0].set_ylabel(r'Population product $m_i\,m_j$', fontsize=FS_AXIS_LABEL)

    cbar = fig.colorbar(sc, ax=axes, shrink=0.88, aspect=18, extend='both',
                        pad=0.02)
    cbar.set_label('Daily travel volume', fontsize=FS_CBAR_LABEL)
    cbar.ax.tick_params(labelsize=FS_CBAR_TICK)

    p = FIGURES / 'bias_correction_scatter_2panel.png'
    plt.savefig(p, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\nWrote -> {p}")

    for name, d in (('observed', obs), ('imputed', imp)):
        print(f"  {name:9s} distance median {d.distance_km.median():7.1f} km | "
              f"pop_product median {d.pop_product.median():.3g} | "
              f"demand median {d.demand.median():8.1f}")


if __name__ == '__main__':
    main()
