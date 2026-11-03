"""
Renders the R2 heatmaps of the article with consistent font sizes and a
serif style matching the body text.

Layout: one panel per model, sized for a subfigure grid on an A4 page.

Reads:  results/detailed_results.csv
Writes: results/figures/heatmaps_etrr/

Usage:
    python render_heatmaps_etrr.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import RESULTS, FIGURES


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.interpolate import griddata

# =============================================================================
# CONFIGURATION
# =============================================================================
CSV_PATH = RESULTS / "detailed_results.csv"
OUTPUT_DIR = FIGURES / "heatmaps_etrr"

# Models shown in the figure; the order is the panel order.
MODELS_FOR_PAPER = [
    "Extended Features",       # (a) Extended Gravity Model
    "With Interactions",       # (b) Extended Gravity with Interaction
    "Random Forest",           # (c) Random Forest
    "XGBoost",                 # (d) XGBoost
    "Poisson Regression",      # (e) Poisson Regression
    "Gaussian Process",        # (f) Gaussian Process
]

EXPERIMENT_TYPE = "combined_3d"

# -----------------------------------------------------------------------------
# Font sizes, enlarged for subfigures on an A4 page
# -----------------------------------------------------------------------------
FS_AXIS_LABEL = 18    # x/y-Label
FS_TICK_LABEL = 15    # tick numbers
FS_CBAR_LABEL = 17    # Colorbar-Label
FS_CBAR_TICK  = 14    # colorbar tick numbers

# Color scale, shared by all panels
VMIN, VMAX = -0.1, 0.6

# Figure size per heatmap
FIGSIZE = (7.5, 5.5)

# Colorbar thickness: a smaller aspect gives a thicker bar
CBAR_ASPECT = 12      # thicker colorbar than the default 20
CBAR_SHRINK = 0.85    # uses almost the full height

DPI = 300

# -----------------------------------------------------------------------------
# Serif face, regular weight, to match the body text of the article
# -----------------------------------------------------------------------------
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "cm",
    "axes.unicode_minus": False,
})


def render_single_heatmap(model_data: pd.DataFrame,
                          model_name: str,
                          output_dir: Path,
                          show_title: bool = False) -> Path:
    """Render one heatmap for one model."""
    if "n_total" not in model_data.columns:
        model_data = model_data.copy()
        model_data["n_total"] = model_data["n_train"] + model_data["n_val"]

    grouped = (model_data
               .groupby(["n_total", "train_size"])["r_squared"]
               .mean()
               .reset_index())

    x = grouped["n_total"].values
    y = grouped["train_size"].values * 100
    z = grouped["r_squared"].values

    xi = np.linspace(x.min(), x.max(), 100)
    yi = np.linspace(y.min(), y.max(), 100)
    Xi, Yi = np.meshgrid(xi, yi)
    Zi = griddata((x, y), z, (Xi, Yi), method="cubic")

    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=150)

    heatmap = ax.pcolormesh(Xi, Yi, Zi, cmap="viridis",
                            shading="auto", vmin=VMIN, vmax=VMAX)

    # Axis labels, regular weight
    ax.set_xlabel("Total Available Samples", fontsize=FS_AXIS_LABEL)
    ax.set_ylabel("Train Split (%)", fontsize=FS_AXIS_LABEL)

    # Tick-Labels
    ax.tick_params(axis="both", labelsize=FS_TICK_LABEL)

    if show_title:
        ax.set_title(f"R$^2$ Performance Heatmap: {model_name}",
                     fontsize=FS_AXIS_LABEL, pad=12)

    # Colorbar, thicker with larger labels
    cbar = fig.colorbar(heatmap, ax=ax,
                        shrink=CBAR_SHRINK, aspect=CBAR_ASPECT,
                        extend="both")
    cbar.set_label("R$^2$ Score", fontsize=FS_CBAR_LABEL)
    cbar.ax.tick_params(labelsize=FS_CBAR_TICK)

    ax.invert_yaxis()
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5, color="white")

    plt.tight_layout()

    safe_name = (model_name.replace(" ", "_")
                          .replace("(", "")
                          .replace(")", "")
                          .replace("+", "plus"))
    out_path = output_dir / f"heatmap_{safe_name}_etrr.png"
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close()
    return out_path


def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"CSV not found: {CSV_PATH}\n"
            f"Expected it in the results directory of this repository."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Reading {CSV_PATH}")
    results_df = pd.read_csv(CSV_PATH)
    print(f"  -> {len(results_df)} rows loaded.")

    if "experiment_type" in results_df.columns:
        before = len(results_df)
        results_df = results_df[results_df["experiment_type"] == EXPERIMENT_TYPE]
        print(f"  -> {len(results_df)}/{before} rows after filtering "
              f"experiment_type=='{EXPERIMENT_TYPE}'")

    available_models = sorted(results_df["model_name"].unique())
    print(f"\nModels available in the CSV: {available_models}")
    print(f"Models used in the article: {MODELS_FOR_PAPER}")

    print("\n--- Rendering heatmaps ---")
    rendered = []
    for model_name in MODELS_FOR_PAPER:
        model_data = results_df[results_df["model_name"] == model_name]
        if model_data.empty:
            print(f"  [WARNING] no data for '{model_name}' "
                  f"-- skipped.")
            continue
        out = render_single_heatmap(model_data, model_name, OUTPUT_DIR,
                                    show_title=False)
        print(f"  Saved: {out}")
        rendered.append(out)

    print(f"\nDone. {len(rendered)} heatmaps in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
