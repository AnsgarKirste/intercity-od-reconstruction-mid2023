"""
Results Visualizer - Generate plots and reports for gravity model experiments

This module provides visualization functions for analyzing model performance
across different training set sizes, comparing multiple models and weight strategies.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import RESULTS, add_modules_to_path
add_modules_to_path()

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def generate_report(all_results: list):
    """
    Generate visualization and summary report from experiment results.

    Args:
        all_results: List of dictionaries, each containing results from one experiment
    """
    # Convert results list to DataFrame for easier analysis
    results_df = pd.DataFrame(all_results)

    output_dir = RESULTS
    output_dir.mkdir(parents=True, exist_ok=True)

    has_weight_strategies = 'weight_strategy' in results_df.columns
    has_multiple_models = 'model_name' in results_df.columns
    experiment_type = results_df.get('experiment_type', pd.Series(['train_size'])).iloc[0] if 'experiment_type' in results_df.columns else 'train_size'

    if experiment_type == 'combined_3d':
        # Combined experiment: 3D surface plot
        plot_3d_surface_per_model(results_df, output_dir)
    elif experiment_type == 'data_availability':
        # Data availability experiment: plot R² vs data availability %
        plot_data_availability_per_model(results_df, output_dir)

        # Also plot comparison (All models in one graph)
        plot_data_availability_comparison(results_df, output_dir)
    elif has_weight_strategies and has_multiple_models:
        # Original: plot R² vs training size with weight strategies
        plot_weight_strategies_per_model(results_df, output_dir)

        # Also plot comparison of models for each weight strategy
        plot_model_comparison(results_df, output_dir)
    else:
        # Fallback to original visualization
        plot_r2_vs_training_size(results_df, output_dir)

        # Also ensure comparison plot is generated if we have multiple models but no weight strategies explicit
        if has_multiple_models:
             plot_model_comparison(results_df, output_dir)

    csv_file = output_dir / 'detailed_results.csv'
    results_df.to_csv(csv_file, index=False)
    print(f"  Saved detailed results to: {csv_file}")

    generate_summary_text(results_df, output_dir)

    print(f"\nAll results saved to: {output_dir}")


def plot_3d_surface_per_model(results_df: pd.DataFrame, output_dir: Path):
    """
    Create one 2D heatmap per model showing R² as color:
    X-axis: Total Available Samples (n_total)
    Y-axis: Train/Val Split Ratio (%)
    Color: R² Score

    Args:
        results_df: DataFrame with all experiment results
        output_dir: Directory to save the plots
    """
    from scipy.interpolate import griddata

    model_names = results_df['model_name'].unique()

    for model_name in model_names:
        model_data = results_df[results_df['model_name'] == model_name]

        # Group by (n_total, train_size) and calculate mean R²
        # Note: If n_total is missing (old results), fallback to n_train + n_val if possible
        if 'n_total' not in model_data.columns:
            model_data['n_total'] = model_data['n_train'] + model_data['n_val']

        grouped = model_data.groupby(['n_total', 'train_size'])['r_squared'].mean().reset_index()

        x = grouped['n_total'].values
        y = grouped['train_size'].values * 100  # Convert to percentage
        z = grouped['r_squared'].values

        xi = np.linspace(x.min(), x.max(), 100)
        yi = np.linspace(y.min(), y.max(), 100)
        Xi, Yi = np.meshgrid(xi, yi)

        # Interpolate Z values onto grid
        Zi = griddata((x, y), z, (Xi, Yi), method='cubic')

        fig, ax = plt.subplots(figsize=(12, 8), dpi=150)

        # Fixed color range for comparability
        # Outliers will be saturated at the ends of the colormap
        vmin, vmax = -0.1, 0.6

        heatmap = ax.pcolormesh(Xi, Yi, Zi, cmap='viridis', shading='auto', vmin=vmin, vmax=vmax)

        # Also plot the actual data points
        #scatter = ax.scatter(x, y, c=z, cmap='viridis', s=80, edgecolors='white',
        #                    linewidth=1.5, zorder=5, vmin=vmin, vmax=vmax)

        # Labels
        ax.set_xlabel('Total Available Samples', fontsize=14, fontweight='bold')
        ax.set_ylabel('Train Split (%)', fontsize=14, fontweight='bold')

        # Title
        title = f'R² Performance Heatmap: {model_name}'
        ax.set_title(title, fontsize=16, fontweight='bold', pad=15)

        cbar = fig.colorbar(heatmap, ax=ax, shrink=0.8, aspect=20, extend='both')
        cbar.set_label('R² Score', fontsize=12, fontweight='bold')

        # Reverse Y-axis (higher train split at top)
        ax.invert_yaxis()

        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5, color='white')

        # Tight layout
        plt.tight_layout()

        safe_model_name = model_name.replace(' ', '_').replace('(', '').replace(')', '').replace('+', 'plus')
        plot_file = output_dir / f'heatmap_{safe_model_name}.png'
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"  Saved heatmap for {model_name}: {plot_file}")


def plot_data_availability_per_model(results_df: pd.DataFrame, output_dir: Path):
    """
    Create one plot per model showing the effect of data availability with different weight strategies.
    X-axis: Number of Training Samples (absolute)
    Y-axis: R² Score

    Args:
        results_df: DataFrame with all experiment results
        output_dir: Directory to save the plots
    """
    model_names = results_df['model_name'].unique()
    weight_strategies = results_df['weight_strategy'].unique()

    # Define colors and markers for different weight strategies
    strategy_styles = {
        'none': {'color': 'steelblue', 'marker': 'o', 'label': 'No Weighting'},
        'linear': {'color': 'darkgreen', 'marker': 's', 'label': 'Linear Weighting'},
        'sqrt': {'color': 'crimson', 'marker': '^', 'label': 'Sqrt Weighting'},
        'log': {'color': 'darkorange', 'marker': 'D', 'label': 'Log Weighting'}
    }

    for model_name in model_names:
        model_data = results_df[results_df['model_name'] == model_name]

        fig, ax = plt.subplots(figsize=(14, 8), dpi=150)

        for strategy in weight_strategies:
            strategy_data = model_data[model_data['weight_strategy'] == strategy]

            # Group by n_train (absolute number of training samples) and calculate mean and std of R²
            grouped = strategy_data.groupby('n_train')['r_squared'].agg(['mean', 'std', 'count'])

            n_train_values = grouped.index.values
            r2_means = grouped['mean'].values
            r2_stds = grouped['std'].values

            style = strategy_styles.get(strategy, {'color': 'gray', 'marker': 'o', 'label': strategy})

            ax.errorbar(
                n_train_values,
                r2_means,
                yerr=r2_stds,
                fmt=style['marker'],
                markersize=7,
                capsize=4,
                capthick=1.5,
                color=style['color'],
                ecolor=style['color'],
                label=f"{style['label']} (Mean ± Std)",
                alpha=0.7,
                linewidth=1.5
            )

            # Add best fit line (3rd degree polynomial)
            if len(n_train_values) > 3:
                coefficients = np.polyfit(n_train_values, r2_means, deg=3)
                polynomial = np.poly1d(coefficients)

                x_smooth = np.linspace(n_train_values.min(), n_train_values.max(), 100)
                y_smooth = polynomial(x_smooth)

                ax.plot(
                    x_smooth,
                    y_smooth,
                    '-',
                    linewidth=2,
                    color=style['color'],
                    alpha=0.5
                )

        # Formatting
        ax.set_xlabel('Number of Training Samples', fontsize=14, fontweight='bold')
        ax.set_ylabel('R² Score (log scale)', fontsize=14, fontweight='bold')

        title = f'Training Data Size Effect: {model_name}'
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)

        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)

        # Set x-axis limits
        all_n_train = model_data['n_train'].unique()
        ax.set_xlim(all_n_train.min() - 20, all_n_train.max() + 20)

        ax.legend(loc='best', fontsize=11, framealpha=0.95, ncol=2)

        # Tight layout to prevent label cutoff
        plt.tight_layout()

        safe_model_name = model_name.replace(' ', '_').replace('(', '').replace(')', '').replace('+', 'plus')
        plot_file = output_dir / f'data_availability_{safe_model_name}.png'
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"  Saved data availability plot for {model_name}: {plot_file}")


def plot_data_availability_comparison(results_df: pd.DataFrame, output_dir: Path):
    """
    Create comparison plots showing R² vs training data size for ALL models in one graph.
    Generates one plot per weight strategy found in the results.

    Args:
        results_df: DataFrame with all experiment results
        output_dir: Directory to save the plots
    """
    if 'model_name' not in results_df.columns:
        return

    weight_strategies = results_df['weight_strategy'].unique() if 'weight_strategy' in results_df.columns else ['none']

    colors = ['steelblue', 'darkgreen', 'crimson', 'purple', 'darkorange', 'gold', 'teal', 'brown']

    for strategy in weight_strategies:
        if 'weight_strategy' in results_df.columns:
            strategy_data = results_df[results_df['weight_strategy'] == strategy]
        else:
            strategy_data = results_df

        if len(strategy_data) == 0:
            continue

        fig, ax = plt.subplots(figsize=(14, 9), dpi=150)

        model_names = strategy_data['model_name'].unique()

        for idx, model_name in enumerate(model_names):
            model_data = strategy_data[strategy_data['model_name'] == model_name]

            # Group by n_train (absolute number of training samples)
            grouped = model_data.groupby('n_train')['r_squared'].agg(['mean', 'std'])

            n_train_values = grouped.index.values
            r2_means = grouped['mean'].values
            r2_stds = grouped['std'].values

            color = colors[idx % len(colors)]

            ax.errorbar(
                n_train_values,
                r2_means,
                yerr=r2_stds,
                fmt='o-', # Points connected by lines
                markersize=14,
                capsize=6,
                capthick=2,
                linewidth=4.0,
                color=color,
                label=f'{model_name}',
                alpha=0.85
            )

        # Formatting
        ax.set_xlabel('Number of Training Samples', fontsize=34, fontweight='bold')
        ax.set_ylabel('R² Score (log scale)', fontsize=34, fontweight='bold')

        # Increase tick label size
        ax.tick_params(axis='both', labelsize=32)

        # Shift y-label slightly down
        ax.yaxis.set_label_coords(-0.12, 0.45)

        # title = f'Data Availability: Model Comparison (Weight Strategy: {strategy})'
        # if 'none' in str(strategy) and len(weight_strategies) == 1:
        #      title = 'Analysis of Training Data Size Effect on Model Performance'

        # ax.set_title(title, fontsize=18, fontweight='bold', pad=20)

        ax.grid(True, alpha=0.3, linestyle='--', linewidth=1.5)

        # Set x-axis limits
        all_n_train = strategy_data['n_train'].unique()
        ax.set_xlim(all_n_train.min() - 50, all_n_train.max() + 50)

        ax.legend(
            loc='upper center',
            bbox_to_anchor=(0.5, -0.2),
            fontsize=32,
            framealpha=0.95,
            shadow=True,
            ncol=1
        )

        # Tight layout
        plt.tight_layout()

        filename = f'data_availability_comparison_{strategy}.png'
        plot_file = output_dir / filename
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        # The unweighted variant is the panel used in the article (Figure 4b)
        if strategy == 'none':
            article_file = output_dir / 'gravityModel_dataAvailability_Comparison.png'
            plt.savefig(article_file, dpi=300, bbox_inches='tight')
            print(f"  Saved article figure: {article_file}")
        plt.close()
        print(f"  Saved data availability comparison plot: {plot_file}")


def plot_weight_strategies_per_model(results_df: pd.DataFrame, output_dir: Path):
    """
    Create one plot per model showing the effect of different weight strategies.

    Args:
        results_df: DataFrame with all experiment results
        output_dir: Directory to save the plots
    """
    model_names = results_df['model_name'].unique()
    weight_strategies = results_df['weight_strategy'].unique()

    # Define colors and markers for different weight strategies
    strategy_styles = {
        'none': {'color': 'steelblue', 'marker': 'o', 'label': 'No Weighting'},
        'linear': {'color': 'darkgreen', 'marker': 's', 'label': 'Linear Weighting'},
        'sqrt': {'color': 'crimson', 'marker': '^', 'label': 'Sqrt Weighting'},
        'log': {'color': 'darkorange', 'marker': 'D', 'label': 'Log Weighting'}
    }

    for model_name in model_names:
        model_data = results_df[results_df['model_name'] == model_name]

        fig, ax = plt.subplots(figsize=(14, 8), dpi=150)

        for strategy in weight_strategies:
            strategy_data = model_data[model_data['weight_strategy'] == strategy]

            # Group by training size and calculate mean and std of R²
            grouped = strategy_data.groupby('train_size')['r_squared'].agg(['mean', 'std', 'count'])

            train_sizes = grouped.index.values
            train_percentages = train_sizes * 100  # Convert to percentages
            r2_means = grouped['mean'].values
            r2_stds = grouped['std'].values

            style = strategy_styles.get(strategy, {'color': 'gray', 'marker': 'o', 'label': strategy})

            ax.errorbar(
                train_percentages,
                r2_means,
                yerr=r2_stds,
                fmt=style['marker'],
                markersize=7,
                capsize=4,
                capthick=1.5,
                color=style['color'],
                ecolor=style['color'],
                label=f"{style['label']} (Mean ± Std)",
                alpha=0.7,
                linewidth=1.5
            )

            # Add best fit line (2nd degree polynomial)
            if len(train_percentages) > 2:  # Need at least 3 points for 2nd degree
                coefficients = np.polyfit(train_percentages, r2_means, deg=3)
                polynomial = np.poly1d(coefficients)

                x_smooth = np.linspace(train_percentages.min(), train_percentages.max(), 100)
                y_smooth = polynomial(x_smooth)

                ax.plot(
                    x_smooth,
                    y_smooth,
                    '-',
                    linewidth=2,
                    color=style['color'],
                    alpha=0.5
                )

        # Formatting
        ax.set_xlabel('Training Set Size (%)', fontsize=14, fontweight='bold')
        ax.set_ylabel('R² Score (log scale)', fontsize=14, fontweight='bold')

        title = f'Weight Strategy Comparison: {model_name}'
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)

        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)

        # Set x-axis limits
        all_train_percentages = model_data['train_size'].unique() * 100
        ax.set_xlim(all_train_percentages.min() - 3, all_train_percentages.max() + 3)

        ax.legend(loc='best', fontsize=11, framealpha=0.95, ncol=2)

        # Tight layout to prevent label cutoff
        plt.tight_layout()

        safe_model_name = model_name.replace(' ', '_').replace('(', '').replace(')', '').replace('+', 'plus')
        plot_file = output_dir / f'weight_strategies_{safe_model_name}.png'
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"  Saved weight strategy plot for {model_name}: {plot_file}")


def plot_model_comparison(results_df: pd.DataFrame, output_dir: Path):
    """
    Create comparison plots showing R² vs training set size for ALL models in one graph.
    Generates one plot per weight strategy found in the results.

    Args:
        results_df: DataFrame with all experiment results
        output_dir: Directory to save the plots
    """
    if 'model_name' not in results_df.columns:
        return

    weight_strategies = results_df['weight_strategy'].unique() if 'weight_strategy' in results_df.columns else ['none']

    colors = ['steelblue', 'darkgreen', 'crimson', 'purple', 'darkorange', 'gold', 'teal', 'brown']

    for strategy in weight_strategies:
        if 'weight_strategy' in results_df.columns:
            strategy_data = results_df[results_df['weight_strategy'] == strategy]
        else:
            strategy_data = results_df

        if len(strategy_data) == 0:
            continue

        fig, ax = plt.subplots(figsize=(14, 9), dpi=150)

        model_names = strategy_data['model_name'].unique()

        for idx, model_name in enumerate(model_names):
            model_data = strategy_data[strategy_data['model_name'] == model_name]

            # Group by training size
            grouped = model_data.groupby('train_size')['r_squared'].agg(['mean', 'std'])

            train_sizes = grouped.index.values
            train_percentages = train_sizes * 100
            r2_means = grouped['mean'].values
            r2_stds = grouped['std'].values

            color = colors[idx % len(colors)]

            ax.errorbar(
                train_percentages,
                r2_means,
                yerr=r2_stds,
                fmt='o-', # Points connected by lines
                markersize=14,
                capsize=6,
                capthick=2,
                linewidth=4.0,
                color=color,
                label=f'{model_name}',
                alpha=0.85
            )

        # Formatting: ticks labelled as train/validation shares (e.g. 20/80)
        min_pct = strategy_data['train_size'].min() * 100
        max_pct = strategy_data['train_size'].max() * 100

        # Ensure we cover the full range, including edges
        start_tick = (int(min_pct) // 5) * 5
        end_tick = (int(max_pct) // 5) * 5 + 5
        ticks = np.arange(start_tick, end_tick + 1, 5)

        # Filter ticks to be reasonably within or close to data range
        # (allow a bit of margin but don't show widely irrelevant ticks)
        ticks = [t for t in ticks if t >= min_pct - 2 and t <= max_pct + 2]

        ax.set_xticks(ticks)

        # Format labels as "Train/Val"
        labels = [f"{int(t)}/{int(100-t)}" for t in ticks]
        ax.set_xticklabels(labels, fontsize=32)
        ax.tick_params(axis='y', labelsize=32)

        ax.set_xlabel('Training Split', fontsize=34, fontweight='bold')
        ax.set_ylabel('R² Score (log scale)', fontsize=34, fontweight='bold')
        # y-label centred on the visible axis range
        ax.yaxis.set_label_coords(-0.12, 0.45)

        # title = f'Model Comparison (Weight Strategy: {strategy})' if strategy != 'none' else 'Model Comparison: Performance vs Training Set Size'
        # if 'none' in str(strategy) and len(weight_strategies) == 1:
        #      title = 'Gravity Based Models Comparison'

        # ax.set_title(title, fontsize=18, fontweight='bold', pad=20)

        ax.grid(True, alpha=0.3, linestyle='--', linewidth=1.5)

        # Set x-axis limits
        all_train_percentages = strategy_data['train_size'].unique() * 100
        ax.set_xlim(all_train_percentages.min() - 5, all_train_percentages.max() + 5)

        # Add legend - move outside the plot at the bottom to avoid blocking the large graphs
        ax.legend(
            loc='upper center',
            bbox_to_anchor=(0.5, -0.2),
            fontsize=32,
            framealpha=0.95,
            shadow=True,
            ncol=1
        )

        # Tight layout
        plt.tight_layout()

        filename = f'model_comparison_{strategy}.png'
        plot_file = output_dir / filename
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')

        # The unweighted variant is the panel used in the article (Figure 4a)
        if strategy == 'none':
            article_file = output_dir / 'gravityModel_trainingSplit_comparison.png'
            plt.savefig(article_file, dpi=300, bbox_inches='tight')
            print(f"  Saved article figure: {article_file}")

        plt.close()
        print(f"  Saved comparison plot: {plot_file}")


def plot_r2_vs_training_size(results_df: pd.DataFrame, output_dir: Path):
    """
    Create plot showing R² vs training set size with error bars and best fit lines.
    Handles both single model and multi-model comparison.

    Args:
        results_df: DataFrame with all experiment results
        output_dir: Directory to save the plot
    """
    has_multiple_models = 'model_name' in results_df.columns

    fig, ax = plt.subplots(figsize=(12, 7), dpi=150)

    colors = ['steelblue', 'darkgreen', 'crimson', 'purple', 'darkorange', 'gold']

    if has_multiple_models:
        model_names = results_df['model_name'].unique()

        for idx, model_name in enumerate(model_names):
            model_data = results_df[results_df['model_name'] == model_name]

            # Group by training size and calculate mean and std of R²
            grouped = model_data.groupby('train_size')['r_squared'].agg(['mean', 'std', 'count'])

            train_sizes = grouped.index.values
            train_percentages = train_sizes * 100  # Convert to percentages
            r2_means = grouped['mean'].values
            r2_stds = grouped['std'].values

            color = colors[idx % len(colors)]

            ax.errorbar(
                train_percentages,
                r2_means,
                yerr=r2_stds,
                fmt='o',  # Circle markers
                markersize=6,
                capsize=4,
                capthick=1.5,
                color=color,
                ecolor=color,
                label=f'{model_name} (Mean ± Std)',
                alpha=0.7
            )

            # Add best fit line (2nd degree polynomial)
            coefficients = np.polyfit(train_percentages, r2_means, deg=4)
            polynomial = np.poly1d(coefficients)

            x_smooth = np.linspace(train_percentages.min(), train_percentages.max(), 100)
            y_smooth = polynomial(x_smooth)

            ax.plot(
                x_smooth,
                y_smooth,
                '-',
                linewidth=2.5,
                color=color,
                label=f'{model_name} (Best Fit)',
                alpha=0.9
            )

        title = 'Model Comparison: Performance vs Training Set Size'

    else:
        # Single model plotting (original behavior)
        grouped = results_df.groupby('train_size')['r_squared'].agg(['mean', 'std', 'count'])

        train_sizes = grouped.index.values
        train_percentages = train_sizes * 100
        r2_means = grouped['mean'].values
        r2_stds = grouped['std'].values

        ax.errorbar(
            train_percentages,
            r2_means,
            yerr=r2_stds,
            fmt='o',
            markersize=8,
            capsize=5,
            capthick=2,
            color='steelblue',
            ecolor='steelblue',
            label='Mean R² ± Std Dev',
            alpha=0.8
        )

        coefficients = np.polyfit(train_percentages, r2_means, deg=4)
        polynomial = np.poly1d(coefficients)

        x_smooth = np.linspace(train_percentages.min(), train_percentages.max(), 100)
        y_smooth = polynomial(x_smooth)

        ax.plot(
            x_smooth,
            y_smooth,
            '-',
            linewidth=2.5,
            color='darkorange',
            label='Best Fit (2nd degree polynomial)',
            alpha=0.9
        )

        title = 'Model Performance vs Training Set Size\nExtended Gravity Model'

    # Formatting
    ax.set_xlabel('Training Set Size (%)', fontsize=13, fontweight='bold')
    ax.set_ylabel('R² Score (log scale)', fontsize=13, fontweight='bold')
    ax.set_title(title, fontsize=15, fontweight='bold', pad=20)

    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)

    # Set x-axis limits
    all_train_percentages = results_df['train_size'].unique() * 100
    ax.set_xlim(all_train_percentages.min() - 5, all_train_percentages.max() + 5)

    ax.legend(loc='best', fontsize=10, framealpha=0.95)

    # Tight layout to prevent label cutoff
    plt.tight_layout()

    plot_file = output_dir / 'r2_vs_training_size_comparison.png'
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  Saved comparison plot to: {plot_file}")


def generate_summary_text(results_df: pd.DataFrame, output_dir: Path):
    """
    Generate text file with summary statistics.
    Handles both single model and multi-model comparison, with weight strategies.

    Args:
        results_df: DataFrame with all experiment results
        output_dir: Directory to save the summary
    """
    summary_file = output_dir / 'summary_statistics.txt'

    has_multiple_models = 'model_name' in results_df.columns
    has_weight_strategies = 'weight_strategy' in results_df.columns

    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("=" * 120 + "\n")
        f.write("GRAVITY MODEL EXPERIMENTS - SUMMARY STATISTICS\n")
        f.write("=" * 120 + "\n\n")

        if has_multiple_models and has_weight_strategies:
            # Group by model and weight strategy
            model_names = results_df['model_name'].unique()
            weight_strategies = results_df['weight_strategy'].unique()

            for model_name in model_names:
                f.write(f"\n{'='*120}\n")
                f.write(f"MODEL: {model_name}\n")
                f.write(f"{'='*120}\n\n")

                model_data = results_df[results_df['model_name'] == model_name]

                for strategy in weight_strategies:
                    strategy_data = model_data[model_data['weight_strategy'] == strategy]

                    f.write(f"\n  WEIGHT STRATEGY: {strategy.upper()}\n")
                    f.write(f"  {'-'*116}\n")

                    # Group by training size
                    grouped = strategy_data.groupby('train_size')

                    f.write(f"  {'TRAIN%':<10} | {'VAL%':<10} | {'N_TRAIN':<10} | {'N_VAL':<10} | {'R² MEAN':<12} | {'R² STD':<12} | {'RMSE MEAN':<12}\n")
                    f.write(f"  {'-'*116}\n")

                    for train_size, group in grouped:
                        val_size = 1 - train_size
                        n_train_mean = group['n_train'].mean()
                        n_val_mean = group['n_val'].mean()
                        r2_mean = group['r_squared'].mean()
                        r2_std = group['r_squared'].std()
                        rmse_mean = group['rmse'].mean()

                        f.write(f"  {int(train_size*100):<10} | {int(val_size*100):<10} | {int(n_train_mean):<10} | {int(n_val_mean):<10} | ")
                        f.write(f"{r2_mean:<12.4f} | {r2_std:<12.4f} | {rmse_mean:<12.4f}\n")

                    # Strategy-specific stats
                    f.write(f"\n  Overall for {strategy}: R² = {strategy_data['r_squared'].mean():.4f} ± {strategy_data['r_squared'].std():.4f}\n")

            # Overall comparison
            f.write("\n" + "=" * 120 + "\n")
            f.write("OVERALL COMPARISON: MODEL × WEIGHT STRATEGY\n")
            f.write("=" * 120 + "\n\n")

            f.write(f"{'MODEL':<30} | {'STRATEGY':<15} | {'AVG R²':<12} | {'STD R²':<12} | {'AVG RMSE':<12}\n")
            f.write("-" * 120 + "\n")

            for model_name in model_names:
                for strategy in weight_strategies:
                    subset = results_df[(results_df['model_name'] == model_name) &
                                       (results_df['weight_strategy'] == strategy)]
                    if len(subset) > 0:
                        f.write(f"{model_name:<30} | {strategy:<15} | {subset['r_squared'].mean():<12.4f} | ")
                        f.write(f"{subset['r_squared'].std():<12.4f} | {subset['rmse'].mean():<12.4f}\n")

        elif has_multiple_models:
            # Original multi-model code (without weight strategies)
            model_names = results_df['model_name'].unique()

            for model_name in model_names:
                f.write(f"\n{'='*120}\n")
                f.write(f"MODEL: {model_name}\n")
                f.write(f"{'='*120}\n\n")

                model_data = results_df[results_df['model_name'] == model_name]

                # Group by training size
                grouped = model_data.groupby('train_size')

                f.write(f"{'TRAIN%':<10} | {'VAL%':<10} | {'N_TRAIN':<10} | {'N_VAL':<10} | {'R² MEAN':<12} | {'R² STD':<12} | {'RMSE MEAN':<12}\n")
                f.write("-" * 120 + "\n")

                for train_size, group in grouped:
                    val_size = 1 - train_size
                    n_train_mean = group['n_train'].mean()
                    n_val_mean = group['n_val'].mean()
                    r2_mean = group['r_squared'].mean()
                    r2_std = group['r_squared'].std()
                    rmse_mean = group['rmse'].mean()

                    f.write(f"{int(train_size*100):<10} | {int(val_size*100):<10} | {int(n_train_mean):<10} | {int(n_val_mean):<10} | ")
                    f.write(f"{r2_mean:<12.4f} | {r2_std:<12.4f} | {rmse_mean:<12.4f}\n")

                # Model-specific overall stats
                f.write("\n" + "-" * 120 + "\n")
                f.write(f"OVERALL FOR {model_name}:\n")
                f.write(f"  Total experiments: {len(model_data)}\n")
                f.write(f"  Best R²: {model_data['r_squared'].max():.4f}\n")
                f.write(f"  Worst R²: {model_data['r_squared'].min():.4f}\n")
                f.write(f"  Mean R²: {model_data['r_squared'].mean():.4f}\n")
                f.write(f"  Std R²: {model_data['r_squared'].std():.4f}\n")

        else:
            # Single model (original behavior)
            grouped = results_df.groupby('train_size')

            f.write(f"{'TRAIN%':<10} | {'VAL%':<10} | {'N_TRAIN':<10} | {'N_VAL':<10} | {'R² MEAN':<12} | {'R² STD':<12} | {'RMSE MEAN':<12}\n")
            f.write("-" * 120 + "\n")

            for train_size, group in grouped:
                val_size = 1 - train_size
                n_train_mean = group['n_train'].mean()
                n_val_mean = group['n_val'].mean()
                r2_mean = group['r_squared'].mean()
                r2_std = group['r_squared'].std()
                rmse_mean = group['rmse'].mean()

                f.write(f"{int(train_size*100):<10} | {int(val_size*100):<10} | {int(n_train_mean):<10} | {int(n_val_mean):<10} | ")
                f.write(f"{r2_mean:<12.4f} | {r2_std:<12.4f} | {rmse_mean:<12.4f}\n")

            f.write("\n" + "=" * 120 + "\n")
            f.write("OVERALL STATISTICS:\n")
            f.write(f"  Total experiments run: {len(results_df)}\n")
            f.write(f"  Best R² achieved: {results_df['r_squared'].max():.4f}\n")
            f.write(f"  Worst R² achieved: {results_df['r_squared'].min():.4f}\n")
            f.write(f"  Overall R² mean: {results_df['r_squared'].mean():.4f}\n")
            f.write(f"  Overall R² std: {results_df['r_squared'].std():.4f}\n")

        f.write("\n" + "=" * 120 + "\n")

    print(f"  Saved summary to: {summary_file}")
