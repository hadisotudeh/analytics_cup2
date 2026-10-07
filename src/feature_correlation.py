"""Correlation of observed numerical defensive features."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform


def plot_correlation(features, method='pearson', min_periods=3):
    """Return heatmap, pairwise correlations, and pairwise observation counts."""
    if method not in ('pearson', 'spearman'):
        raise ValueError("method must be 'pearson' or 'spearman'")
    values = features.replace([np.inf, -np.inf], np.nan)
    correlation = values.corr(method=method, min_periods=min_periods)
    observed = values.notna().astype('int64')
    counts = observed.T @ observed
    # Cluster by strength so both positive and negative relationships form blocks.
    # Features without any defined correlation stay at the end, in input order.
    usable = correlation.columns[correlation.notna().any(axis=0)].tolist()
    undefined = [name for name in correlation.columns if name not in usable]
    if len(usable) > 1:
        distance = 1 - correlation.loc[usable, usable].abs().fillna(0).clip(0, 1).to_numpy()
        distance = (distance + distance.T) / 2
        np.fill_diagonal(distance, 0)
        tree = linkage(squareform(distance), method='average', optimal_ordering=True)
        usable = [usable[i] for i in leaves_list(tree)]
    order = usable + undefined
    correlation = correlation.loc[order, order]
    counts = counts.loc[order, order]
    size = max(12, len(correlation) * .42)
    fig, ax = plt.subplots(figsize=(size + 4, size), constrained_layout=True)
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#eeeeee')
    heatmap = ax.imshow(np.ma.masked_invalid(correlation.to_numpy()),
                        cmap=cmap, vmin=-1, vmax=1)
    geometry_labels = {
        'compactness_hull_area_m2': 'Mean hull area (m²)',
        'defensive_width_m': 'Mean defensive width (m)',
        'defensive_depth_m': 'Mean defensive depth (m)',
        'defensive_line_height_m': 'Line height: endpoint mean (m)',
    }
    labels = [geometry_labels.get(name, name.replace('_', ' ')) for name in correlation.columns]
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha='right')
    ax.set_yticks(range(len(labels)), labels)
    for row in range(len(labels)):
        for col in range(len(labels)):
            value = correlation.iloc[row, col]
            ax.text(col, row, f'{value:.2f}' if np.isfinite(value) else 'N/A',
                    ha='center', va='center', fontsize=6 if len(correlation) > 25 else 10,
                    color='white' if np.isfinite(value) and abs(value) > .65 else 'black')
    ax.tick_params(axis='both', labelsize=7 if len(correlation) > 25 else 10)
    ax.set_title(f'{method.capitalize()} feature correlation · {len(values):,} moments\n'
                 f'Grouped by correlation strength (|r|); minimum {min_periods} observations per pair')
    fig.colorbar(heatmap, ax=ax, shrink=.8, label='Correlation coefficient')
    return fig, correlation, counts
