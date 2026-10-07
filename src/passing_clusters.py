"""Exploratory clustering of passing situations, with outcomes held aside."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import display, clear_output
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score

GROUPS = {
    'shape': ['compactness_hull_area_m2', 'defensive_width_m', 'defensive_depth_m'],
    'activity': ['runs_per_second', 'pressing_per_second', 'other_engagements_per_second'],
    'options': ['n_passing_options_at_end', 'potential_line_breaks'],
    'pressure_and_ease': ['pressure_level', 'option_difficulty'],
}


def prepare_cases(cases, defensive_structure='4-4-2'):
    mask = cases.organised_defense.eq(1) & cases.tracked_defenders.eq(10)
    if defensive_structure is not None:
        mask &= cases.defensive_structure.eq(defensive_structure)
    selected = cases.loc[mask].copy()
    duration = pd.to_numeric(selected.possession_duration_s, errors='coerce')
    selected = selected.loc[duration.gt(0)].copy()
    exposure = duration.loc[selected.index].clip(lower=1)
    selected['runs_per_second'] = selected.runs / exposure
    selected['pressing_per_second'] = selected.pressing / exposure
    selected['other_engagements_per_second'] = (selected.engagements-selected.pressing).clip(lower=0) / exposure
    selected['pressure_level'] = selected.pressure.map(dict(zip(
        ['no_pressure', 'low_pressure', 'medium_pressure', 'high_pressure', 'very_high_pressure'], range(5))))
    selected['option_difficulty'] = selected.passing_option_ease.map(dict(zip(
        ['very_easy', 'easy', 'medium', 'hard', 'very_hard'], range(5))))
    columns = sum(GROUPS.values(), [])
    raw = selected[columns].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    # Drop columns without usable variation rather than giving missing indicators distance weight.
    usable = raw.columns[raw.nunique().gt(1) & raw.notna().mean().ge(.5)]
    raw = raw[usable]
    if len(raw) < 30 or raw.shape[1] < 2:
        raise ValueError('Need at least 30 eligible cases and two varying features. Load more matches or set DEFENSIVE_STRUCTURE = None.')
    audit = pd.DataFrame({'missing_fraction': raw.isna().mean(), 'median': raw.median()})
    return selected, raw, audit


def transform(raw, fit_rows=None):
    values = raw.copy()
    for col in sum([GROUPS['activity'], GROUPS['options']], []):
        if col in values:
            values[col] = np.log1p(values[col].clip(lower=0))
    fit = values if fit_rows is None else values.iloc[fit_rows]
    imputer = SimpleImputer(strategy='median', keep_empty_features=True).fit(fit)
    scaler = RobustScaler().fit(imputer.transform(fit))
    x = np.clip(scaler.transform(imputer.transform(values)), -5, 5)
    # Equal total squared-distance weight for each feature family.
    weights = np.array([1 / np.sqrt(sum(c in values for c in group))
                        for col in values for group in GROUPS.values() if col in group])
    return x * weights, (imputer, scaler, weights)


def cluster_cases(cases, defensive_structure='4-4-2', k=None, seed=42, stability_repeats=5):
    selected, raw, audit = prepare_cases(cases, defensive_structure)
    x, preprocessing = transform(raw)
    rng = np.random.default_rng(seed)
    matches = selected.match_id.unique()
    diagnostics, models = [], {}
    for count in range(3, min(8, len(np.unique(x, axis=0))-1) + 1):
        model = KMeans(n_clusters=count, n_init=20, random_state=seed).fit(x)
        labels = model.labels_
        sizes = np.bincount(labels, minlength=count)
        stability = []
        if len(matches) >= 3:
            for repeat in range(stability_repeats):
                retained = rng.choice(matches, max(2, int(np.ceil(.8*len(matches)))), replace=False)
                rows = np.flatnonzero(selected.match_id.isin(retained).to_numpy())
                xx, _ = transform(raw, rows)
                if len(np.unique(xx[rows], axis=0)) < count:
                    continue
                resampled = KMeans(n_clusters=count, n_init=10, random_state=seed+repeat).fit(xx[rows])
                stability.append(adjusted_rand_score(labels, resampled.predict(xx)))
        diagnostics.append(dict(k=count, silhouette=silhouette_score(x, labels, sample_size=min(2000, len(x)), random_state=seed),
                                smallest_cluster_share=sizes.min()/len(x),
                                match_subsample_ari=np.mean(stability) if stability else np.nan))
        models[count] = model
    diagnostic = pd.DataFrame(diagnostics)
    if diagnostic.empty:
        raise ValueError('Too few distinct feature vectors for 3–8 clusters.')
    if k is None:
        candidates = diagnostic.loc[diagnostic.smallest_cluster_share.ge(.05)]
        if candidates.empty:
            candidates = diagnostic
        k = int(candidates.sort_values(['silhouette', 'k'], ascending=[False, True]).iloc[0].k)
    if k not in models:
        raise ValueError(f'Choose k from {list(models)}.')
    model = models[k]
    selected['cluster'] = model.labels_ + 1
    selected['distance_to_center'] = np.linalg.norm(x-model.cluster_centers_[model.labels_], axis=1)
    pca = PCA(n_components=2).fit(x)
    coords = pca.transform(x)
    selected['PC1'], selected['PC2'] = coords[:, 0], coords[:, 1]
    return dict(cases=selected, raw=raw, audit=audit, x=x, model=model, preprocessing=preprocessing,
                diagnostics=diagnostic, pca=pca, defensive_structure=defensive_structure)


def cluster_summary(result, seed=42, bootstrap_repeats=400):
    cases = result['cases']
    rng = np.random.default_rng(seed)
    rows = []
    for label, group in cases.groupby('cluster'):
        epv = pd.to_numeric(group.epv_danger, errors='coerce')
        by_match = group.assign(epv=epv).groupby('match_id').epv.agg(['sum', 'count'])
        by_match = by_match.loc[by_match['count'].gt(0)]
        interval = [np.nan, np.nan]
        if len(by_match) >= 3:
            sampled = rng.integers(0, len(by_match), (bootstrap_repeats, len(by_match)))
            means = by_match['sum'].to_numpy()[sampled].sum(axis=1) / by_match['count'].to_numpy()[sampled].sum(axis=1)
            interval = np.quantile(means, [.025, .975])
        rows.append(dict(cluster=label, moments=len(group), matches=group.match_id.nunique(),
                         largest_match_share=group.match_id.value_counts(normalize=True).max(),
                         largest_team_share=group.defending_team.value_counts(normalize=True).max(),
                         epv_observed=epv.notna().sum(), epv_mean=epv.mean(), epv_median=epv.median(),
                         epv_mean_ci_low=interval[0], epv_mean_ci_high=interval[1],
                         possession_danger_observed=group.possession_danger.notna().sum(),
                         possession_danger_share=group.possession_danger.mean(),
                         median_duration_s=group.possession_duration_s.median()))
    return pd.DataFrame(rows).set_index('cluster')


def plot_clusters(result):
    cases, raw = result['cases'], result['raw']
    labels = sorted(cases.cluster.unique())
    colors = plt.get_cmap('tab10')
    # Original-unit feature means standardized only for this explanatory heatmap.
    profiles = ((raw-raw.mean())/raw.std().replace(0, np.nan)).groupby(cases.cluster).mean()
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), constrained_layout=True)
    ax = axes[0, 0]
    limit = max(1., float(np.nanmax(np.abs(profiles.to_numpy()))))
    heat = ax.imshow(profiles, cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto')
    ax.set_xticks(range(len(profiles.columns)), profiles.columns, rotation=65, ha='right', fontsize=8)
    ax.set_yticks(range(len(labels)), [f'Cluster {i}' for i in labels])
    ax.set_title('Cluster profiles · mean difference in cohort SDs')
    fig.colorbar(heat, ax=ax, shrink=.6)
    ax = axes[0, 1]
    for label in labels:
        g = cases.loc[cases.cluster.eq(label)]
        ax.scatter(g.PC1, g.PC2, s=10, alpha=.35, color=colors(label-1), label=f'{label} (n={len(g)})', rasterized=True)
    explained = result['pca'].explained_variance_ratio_
    ax.set(xlabel=f'PC1 ({explained[0]:.1%})', ylabel=f'PC2 ({explained[1]:.1%})', title='PCA projection · clustering uses all input dimensions')
    ax.legend(title='Cluster', fontsize=8)
    ax = axes[1, 0]
    observed = [(label, cases.loc[cases.cluster.eq(label), 'epv_danger'].dropna().to_numpy(dtype=float)) for label in labels]
    observed = [(label, values) for label, values in observed if len(values)]
    if observed:
        ax.boxplot([v for _, v in observed], positions=[l for l, _ in observed], showfliers=False)
        rng = np.random.default_rng(42)
        for label, values in observed:
            sample = rng.choice(values, min(250, len(values)), replace=False)
            ax.scatter(label+rng.uniform(-.15, .15, len(sample)), sample, s=6, alpha=.25, color=colors(label-1))
    ax.axhline(0, color='gray', linewidth=.7)
    ax.set(xlabel='Cluster', ylabel='Possession + pass EPV-for change', title='Retrospective danger · points sampled, boxes use all observed EPV')
    ax = axes[1, 1]
    d = result['diagnostics']
    ax.plot(d.k, d.silhouette, 'o-', label='Silhouette')
    if d.match_subsample_ari.notna().any():
        ax.plot(d.k, d.match_subsample_ari, 's-', label='Match-subsample stability (ARI)')
    ax.axvline(result['model'].n_clusters, color='gray', linestyle='--', label='Selected k')
    ax.set(xlabel='Number of clusters', ylabel='Score', title='Separation and descriptive stability')
    ax.legend()
    return fig


def cluster_browser(result, match_data, data_dir='data'):
    from src.defense_animation import animation_html, window_epv_for
    cases = result['cases']
    cluster = widgets.Dropdown(options=sorted(cases.cluster.unique()), description='Cluster:')
    ordering = widgets.Dropdown(options=['Nearest center', 'Highest EPV danger'], description='Order:')
    moment = widgets.Dropdown(description='Moment:', layout=widgets.Layout(width='95%'))
    output = widgets.Output()
    def render(change=None):
        with output:
            clear_output(wait=True)
            if moment.value is None:
                return
            row = cases.loc[moment.value]
            tables = match_data[row.match_id]
            meta = json.loads((Path(data_dir)/f'{int(row.match_id)}_meta.json').read_text())
            parts = [t.loc[t.period.eq(row.period) & t.frame.between(row.frame_start, row.frame_end)]
                     for t in [tables['tracking'], tables['goalkeepers']]]
            tracking = pd.concat(parts, ignore_index=True)
            display(row[['match_id', 'defending_team', 'defensive_structure', 'epv_danger', 'distance_to_center']].to_frame('value'))
            if tracking.empty:
                print('No tracking for this window.'); return
            events = tables['events']
            possession = events.loc[events.event_id.eq(row.possession_event_id)]
            display(animation_html(tracking, tables['lineup'], meta, row.defending_team,
                                   row.defensive_structure, ball=tables['ball'], events=events,
                                   phases=tables.get('phases'), window_duration=(row.frame_end-row.frame_start)/10,
                                   window_epv=window_epv_for(possession), organized=True))
    def update(change=None):
        group = cases.loc[cases.cluster.eq(cluster.value)]
        col = 'distance_to_center' if ordering.value == 'Nearest center' else 'epv_danger'
        group = group.sort_values(col, ascending=col == 'distance_to_center', na_position='last')
        moment.unobserve(render, names='value')
        moment.options = [(f'{r.defending_team} | {int(r.match_id)} | P{int(r.period)} frame {int(r.frame_end)} | EPV {r.epv_danger:.4f}', i)
                          for i, r in group.iterrows()]
        moment.value = group.index[0] if len(group) else None
        moment.observe(render, names='value')
        render()
    cluster.observe(update, names='value')
    ordering.observe(update, names='value')
    moment.observe(render, names='value')
    update()
    return widgets.VBox([widgets.HBox([cluster, ordering]), moment, output])
