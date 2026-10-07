"""Exploratory feature-pair ranking against defensive structure labels."""
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import recall_score
from src.defensive_shape import FEATURES, EXTRA_FEATURES, legend_groups, LEGEND_TITLES

LABELS = {
    'compactness_hull_area_m2': 'Convex hull area (m²)',
    'defensive_line_height_m': 'Last defensive line height (m)',
    'defensive_width_m': 'Defensive width (m)',
    'defensive_depth_m': 'Defensive depth (m)',
    'n_off_ball_runs': 'Off-ball runs (window count)',
    'n_passing_options_at_end': 'Passing options at end',
    'n_passing_options_line_break': 'Potential line-breaking options',
    'duration': 'Possession duration (s)',
}


def rank_pairs(cases):
    # One fixed cohort and identical match splits for every pair.
    cohort = cases.loc[cases.tracked_defenders.eq(10) & cases.defensive_structure.notna()].copy()
    support = cohort.groupby('defensive_structure').agg(moments=('match_id', 'size'), matches=('match_id', 'nunique'))
    eligible = support.index[(support.moments >= 30) & (support.matches >= 3)]
    cohort = cohort.loc[cohort.defensive_structure.isin(eligible)].copy()
    if len(eligible) < 2 or cohort.match_id.nunique() < 3:
        raise ValueError('Pair ranking needs at least two structures with 30 moments across three matches each.')
    raw = cohort[FEATURES + EXTRA_FEATURES].replace([np.inf, -np.inf], np.nan)
    audit = pd.DataFrame({'observed_fraction': raw.notna().mean(), 'unique_values': raw.nunique()})
    columns = audit.index[(audit.observed_fraction >= .8) & (audit.unique_values > 1)].tolist()
    splits = list(GroupKFold(n_splits=min(5, cohort.match_id.nunique())).split(raw, groups=cohort.match_id))
    target = cohort.defensive_structure.to_numpy()
    rows = []
    for first, second in combinations(columns, 2):
        values = raw[[first, second]]
        predicted = np.empty(len(cohort), dtype=object)
        fold_scores = []
        for train, test in splits:
            model = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True),
                                  RobustScaler(), KNeighborsClassifier(n_neighbors=min(25, len(train)), weights='uniform'))
            model.fit(values.iloc[train], target[train])
            predicted[test] = model.predict(values.iloc[test])
            fold_scores.append(recall_score(target[test], predicted[test], labels=np.unique(target[test]), average='macro', zero_division=0))
        rows.append(dict(feature_x=first, feature_y=second,
                         balanced_accuracy=recall_score(target, predicted, labels=eligible, average='macro', zero_division=0),
                         fold_score_sd=np.std(fold_scores),
                         complete_pair_fraction=values.notna().all(axis=1).mean()))
    if not rows:
        raise ValueError('Fewer than two candidate features have adequate coverage and variation.')
    ranking = pd.DataFrame(rows).sort_values('balanced_accuracy', ascending=False).reset_index(drop=True)
    return dict(ranking=ranking, cohort=cohort, support=support.assign(used_for_ranking=support.index.isin(eligible)),
                audit=audit, chance=1 / len(eligible))


def plot_pairs(cases, pairs, legend_by='defensive_structure'):
    """Same label colors across every panel; only observed values are plotted."""
    structures, labels, colors = legend_groups(cases, legend_by)
    fig, axes = plt.subplots(int(np.ceil(len(pairs) / 2)), 2, figsize=(15, 5 * int(np.ceil(len(pairs) / 2))), squeeze=False)
    for ax, (first, second) in zip(axes.flat, pairs):
        valid = cases[[first, second]].replace([np.inf, -np.inf], np.nan).notna().all(axis=1)
        # Deterministic shuffle avoids systematically drawing one label on top.
        group = cases.loc[valid].sample(frac=1, random_state=42)
        ax.scatter(group[first], group[second], c=structures.loc[group.index].map(colors).tolist(),
                   s=10, alpha=.35, edgecolors='none', rasterized=True)
        ax.set(xlabel=LABELS[first], ylabel=LABELS[second], title=f'{len(group):,} observed moments')
        ax.grid(alpha=.15)
    for ax in list(axes.flat)[len(pairs):]:
        ax.set_visible(False)
    handles = [Line2D([], [], marker='o', linestyle='', color=colors[label], label=label) for label in labels]
    fig.legend(handles=handles, title=LEGEND_TITLES[legend_by], loc='center left', bbox_to_anchor=(.81, .5), fontsize=8)
    fig.tight_layout(rect=(0, 0, .81, 1))
    return fig
