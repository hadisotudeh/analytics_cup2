"""Window-averaged defensive geometry and linked dynamic-event features."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.organized_defense_viewer import passing_moments, formation_label
from src.passing_features import convex_hull_area, boolean

FEATURES = ['compactness_hull_area_m2', 'defensive_line_height_m']
EXTRA_FEATURES = ['defensive_width_m', 'defensive_depth_m', 'n_off_ball_runs',
                  'n_passing_options_at_end', 'n_passing_options_line_break',
                  'n_simultaneous_passing_options_mean', 'n_on_ball_engagements',
                  'n_pressing_engagements', 'n_pressing_chain_engagements',
                  'pressing_chain_length_mean', 'n_simultaneous_defensive_engagements']
SUGGESTED_FEATURES = [
    'separation_start', 'separation_end', 'separation_gain',
    'engagement_distance_min_m', 'engagement_distance_mean_min_m',
    'last_defensive_line_height_gain', 'n_passing_options_dangerous_not_difficult',
    'n_passing_options_second_last_line_break', 'n_passing_options_last_line_break',
    'n_passing_options_ahead_change', 'passing_option_xthreat_max',
    'passing_option_xpass_completion_mean',
]
EXTRA_FEATURES += SUGGESTED_FEATURES
# Explicit analysis selection; extraction retains source measurements for derived features.
CORRELATION_NUMERIC_FEATURES = [
    'compactness_hull_area_m2', 'defensive_line_height_m', 'n_off_ball_runs',
    'n_passing_options_at_end', 'n_passing_options_line_break',
    'n_pressing_engagements',
    'separation_gain', 'engagement_distance_mean_min_m',
]
CATEGORICAL_FEATURES = ['team_out_of_possession_phase_type',
                        'overall_pressure_start', 'overall_pressure_end',
                        'passing_option_ease_start', 'passing_option_ease_end']


def linked_window_events(group, linked, events, attack_id, defense_id):
    """Return distinct linked engagements/options for one possession window."""
    p = group.iloc[0]
    associated = pd.concat([linked.get(eid, events.iloc[:0]) for eid in group.event_id.unique()])
    associated = associated.drop_duplicates('event_id')
    associated = associated.loc[associated.period.eq(p.period) & associated.frame_start.le(p.frame_end)
                                & associated.frame_end.ge(p.frame_start)]
    engagements = associated.loc[associated.event_type.eq('on_ball_engagement')
                                 & associated.team_id.eq(defense_id)
                                 & associated.player_in_possession_id.isin(group.player_id)]
    options = associated.loc[associated.event_type.eq('passing_option') & associated.team_id.eq(attack_id)
                             & associated.player_in_possession_id.isin(group.player_id)]
    return engagements, options


def suggested_window_features(possession, engagements, options):
    """Additional numerical features documented in doc.pdf, pp. 64–89.

    Event summaries retain provider timing; they are not tracking-frame averages.
    Missing measurements or absent linked events remain NaN, never zero.
    """
    def number(name):
        value = pd.to_numeric(possession.get(name, np.nan), errors='coerce')
        return float(value) if pd.notna(value) and np.isfinite(value) else np.nan

    def values(table, name):
        return pd.to_numeric(table.reindex(columns=[name])[name], errors='coerce').replace([np.inf, -np.inf], np.nan)

    distances = values(engagements, 'interplayer_distance_min')
    row = {name: number(name) for name in [
        'separation_start', 'separation_end', 'last_defensive_line_height_gain',
        'n_passing_options_dangerous_not_difficult',
        'n_passing_options_second_last_line_break', 'n_passing_options_last_line_break',
    ]}
    row.update(
        separation_gain=row['separation_end'] - row['separation_start'],
        engagement_distance_min_m=distances.min(),
        engagement_distance_mean_min_m=distances.mean(),
        n_passing_options_ahead_change=number('n_passing_options_ahead_at_end') - number('n_passing_options_ahead_at_start'),
        passing_option_xthreat_max=values(options, 'xthreat').max(),
        passing_option_xpass_completion_mean=values(options, 'xpass_completion').mean(),
    )
    return row


def _frame_geometry(tracking, moments):
    """Compute geometry once per observed frame within any selected window."""
    for period, windows in moments.groupby('period'):
        points = tracking.loc[tracking.period.eq(period)].sort_values(['frame', 'player_id'])
        starts = windows.frame_start.sort_values().to_numpy()
        ends = windows.sort_values('frame_start').frame_end.cummax().to_numpy()
        frames = points.frame.to_numpy()
        idx = np.searchsorted(starts, frames, side='right') - 1
        points = points.loc[(idx >= 0) & (frames <= ends[np.maximum(idx, 0)])]
        points = points.drop_duplicates(['frame', 'player_id'])
        xy_all = points[['x', 'y']].to_numpy(dtype=float)
        period_rows = []
        for frame, indices in points.groupby('frame', sort=False).indices.items():
            xy = xy_all[indices]
            xy = xy[np.isfinite(xy).all(axis=1)]
            if len(xy) == 10:
                period_rows.append((frame, convex_hull_area(xy), np.ptp(xy[:, 1]), np.ptp(xy[:, 0])))
        yield period, pd.DataFrame(period_rows, columns=['frame', 'area', 'width', 'depth'], dtype=float).set_index('frame')


def match_shape_cases(match_id, tables, metadata):
    """One row per window; geometry averages valid frames inclusively start to end.

    Linked events must overlap the window and match its period/team/carrier.
    Event counts count distinct events, not frames. No geometry is imputed.
    """
    events, tracking = tables['events'], tables['tracking']
    keepers = tables['lineup'].loc[tables['lineup'].skillcorner_position.eq('GK'), 'player_id']
    linked = dict(tuple(events.loc[events.associated_player_possession_event_id.notna()]
                        .groupby('associated_player_possession_event_id')))
    engagement_types = sorted(set(events.loc[events.event_type.eq('on_ball_engagement'), 'event_subtype']
                                  .fillna('unknown')) | {'pressure', 'pressing', 'counter_press', 'recovery_press', 'other'})
    break_types = sorted(set(events.first_line_break_type.dropna()) | {'through', 'around'})
    chain_end_types = sorted(set(events.pressing_chain_end_type.dropna()) | {'regain', 'disruption'})
    rows = []
    for attack, defense in [('home_team', 'away_team'), ('away_team', 'home_team')]:
        attack_id, defense_id = metadata[attack]['id'], metadata[defense]['id']
        moments = passing_moments(events, attack_id)
        moments = moments.loc[moments.organised_defense.map(boolean).eq(1)
                              & moments.period.notna() & moments.frame_start.notna()
                              & moments.frame_end.ge(moments.frame_start)]
        selected = tracking.loc[tracking.team_name.eq(metadata[defense]['name'])
                                & ~tracking.player_id.isin(keepers)]
        geometry = {period: data for period, data in _frame_geometry(selected, moments)}
        for (period, start, end), group in moments.groupby(['period', 'frame_start', 'frame_end']):
            p = group.iloc[0]
            samples = geometry[period].loc[start:end]
            engagements, options = linked_window_events(group, linked, events, attack_id, defense_id)
            subtype = engagements.event_subtype.fillna('unknown')
            linebreak = options.first_line_break_type.copy()
            linebreak = linebreak.mask(options.first_line_break.map(boolean).eq(0), 'no_break').fillna('unknown')
            height = pd.to_numeric(pd.Series([p.last_defensive_line_height_start,
                                             p.last_defensive_line_height_end]), errors='coerce')
            # Both endpoints required; this is explicitly an endpoint approximation.
            height = height.replace([np.inf, -np.inf], np.nan)
            row = dict(match_id=match_id, defending_team=metadata[defense]['name'],
                       opponent=metadata[attack]['name'], period=period, frame_start=start, frame_end=end,
                       defensive_structure=formation_label(p.defensive_structure),
                       tracked_defenders=10 if len(samples) else 0,
                       geometry_valid_frames=len(samples), geometry_expected_frames=int(end-start+1),
                       geometry_frame_coverage=len(samples)/(end-start+1),
                       compactness_hull_area_m2=samples.area.mean(),
                       defensive_width_m=samples.width.mean(), defensive_depth_m=samples.depth.mean(),
                       defensive_line_height_m=height.mean() if height.notna().all() else np.nan,
                       n_simultaneous_passing_options_mean=pd.to_numeric(options.n_simultaneous_passing_options, errors='coerce').mean(),
                       n_on_ball_engagements=len(engagements),
                       n_pressing_engagements=int(subtype.isin(['pressing', 'counter_press', 'recovery_press']).sum()),
                       n_pressing_chain_engagements=int(engagements.pressing_chain.map(boolean).eq(1).sum()),
                       pressing_chain_length_mean=pd.to_numeric(engagements.pressing_chain_length, errors='coerce').mean(),
                       n_simultaneous_defensive_engagements=int(engagements.simultaneous_defensive_engagement_same_target.map(boolean).eq(1).sum()),
                       **{name: p.get(name, np.nan) for name in CATEGORICAL_FEATURES},
                       **{name: pd.to_numeric(p.get(name, np.nan), errors='coerce') for name in
                          ['n_off_ball_runs', 'n_passing_options_at_end', 'n_passing_options_line_break']})
            row.update({f'n_on_ball_engagement_{name}': int(subtype.eq(name).sum()) for name in engagement_types})
            row.update({f'n_first_line_break_type_{name}': int(linebreak.eq(name).sum())
                        for name in break_types + ['no_break', 'unknown']})
            row.update({f'n_pressing_chain_end_{name}': int(engagements.pressing_chain_end_type.eq(name).sum())
                        for name in chain_end_types})
            row.update(suggested_window_features(p, engagements, options))
            rows.append(row)
    return pd.DataFrame(rows)


def numeric_shape_features(cases):
    """Select numerical measurements and event counts, excluding category indicators."""
    numeric = cases.reindex(columns=CORRELATION_NUMERIC_FEATURES).apply(pd.to_numeric, errors='coerce')
    return numeric.replace([np.inf, -np.inf], np.nan)


def encode_shape_features(cases):
    """Numerical measurements plus one-hot categories; never encode category IDs."""
    numeric = numeric_shape_features(cases)
    categorical = pd.get_dummies(cases.reindex(columns=CATEGORICAL_FEATURES).astype('string').fillna('unknown'), dtype=float)
    categorical = categorical.drop(columns=[
        'overall_pressure_start_unknown', 'overall_pressure_end_unknown',
        'overall_pressure_end_no_pressure',
    ], errors='ignore')
    return pd.concat([numeric, categorical], axis=1).replace([np.inf, -np.inf], np.nan)


LEGEND_TITLES = {'defensive_structure': 'Defensive structure',
                 'defending_team': 'Defending team'}


def legend_groups(cases, legend_by='defensive_structure'):
    """Build consistent category colors for a plot's complete cohort."""
    if legend_by not in LEGEND_TITLES:
        raise ValueError(f'legend_by must be one of {tuple(LEGEND_TITLES)}')
    structures = cases[legend_by].fillna('Unlabeled')
    labels = sorted(label for label in structures.unique() if label != 'Unlabeled')
    palette = plt.get_cmap('tab20' if len(labels) <= 20 else 'gist_rainbow')
    colors = {label: palette(i if len(labels) <= 20 else i / len(labels))
              for i, label in enumerate(labels)}
    if structures.eq('Unlabeled').any():
        labels.append('Unlabeled')
        colors['Unlabeled'] = '#999999'
    return structures, labels, colors


def plot_shape(cases, legend_by='defensive_structure'):
    """Plot original measurements without projection, scaling, or clustering."""
    fig, ax = plt.subplots(figsize=(12, 7), constrained_layout=True)
    structures, labels, colors = legend_groups(cases, legend_by)
    for label in labels:
        group = cases.loc[structures.eq(label)]
        ax.scatter(group[FEATURES[0]], group[FEATURES[1]], s=14, alpha=.45,
                   color=colors[label], edgecolors='none', rasterized=True,
                   label=f'{label} (n={len(group):,})')
    if labels:
        legend = ax.legend(title=LEGEND_TITLES[legend_by], loc='upper left',
                           bbox_to_anchor=(1.01, 1), fontsize=8, frameon=False,
                           ncol=max(1, (len(labels) + 23) // 24))
        for handle in legend.legend_handles:
            handle.set_alpha(1)
    ax.set(xlabel='Defensive convex hull area (m²) — smaller = more compact',
           ylabel='Defensive line height above own goal line (m)',
           title=f'Organized defense · {len(cases):,} passing moments')
    ax.grid(alpha=.15)
    return fig


PRESSURE_ORDER = ['no_pressure', 'low_pressure', 'medium_pressure',
                  'high_pressure', 'very_high_pressure']


def plot_pressure_panels(cases, legend_by='defensive_structure'):
    """Compare observed geometry with shared axes and colors across pressure levels."""
    valid = (cases.tracked_defenders.eq(10)
             & np.isfinite(cases[FEATURES]).all(axis=1))
    selected = cases.loc[valid].copy()
    pressure = selected.overall_pressure_end.astype('string').fillna('Missing')
    structures, labels, colors = legend_groups(selected, legend_by)
    categories = PRESSURE_ORDER + sorted(set(pressure) - set(PRESSURE_ORDER))
    rows = int(np.ceil(len(categories) / 3))
    fig, axes = plt.subplots(rows, 3, figsize=(17, 4.5 * rows),
                             sharex=True, sharey=True, squeeze=False)
    summary = []
    for ax, category in zip(axes.flat, categories):
        group = selected.loc[pressure.eq(category)].sample(frac=1, random_state=42)
        ax.scatter(group[FEATURES[0]], group[FEATURES[1]],
                   c=structures.loc[group.index].map(colors).tolist(),
                   s=12, alpha=.4, edgecolors='none', rasterized=True)
        ax.set_title(f'{category.replace("_", " ").capitalize()} · n={len(group):,}')
        ax.grid(alpha=.15)
        if group.empty:
            ax.text(.5, .5, 'No observed moments', transform=ax.transAxes, ha='center')
        summary.append(dict(pressure=category, moments=len(group),
                            matches=group.match_id.nunique(),
                            median_hull_area_m2=group[FEATURES[0]].median(),
                            median_line_height_m=group[FEATURES[1]].median()))
    for ax in list(axes.flat)[len(categories):]:
        ax.set_visible(False)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker='o', linestyle='', color=colors[label], label=label)
               for label in labels]
    if handles:
        fig.legend(handles=handles, title=LEGEND_TITLES[legend_by], loc='center left',
                   bbox_to_anchor=(.84, .5), fontsize=8)
    fig.supxlabel('Defensive convex hull area (m²) — smaller = more compact')
    fig.supylabel('Supplied last defensive line height (m)')
    fig.suptitle('Compactness and line height by pressure at possession end')
    fig.tight_layout(rect=(.02, .03, .84, .95))
    return fig, pd.DataFrame(summary).set_index('pressure')
