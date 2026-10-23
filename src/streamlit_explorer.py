"""Data preparation and strip-plot helpers for the Streamlit defense explorer."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

from src.epv_analysis import finite_numeric
from src.defense_animation import defensive_line_groups, average_defender_positions

WINDOW_KEYS = ['match_id', 'defending_team', 'period', 'frame_start', 'frame_end', 'defensive_structure']
RAW_SUFFIXES = ['meta.json', 'tracking.jsonl', 'dynamic_events.csv', 'phases_of_play.csv']


def center_back_distance(window, lineup, defending_team, expected_frames, formation):
    """Mean distance of the two most central members of the deepest red line."""
    groups = defensive_line_groups(window, lineup, defending_team, formation)
    if not groups or len(groups[0]) < 2:
        return float('nan'), 0.
    means = average_defender_positions(window, lineup, defending_team).loc[groups[0]]
    members = means.y.abs().sort_values(kind='stable').index[:2].tolist()
    positions = window.loc[window.team_name.eq(defending_team) & window.player_id.isin(members)]
    positions = (positions.replace([np.inf, -np.inf], np.nan)
                 .drop_duplicates(['frame', 'player_id']))
    x = positions.pivot(index='frame', columns='player_id', values='x').reindex(columns=members)
    y = positions.pivot(index='frame', columns='player_id', values='y').reindex(columns=members)
    complete = x.notna().all(axis=1) & y.notna().all(axis=1)
    x, y = x.loc[complete].to_numpy(), y.loc[complete].to_numpy()
    if not len(x):
        return float('nan'), 0.
    left, right = np.triu_indices(len(members), k=1)
    distances = np.hypot(x[:, left] - x[:, right], y[:, left] - y[:, right])
    return float(distances.mean()), len(x) / expected_frames


def match_catalog(data_dir):
    """Read lightweight metadata; list only complete locally cached matches."""
    rows = []
    for path in sorted(Path(data_dir).glob('*_meta.json')):
        match_id = int(path.name.split('_')[0])
        if not all((Path(data_dir) / f'{match_id}_{suffix}').is_file() for suffix in RAW_SUFFIXES):
            continue
        meta = json.loads(path.read_text())
        rows.append(dict(match_id=match_id, home_team=meta['home_team']['name'],
                         away_team=meta['away_team']['name'], date=meta['date_time'][:10],
                         label=f"{meta['date_time'][:10]} · {meta['home_team']['name']} vs {meta['away_team']['name']} · {match_id}"))
    return pd.DataFrame(rows, columns=['match_id', 'home_team', 'away_team', 'date', 'label']).sort_values(['date', 'match_id'])


def file_signature(data_dir, match_id):
    return tuple((Path(data_dir) / f'{match_id}_{suffix}').stat().st_mtime_ns for suffix in RAW_SUFFIXES)


def reset_at_window_start(windows, tables, metadata):
    """Require all eleven defenders, including GK, at/behind the ball at start.

    Players use team-oriented x (own goal at negative x); ball x is raw and
    must be oriented for the defending team and period. Missing data fails closed.
    """
    keys = ['period', 'frame']
    starts = windows[['period', 'frame_start']].rename(columns={'frame_start': 'frame'}).drop_duplicates()
    columns = keys + ['team_name', 'player_id', 'x']
    players = pd.concat([tables['tracking'][columns], tables['goalkeepers'][columns]], ignore_index=True)
    players = players.merge(starts, on=keys, how='inner').drop_duplicates(keys + ['team_name', 'player_id'])
    players['x'] = pd.to_numeric(players.x, errors='coerce').replace([np.inf, -np.inf], np.nan)
    summary = players.groupby(['team_name'] + keys).agg(count=('x', 'count'), furthest=('x', 'max'))
    ball = tables['ball'].drop_duplicates(keys).set_index(keys).x
    flags = []
    for row in windows.itertuples():
        key = (row.defending_team, row.period, row.frame_start)
        ball_x = ball.get((row.period, row.frame_start), np.nan)
        if key not in summary.index or pd.isna(ball_x) or not np.isfinite(ball_x):
            flags.append(False)
            continue
        home_sign = 1 if metadata['home_team_side'][int(row.period) - 1] == 'left_to_right' else -1
        sign = home_sign if row.defending_team == metadata['home_team']['name'] else -home_sign
        frame = summary.loc[key]
        flags.append(bool(frame['count'] == 11 and frame.furthest <= ball_x * sign))
    return pd.Series(flags, index=windows.index, dtype=bool)


def build_match_features(match_id, tables, metadata):
    """Classify possessions first, then compute geometry once per merged interval."""
    from src.all_matches_analysis import build_source_windows

    tables = dict(tables, tracking=tables['tracking'][
        ['team_name', 'period', 'frame', 'player_id', 'x', 'y']])
    cases = build_source_windows(match_id, tables['events'], metadata)
    if cases.empty:
        return cases
    cases['epv_delta'] = cases['epv_danger']
    cases['reset_at_start'] = reset_at_window_start(cases, tables, metadata)
    cases['match_label'] = (f"{metadata['date_time'][:10]} · "
                            f"{metadata['home_team']['name']} vs {metadata['away_team']['name']}")
    return merge_match_windows(cases, tables, metadata)


def consecutive_window_groups(cases, events, phases, metadata):
    """Group consecutive passing windows within one continuous provider phase.

    Unclassified/non-passing possessions and missing phase coverage break runs.
    Group before UI filtering so hidden windows cannot make runs consecutive.
    """
    groups = []
    for (match_id, team, period), rows in cases.groupby(['match_id', 'defending_team', 'period'], sort=False):
        attack_id = next(metadata[side]['id'] for side in ('home_team', 'away_team')
                         if metadata[side]['name'] != team)
        timeline = events.loc[events.event_type.eq('player_possession') & events.period.eq(period)]
        timeline = timeline.sort_values(['frame_start', 'frame_end'], kind='stable').drop_duplicates(
            ['frame_start', 'frame_end', 'team_id'])
        ranks = {(r.frame_start, r.frame_end, r.team_id): i for i, r in enumerate(timeline.itertuples())}
        phase_rows = phases.loc[phases.period.eq(period)
                               & phases.team_in_possession_id.eq(attack_id)]
        previous = None
        for idx, row in rows.sort_values(['frame_start', 'frame_end'], kind='stable').iterrows():
            covering = phase_rows.loc[phase_rows.frame_start.le(row.frame_start)
                                      & phase_rows.frame_end.ge(row.frame_end)
                                      & phase_rows.frame_end.gt(row.frame_start)
                                      & phase_rows.team_out_of_possession_phase_type.eq(row.defending_phase)]
            phase = tuple(covering.iloc[0][['frame_start', 'frame_end']]) if len(covering) == 1 else None
            rank = ranks.get((row.frame_start, row.frame_end, attack_id))
            identity = (match_id, team, period, phase, row.defending_phase,
                        row.base_structure, row.defensive_activity)
            if previous is not None and phase is not None and rank is not None \
                    and previous[0] == identity and previous[1] is not None and rank == previous[1] + 1:
                groups[-1].append(idx)
            else:
                groups.append([idx])
            previous = (identity, rank)
    return groups


def merge_match_windows(cases, tables, metadata):
    """Recompute geometry over each merged interval; retain source possessions for EPV."""
    from src.defensive_shape import _frame_geometry
    from src.defensive_line_distances import window_line_distances

    if cases.empty:
        return cases.copy()
    groups = consecutive_window_groups(cases, tables['events'], tables['phases'], metadata)
    records = []
    for group in groups:
        members = cases.loc[group].sort_values(['frame_start', 'frame_end'])
        row = members.iloc[0].to_dict()
        row['frame_end'] = members.frame_end.max()
        row['source_windows'] = list(zip(members.frame_start.astype(int), members.frame_end.astype(int)))
        row['source_window_count'] = len(members)
        row['epv_delta'] = members.epv_delta.sum(min_count=len(members))
        records.append(row)
    merged = pd.DataFrame(records)
    # Clear old gap columns: regrouping across the longer interval may change validity.
    gap_columns = [c for c in merged if c.startswith('line_gap_')]
    merged.loc[:, gap_columns] = np.nan
    tracking = tables['tracking']
    keepers = tables['lineup'].loc[tables['lineup'].skillcorner_position.eq('GK'), 'player_id']
    for team, windows in merged.groupby('defending_team'):
        team_tracking = tracking.loc[tracking.team_name.eq(team) & ~tracking.player_id.isin(keepers)]
        geometry = dict(_frame_geometry(team_tracking, windows))
        periods = {period: rows.sort_values('frame')
                   for period, rows in team_tracking.groupby('period')}
        attack_id = next(metadata[side]['id'] for side in ('home_team', 'away_team')
                         if metadata[side]['name'] != team)
        possessions = tables['events'].loc[tables['events'].event_type.eq('player_possession')
                                          & tables['events'].team_id.eq(attack_id)]
        possession_periods = dict(tuple(possessions.groupby('period')))
        for idx, row in windows.iterrows():
            period_tracking = periods.get(row.period, team_tracking.iloc[:0])
            frames = period_tracking.frame.to_numpy()
            window = period_tracking.iloc[np.searchsorted(frames, row.frame_start):
                                          np.searchsorted(frames, row.frame_end, side='right')]
            expected = int(row.frame_end - row.frame_start + 1)
            samples = geometry[row.period].loc[row.frame_start:row.frame_end]
            merged.at[idx, 'compactness_hull_area_m2'] = samples.area.mean()
            merged.at[idx, 'geometry_frame_coverage'] = len(samples) / expected
            distance, coverage = center_back_distance(window, tables['lineup'], team, expected,
                                                      row.base_structure)
            merged.at[idx, 'center_back_distance_m'] = distance
            merged.at[idx, 'center_back_frame_coverage'] = coverage
            pairs, _, _ = window_line_distances(window, tables['lineup'], team, row.base_structure)
            for number, pair in enumerate(pairs, 1):
                merged.at[idx, f'line_gap_{number}_mean_m'] = pair['mean_gap_m']
                merged.at[idx, f'line_gap_{number}_max_m'] = pair['max_gap_m']
                merged.at[idx, f'line_gap_{number}_coverage'] = pair['valid_frames'] / expected
            period_possessions = possession_periods.get(row.period, possessions.iloc[:0])
            first = period_possessions.loc[period_possessions.frame_start.eq(row.frame_start)]
            last = period_possessions.loc[period_possessions.frame_end.eq(row.frame_end)]
            heights = pd.to_numeric(pd.Series([
                first.iloc[0].get('last_defensive_line_height_start') if len(first) else None,
                last.iloc[-1].get('last_defensive_line_height_end') if len(last) else None,
            ]), errors='coerce').replace([np.inf, -np.inf], np.nan)
            merged.at[idx, 'defensive_line_height_m'] = heights.mean() if heights.notna().all() else np.nan
    # Same total shown as EPV Danger on the pitch; retain epv_delta for existing consumers.
    merged['epv_danger'] = merged['epv_delta']
    merged['window_id'] = merged[WINDOW_KEYS].astype(str).agg('|'.join, axis=1)
    return merged


def scope_key(values):
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:16]


def selected_window_ids(event):
    """None means no filter; an empty box/lasso means an active empty selection."""
    selection = event.get('selection', {})
    points = selection.get('points', [])
    active = bool(points or selection.get('box') or selection.get('lasso'))
    if not active:
        return None
    return {str(point['customdata'][0]) for point in points if point.get('customdata')}


def intersection_windows(cases, selections):
    ids = set(cases.window_id)
    for selection in selections:
        if selection is not None:
            ids &= selection
    return cases.loc[cases.window_id.isin(ids)].copy()


def ordered_windows(cases):
    """Browse highest EPV Danger first, with deterministic ties and missing values last."""
    cases = cases.copy()
    cases['epv_danger'] = finite_numeric(cases['epv_danger'] if 'epv_danger' in cases else cases['epv_delta'])
    return cases.sort_values(['epv_danger', 'match_id', 'period', 'frame_start'],
                             ascending=[False, True, True, True], na_position='last',
                             kind='stable').reset_index(drop=True)


def strip_figure(cases, column, title, unit):
    """One dot per window, with stable vertical jitter and horizontal brushing."""
    import plotly.graph_objects as go
    observed = cases.loc[np.isfinite(pd.to_numeric(cases[column], errors='coerce'))].copy()
    jitter = observed.window_id.map(lambda key: int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xffffffff - .5)
    figure = go.Figure(go.Scatter(
        x=observed[column].tolist(), y=jitter.mul(.6).tolist(), mode='markers',
        marker=dict(size=7, color='#2563eb', opacity=.65),
        customdata=observed[['window_id', 'match_label', 'defensive_structure', 'period', 'frame_start', 'frame_end']].values.tolist(),
        hovertemplate=(f'%{{x:.2f}} {unit}<br>%{{customdata[1]}}<br>'
                       'Structure %{customdata[2]} · Period %{customdata[3]}<br>'
                       'Frames %{customdata[4]}–%{customdata[5]}<extra></extra>'),
        selected=dict(marker=dict(color='#1d4ed8', opacity=1)),
        unselected=dict(marker=dict(opacity=.12)),
    ))
    figure.update_layout(
        title=dict(text=f'{title} · {len(observed):,} windows', font=dict(size=15)),
        height=185, margin=dict(l=15, r=15, t=38, b=38),
        dragmode='select', selectdirection='h', clickmode='event+select',
        xaxis=dict(title=dict(text=unit), zeroline=False),
        yaxis=dict(visible=False, range=[-.5, .5], fixedrange=True),
        plot_bgcolor='#f8fafc', paper_bgcolor='rgba(0,0,0,0)', showlegend=False,
    )
    return figure, observed
