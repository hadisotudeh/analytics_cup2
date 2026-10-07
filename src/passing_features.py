"""Descriptive feature vectors for the explorer's passing-possession cases."""
import numpy as np
import pandas as pd

from src.defense_animation import window_epv_for
from src.organized_defense_viewer import passing_moments, formation_label


def convex_hull_area(points):
    """Monotone-chain hull and shoelace area in m²; degenerate hulls have area 0."""
    points = sorted(set(map(tuple, points)))
    if len(points) < 3:
        return np.nan
    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    halves = []
    for ordered in (points, points[::-1]):
        half = []
        for p in ordered:
            while len(half) >= 2 and cross(half[-2], half[-1], p) <= 0:
                half.pop()
            half.append(p)
        halves.append(half[:-1])
    hull = halves[0] + halves[1]
    return abs(sum(a[0]*b[1]-b[0]*a[1] for a, b in zip(hull, hull[1:]+hull[:1]))) / 2


def boolean(value):
    if pd.isna(value):
        return np.nan
    return {"true": 1., "1": 1., "1.0": 1., "false": 0., "0": 0., "0.0": 0.}.get(str(value).lower(), np.nan)


def match_passing_features(match_id, tables):
    """One row per team/period/start/end; only explicitly classified passes.

    Event summaries cover the associated possession window. Spatial features use
    the exact frame_end snapshot, without interpolation or future-frame fallback.
    """
    events, tracking = tables['events'], tables['tracking']
    lineup = tables['lineup']
    team_names = lineup.drop_duplicates('player_id').set_index('player_id')['team_name']
    teams = set(lineup.team_name.dropna())
    # Some event players are absent from the supplied match lineup. Resolve the
    # event's team ID using all known players, not just this possession's carrier.
    team_links = events[['team_id', 'player_id']].drop_duplicates().copy()
    team_links['team_name'] = team_links.player_id.map(team_names)
    team_links = team_links.dropna(subset=['team_id', 'team_name'])
    if team_links.groupby('team_id').team_name.nunique().gt(1).any():
        raise ValueError(f'Conflicting event-to-lineup team mappings for {match_id}')
    names_by_team_id = team_links.drop_duplicates('team_id').set_index('team_id').team_name
    keepers = set(lineup.loc[lineup.skillcorner_position.eq('GK'), 'player_id'])
    possessions = pd.concat([passing_moments(events, team) for team in events.team_id.dropna().unique()])
    possessions = possessions.loc[possessions.period.notna() & possessions.frame_start.notna()
                                  & possessions.frame_end.ge(possessions.frame_start)]
    linked = {key: group.drop_duplicates('event_id') for key, group in
              events.loc[events.associated_player_possession_event_id.notna()].groupby('associated_player_possession_event_id')}
    # Restrict snapshots before grouping: avoid a large dictionary of every match frame.
    keys = pd.MultiIndex.from_frame(possessions[['period', 'frame_end']].rename(columns={'frame_end': 'frame'}).drop_duplicates())
    selected = tracking.loc[pd.MultiIndex.from_frame(tracking[['period', 'frame']]).isin(keys)]
    snapshots = dict(tuple(selected.groupby(['period', 'frame', 'team_name'])))
    records = []
    for (team, period, start, end), group in possessions.groupby(['team_id', 'period', 'frame_start', 'frame_end'], sort=True):
        p = group.iloc[0]
        attack = names_by_team_id.get(team)
        opponents = teams - {attack}
        if attack not in teams or len(opponents) != 1:
            raise ValueError(f'Cannot identify defending team for {match_id}: {p.event_id}')
        defend = next(iter(opponents))
        associated = pd.concat([linked.get(eid, events.iloc[:0]) for eid in group.event_id.unique()]).drop_duplicates('event_id')
        associated = associated.loc[associated.period.eq(period) & associated.frame_start.le(end) & associated.frame_end.ge(start)]
        runs = associated.loc[associated.event_type.eq('off_ball_run') & associated.team_id.eq(team)]
        engagements = associated.loc[associated.event_type.eq('on_ball_engagement') & associated.team_id.ne(team)
                                     & associated.player_in_possession_id.eq(p.player_id)]
        danger = engagements.possession_danger.map(boolean)
        points = snapshots.get((period, end, defend), tracking.iloc[:0])
        points = points.loc[~points.player_id.isin(keepers)].drop_duplicates('player_id')
        points = points.replace([np.inf, -np.inf], np.nan).dropna(subset=['x', 'y'])
        xy = points[['x', 'y']].to_numpy()
        r = dict(match_id=match_id, attacking_team_id=team, attacking_team=attack,
                 defending_team=defend, period=period, frame_start=start, frame_end=end,
                 possession_event_id=p.event_id, player_id=p.player_id,
                 defensive_structure=formation_label(p.defensive_structure),
                 organised_defense=boolean(p.organised_defense),
                 epv_danger=window_epv_for(group)['total'],
                 runs=len(runs), engagements=len(engagements),
                 pressing=int(engagements.event_subtype.isin(['pressing', 'counter_press', 'recovery_press']).sum()),
                 pressure_engagements=int(engagements.event_subtype.eq('pressure').sum()),
                 possession_danger=(1. if danger.eq(1).any() else 0. if len(danger) and danger.notna().all() else np.nan),
                 compactness_hull_area_m2=convex_hull_area(xy),
                 tracked_defenders=len(points),
                 defensive_depth_m=np.ptp(xy[:, 0]) if len(xy) else np.nan,
                 defensive_width_m=np.ptp(xy[:, 1]) if len(xy) else np.nan,
                 possession_duration_s=p.get('duration', np.nan),
                 defending_score_margin=p.opponent_team_score-p.team_score,
                 pressure=p.overall_pressure_end,
                 passing_option_ease=p.passing_option_ease_end,
                 potential_line_breaks=p.n_passing_options_line_break)
        for col in ['n_off_ball_runs', 'n_passing_options', 'n_passing_options_at_end',
                    'n_passing_options_first_line_break', 'n_passing_options_second_last_line_break',
                    'n_passing_options_last_line_break', 'n_defensive_lines',
                    'possession_epv_for_start', 'possession_epv_for_end', 'x_end', 'y_end']:
            r[col] = p.get(col, np.nan)
        records.append(r)
    return pd.DataFrame(records)


CATEGORICAL_FEATURES = ['defensive_structure', 'pressure', 'passing_option_ease']
NUMERIC_FEATURES = [
    'epv_danger', 'organised_defense', 'runs', 'engagements', 'compactness_hull_area_m2',
    'pressing', 'pressure_engagements', 'possession_danger', 'potential_line_breaks',
    'tracked_defenders', 'defensive_depth_m', 'defensive_width_m', 'possession_duration_s',
    'defending_score_margin', 'n_off_ball_runs', 'n_passing_options', 'n_passing_options_at_end',
    'n_passing_options_first_line_break', 'n_passing_options_second_last_line_break',
    'n_passing_options_last_line_break', 'n_defensive_lines', 'possession_epv_for_start',
    'possession_epv_for_end', 'x_end', 'y_end',
]


def encode_passing_features(cases):
    """Named numeric matrix; categorical missingness is its own indicator.

    Numeric missingness stays NaN, with a separate indicator per numeric column.
    Fit any imputation/scaling and freeze categorical vocabulary on training data
    before using this descriptive matrix for predictive modelling.
    """
    numeric = cases.reindex(columns=NUMERIC_FEATURES).apply(pd.to_numeric, errors='coerce')
    categories = pd.get_dummies(cases.reindex(columns=CATEGORICAL_FEATURES).astype('string'),
                                dummy_na=True, dtype=float)
    missing = numeric.isna().astype(float).add_suffix('__missing')
    return pd.concat([numeric, missing, categories], axis=1).astype(float)
