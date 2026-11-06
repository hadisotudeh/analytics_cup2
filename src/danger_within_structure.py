"""What explains EPV Danger within a defensive structure: pressure on the ball, and the gap
between the back line and the line in front of it, beyond the situation at the start.

Windows are the merged organised-defence windows of the Overall page. Every
model is fitted on 19 matches and scores the 20th, so no score comes from a
model that saw the match it is scoring.
"""
import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from src.all_matches_analysis import build_analysis_windows
from src.cache import cached_match_result
from src.data_parser import SkillCorner
from src.defense_animation import defensive_line_groups
from src.project import DATA, EXCLUDED_PHASES, ROOT
from src.streamlit_explorer import file_signature

PRESSURE_LEVELS = {'no_pressure': 0, 'low_pressure': 1, 'medium_pressure': 2,
                   'high_pressure': 3, 'very_high_pressure': 4}
# The situation at the start of the window: the baseline every other measure must beat.
SITUATION_CATEGORIES = ['defending_phase', 'game_state', 'start_type']
SITUATION_NUMBERS = ['start_epv', 'start_abs_y']
# What the attack had at the start of the first possession, for checks that hold these fixed.
OPTIONS_AND_RUNS = ['n_passing_options_at_start', 'n_passing_options_ahead_at_start', 'n_off_ball_runs']
CLOSE_METRES = 5
# SkillCorner names lines from the attacker's view: the first line is the defenders' front line.
LINE_DEPTH = {'first': 1, 'second_last': 2, 'last': 3}


def is_true(values):
    """SkillCorner booleans arrive as True/False, 'True'/'False' or missing."""
    return values.astype(str).str.lower().eq('true')


def team_sign(metadata, team, period):
    """+1 or -1 to turn raw stadium coordinates into this team's own attacking direction."""
    home = 1 if metadata['home_team_side'][int(period) - 1] == 'left_to_right' else -1
    return home if team == metadata['home_team']['name'] else -home


def add_situation(windows, events, metadata):
    """Attach the attacking team's first possession (situation, pressure) and window outcomes."""
    names = {metadata[side]['name']: metadata[side]['id'] for side in ('home_team', 'away_team')}
    windows = windows.reset_index(drop=True)
    windows['attacking_team'] = [next(n for n in names if n != team) for team in windows.defending_team]
    windows['attacking_team_id'] = windows.attacking_team.map(names)
    possessions = events.loc[events.event_type.eq('player_possession'),
                             ['team_id', 'period', 'frame_start', 'x_start', 'y_start',
                              'possession_epv_for_start', 'game_state', 'start_type',
                              'overall_pressure_start', 'lead_to_shot',
                              'team_possession_loss_in_phase', 'furthest_line_break', 'pass_outcome']
                             + OPTIONS_AND_RUNS]
    pairs = windows.reset_index().merge(
        possessions.rename(columns={'frame_start': 'possession_start', 'team_id': 'attacking_team_id'}),
        on=['attacking_team_id', 'period'])
    pairs = pairs.loc[pairs.possession_start.between(pairs.frame_start, pairs.frame_end)]
    pairs['shot'] = is_true(pairs.lead_to_shot)
    # 0 = no completed line-breaking pass, 3 = the last line was broken.
    pairs['depth'] = pairs.furthest_line_break.map(LINE_DEPTH).where(pairs.pass_outcome.eq('successful')).fillna(0)
    pairs = pairs.sort_values(['index', 'possession_start'], kind='stable')
    by_window = pairs.groupby('index')
    # Whole rows, not groupby.first(): that fills a missing value from a later possession.
    first = pairs.drop_duplicates('index').set_index('index')
    last = pairs.drop_duplicates('index', keep='last').set_index('index')
    # Event coordinates already point in the attacking direction: +x is towards the defended goal.
    windows['start_x'] = first.x_start
    windows['start_abs_y'] = first.y_start.abs()
    windows['start_epv'] = first.possession_epv_for_start
    windows['game_state'] = first.game_state
    windows['start_type'] = first.start_type
    windows['pressure_level'] = first.overall_pressure_start.map(PRESSURE_LEVELS)
    windows[OPTIONS_AND_RUNS] = first[OPTIONS_AND_RUNS]
    windows['shot'] = by_window.shot.any()
    windows['ball_won_back'] = is_true(last.team_possession_loss_in_phase)
    windows['line_break_depth'] = by_window.depth.max().astype(int)
    return windows


def ball_proximity(windows, tracking, ball, metadata, seconds=1, fps=10):
    """Per window, over its first `seconds`: nearest outfield defender's distance to the ball
    and the number of outfield defenders within CLOSE_METRES, both averaged over frames."""
    frames = windows[['defending_team', 'period', 'frame_start', 'frame_end']].reset_index()
    frames = frames.loc[frames.index.repeat(seconds * fps)]
    frames['frame'] = frames.frame_start + frames.groupby('index').cumcount()
    frames = frames.loc[frames.frame.le(frames.frame_end)]
    frames['sign'] = [team_sign(metadata, t, p) for t, p in zip(frames.defending_team, frames.period)]
    frames = frames.merge(ball[['period', 'frame', 'x', 'y']].dropna(), on=['period', 'frame'])
    frames['ball_x'], frames['ball_y'] = frames.x * frames.sign, frames.y * frames.sign
    players = frames[['index', 'defending_team', 'period', 'frame', 'ball_x', 'ball_y']].merge(
        tracking[['team_name', 'period', 'frame', 'x', 'y']].rename(columns={'team_name': 'defending_team'}),
        on=['defending_team', 'period', 'frame'])
    players['distance'] = np.hypot(players.x - players.ball_x, players.y - players.ball_y)
    per_frame = players.groupby(['index', 'frame']).distance.agg(
        nearest_defender_m='min', defenders_close=lambda d: int((d <= CLOSE_METRES).sum()))
    measures = per_frame.groupby('index').mean()
    return windows.join(measures)


def line_gap_at_start(windows, tracking, lineup, seconds=1, fps=10):
    """Per window: longitudinal gap between the back line and the line in front of it,
    averaged over the first `seconds`. Line membership is the app's red-line grouping, without
    single-player groups: SkillCorner only counts two or more players as a line."""
    gaps = pd.Series(np.nan, index=windows.index)
    for (team, period), rows in windows.groupby(['defending_team', 'period']):
        team_tracking = tracking.loc[tracking.team_name.eq(team) & tracking.period.eq(period)].sort_values('frame')
        frames = team_tracking.frame.to_numpy()
        for index, row in rows.iterrows():
            window = team_tracking.iloc[np.searchsorted(frames, row.frame_start):
                                        np.searchsorted(frames, row.frame_end, side='right')]
            groups = [group for group in defensive_line_groups(window, lineup, team, row.base_structure)
                      if len(group) >= 2]
            if len(groups) < 2:
                continue
            start = window.loc[window.frame.lt(row.frame_start + seconds * fps)]
            depth = start.pivot_table(index='frame', columns='player_id', values='x')
            gaps[index] = (depth.reindex(columns=groups[1]).mean(axis=1)
                           - depth.reindex(columns=groups[0]).mean(axis=1)).abs().mean()
    return windows.assign(line_gap_start_m=gaps)


def parsed_tables(match_id):
    """Parsed tracking tables, shared with the app's cache in .cache/parsed_matches."""
    def parse():
        parser = SkillCorner(DATA)
        try:
            return dict(zip(('metadata', 'lineup', 'tracking', 'events', 'phases', 'goalkeepers', 'ball'),
                            parser.load(match_id), strict=True))
        finally:
            parser.session.close()
    return cached_match_result(ROOT / '.cache/parsed_matches', match_id, file_signature(DATA, match_id),
                               (ROOT / 'src/data_parser.py').stat().st_mtime_ns, parse)


def match_windows(match_id):
    """All analysed windows of one match with situation, pressure measures and outcomes."""
    tables = parsed_tables(match_id)
    metadata = json.loads((DATA / f'{match_id}_meta.json').read_text())
    windows = build_analysis_windows(match_id, tables['events'], tables['phases'], metadata)
    windows = windows.loc[~windows.defending_phase.isin(EXCLUDED_PHASES) & windows.epv_danger.notna()]
    windows = add_situation(windows, tables['events'], metadata)
    windows = ball_proximity(windows, tables['tracking'], tables['ball'], metadata)
    return line_gap_at_start(windows, tables['tracking'], tables['lineup'])


def rank_normal(values):
    """EPV Danger is heavy-tailed; rank it and map the ranks onto a normal curve."""
    return pd.Series(stats.norm.ppf((values.rank() - .5) / len(values)), index=values.index)


def situation_model(categories, numbers, raw=(), classify=False):
    """Situation plus extra columns; `raw` columns enter unscaled and last, so their
    coefficients are in their own units (metres, levels)."""
    return make_pipeline(
        ColumnTransformer([
            ('categories', OneHotEncoder(drop='first', handle_unknown='ignore', min_frequency=20), categories),
            ('numbers', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), numbers),
            # Danger does not change linearly with distance to goal.
            ('start_x', make_pipeline(SimpleImputer(strategy='median'),
                                      SplineTransformer(n_knots=5, include_bias=False)), ['start_x']),
            ('raw', SimpleImputer(strategy='median'), list(raw))]),
        LogisticRegression(C=np.inf, max_iter=5000) if classify else LinearRegression())


def held_out_predictions(cases, target, categories=(), numbers=(), classify=False):
    """Predict each match from a model fitted on all other matches (situation always included)."""
    categories, numbers = SITUATION_CATEGORIES + list(categories), SITUATION_NUMBERS + list(numbers)
    columns = categories + numbers + ['start_x']
    predictions = pd.Series(np.nan, index=cases.index)
    for match_id in cases.match_id.unique():
        model = situation_model(categories, numbers, classify=classify)
        train, test = cases.match_id.ne(match_id), cases.match_id.eq(match_id)
        model.fit(cases.loc[train, columns], cases.loc[train, target])
        predictions[test] = (model.predict_proba(cases.loc[test, columns])[:, 1] if classify
                             else model.predict(cases.loc[test, columns]))
    return predictions


def adjusted_effect(cases, target, column, categories=(), numbers=(), classify=False):
    """Coefficient of `column` per unit, adjusted for the situation, `categories` and `numbers`
    (a log odds ratio when `classify`). Pair with match_bootstrap for a confidence interval."""
    categories, numbers = SITUATION_CATEGORIES + list(categories), SITUATION_NUMBERS + list(numbers)
    model = situation_model(categories, numbers, raw=[column], classify=classify)
    model.fit(cases[categories + numbers + ['start_x', column]], cases[target])
    return float(np.ravel(model[-1].coef_)[-1])


def r_squared(actual, predicted):
    return 1 - ((actual - predicted) ** 2).sum() / ((actual - actual.mean()) ** 2).sum()


def match_bootstrap(cases, statistic, repeats=1000, seed=0):
    """Resample whole matches with replacement; returns the statistic for each resample."""
    rng = np.random.default_rng(seed)
    matches = cases.match_id.unique()
    groups = {m: cases.index[cases.match_id.eq(m)] for m in matches}
    return np.array([statistic(cases.loc[np.concatenate([groups[m] for m in rng.choice(matches, len(matches))])])
                     for _ in range(repeats)])
