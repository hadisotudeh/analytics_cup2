"""Does pressure on the ball explain EPV Danger beyond the situation and the defensive structure?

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
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from src.all_matches_analysis import build_analysis_windows
from src.cache import cached_match_result
from src.data_parser import SkillCorner
from src.project import DATA, EXCLUDED_PHASES, ROOT
from src.streamlit_explorer import file_signature

PRESSURE_LEVELS = {'no_pressure': 0, 'low_pressure': 1, 'medium_pressure': 2,
                   'high_pressure': 3, 'very_high_pressure': 4}
# The situation at the start of the window: the baseline every other measure must beat.
SITUATION_CATEGORIES = ['defending_phase', 'game_state', 'start_type']
SITUATION_NUMBERS = ['start_epv', 'start_abs_y']
CLOSE_METRES = 5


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
                              'team_possession_loss_in_phase']]
    pairs = windows.reset_index().merge(
        possessions.rename(columns={'frame_start': 'possession_start', 'team_id': 'attacking_team_id'}),
        on=['attacking_team_id', 'period'])
    pairs = pairs.loc[pairs.possession_start.between(pairs.frame_start, pairs.frame_end)]
    pairs = pairs.sort_values(['index', 'possession_start'], kind='stable').groupby('index')
    first, last = pairs.first(), pairs.last()
    # Event coordinates already point in the attacking direction: +x is towards the defended goal.
    windows['start_x'] = first.x_start
    windows['start_abs_y'] = first.y_start.abs()
    windows['start_epv'] = first.possession_epv_for_start
    windows['game_state'] = first.game_state
    windows['start_type'] = first.start_type
    windows['pressure_level'] = first.overall_pressure_start.map(PRESSURE_LEVELS)
    windows['shot'] = pairs.lead_to_shot.apply(lambda s: s.astype(str).str.lower().eq('true').any())
    windows['ball_won_back'] = last.team_possession_loss_in_phase.astype(str).str.lower().eq('true')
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
    return ball_proximity(windows, tables['tracking'], tables['ball'], metadata)


def rank_normal(values):
    """EPV Danger is heavy-tailed; rank it and map the ranks onto a normal curve."""
    return pd.Series(stats.norm.ppf((values.rank() - .5) / len(values)), index=values.index)


def held_out_predictions(cases, target, categories=(), numbers=(), classify=False):
    """Predict each match from a model fitted on all other matches (situation always included)."""
    categories, numbers = SITUATION_CATEGORIES + list(categories), SITUATION_NUMBERS + list(numbers)
    columns = categories + numbers + ['start_x']
    predictions = pd.Series(np.nan, index=cases.index)
    for match_id in cases.match_id.unique():
        model = make_pipeline(
            ColumnTransformer([
                ('categories', OneHotEncoder(handle_unknown='ignore', min_frequency=20), categories),
                ('numbers', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), numbers),
                # Danger does not change linearly with distance to goal.
                ('start_x', make_pipeline(SimpleImputer(strategy='median'), SplineTransformer(n_knots=5)),
                 ['start_x'])]),
            LogisticRegression(max_iter=2000) if classify else Ridge(alpha=1.0))
        train, test = cases.match_id.ne(match_id), cases.match_id.eq(match_id)
        model.fit(cases.loc[train, columns], cases.loc[train, target])
        predictions[test] = (model.predict_proba(cases.loc[test, columns])[:, 1] if classify
                             else model.predict(cases.loc[test, columns]))
    return predictions


def r_squared(actual, predicted):
    return 1 - ((actual - predicted) ** 2).sum() / ((actual - actual.mean()) ** 2).sum()


def match_bootstrap(cases, statistic, repeats=1000, seed=0):
    """Resample whole matches with replacement; returns the statistic for each resample."""
    rng = np.random.default_rng(seed)
    matches = cases.match_id.unique()
    groups = {m: cases.index[cases.match_id.eq(m)] for m in matches}
    return np.array([statistic(cases.loc[np.concatenate([groups[m] for m in rng.choice(matches, len(matches))])])
                     for _ in range(repeats)])
