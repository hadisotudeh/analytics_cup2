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
from src.block_features import block_features, window_lines
from src.defensive_lines import played_through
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


def lines_on_camera(windows, tracking, lineup, match_id, fps=10):
    """Per window: was every back-line and midfield-line player detected by the broadcast camera in
    every frame of the first second? Undetected players have extrapolated positions."""
    needed = {(int(w.period), f) for w in windows.itertuples()
              for f in range(int(w.frame_start), int(min(w.frame_start + fps - 1, w.frame_end)) + 1)}
    detected = {}
    with (DATA / f'{match_id}_tracking.jsonl').open(encoding='utf-8') as source:
        for line in source:
            row = json.loads(line)
            if row.get('period') and (int(row['period']), row['frame']) in needed:
                detected.update({(row['frame'], p['player_id']): bool(p.get('is_detected')) for p in row['player_data']})
    on_camera = pd.Series(np.nan, index=windows.index, dtype=object)
    for index, w in windows.iterrows():
        end = min(w.frame_start + fps - 1, w.frame_end)
        first = tracking.loc[tracking.period.eq(w.period) & tracking.frame.between(w.frame_start, end)
                             & tracking.team_name.eq(w.defending_team)]
        groups = window_lines(first, lineup, w.defending_team, w.base_structure)
        if len(groups) >= 2:
            on_camera[index] = all(detected.get((f, p), False) for f in range(int(w.frame_start), int(end) + 1)
                                   for p in groups[0] + groups[1])
    return on_camera


def tracked_through(windows, tracking, lineup, events, fps=10):
    """Per window: did a completed pass go from in front of the defence's midfield line to behind it?
    The midfield line is the next line of two or more in front of the back line (as for the gap),
    taken where its players stand at the moment of the pass. Missing without two lines."""
    passes = events.loc[events.event_type.eq('player_possession') & events.pass_outcome.eq('successful'),
                        ['team_id', 'period', 'frame_start', 'frame_end', 'x_end', 'player_targeted_x_reception']]
    through = pd.Series(np.nan, index=windows.index, dtype=object)
    for index, w in windows.iterrows():
        period = tracking.loc[tracking.period.eq(w.period)]
        groups = window_lines(period.loc[period.frame.between(w.frame_start, min(w.frame_start + fps - 1, w.frame_end))],
                              lineup, w.defending_team, w.base_structure)
        if len(groups) < 2:
            continue
        mine = passes.loc[passes.team_id.eq(w.attacking_team_id) & passes.period.eq(w.period)
                          & passes.frame_start.between(w.frame_start, w.frame_end)]
        midfield = period.loc[period.frame.isin(mine.frame_end) & period.player_id.isin(groups[1])].groupby('frame').x.mean()
        # Event coordinates point the attacking way; the defending team's x points the other way.
        through[index] = bool(played_through(-mine.x_end, -mine.player_targeted_x_reception,
                                             mine.frame_end.map(midfield)).any())
    return through


def match_windows(match_id):
    """All analysed windows of one match with situation, pressure, the block's shape and outcomes."""
    tables = parsed_tables(match_id)
    metadata = json.loads((DATA / f'{match_id}_meta.json').read_text(encoding='utf-8'))
    windows = build_analysis_windows(match_id, tables['events'], tables['phases'], metadata)
    windows = windows.loc[~windows.defending_phase.isin(EXCLUDED_PHASES) & windows.epv_danger.notna()]
    windows = add_situation(windows, tables['events'], metadata)
    windows = ball_proximity(windows, tables['tracking'], tables['ball'], metadata)
    windows = block_features(windows, tables['tracking'], tables['lineup'])
    # Robustness: the same gap at the moment of reception and over the first half second.
    for column, seconds in [('gap_at_reception_m', .1), ('gap_half_second_m', .5)]:
        windows[column] = block_features(windows[['defending_team', 'period', 'frame_start', 'frame_end', 'base_structure']],
                                         tables['tracking'], tables['lineup'], seconds=seconds).line_gap_m
    windows['lines_on_camera'] = lines_on_camera(windows, tables['tracking'], tables['lineup'], match_id)
    windows['tracked_through'] = tracked_through(windows, tables['tracking'], tables['lineup'], tables['events'])
    return windows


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
        # Newton steps: lbfgs stopped short of the maximum likelihood on the unscaled raw column.
        LogisticRegression(C=np.inf, solver='newton-cholesky', max_iter=1000) if classify else LinearRegression())


def leave_one_match_out(cases, target, columns, make_model, classify=False):
    """Predict each match from a fresh `make_model()` fitted on all other matches."""
    predictions = pd.Series(np.nan, index=cases.index)
    for match_id in cases.match_id.unique():
        train, test = cases.match_id.ne(match_id), cases.match_id.eq(match_id)
        model = make_model().fit(cases.loc[train, columns], cases.loc[train, target])
        predictions[test] = (model.predict_proba(cases.loc[test, columns])[:, 1] if classify
                             else model.predict(cases.loc[test, columns]))
    return predictions


def held_out_predictions(cases, target, categories=(), numbers=(), classify=False):
    """Predict each match from a model fitted on all other matches (situation always included)."""
    categories, numbers = SITUATION_CATEGORIES + list(categories), SITUATION_NUMBERS + list(numbers)
    return leave_one_match_out(cases, target, categories + numbers + ['start_x'],
                               lambda: situation_model(categories, numbers, classify=classify), classify)


def fitted_with(cases, target, column, categories=(), numbers=(), classify=False):
    """The situation model plus `categories`, `numbers` and `column` (unscaled, last), fitted on all
    cases. Returns the model and the columns it reads."""
    categories, numbers = SITUATION_CATEGORIES + list(categories), SITUATION_NUMBERS + list(numbers)
    columns = categories + numbers + ['start_x', column]
    model = situation_model(categories, numbers, raw=[column], classify=classify)
    return model.fit(cases[columns], cases[target]), columns


def adjusted_effect(cases, target, column, categories=(), numbers=(), classify=False):
    """Coefficient of `column` per unit, adjusted for the situation, `categories` and `numbers`
    (a log odds ratio when `classify`). Pair with match_bootstrap for a confidence interval."""
    model, _ = fitted_with(cases, target, column, categories, numbers, classify)
    return float(np.ravel(model[-1].coef_)[-1])


def predicted_at(cases, target, column, values, categories=(), numbers=(), classify=False):
    """Average predicted outcome with `column` set to each of `values` for every window, the rest
    as observed (a probability when `classify`)."""
    model, columns = fitted_with(cases, target, column, categories, numbers, classify)
    predict = (lambda x: model.predict_proba(x)[:, 1]) if classify else model.predict
    return [float(predict(cases[columns].assign(**{column: value})).mean()) for value in values]


def r_squared(actual, predicted):
    return 1 - ((actual - predicted) ** 2).sum() / ((actual - actual.mean()) ** 2).sum()


def match_bootstrap(cases, statistic, repeats=1000, seed=0):
    """Resample whole matches with replacement; returns the statistic for each resample."""
    rng = np.random.default_rng(seed)
    matches = cases.match_id.unique()
    groups = {m: cases.index[cases.match_id.eq(m)] for m in matches}
    return np.array([statistic(cases.loc[np.concatenate([groups[m] for m in rng.choice(matches, len(matches))])])
                     for _ in range(repeats)])
