import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import stats

from src.danger_within_structure import (add_situation, adjusted_effect, ball_proximity, held_out_predictions,
                                         lines_on_camera, predicted_at, rank_normal, tracked_through)

METADATA = {'home_team': {'id': 1, 'name': 'Home'}, 'away_team': {'id': 2, 'name': 'Away'},
            'home_team_side': ['right_to_left', 'left_to_right']}


class DangerWithinStructureTests(unittest.TestCase):
    def test_situation_uses_first_possession_and_outcomes_use_the_whole_window(self):
        windows = pd.DataFrame([dict(defending_team='Away', period=1, frame_start=0, frame_end=30)])
        possession = dict(event_type='player_possession', team_id=1, period=1, x_start=10., y_start=-7.,
                          possession_epv_for_start=.02, game_state='drawing', start_type='pass_reception',
                          overall_pressure_start='high_pressure', lead_to_shot=False,
                          team_possession_loss_in_phase=False, furthest_line_break=np.nan,
                          pass_outcome='successful', n_passing_options_at_start=2,
                          n_passing_options_ahead_at_start=np.nan, n_off_ball_runs=0)
        events = pd.DataFrame([
            dict(possession, frame_start=15, x_start=30., overall_pressure_start='no_pressure',
                 lead_to_shot=True, team_possession_loss_in_phase=True),
            # Broke the last line, but the pass failed: does not count.
            dict(possession, frame_start=0, furthest_line_break='last', pass_outcome='unsuccessful',
                 n_off_ball_runs=3),
            # A later possession must not fill in what the first one did not record.
            dict(possession, frame_start=8, x_start=20., furthest_line_break='second_last',
                 n_passing_options_ahead_at_start=4),
            dict(possession, frame_start=40, lead_to_shot=True),  # after the window
            dict(possession, frame_start=5, team_id=2),          # the defending team
        ])
        row = add_situation(windows, events, METADATA).iloc[0]
        self.assertEqual((row.start_x, row.start_abs_y, row.start_epv), (10., 7., .02))
        self.assertEqual(row.pressure_level, 3)
        self.assertTrue(row.shot)
        self.assertTrue(row.ball_won_back)
        self.assertEqual(row.line_break_depth, 2)
        self.assertEqual(row.n_off_ball_runs, 3)
        self.assertTrue(np.isnan(row.n_passing_options_ahead_at_start))

    def test_ball_proximity_orients_the_ball_and_stops_at_the_window_end(self):
        # Home defends right to left in period 1, so raw ball x=-2 is x=2 in its own direction.
        windows = pd.DataFrame([dict(defending_team='Home', period=1, frame_start=0, frame_end=1)])
        ball = pd.DataFrame(dict(period=1, frame=[0, 1, 2], x=-2., y=0.))
        tracking = pd.DataFrame([
            dict(team_name='Home', frame=0, x=5, y=0), dict(team_name='Home', frame=0, x=2, y=4),
            dict(team_name='Home', frame=0, x=20, y=0), dict(team_name='Away', frame=0, x=2, y=0),
            dict(team_name='Home', frame=1, x=8, y=0), dict(team_name='Home', frame=1, x=2, y=4),
            dict(team_name='Home', frame=2, x=2, y=0),  # after the window
        ]).assign(period=1)
        row = ball_proximity(windows, tracking, ball, METADATA).iloc[0]
        self.assertAlmostEqual(row.nearest_defender_m, (3 + 4) / 2)
        self.assertAlmostEqual(row.defenders_close, (2 + 1) / 2)

    def test_held_out_predictions_never_see_the_scored_match(self):
        rng = np.random.default_rng(0)
        cases = pd.DataFrame(dict(match_id=np.repeat([1, 2, 3], 40), start_x=rng.uniform(-50, 50, 120),
                                  start_abs_y=rng.uniform(0, 30, 120), start_epv=rng.uniform(0, .1, 120),
                                  defending_phase='mid_block', game_state='drawing',
                                  start_type='pass_reception', y=rng.normal(size=120)))
        before = held_out_predictions(cases, 'y')
        cases.loc[cases.match_id.eq(1), 'y'] += 100
        after = held_out_predictions(cases, 'y')
        pd.testing.assert_series_equal(before[cases.match_id.eq(1)], after[cases.match_id.eq(1)])

    def test_adjusted_effect_recovers_a_known_slope_despite_the_situation(self):
        rng = np.random.default_rng(1)
        n = 3000
        cases = pd.DataFrame(dict(match_id=rng.integers(0, 20, n), start_x=rng.uniform(-50, 50, n),
                                  start_abs_y=rng.uniform(0, 30, n), start_epv=rng.uniform(0, .1, n),
                                  defending_phase=rng.choice(['low_block', 'high_block'], n),
                                  game_state='drawing', start_type='pass_reception'))
        # The gap is partly driven by ball position, which also drives the outcome.
        cases['gap'] = 10 + cases.start_x / 10 + rng.normal(size=n)
        cases['y'] = .3 * cases.gap + (cases.start_x / 25) ** 2 + 50 * cases.start_epv + rng.normal(size=n)
        self.assertAlmostEqual(adjusted_effect(cases, 'y', 'gap'), .3, delta=.05)

    def test_predicted_at_sets_the_column_for_every_window(self):
        rng = np.random.default_rng(2)
        n = 2000
        cases = pd.DataFrame(dict(match_id=rng.integers(0, 20, n), start_x=rng.uniform(-50, 50, n),
                                  start_abs_y=rng.uniform(0, 30, n), start_epv=rng.uniform(0, .1, n),
                                  defending_phase='mid_block', game_state='drawing', start_type='pass_reception',
                                  gap=rng.uniform(5, 20, n)))
        cases['y'] = .3 * cases.gap + cases.start_x / 10 + rng.normal(size=n)
        tight, wide = predicted_at(cases, 'y', 'gap', [9, 14])
        self.assertAlmostEqual(wide - tight, .3 * 5, delta=.1)
        cases['through'] = (cases.y > cases.y.median()).astype(int)
        low, high = predicted_at(cases, 'through', 'gap', [9, 14], classify=True)
        self.assertTrue(0 < low < high < 1)

    def test_lines_on_camera_needs_every_line_player_in_every_frame(self):
        lineup = pd.DataFrame(dict(player_id=range(10), skillcorner_position='CM'))
        x = [-30] * 4 + [-20] * 4 + [-10] * 2
        tracking = pd.DataFrame([dict(team_name='Home', period=1, frame=f, player_id=p, x=x[p], y=float(p))
                                 for f in range(30) for p in range(10)])
        # Back-line player 2 is off camera in frame 3 only; the striker (9) never counts.
        frames = [dict(frame=f, period=1, player_data=[dict(player_id=p, is_detected=not ((p == 2 and f == 3) or p == 9))
                                                       for p in range(10)]) for f in range(30)]
        windows = pd.DataFrame([dict(defending_team='Home', period=1, frame_start=0, frame_end=19, base_structure='4-4-2'),
                                dict(defending_team='Home', period=1, frame_start=20, frame_end=29, base_structure='4-4-2'),
                                dict(defending_team='Home', period=1, frame_start=20, frame_end=29, base_structure='unlabeled')])
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / '1_tracking.jsonl').write_text('\n'.join(map(json.dumps, frames)), encoding='utf-8')
            with patch('src.danger_within_structure.DATA', Path(folder)):
                result = lines_on_camera(windows, tracking, lineup, match_id=1)
        self.assertEqual(result.iloc[0], False)
        self.assertEqual(result.iloc[1], True)
        self.assertTrue(pd.isna(result.iloc[2]))

    def test_tracked_through_needs_a_completed_pass_past_the_midfield_line(self):
        lineup = pd.DataFrame(dict(player_id=range(10), skillcorner_position='CM'))
        x = [-30] * 4 + [-20] * 4 + [-10] * 2
        tracking = pd.DataFrame([dict(team_name='Home', period=1, frame=f, player_id=p, x=x[p], y=float(p))
                                 for f in range(30) for p in range(10)])
        # Event x points the attacking way: 15 is -15 for the defenders, in front of their midfield
        # line at -20; 25 is -25, behind it.
        def possession(team, start, x_end, received, outcome='successful'):
            return dict(event_type='player_possession', team_id=team, period=1, frame_start=start, frame_end=start + 3,
                        x_end=x_end, player_targeted_x_reception=received, pass_outcome=outcome)
        events = pd.DataFrame([possession(2, 5, 15, 25),            # window 1: through the midfield line
                               possession(2, 21, 5, 15),            # window 2: stays in front of it
                               possession(2, 23, 15, 25, 'unsuccessful'),
                               possession(1, 25, 15, 25)])          # the defending team's own pass
        windows = pd.DataFrame([dict(defending_team='Home', attacking_team_id=2, period=1, frame_start=0, frame_end=19,
                                     base_structure='4-4-2'),
                                dict(defending_team='Home', attacking_team_id=2, period=1, frame_start=20, frame_end=29,
                                     base_structure='4-4-2'),
                                dict(defending_team='Home', attacking_team_id=2, period=1, frame_start=0, frame_end=19,
                                     base_structure='unlabeled')])
        result = tracked_through(windows, tracking, lineup, events)
        self.assertEqual(result.iloc[0], True)
        self.assertEqual(result.iloc[1], False)
        self.assertTrue(pd.isna(result.iloc[2]))

    def test_rank_normal(self):
        np.testing.assert_allclose(rank_normal(pd.Series([3., 1., 2.])),
                                   stats.norm.ppf([5 / 6, 1 / 6, .5]))


if __name__ == '__main__':
    unittest.main()
