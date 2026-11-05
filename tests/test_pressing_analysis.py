import unittest

import numpy as np
import pandas as pd
from scipy import stats

from src.pressing_analysis import add_situation, ball_proximity, held_out_predictions, rank_normal

METADATA = {'home_team': {'id': 1, 'name': 'Home'}, 'away_team': {'id': 2, 'name': 'Away'},
            'home_team_side': ['right_to_left', 'left_to_right']}


class PressingAnalysisTests(unittest.TestCase):
    def test_situation_uses_first_possession_and_outcomes_use_the_whole_window(self):
        windows = pd.DataFrame([dict(defending_team='Away', period=1, frame_start=0, frame_end=30)])
        possession = dict(event_type='player_possession', team_id=1, period=1, x_start=10., y_start=-7.,
                          possession_epv_for_start=.02, game_state='drawing', start_type='pass_reception',
                          overall_pressure_start='high_pressure', lead_to_shot=False,
                          team_possession_loss_in_phase=False)
        events = pd.DataFrame([
            dict(possession, frame_start=15, x_start=30., overall_pressure_start='no_pressure',
                 lead_to_shot=True, team_possession_loss_in_phase=True),
            dict(possession, frame_start=0),
            dict(possession, frame_start=40, lead_to_shot=True),  # after the window
            dict(possession, frame_start=5, team_id=2),          # the defending team
        ])
        row = add_situation(windows, events, METADATA).iloc[0]
        self.assertEqual((row.start_x, row.start_abs_y, row.start_epv), (10., 7., .02))
        self.assertEqual(row.pressure_level, 3)
        self.assertTrue(row.shot)
        self.assertTrue(row.ball_won_back)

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

    def test_rank_normal(self):
        np.testing.assert_allclose(rank_normal(pd.Series([3., 1., 2.])),
                                   stats.norm.ppf([5 / 6, 1 / 6, .5]))


if __name__ == '__main__':
    unittest.main()
