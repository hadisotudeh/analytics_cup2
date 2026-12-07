import unittest

import numpy as np
import pandas as pd

from src.defense_animation import defensive_line_groups
from src.defensive_lines import line_gap, line_groups, played_through


class DefensiveLinesTests(unittest.TestCase):
    def test_line_groups_are_the_app_grouping_without_single_player_lines(self):
        rng = np.random.default_rng(0)
        lineup = pd.DataFrame(dict(player_id=range(10), skillcorner_position='CM'))
        tracking = pd.DataFrame(dict(team_name='Home', period=1, frame=0, player_id=range(10),
                                     x=rng.uniform(-40, 0, 10), y=rng.uniform(-30, 30, 10)))
        depth = tracking.set_index('player_id').x
        for formation in ['4-4-2', '4-1-4-1', '5-3-2', '4-2-3-1', 'unlabeled']:
            app = [group for group in defensive_line_groups(tracking, lineup, 'Home', formation) if len(group) >= 2]
            self.assertEqual(line_groups(depth, formation), app)

    def test_line_gap_skips_the_lone_six(self):
        depth = pd.Series([-30] * 4 + [-25] + [-20] * 4 + [-5], index=range(10))
        self.assertAlmostEqual(line_gap(depth, '4-1-4-1'), 10)
        self.assertTrue(np.isnan(line_gap(depth, '4-4-1')))  # a 4-4-1 has nine players, not ten

    def test_played_through_needs_to_start_in_front_and_end_behind(self):
        np.testing.assert_array_equal(played_through([-15, -15, -25, -15], [-25, -18, -28, -25], [-20, -20, -20, np.nan]),
                                      [True, False, False, False])


if __name__ == '__main__':
    unittest.main()
