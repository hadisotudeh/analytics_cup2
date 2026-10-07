import unittest

import numpy as np
import pandas as pd

from src.defensive_line_distances import window_line_distances


class SingletonLineTests(unittest.TestCase):
    def fixture(self):
        depths = [-30] * 4 + [-15] + [0] * 4 + [20]
        window = pd.DataFrame([
            dict(period=1, frame=frame, player_id=i, team_name='A', x=x, y=i)
            for frame in [1, 2] for i, x in enumerate(depths)
        ])
        lineup = pd.DataFrame({'player_id': range(10), 'skillcorner_position': ['CB'] * 10})
        return window, lineup

    def test_4141_has_four_lines_and_three_adjacent_gaps(self):
        window, lineup = self.fixture()
        pairs, count, status = window_line_distances(window, lineup, 'A', '4-1-4-1')
        self.assertEqual((count, status), (4, 'ok'))
        self.assertEqual([p['mean_gap_m'] for p in pairs], [15, 15, 20])
        self.assertEqual([(p['back_players'], p['front_players']) for p in pairs],
                         [(4, 1), (1, 4), (4, 1)])
        self.assertEqual([p['valid_frames'] for p in pairs], [2, 2, 2])

    def test_missing_singleton_only_excludes_its_adjacent_pairs(self):
        window, lineup = self.fixture()
        window.loc[window.frame.eq(2) & window.player_id.eq(4), 'x'] = np.nan
        pairs, count, status = window_line_distances(window, lineup, 'A', '4141')
        self.assertEqual((count, status), (4, 'ok'))
        self.assertEqual([p['valid_frames'] for p in pairs], [1, 1, 2])
        self.assertEqual([p['mean_gap_m'] for p in pairs], [15, 15, 20])
