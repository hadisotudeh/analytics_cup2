import unittest

import numpy as np
import pandas as pd

from src.block_features import block_features, hull_geometry, window_block_features


class BlockFeatureTests(unittest.TestCase):
    def test_hull_geometry(self):
        # Triangle (0,0), (10,0), (0,10) with one player inside at (2,2): hull 50 m², nobody on an
        # inner hull, and the largest Delaunay triangle is (10,0), (0,10), (2,2) = 50 - 10 - 10.
        result = hull_geometry(np.array([[0, 0], [10, 0], [0, 10], [2, 2]], dtype=float))
        self.assertAlmostEqual(result['hull_area_m2'], 50)
        self.assertAlmostEqual(result['layer_ratio'], 0)
        self.assertAlmostEqual(result['largest_triangle_m2'], 30)
        # A 10 x 10 square inside a 20 x 20 square: layer ratio 100 / 400.
        squares = [[0, 0], [20, 0], [20, 20], [0, 20], [5, 5], [15, 5], [15, 15], [5, 15]]
        self.assertAlmostEqual(hull_geometry(np.array(squares, dtype=float))['layer_ratio'], .25)

    def test_window_features_for_a_four_four_two(self):
        lineup = pd.DataFrame(dict(player_id=range(10), skillcorner_position='CM'))
        x = [-30] * 4 + [-20] * 4 + [-10] * 2
        y = [-15, -5, 5, 15, -18, -2, 2, 18, -5, 5]

        def defenders(frame, back_x):
            return [dict(team_name='Home', period=1, frame=frame, player_id=p, x=back_x if p < 4 else x[p], y=y[p])
                    for p in range(10)]
        # Attackers are stored in their own direction: (25, 0) is (-25, 0) for the defending team,
        # between the back line (-30) and the midfield (-20). The second is outside the block's width,
        # the third is in front of the midfield.
        attackers = [dict(team_name='Away', period=1, frame=f, player_id=100 + i, x=ax, y=ay)
                     for f in range(10, 20) for i, (ax, ay) in enumerate([(25, 0), (25, -30), (5, 0)])]
        start = pd.DataFrame([row for f in range(10, 20) for row in defenders(f, -30)] + attackers)
        # In the second before the possession, the back line stepped up 2 m; nobody else moved.
        before = pd.DataFrame(defenders(0, -32) + defenders(10, -30))
        features = window_block_features(start, before, lineup, 'Home', '4-4-2', fps=10)
        self.assertEqual((features['block_width_m'], features['block_length_m']), (36, 20))
        self.assertAlmostEqual(features['line_gap_m'], 10)
        self.assertAlmostEqual(features['second_gap_m'], 10)
        self.assertAlmostEqual(features['lateral_gap_back_m'], 10)
        self.assertAlmostEqual(features['lateral_gap_middle_m'], 16)
        self.assertEqual(features['attackers_between_lines'], 1)
        self.assertAlmostEqual(features['back_line_forward_ms'], 2)
        self.assertAlmostEqual(features['middle_line_forward_ms'], 0)
        # Four of ten defenders move exactly with the team's mean movement, six stand still.
        self.assertAlmostEqual(features['directional_consensus'], .4, places=4)

    def test_gap_uses_the_first_second_only_and_skips_a_single_player_line(self):
        # 4-1-4-1: back four at x=-30, a lone 6 at x=-25, midfield four at x=-20, striker at x=-5.
        # After the first second the midfield four step up to x=-10. SkillCorner only counts lines of
        # two or more, so the gap runs from the back four to the midfield four: 10 m at the start.
        lineup = pd.DataFrame(dict(player_id=range(10), skillcorner_position='CM'))

        def depth(frame, player):
            base = [-30] * 4 + [-25] + [-20] * 4 + [-5]
            return base[player] + (10 if 5 <= player <= 8 and frame >= 10 else 0)

        tracking = pd.DataFrame([dict(team_name='Home', period=1, frame=f, player_id=p, x=depth(f, p), y=float(p))
                                 for f in range(20) for p in range(10)])
        windows = pd.DataFrame([dict(defending_team='Home', period=1, frame_start=0, frame_end=19,
                                     base_structure='4-1-4-1')])
        self.assertAlmostEqual(block_features(windows, tracking, lineup).line_gap_m.iloc[0], 10)

    def test_no_features_without_two_lines(self):
        lineup = pd.DataFrame(dict(player_id=range(10), skillcorner_position='CM'))
        start = pd.DataFrame([dict(team_name='Home', period=1, frame=0, player_id=p, x=-p, y=p) for p in range(10)])
        self.assertEqual(window_block_features(start, start, lineup, 'Home', 'unlabeled', fps=10), {})


if __name__ == '__main__':
    unittest.main()
