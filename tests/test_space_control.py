import unittest

import numpy as np
import pandas as pd

from src.space_control import GRID, attack_control, epv_by_cell, onside, space, staying_onside


def still(*points):
    """Positions and zero velocities for players standing at `points`."""
    positions = np.array(points, dtype=float)
    return positions, np.zeros_like(positions)


class SpaceControlTests(unittest.TestCase):
    def test_control_is_even_halfway_between_and_follows_the_nearer_player(self):
        control = attack_control(still([10, 0]), still([-10, 0]), np.array([[0., 0.], [9., 0.], [-9., 0.]]))
        np.testing.assert_allclose(control[0], .5)
        self.assertGreater(control[1], .95)
        self.assertLess(control[2], .05)

    def test_offside_needs_to_be_behind_the_second_last_defender_and_the_ball_in_their_half(self):
        defenders = np.array([-50., -30., -30., -20.])  # goalkeeper and three outfield players
        attackers = np.array([-35., -25., -35., 10.])
        np.testing.assert_array_equal(onside(attackers, defenders, ball_x=-10.), [False, True, False, True])
        np.testing.assert_array_equal(onside(attackers, defenders, ball_x=-40.), [True, True, True, True])

    def test_epv_by_cell_mirrors_the_attacking_view(self):
        # One possession started near the defended goal (attacking view x = 50) with EPV 0.3, one at halfway.
        possessions = pd.DataFrame(dict(x_start=[50., 1.], y_start=[2., 2.], possession_epv_for_start=[.3, .01]))
        value = epv_by_cell(possessions)
        near_own_goal = (GRID[:, 0] < -47.5) & (np.abs(GRID[:, 1]) < 5)
        np.testing.assert_allclose(value[near_own_goal], .3)

    def test_space_counts_only_behind_the_midfield_line_and_skips_offside_attackers(self):
        # Goalkeeper, two wide defenders on the back line (x = -30) and one far ahead at halfway; an
        # attacker alone between the back line and the midfield line (x = -20) at x = -25.
        value = np.ones(len(GRID))
        defence = still([-52, 0], [-30, -30], [-30, 30], [0, 0])
        measures = space(still([-25, 0]), defence, ball_x=10, back_x=-30, midfield_x=-20, value=value)
        self.assertGreater(measures['space_between_m2'], 300)
        self.assertLessEqual(measures['space_between_m2'], 10 * 68)
        self.assertAlmostEqual(measures['dangerous_space'], measures['space_between_m2'] + measures['space_behind_m2'])
        # The same attacker behind the back line and the ball is offside and controls nothing.
        offside = space(still([-35, 0]), defence, ball_x=10, back_x=-30, midfield_x=-20, value=value)
        self.assertEqual(offside['dangerous_space'], 0)

    def test_onside_attackers_stand_level_with_a_moved_line(self):
        defenders = np.array([-50., -20., -20.])  # the back line stepped up from -30 to -20
        attackers = np.array([[-25., 0.], [-40., 5.], [-10., 0.]])
        was_onside = np.array([True, False, True])  # the second was already offside before the move
        np.testing.assert_allclose(staying_onside(attackers, defenders, ball_x=0., was_onside=was_onside),
                                   [[-20., 0.], [-40., 5.], [-10., 0.]])

if __name__ == '__main__':
    unittest.main()
