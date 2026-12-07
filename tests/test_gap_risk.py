import unittest

import numpy as np
import pandas as pd

from src.gap_risk import accumulated_local_effect, held_out_risk


class GapRiskTests(unittest.TestCase):
    def test_held_out_risk_never_sees_the_scored_match(self):
        rng = np.random.default_rng(0)
        cases = pd.DataFrame(dict(match_id=np.repeat([1, 2, 3], 200), gap=rng.uniform(5, 20, 600),
                                  shape=rng.choice(['4-4-2', '5-3-2'], 600), second_gap=rng.uniform(5, 15, 600)))
        cases.loc[::7, 'second_gap'] = np.nan
        cases['through'] = (rng.uniform(size=600) < cases.gap / 25).astype(int)
        before = held_out_risk(cases, 'through', ['shape'], ['gap', 'second_gap'])
        self.assertTrue(before.between(0, 1).all())
        cases.loc[cases.match_id.eq(1), 'through'] = 1 - cases.loc[cases.match_id.eq(1), 'through']
        after = held_out_risk(cases, 'through', ['shape'], ['gap', 'second_gap'])
        pd.testing.assert_series_equal(before[cases.match_id.eq(1)], after[cases.match_id.eq(1)])

    def test_accumulated_local_effect_recovers_a_known_slope_and_the_average(self):
        rng = np.random.default_rng(0)
        data = pd.DataFrame(dict(gap=rng.uniform(0, 20, 500), other=rng.uniform(0, 1, 500)))
        predict = lambda d: (.01 * d.gap + .1 * d.other).to_numpy()
        edges = [2, 6, 10, 14, 18]
        curve = accumulated_local_effect(predict, data, 'gap', edges)
        np.testing.assert_allclose(np.diff(curve), .01 * np.diff(edges))
        # Anchored at the average prediction of the windows between the outer edges.
        inside = data[data.gap.between(2, 18)]
        bins = np.clip(np.searchsorted(edges, inside.gap, side='right') - 1, 0, 3)
        self.assertAlmostEqual(np.average((curve[:-1] + curve[1:]) / 2, weights=np.bincount(bins)),
                               predict(inside).mean())


if __name__ == '__main__':
    unittest.main()
