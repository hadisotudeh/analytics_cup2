import unittest
import numpy as np
import pandas as pd
from src.parallel_coordinates import parallel_payload, parallel_selected_ids


class ParallelCoordinatesTests(unittest.TestCase):
    def setUp(self):
        self.cases = pd.DataFrame(dict(window_id=['a', 'b', 'c'], match_label=['M']*3,
            defensive_structure=['442']*3, frame_start=[1, 2, 3], frame_end=[2, 3, 4],
            gap=[10., 20., np.nan], area=[100., 200., 300.], absent=[np.nan]*3))

    def test_missing_values_preserved_and_empty_axis_omitted(self):
        data = parallel_payload(self.cases, [('gap', 'Gap', 'm'), ('absent', 'Absent', 'm')])
        self.assertEqual(len(data['axes']), 1)
        self.assertEqual(data['axes'][0]['missing'], 1)
        self.assertEqual(data['axes'][0]['quartiles'], [12.5, 15., 17.5])
        self.assertIsNone(data['rows'][2]['values'][0])
        self.assertEqual([r['highlighted'] for r in data['rows']], [True, True, True])

    def test_brushes_intersect_and_missing_values_only_fail_brushed_axes(self):
        self.assertIsNone(parallel_selected_ids(self.cases, {}))
        self.assertEqual(parallel_selected_ids(self.cases, {'area': [200, 300]}), {'b', 'c'})
        self.assertEqual(parallel_selected_ids(self.cases, {'gap': [10, 20], 'area': [200, 300]}), {'b'})
        self.assertEqual(parallel_selected_ids(self.cases, {'gap': [30, 40]}), set())

    def test_structure_selection_excludes_other_rows_and_empty_features(self):
        data = parallel_payload(self.cases, [('gap', 'Gap', 'm'), ('area', 'Area', 'm²')], {'c'})
        self.assertEqual([row['id'] for row in data['rows']], ['c'])
        self.assertEqual([axis['key'] for axis in data['axes']], ['area'])
        self.assertEqual(data['axes'][0]['quartiles'], [300., 300., 300.])
        empty = parallel_payload(self.cases, [('gap', 'Gap', 'm')], set())
        self.assertEqual(empty, {'axes': [], 'rows': []})

    def test_constant_axis_has_finite_nonzero_range(self):
        self.cases['gap'] = 4.
        axis = parallel_payload(self.cases, [('gap', 'Gap', 'm')])['axes'][0]
        self.assertLess(axis['low'], 4)
        self.assertGreater(axis['high'], 4)


if __name__ == '__main__':
    unittest.main()
