import unittest
import pandas as pd
from src.streamlit_explorer import consecutive_window_groups, merge_match_windows


class WindowMergingTests(unittest.TestCase):
    def setUp(self):
        self.metadata = {'home_team': {'id': 1, 'name': 'A'}, 'away_team': {'id': 2, 'name': 'B'}}
        self.cases = pd.DataFrame([
            dict(match_id=1, defending_team='A', period=1, frame_start=start,
                 frame_end=start+5, defending_phase='medium_block', base_structure='4-4-2',
                 defensive_activity='passive', defensive_structure='4-4-2-passive',
                 epv_delta=.1, reset_at_start=True)
            for start in [10, 20, 30, 40]
        ])
        self.events = self.cases[['period', 'frame_start', 'frame_end']].assign(
            event_type='player_possession', team_id=2)
        self.phases = pd.DataFrame([dict(period=1, frame_start=0, frame_end=100,
            team_in_possession_id=2, team_out_of_possession_phase_type='medium_block')])

    def groups(self):
        return consecutive_window_groups(self.cases, self.events, self.phases, self.metadata)

    def test_merge_across_pass_gaps(self):
        self.assertEqual(self.groups(), [[0, 1, 2, 3]])

    def test_activity_and_structure_changes_break_runs(self):
        self.cases.loc[1, 'defensive_activity'] = 'active'
        self.assertEqual(self.groups(), [[0], [1], [2, 3]])
        self.cases.loc[3, 'base_structure'] = '4-1-4-1'
        self.assertEqual(self.groups(), [[0], [1], [2], [3]])

    def test_distinct_phase_instances_do_not_merge(self):
        self.phases.loc[0, 'frame_end'] = 28
        self.phases.loc[1] = [1, 28, 100, 2, 'medium_block']
        self.assertEqual(self.groups(), [[0, 1], [2, 3]])

    def test_omitted_window_is_a_barrier(self):
        self.cases = self.cases.drop(index=1)
        self.assertEqual(self.groups(), [[0], [2, 3]])

    def test_no_phase_coverage_does_not_merge(self):
        self.phases = self.phases.iloc[:0]
        self.assertEqual(self.groups(), [[0], [1], [2], [3]])

    def test_recompute_merged_geometry_and_preserve_source_windows(self):
        tracking = pd.DataFrame([
            dict(period=1, frame=frame, player_id=i, team_name='A',
                 x=([-30]*4+[-10]*4+[10]*2)[i], y=i*2)
            for frame in range(10, 46) for i in range(10)
        ])
        lineup = pd.DataFrame({'player_id': range(10), 'team_name': ['A']*10,
                               'skillcorner_position': ['CB']*2+['MF']*8})
        self.events['last_defensive_line_height_start'] = 10.
        self.events['last_defensive_line_height_end'] = 20.
        tables = dict(tracking=tracking, lineup=lineup, events=self.events, phases=self.phases)
        merged = merge_match_windows(self.cases, tables, self.metadata)
        self.assertEqual(len(merged), 1)
        row = merged.iloc[0]
        self.assertEqual((row.frame_start, row.frame_end, row.source_window_count), (10, 45, 4))
        self.assertEqual(row.source_windows, [(10, 15), (20, 25), (30, 35), (40, 45)])
        self.assertAlmostEqual(row.epv_delta, .4)
        self.assertEqual(row.line_gap_1_mean_m, 20)
        self.assertEqual(row.line_gap_2_mean_m, 20)
        self.assertEqual(row.geometry_frame_coverage, 1)
        self.assertEqual(row.defensive_line_height_m, 15)


if __name__ == '__main__':
    unittest.main()
