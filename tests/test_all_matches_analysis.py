import unittest

import numpy as np
import pandas as pd

from src.all_matches_analysis import build_analysis_windows


class AllMatchesAnalysisTests(unittest.TestCase):
    def test_merging_activity_missing_epv_and_possession_breaks(self):
        metadata = {'home_team': {'id': 1, 'name': 'Home'},
                    'away_team': {'id': 2, 'name': 'Away'}}
        rows = [dict(event_id=i, team_id=1, period=1, frame_start=i * 10,
                     frame_end=i * 10 + 9, player_id=5, event_type='player_possession',
                     event_subtype=None, end_type='pass', organised_defense=True,
                     defensive_structure=442, team_out_of_possession_phase_type='mid_block',
                     associated_player_possession_event_id=np.nan,
                     player_in_possession_id=np.nan, possession_epv_delta_for=.1,
                     pass_epv_delta_for=.2) for i in range(6)]
        # An unorganized window breaks consecutive organized windows.
        rows[3]['organised_defense'] = False
        rows[5]['pass_epv_delta_for'] = np.nan
        # Only the correctly linked defending-team engagement marks window 2 active.
        for eid, team, carrier, start in [(10, 2, 5, 20), (11, 1, 5, 0),
                                          (12, 2, 99, 0), (13, 2, 5, 100)]:
            rows.append(dict(rows[0], event_id=eid, event_type='on_ball_engagement',
                             event_subtype='pressing', team_id=team, player_in_possession_id=carrier,
                             frame_start=start, frame_end=start + 1,
                             associated_player_possession_event_id=2 if eid == 10 else 0))
        phases = pd.DataFrame([dict(period=1, frame_start=0, frame_end=100,
                                    team_in_possession_id=1,
                                    team_out_of_possession_phase_type='mid_block')])
        result = build_analysis_windows(1, pd.DataFrame(rows), phases, metadata)
        self.assertEqual(result.source_window_count.tolist(), [2, 1, 2])
        self.assertEqual(result.frame_start.tolist(), [0, 20, 40])
        self.assertEqual(result.defensive_activity.tolist(), ['passive', 'active', 'passive'])
        self.assertEqual(result.base_structure.tolist(), ['4-4-2'] * 3)
        np.testing.assert_allclose(result.epv_danger, [.6, .3, np.nan], equal_nan=True)

    def test_empty_organized_cohort(self):
        events = pd.DataFrame(columns=['event_type', 'event_subtype', 'team_id', 'period',
                                      'frame_start', 'frame_end', 'end_type', 'organised_defense',
                                      'associated_player_possession_event_id'])
        metadata = {'home_team': {'id': 1, 'name': 'Home'},
                    'away_team': {'id': 2, 'name': 'Away'}}
        result = build_analysis_windows(1, events, pd.DataFrame(), metadata)
        self.assertTrue(result.empty)
        self.assertIn('epv_danger', result)


if __name__ == '__main__':
    unittest.main()
