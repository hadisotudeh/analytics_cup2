import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from src.data_parser import SkillCorner


class DataParserTests(unittest.TestCase):
    def test_cached_match_uses_match_date_for_timestamps_and_ages(self):
        kit = {'jersey_color': '#123456', 'number_color': '#ffffff'}
        players = [dict(id=number, short_name='Player', team_id=1, number=number,
                        player_role={'acronym': role},
                        playing_time={'total': {'minutes_tip': 1, 'minutes_otip': 1}},
                        start_time='00:00:00', end_time=None, birthday='2000-02-02')
                   for number, role in [(1, 'CB'), (2, 'GK')]]
        metadata = dict(home_team={'id': 1, 'name': 'Home'}, away_team={'id': 2, 'name': 'Away'},
                        home_team_kit=kit, away_team_kit=kit, home_team_side=['left_to_right'],
                        date_time='2025-02-01T12:00:00Z', players=players)
        frame = dict(period=1, frame=1, timestamp='00:00:00.100', possession={'group': 'home team'},
                     player_data=[{'player_id': number, 'x': 1., 'y': 2.} for number in [1, 2]],
                     ball_data={'x': 0., 'y': 0.})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / '1_meta.json').write_text(json.dumps(metadata))
            (root / '1_tracking.jsonl').write_text(json.dumps(frame) + '\n')
            pd.DataFrame({'event_type': ['player_possession']}).to_csv(root / '1_dynamic_events.csv', index=False)
            pd.DataFrame({'frame_start': [0], 'frame_end': [10],
                          'team_in_possession_phase_type': ['build_up'],
                          'team_out_of_possession_phase_type': ['mid_block']}).to_csv(
                              root / '1_phases_of_play.csv', index=False)
            parser = SkillCorner(root)
            try:
                with patch.object(parser.session, 'get', side_effect=AssertionError('Unexpected download')):
                    _, lineup, tracking, _, _, keepers, _ = parser.load(1)
            finally:
                parser.session.close()
            self.assertEqual(lineup.age.tolist(), [24, 24])
            for rows in [tracking, keepers]:
                self.assertEqual(rows.timestamp.iloc[0], pd.Timestamp('2025-02-01 00:00:00.100'))


if __name__ == '__main__':
    unittest.main()
