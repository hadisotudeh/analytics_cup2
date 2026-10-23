import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd

from src.streamlit_explorer import (
    selected_window_ids, intersection_windows, match_catalog, strip_figure, center_back_distance,
    reset_at_window_start, ordered_windows,
)


from streamlit_app import selected_structure_window_ids, attach_ball_zones, filter_ball_zones
from src.cache import cached_match_result


class StreamlitExplorerTests(unittest.TestCase):
    def test_navigation_orders_numeric_danger_descending_with_missing_last(self):
        cases = pd.DataFrame({'window_id': ['missing', 'lower', 'later', 'earlier', 'invalid'],
                              'epv_danger': [None, '-.1', '.3', '.3', np.inf],
                              'match_id': [1] * 5, 'period': [1] * 5,
                              'frame_start': [0, 1, 30, 20, 40]})
        ordered = ordered_windows(cases)
        self.assertEqual(ordered.window_id.tolist(), ['earlier', 'later', 'lower', 'missing', 'invalid'])
        self.assertEqual(cases.window_id.iloc[0], 'missing')
        legacy = cases.rename(columns={'epv_danger': 'epv_delta'})
        self.assertEqual(ordered_windows(legacy).window_id.tolist(), ordered.window_id.tolist())

    def test_corrupt_cache_is_rebuilt_atomically(self):
        with tempfile.TemporaryDirectory() as directory:
            cached_match_result(directory, 1, [], [], lambda: {'value': 1})
            path = next(Path(directory).glob('*.pkl'))
            path.write_bytes(b'truncated cache')
            self.assertEqual(cached_match_result(directory, 1, [], [], lambda: {'value': 2}), {'value': 2})
            self.assertEqual([file.suffix for file in Path(directory).iterdir()], ['.pkl'])

    def test_parsed_table_cache_round_trip_skips_reparsing(self):
        tables = {'tracking': pd.DataFrame({'frame': [1, 2], 'x': [0., 1.]}),
                  'lineup': pd.DataFrame({'player_id': [7]})}
        with tempfile.TemporaryDirectory() as directory:
            cached_match_result(directory, 1, [1], [1], lambda: tables)
            def unexpected_parse():
                self.fail('A cached match should not be parsed again')
            loaded = cached_match_result(directory, 1, [1], [1], unexpected_parse)
            for name in tables:
                pd.testing.assert_frame_equal(tables[name], loaded[name])
            calls = []
            def rebuild():
                calls.append(True)
                return tables
            cached_match_result(directory, 1, [2], [1], rebuild)
            cached_match_result(directory, 1, [2], [2], rebuild)
            self.assertEqual(len(calls), 2)

    def test_ball_zones_use_match_team_period_and_window_start(self):
        windows = pd.DataFrame(dict(match_id=[1, 1, 2], defending_team=['A'] * 3,
                                    period=[1, 2, 1], frame_start=[10] * 3,
                                    frame_end=[50] * 3))
        zones = pd.DataFrame(dict(match_id=[1, 1, 1], defending_team=['A'] * 3,
                                  period=[1, 2, 1], frame_start=[10, 10, 20],
                                  third_start=['middle_third', 'attacking_third', 'defensive_third'],
                                  channel_start=['center', 'wide_left', 'wide_right']))
        joined = attach_ball_zones(windows, zones)
        self.assertEqual(len(joined), 3)
        self.assertEqual(joined.third_start.tolist(), ['middle_third', 'defensive_third', 'unknown'])
        self.assertEqual(len(filter_ball_zones(joined, 'all', 'all')), 3)
        self.assertEqual(len(filter_ball_zones(joined, 'middle_third', 'center')), 1)
        self.assertTrue(filter_ball_zones(joined, 'middle_third', 'wing').empty)
        self.assertEqual(len(filter_ball_zones(joined, 'unknown', 'unknown')), 1)
        self.assertEqual(len(filter_ball_zones(joined, [], [])), 3)
        self.assertEqual(len(filter_ball_zones(joined, ['middle_third', 'defensive_third'], [])), 2)
        self.assertEqual(len(filter_ball_zones(joined, ['middle_third', 'defensive_third'], ['center'])), 1)

    def test_defending_zones_reverse_thirds_and_merge_both_sides(self):
        zones = pd.DataFrame(dict(match_id=[1] * 5, defending_team=['A'] * 5,
                                  period=[1] * 5, frame_start=list(range(5)),
                                  third_start=['defensive_third', 'attacking_third', 'middle_third',
                                               'middle_third', 'middle_third'],
                                  channel_start=['wide_left', 'wide_right', 'half_space_left',
                                                 'half_space_right', 'center']))
        windows = zones[['match_id', 'defending_team', 'period', 'frame_start']].copy()
        joined = attach_ball_zones(windows, zones)
        self.assertEqual(joined.third_start.tolist()[:2], ['attacking_third', 'defensive_third'])
        self.assertEqual(joined.channel_start.tolist(), ['wing', 'wing', 'half_space', 'half_space', 'center'])
        self.assertEqual(len(filter_ball_zones(joined, [], ['wing'])), 2)
        self.assertEqual(len(filter_ball_zones(joined, [], ['half_space'])), 2)
        self.assertEqual(len(filter_ball_zones(joined, ['defensive_third'], ['wing'])), 1)

    def test_reset_uses_start_frame_team_direction_and_complete_team(self):
        windows = pd.DataFrame({'defending_team': ['A', 'A', 'B', 'B'],
                                'period': [1, 2, 1, 2], 'frame_start': [10] * 4})
        records = [dict(team_name=team, period=period, frame=frame, player_id=i,
                        x=-6. if frame == 10 else 30.)
                   for team in ['A', 'B'] for period in [1, 2]
                   for frame in [10, 11] for i in range(11)]
        players = pd.DataFrame(records)
        tables = {'tracking': players.loc[players.player_id.ne(10)].copy(),
                  'goalkeepers': players.loc[players.player_id.eq(10)].copy(),
                  'ball': pd.DataFrame({'period': [1, 2], 'frame': [10, 10], 'x': [5., 5.]})}
        metadata = {'home_team': {'name': 'A'}, 'home_team_side': ['left_to_right', 'right_to_left']}
        self.assertEqual(reset_at_window_start(windows, tables, metadata).tolist(), [True] * 4)
        tables['tracking'].loc[tables['tracking'].player_id.eq(0), 'x'] = 0.
        self.assertEqual(reset_at_window_start(windows, tables, metadata).tolist(), [True, False, False, True])
        tables['goalkeepers']['x'] = np.nan
        self.assertFalse(reset_at_window_start(windows, tables, metadata).any())
        tables['goalkeepers']['x'] = -6.
        tables['ball']['x'] = np.nan
        self.assertFalse(reset_at_window_start(windows, tables, metadata).any())

    def test_structure_selection_filters_activity_and_combines_with_strips(self):
        cases = pd.DataFrame({'window_id': ['a', 'b', 'c', 'd'],
                              'defensive_structure': ['4-4-2-passive', '4-4-2-active',
                                                      '4-4-2-passive', '4-3-3-active']})
        event = {'selection': {'points': [{'customdata': ['4-4-2-passive', 66.7]}]}}
        ids = selected_structure_window_ids(event, cases)
        self.assertEqual(ids, {'a', 'c'})
        self.assertEqual(intersection_windows(cases, [ids, {'b', 'c'}]).window_id.tolist(), ['c'])
        event['selection']['points'].append({'customdata': ['4-4-2-active', 33.3]})
        self.assertEqual(selected_structure_window_ids(event, cases), {'a', 'b', 'c'})
        self.assertIsNone(selected_structure_window_ids({'selection': {'points': []}}, cases))

    def test_feature_cache_reuses_results_and_invalidates_data_and_code(self):
        calls = []
        def build():
            calls.append(True)
            return pd.DataFrame({'value': [len(calls)]})
        with tempfile.TemporaryDirectory() as directory:
            first = cached_match_result(directory, 1, [1], [1], build)
            second = cached_match_result(directory, 1, [1], [1], build)
            pd.testing.assert_frame_equal(first, second)
            self.assertEqual(len(calls), 1)
            cached_match_result(directory, 1, [2], [1], build)
            cached_match_result(directory, 1, [2], [2], build)
            cached_match_result(directory, 2, [2], [2], build)
            self.assertEqual(len(calls), 4)

    def test_center_back_distance_uses_complete_frames_and_defending_team(self):
        lineup = pd.DataFrame({'player_id': [1, 2, 3, 4], 'team_name': ['A', 'A', 'A', 'B'],
                               'skillcorner_position': ['LCB', 'RCB', 'LB', 'CB']})
        window = pd.DataFrame({'frame': [1, 1, 1, 1, 2, 2],
                               'player_id': [1, 2, 3, 4, 1, 2],
                               'team_name': ['A', 'A', 'A', 'B', 'A', 'A'],
                               'x': [0., 3., 50., 60., 0., np.nan],
                               'y': [0., 4., 50., 60., 0., 4.]})
        window['period'] = 1
        distance, coverage = center_back_distance(window, lineup, 'A', 2, '2-1')
        self.assertEqual(distance, 5.)
        self.assertEqual(coverage, .5)
        distance, coverage = center_back_distance(window, lineup, 'B', 2, '2-1')
        self.assertTrue(np.isnan(distance))
        self.assertEqual(coverage, 0.)

    def test_last_line_uses_two_central_players_regardless_of_lineup_tags(self):
        lineup = pd.DataFrame({'player_id': [1, 2, 3], 'team_name': ['A'] * 3,
                               'skillcorner_position': ['LB', 'RB', 'CB']})
        window = pd.DataFrame({'frame': [1] * 3, 'player_id': [1, 2, 3],
                               'team_name': ['A'] * 3, 'x': [0., 3., 0.], 'y': [0., 0., 4.]})
        window['period'] = 1
        self.assertEqual(center_back_distance(window, lineup, 'A', 1, '2-1'), (4., 1.))

    def test_back_three_selects_only_two_players_nearest_pitch_center(self):
        lineup = pd.DataFrame({'player_id': [1, 2, 3, 4, 5],
                               'skillcorner_position': ['LB', 'RB', 'CB', 'CB', 'CB']})
        window = pd.DataFrame({'period': [1] * 5, 'frame': [1] * 5,
                               'player_id': [1, 2, 3, 4, 5], 'team_name': ['A'] * 5,
                               'x': [0., 0., 0., 20., 20.],
                               'y': [-2., 3., 15., 0., 1.]})
        self.assertEqual(center_back_distance(window, lineup, 'A', 1, '3-2'), (5., 1.))

    def test_no_selection_differs_from_empty_brush(self):
        self.assertIsNone(selected_window_ids({'selection': {'points': [], 'box': [], 'lasso': []}}))
        self.assertEqual(selected_window_ids({'selection': {'points': [], 'box': [{'x': [10, 12]}]}}), set())

    def test_selections_use_window_identity_and_intersection(self):
        event = {'selection': {'points': [{'customdata': ['a', 'match label']}, {'customdata': ['b', 'match label']}]}}
        self.assertEqual(selected_window_ids(event), {'a', 'b'})
        cases = pd.DataFrame({'window_id': ['a', 'b', 'c']})
        self.assertEqual(intersection_windows(cases, [{'a', 'b'}, {'b', 'c'}]).window_id.tolist(), ['b'])
        self.assertEqual(intersection_windows(cases, [None]).window_id.tolist(), ['a', 'b', 'c'])
        self.assertTrue(intersection_windows(cases, [set()]).empty)

    def test_only_complete_cached_matches_are_listed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            meta = {'home_team': {'name': 'A'}, 'away_team': {'name': 'B'}, 'date_time': '2025-01-01T00:00:00'}
            for match in [1, 2]:
                (root / f'{match}_meta.json').write_text(json.dumps(meta))
            for suffix in ['tracking.jsonl', 'dynamic_events.csv', 'phases_of_play.csv']:
                (root / f'1_{suffix}').write_text('cached')
            self.assertEqual(match_catalog(root).match_id.tolist(), [1])

    def test_strip_retains_identity_and_excludes_missing_values(self):
        cases = pd.DataFrame({'window_id': ['a', 'b', 'c'], 'match_label': ['M'] * 3,
                              'defensive_structure': ['4-4-2'] * 3, 'period': [1] * 3,
                              'frame_start': [10, 20, 30], 'frame_end': [12, 22, 32],
                              'feature': [14., np.nan, 20.]})
        figure, observed = strip_figure(cases, 'feature', 'Feature', 'm')
        self.assertEqual(observed.window_id.tolist(), ['a', 'c'])
        self.assertEqual([row[0] for row in figure.data[0].customdata], ['a', 'c'])
        self.assertEqual(figure.layout.selectdirection, 'h')
        second, _ = strip_figure(cases.iloc[::-1], 'feature', 'Feature', 'm')
        self.assertEqual(list(figure.data[0].y), list(second.data[0].y)[::-1])


if __name__ == '__main__':
    unittest.main()
