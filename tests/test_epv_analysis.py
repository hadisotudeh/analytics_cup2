import unittest

import numpy as np
import pandas as pd

from src.epv_analysis import feature_correlations, structure_association


class EPVAnalysisTests(unittest.TestCase):
    def test_team_point_selection_is_consumed_once(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_string('''
import pandas as pd
import streamlit as st
from unittest.mock import patch
from streamlit_app import render_epv_analysis
cases = pd.DataFrame({'base_structure': ['4-4-2'] * 3,
    'epv_danger': [.2, None, .1], 'window_id': ['later', 'missing', 'earlier'],
    'match_label': ['Match'] * 3, 'period': [1] * 3, 'frame_start': [20, 30, 10],
    'frame_end': [25, 35, 15], 'defensive_activity': ['active'] * 3})
def chart(figure, **kwargs):
    assert all(trace.type == 'scatter' and len(trace.customdata) for trace in figure.data)
    assert figure.layout.xaxis.type == 'linear'
    assert list(figure.layout.xaxis.ticktext) == ['4-4-2']
    points = figure.data[-1]
    assert points.type == 'scatter'
    assert points.marker.color == '#D48681'
    assert all(-.5 < x < .5 for x in points.x)
    assert [row[0] for row in points.customdata] == ['later', 'earlier']
    if not st.session_state.get('clicked'):
        st.session_state[kwargs['key']] = {'selection': {'points': [
            {'customdata': ['earlier'], 'point_index': 1}]}}
        kwargs['on_select']()
        st.session_state['clicked'] = True
with patch('streamlit_app.st.plotly_chart', side_effect=chart):
    selected = render_epv_analysis(cases, activity_filter=True, selection_scope='team')
st.text(str(selected))
''').run()
        self.assertFalse(app.exception)
        self.assertEqual(app.text[0].value, 'earlier')
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.text[0].value, 'None')

    def test_epv_selection_rejects_nonwindow_points_and_stale_ids(self):
        from streamlit_app import epv_point_window
        self.assertIsNone(epv_point_window({'selection': {'points': [{'x': '4-4-2'}]}}, {'a'}))
        self.assertIsNone(epv_point_window({'selection': {'points': [{'customdata': ['old']}]}}, {'a'}))
        self.assertEqual(epv_point_window({'selection': {'points': [{'customdata': ['a']}]}}, {'a'}), 'a')

    def test_all_matches_page_pools_both_teams_and_orders_charts(self):
        from pathlib import Path
        from streamlit.testing.v1 import AppTest

        page = Path(__file__).resolve().parents[1] / 'pages/1_All_Matches_Analysis.py'
        app = AppTest.from_string('''
import runpy
from unittest.mock import patch
import pandas as pd
import streamlit as st
st.session_state['team'] = 'Home'
def features(mid, *args):
    return pd.DataFrame({'match_id': [mid, mid], 'defending_team': ['Home', 'Away'],
        'base_structure': ['4-4-2', '4-3-3'],
        'defensive_structure': ['4-4-2-passive', '4-3-3-active'],
        'defensive_activity': ['passive', 'active'], 'defending_phase': ['mid_block'] * 2,
        'epv_danger': [float(mid), float(mid + 1)]})
with patch('src.streamlit_explorer.match_catalog', return_value=pd.DataFrame({'match_id': range(20)})), \\
     patch('src.all_matches_analysis.analysis_signature', return_value=()), \\
     patch('streamlit_app.analysis_match_features', side_effect=features) as loader:
    runpy.run_path(PAGE, run_name='__main__')
    assert [call.args[0] for call in loader.call_args_list] == list(range(20))
'''.replace('PAGE', repr(str(page)))).run()
        self.assertFalse(app.exception)
        self.assertEqual([item.value for item in app.subheader],
                         ['Defensive structure frequency', 'Defensive structures and EPV Danger'])
        self.assertEqual(len(app.get('plotly_chart')), 2)
        self.assertEqual(app.dataframe[0].value['Windows'].sum(), 40)
        self.assertFalse(app.multiselect)
        self.assertFalse(app.selectbox)
        frequency = app.get('plotly_chart')[0].proto.spec
        for activity, formation in [('Active', '4-3-3'), ('Passive', '4-4-2')]:
            app.radio[0].set_value(activity).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.dataframe[0].value['Windows'].sum(), 20)
            self.assertEqual(app.dataframe[0].value.index.tolist(), [formation])
            self.assertEqual(app.get('plotly_chart')[0].proto.spec, frequency)
        app.radio[0].set_value('All').run()
        self.assertEqual(app.dataframe[0].value['Windows'].sum(), 40)

    def test_render_supports_old_caches_and_live_imports(self):
        from streamlit.testing.v1 import AppTest

        for column, legacy_helper in [('epv_delta', False), ('epv_danger', False),
                                      ('epv_delta', True), ('epv_danger', True)]:
            with self.subTest(column=column, legacy_helper=legacy_helper):
                app = AppTest.from_string('''
import pandas as pd
from unittest.mock import patch
import streamlit_app

cases = pd.DataFrame({'base_structure': ['A'] * 3 + ['B'] * 3,
    'defensive_structure': ['A-passive'] * 3 + ['B-active'] * 3,
    COLUMN: [-.1, 0, .1, .2, .3, .4], 'gap': [1, 2, 3, 4, 5, 6]})
original = streamlit_app.structure_association
def legacy(cases, category):
    observed, summary, eta = original(cases, category)
    return observed.rename(columns={'epv_danger': 'epv_delta'}), summary, eta
with patch.object(streamlit_app, 'structure_association', legacy if LEGACY else original):
    streamlit_app.render_epv_analysis(cases, [('gap', 'Line gap', 'm')])
'''.replace('COLUMN', repr(column)).replace('LEGACY', repr(legacy_helper))).run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.dataframe), 2)
                self.assertFalse(app.selectbox)
                app.radio[0].set_value('Pearson').run()
                self.assertFalse(app.exception)

    def test_categorical_association_and_missing_values(self):
        cases = pd.DataFrame({'structure': ['A', 'A', 'B', 'B', 'B', None],
                              'epv_danger': [0, 2, 4, 6, np.inf, 99]})
        observed, summary, eta = structure_association(cases, 'structure')
        self.assertEqual(len(observed), 4)
        self.assertEqual(summary.windows.tolist(), [2, 2])
        self.assertAlmostEqual(eta, .8)
        cases['structure'] = 'A'
        self.assertTrue(np.isnan(structure_association(cases, 'structure')[2]))
        cases['epv_danger'] = 1
        self.assertTrue(np.isnan(structure_association(cases, 'structure')[2]))

    def test_pairwise_correlations_and_undefined_results(self):
        cases = pd.DataFrame({'epv_danger': [1, 2, 3, 4, 5],
                              'gap': [1, 4, 9, np.inf, None],
                              'constant': [2] * 5, 'sparse': [1, 2, None, None, None]})
        features = [(name, name, 'm') for name in ['gap', 'constant', 'sparse']]
        rank = feature_correlations(cases, features, 'Spearman')
        linear = feature_correlations(cases, features, 'Pearson')
        self.assertAlmostEqual(rank.iloc[0].Correlation, 1)
        self.assertLess(linear.iloc[0].Correlation, 1)
        self.assertEqual(rank['Paired windows'].tolist(), [3, 5, 2])
        self.assertTrue(rank.Correlation.iloc[1:].isna().all())
        empty = feature_correlations(cases.iloc[:0], features, 'Pearson')
        self.assertTrue(empty.Correlation.isna().all())


if __name__ == '__main__':
    unittest.main()
