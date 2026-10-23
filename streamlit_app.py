"""Run with: pipenv run streamlit run streamlit_app.py"""
import base64
from html import escape
import json
import requests
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_parser import SkillCorner
from src.project import ROOT, DATA, LOGOS, EXCLUDED_PHASES, feature_source_version
from src.animation_viewer import animation_component
from src.cache import cached_match_result
from src.defense_animation import animation_html, window_epv_for
from src.organized_defense_viewer import passing_moments
from src.parallel_coordinates import parallel_coordinates
from src import streamlit_explorer
from src.epv_analysis import structure_association, feature_correlations
from src.all_matches_analysis import cached_analysis_windows
from src.streamlit_explorer import (
    match_catalog, file_signature, build_match_features, scope_key,
    intersection_windows, ordered_windows, RAW_SUFFIXES,
)



SOURCE_VERSION = feature_source_version()


def ensure_match_data():
    """Download missing raw data on first use and resume incomplete downloads."""
    parser = SkillCorner(data_dir=DATA)
    try:
        with st.spinner('Checking match data…'):
            matches = parser.load_matches()
        missing = [int(match_id) for match_id in matches.match_id
                   if not all((path := DATA / f'{match_id}_{suffix}').is_file()
                              and path.stat().st_size > 0 for suffix in RAW_SUFFIXES)]
        if not missing:
            return
        st.info('Downloading match data for first use. Files are saved locally and reused '
                'on future runs. Tracking files are large; this can take several minutes.')
        progress = st.progress(0, text=f'Downloading {len(missing)} missing matches…')
        for index, match_id in enumerate(missing):
            progress.progress(index / len(missing),
                              text=f'Downloading match {match_id} ({index + 1}/{len(missing)})…')
            parser.download_match(match_id)
        progress.empty()
    except (requests.RequestException, OSError, ValueError, KeyError) as error:
        st.error(f'Could not prepare match data: {error}')
        st.info('Check your internet connection and available disk space. Retry to resume; '
                'completed files will be reused.')
        if st.button('Retry data download'):
            st.rerun()
        st.stop()
    finally:
        parser.session.close()


@st.cache_resource(show_spinner=False, max_entries=2)
def parsed_match(match_id, signature, parser_version=(ROOT / 'src/data_parser.py').stat().st_mtime_ns):
    def build():
        parser = SkillCorner(data_dir=DATA)
        try:
            return dict(zip(('metadata', 'lineup', 'tracking', 'events', 'phases', 'goalkeepers', 'ball'),
                            parser.load(match_id), strict=True))
        finally:
            parser.session.close()
    return cached_match_result(ROOT / '.cache' / 'parsed_matches', match_id,
                               signature, parser_version, build)


@st.cache_data(show_spinner=False, max_entries=40)
def match_features(match_id, signature, source_version):
    def build():
        tables = parsed_match(match_id, signature)
        metadata = json.loads((DATA / f'{match_id}_meta.json').read_text())
        return build_match_features(match_id, tables, metadata)
    return cached_match_result(ROOT / '.cache' / 'defense_features', match_id,
                                 signature, source_version, build)


@st.cache_data(show_spinner=False, max_entries=40)
def analysis_match_features(match_id, signature, source_version):
    return cached_analysis_windows(DATA, ROOT / '.cache' / 'all_matches_analysis',
                                   match_id, signature, source_version)


def selected_structure_window_ids(event, cases):
    """Map selected formation/activity bar segments to their window identities."""
    points = event.get('selection', {}).get('points', [])
    if not points:
        return None
    structures = {str(point['customdata'][0]) for point in points if point.get('customdata')}
    return set(cases.loc[cases.defensive_structure.isin(structures), 'window_id'])


@st.cache_data(show_spinner=False, max_entries=80)
def classified_windows(match_id, signature, source_version, reset=False):
    def build():
        events = pd.read_csv(DATA / f'{match_id}_dynamic_events.csv', low_memory=False,
                             usecols=['team_id', 'event_type', 'end_type', 'organised_defense',
                                      'period', 'frame_start', 'frame_end',
                                      'team_out_of_possession_phase_type'])
        metadata = json.loads((DATA / f'{match_id}_meta.json').read_text())
        frames = []
        for defense, attack in [('home_team', 'away_team'), ('away_team', 'home_team')]:
            windows = passing_moments(events, metadata[attack]['id'])
            windows = windows.loc[windows.period.notna() & windows.frame_start.notna()
                                  & windows.frame_end.ge(windows.frame_start)]
            windows = windows.drop_duplicates(['period', 'frame_start', 'frame_end']).copy()
            windows['defending_team'] = metadata[defense]['name']
            windows['defending_phase'] = windows.team_out_of_possession_phase_type.fillna('Unknown')
            windows['organized'] = windows.organised_defense.astype(str).str.lower().isin(['true', '1', '1.0'])
            frames.append(windows)
        windows = pd.concat(frames, ignore_index=True)
        if reset:
            windows = windows.loc[streamlit_explorer.reset_at_window_start(
                windows, parsed_match(match_id, signature), metadata)].copy()
        return windows
    return cached_match_result(ROOT / '.cache' / ('reset_counts' if reset else 'window_counts'),
                                 match_id, signature, source_version, build)


def reset_selections():
    st.session_state['selection_generation'] = st.session_state.get('selection_generation', 0) + 1


@st.cache_data(show_spinner=False)
def ball_zones(match_id, signature):
    events = pd.read_csv(DATA / f'{match_id}_dynamic_events.csv', low_memory=False,
                         usecols=['event_type', 'team_id', 'period', 'frame_start',
                                  'third_start', 'channel_start'])
    events = events.loc[events.event_type.eq('player_possession')].copy()
    metadata = json.loads((DATA / f'{match_id}_meta.json').read_text())
    opponents = {metadata['home_team']['id']: metadata['away_team']['name'],
                 metadata['away_team']['id']: metadata['home_team']['name']}
    events['defending_team'] = events.team_id.map(opponents)
    events['match_id'] = match_id
    keys = ['match_id', 'defending_team', 'period', 'frame_start']
    return events[keys + ['third_start', 'channel_start']].drop_duplicates(keys)


def attach_ball_zones(windows, zones):
    keys = ['match_id', 'defending_team', 'period', 'frame_start']
    result = windows.merge(zones, on=keys, how='left', validate='many_to_one')
    result['third_start'] = result.third_start.map({
        'attacking_third': 'defensive_third', 'middle_third': 'middle_third',
        'defensive_third': 'attacking_third'}).fillna('unknown')
    result['channel_start'] = result.channel_start.map({
        'wide_left': 'wing', 'wide_right': 'wing',
        'half_space_left': 'half_space', 'half_space_right': 'half_space',
        'center': 'center'}).fillna('unknown')
    return result


def filter_ball_zones(windows, third, channel):
    thirds = ([third] if third != 'all' else []) if isinstance(third, str) else third
    channels = ([channel] if channel != 'all' else []) if isinstance(channel, str) else channel
    if thirds:
        windows = windows.loc[windows.third_start.isin(thirds)]
    if channels:
        windows = windows.loc[windows.channel_start.isin(channels)]
    return windows


def epv_point_window(event, valid_ids):
    """Resolve a plotted observation by identity, never by its sorted position."""
    for point in reversed(event.get('selection', {}).get('points', [])):
        custom = point.get('customdata')
        if custom and custom[0] in valid_ids:
            return custom[0]
    return None


def render_epv_analysis(cases, features=None, activity_filter=False, selection_scope=None):
    # Older feature caches and already-imported helpers use epv_delta for the
    # identical EPV Danger total. Keep both names available during live reruns.
    cases = cases.copy()
    if 'epv_danger' not in cases and 'epv_delta' in cases:
        cases['epv_danger'] = cases['epv_delta']
    if 'epv_delta' not in cases and 'epv_danger' in cases:
        cases['epv_delta'] = cases['epv_danger']
    if 'defensive_activity' not in cases:
        cases['defensive_activity'] = cases.defensive_structure.str.rsplit('-', n=1).str[-1]
    st.subheader('Defensive structures and EPV Danger')
    selected_activity = 'All'
    if activity_filter:
        activity = st.radio('Defensive activity', ['All', 'Active', 'Passive'],
                            horizontal=True, key='epv_activity_filter' if selection_scope is None else 'team_epv_activity_filter',
                            help='Filters this analysis only. Active means pressing, counter-press '
                                 'or recovery-press was recorded; passive means none was recorded.')
        selected_activity = activity
        if activity != 'All':
            cases = cases.loc[cases.defensive_activity.eq(activity.lower())]
    if cases.empty:
        st.info('No windows match the current selections.')
        return
    category = 'base_structure'
    observed, summary, eta_squared = structure_association(cases, category)
    if 'epv_danger' not in observed and 'epv_delta' in observed:
        observed = observed.rename(columns={'epv_delta': 'epv_danger'})
    if observed.empty:
        st.info('No usable EPV Danger measurements in this selection.')
        return
    st.metric('Structure association · η²', f'{eta_squared:.3f}' if pd.notna(eta_squared) else 'N/A',
              help='Fraction of observed EPV Danger variance between structure groups (0–1). '
                   'Requires at least two groups and nonconstant EPV Danger. This is descriptive, not causal.')
    figure = go.Figure()
    points = cases.loc[observed.index]
    activity_colors = {'passive': '#7A9DCF', 'active': '#D48681'}
    combined = selection_scope is None and selected_activity == 'All'
    plot_groups = {'all': '#808080'} if combined else activity_colors
    formations = summary.sort_values('mean').index.tolist()
    positions = {formation: index for index, formation in enumerate(formations)}
    for activity, color in plot_groups.items():
        values = observed if combined else observed.loc[points.defensive_activity.eq(activity)]
        if values.empty:
            continue
        if selection_scope is None:
            figure.add_trace(go.Box(x=values[category], y=values.epv_danger,
                                    name=activity.title(), legendgroup=activity,
                                    marker_color=color, line_color=color,
                                    boxpoints='outliers', boxmean=True))
        else:
            activity_points = points.loc[values.index]
            # Stable horizontal spread separates overlapping windows without
            # changing EPV values. Explicit numeric ticks avoid axis inference
            # from empty legend traces, which could hide categorical points.
            offsets = activity_points.window_id.map(
                lambda value: (int(scope_key([value])[:8], 16) / 0xffffffff - .5) * .5)
            figure.add_trace(go.Scatter(
                x=(values[category].map(positions) + offsets).tolist(),
                y=values.epv_danger.tolist(), mode='markers',
                marker=dict(size=5, color=color, opacity=.8, line=dict(width=.5, color='white')),
                selected=dict(marker=dict(size=7, opacity=1)),
                unselected=dict(marker=dict(opacity=.5)),
                name=activity.title(), legendgroup=activity,
                customdata=activity_points[['window_id', 'match_label', 'period', 'frame_start',
                                           'frame_end', 'defensive_activity', 'base_structure']].values.tolist(),
                hovertemplate='Formation %{customdata[6]}<br>EPV Danger %{y:.4f}<br>%{customdata[1]}'
                              '<br>Period %{customdata[2]} · frames %{customdata[3]}–%{customdata[4]}'
                              '<br>%{customdata[5]}<extra></extra>'))
    clicked_window = None
    if selection_scope is not None:
        figure.update_layout(clickmode='event+select', hovermode='closest')
    figure.add_hline(y=0, line_dash='dot', line_color='gray')
    figure.update_layout(yaxis_title='EPV Danger', xaxis_title='Defensive structure',
                         boxmode='group', showlegend=True,
                         legend=dict(orientation='h', y=1.02, yanchor='bottom'),
                         xaxis=dict(categoryorder='array', categoryarray=summary.sort_values('mean').index.tolist(),
                                    tickangle=-45, automargin=True),
                         height=350, margin=dict(t=40, b=80))
    if selection_scope is not None:
        figure.update_xaxes(type='linear', tickmode='array', tickvals=list(positions.values()),
                            ticktext=formations, range=[-.5, len(formations) - .5])
    if selection_scope is None:
        st.plotly_chart(figure, width='stretch', key='epv_structure_distribution')
    else:
        chart_key = 'team_epv_points_v2_' + scope_key([selection_scope, points.window_id.tolist()])
        pending_key = chart_key + '_pending'
        def select_point():
            st.session_state[pending_key] = epv_point_window(
                st.session_state.get(chart_key, {}), set(points.window_id))
        st.plotly_chart(figure, width='stretch', key=chart_key,
                        on_select=select_point, selection_mode='points')
        # Consume only a new selection on subsequent reruns.
        clicked_window = st.session_state.pop(pending_key, None)
        if clicked_window not in set(points.window_id):
            clicked_window = None
    st.caption('Each merged window has equal weight. '
               'EPV Danger sums attacking possession and pass-reception deltas; positive values '
               'mean the opponent gained threat. Missing or non-finite measurements are excluded.')
    st.caption(f'{len(observed):,} of {len(cases):,} windows have usable EPV Danger and structure labels.')
    st.dataframe(summary.rename(columns={'windows': 'Windows', 'mean': 'Mean EPV Danger',
                                         'median': 'Median EPV Danger', 'std': 'Std. deviation'}),
                 width='stretch')
    st.latex(r'\eta^2 = \frac{\sum_g n_g(\bar{x}_g - \bar{x})^2}{\sum_i(x_i - \bar{x})^2}')
    st.caption('Structure association η² is between-formation variation divided by total variation. '
               'Here, xᵢ is a window’s EPV Danger, x̄ is the overall mean, x̄_g is the mean for '
               'formation g, and n_g is its window count. Each merged window has equal weight.')
    if features:
        render_feature_correlations(cases, features)
    return clicked_window


def render_feature_correlations(cases, features):
    method = st.radio('Feature correlation method', ['Spearman', 'Pearson'], horizontal=True,
                      key='epv_correlation_method',
                      help='Spearman measures rank association; Pearson measures linear association.')
    correlations = feature_correlations(cases, features, method)
    st.dataframe(correlations, hide_index=True, width='stretch',
                 column_config={'Correlation': st.column_config.NumberColumn(format='%.3f')})
    st.caption('Feature correlations range from −1 to +1 and use complete pairs separately for each '
               'feature. Positive means larger feature values accompany higher EPV Danger. '
               'At least three paired windows and variation in both values are required.')


def main():
    st.set_page_config(page_title='Defensive Structure Explorer', page_icon='⚽', layout='wide')
    st.markdown('<h1 style="text-align: center;">Defensive Structure Explorer</h1>', unsafe_allow_html=True)
    st.caption('We use the defensive structure labels defined in '
               '<strong style="color: #00c800;">SkillCorner</strong>’s '
               '**[Dynamic Events]('
               'https://26560301.fs1.hubspotusercontent-eu1.net/hubfs/26560301/Guides/'
               'Dynamic%20Events/20250216%20-%20Dynamic%20Events%20CSV%20Specifications.pdf)** '
               'and enrich them with tracking data to explore defensive structures.',
               unsafe_allow_html=True)
    ensure_match_data()
    catalog = match_catalog(DATA)
    if catalog.empty:
        st.info('No matches are available in the downloaded match index.')
        st.stop()
    teams = sorted(set(catalog.home_team) | set(catalog.away_team))
    with st.sidebar:
        st.header('Filters')
        team = st.selectbox('Defending team', teams, key='team')
        team_matches = catalog.loc[catalog.home_team.eq(team) | catalog.away_team.eq(team)]
        labels = team_matches.set_index('match_id').label.to_dict()
        available_matches = team_matches.match_id.tolist()
        match_key = f'match_dropdown_{team}'
        with st.container(key='matches_filter'):
            match_ids = st.multiselect(
                'Matches', available_matches, default=available_matches,
                format_func=lambda value: labels[value],
                key=match_key,
                help='Choose the matches to include.')
            if match_ids and set(match_ids) == set(available_matches):
                st.markdown('''<style>
                    .st-key-matches_filter [data-baseweb="tag"] { display: none; }
                    .st-key-matches_filter [data-baseweb="select"] > div:first-child::before {
                        content: "Selected all";
                        padding-left: .5rem;
                        white-space: nowrap;
                    }
                    .st-key-matches_filter [data-baseweb="select"]:focus-within > div:first-child::before {
                        display: none;
                    }
                </style>''', unsafe_allow_html=True)
        if not match_ids:
            st.info('Select at least one match.')
            st.stop()
        st.caption(f'{len(match_ids)} of {len(team_matches)} team matches selected')
    frames = []
    loading = st.empty()
    with st.spinner('Preparing window features. First-time loading can take a moment…'):
        for i, match_id in enumerate(match_ids):
            loading.caption(f'Preparing match {i + 1} of {len(match_ids)}')
            signature = file_signature(DATA, match_id)
            frames.append(match_features(match_id, signature, SOURCE_VERSION))
    loading.empty()
    cases = pd.concat(frames, ignore_index=True)
    logo_entry = json.loads((LOGOS / 'manifest.json').read_text()).get(team)
    if logo_entry and (logo_path := LOGOS / logo_entry['file']).is_file():
        mime = 'image/svg+xml' if logo_path.suffix == '.svg' else 'image/png'
        encoded = base64.b64encode(logo_path.read_bytes()).decode('ascii')
        st.markdown(f'<div class="club-heading"><img src="data:{mime};base64,{encoded}" '
                    f'alt="{escape(team)} crest"><h2>{escape(team)}</h2></div>', unsafe_allow_html=True)
    else:
        st.subheader(team)
    metric_columns = st.columns(5)
    if cases.empty:
        st.info('No organized passing windows are available in the selected matches.')
        st.stop()
    cases = cases.loc[cases.defending_team.eq(team)].copy()
    if cases.empty:
        st.info('No organized passing windows are available for this team and match selection.')
        st.stop()
    cases = cases.loc[~cases.defending_phase.isin(EXCLUDED_PHASES)].copy()
    if cases.empty:
        st.info('No organized passing windows remain after excluding set pieces, chaotic phases, and transitions.')
        st.stop()
    moment_panel, plots = st.columns([1, 1.65], gap='small')
    with plots:
        frequency_heading, phase_filter, zone_filter = st.columns([2, 1, 1.5], vertical_alignment='center')
        frequency_heading.subheader('Defensive structure frequency')
    with phase_filter:
        available_phases = sorted(cases.defending_phase.unique())
        selected_phase = st.selectbox(
            'Phase of play', ['All'] + available_phases,
            format_func=lambda value: value.replace('_', ' ').title(),
            key=f'phase_dropdown_single_{team}_{scope_key(match_ids)}',
            help='Choose All or one phase. '
                 'Defending team’s out-of-possession phase. Filters the frequency plot, '
                 'feature distributions, summary metrics, and pitch windows. Set pieces, '
                 'chaotic phases, transitions, and quick breaks are excluded.')
        phases = available_phases if selected_phase == 'All' else [selected_phase]
    zones = pd.concat([ball_zones(mid, file_signature(DATA, mid)) for mid in match_ids], ignore_index=True)
    cases = attach_ball_zones(cases, zones)
    with zone_filter:
        zone_labels = {
            'reset': 'In Front',
            'third:defensive_third': 'Third · Defensive',
            'third:middle_third': 'Third · Middle',
            'third:attacking_third': 'Third · Attacking',
            'channel:wing': 'Channel · Wing',
            'channel:half_space': 'Channel · Half Space',
            'channel:center': 'Channel · Centre',
        }
        zone_key = f'ball_zones_defending_{team}'
        if zone_key in st.session_state:
            st.session_state[zone_key] = [choice for choice in st.session_state[zone_key]
                                          if choice in zone_labels]
        zone_choices = st.multiselect(
            'Ball Zone', list(zone_labels), format_func=zone_labels.get,
            key=zone_key, placeholder='All ball zones',
            help='Leave empty for all windows. Choose any thirds and channels: choices within '
                 'the same category are alternatives; different categories must both match. '
                 'In Front additionally requires all 11 defenders at or behind the ball. '
                 'Positions use the window start, from the defending team’s perspective. '
                 'Wing and Half Space each include both sides; '
                 'merged windows use their first source window.')
        state = 'reset' if 'reset' in zone_choices else 'all'
        third = sorted(choice.split(':', 1)[1] for choice in zone_choices if choice.startswith('third:'))
        channel = sorted(choice.split(':', 1)[1] for choice in zone_choices if choice.startswith('channel:'))
    with st.sidebar:
        st.button('Clear plot selections', on_click=reset_selections, width='stretch')
    cases = cases.loc[cases.defending_phase.isin(phases)].copy()
    cases = filter_ball_zones(cases, third, channel)
    if state == 'reset':
        cases = cases.loc[cases.reset_at_start].copy()
    all_windows = pd.concat([classified_windows(match_id, file_signature(DATA, match_id),
                                                SOURCE_VERSION, reset=state == 'reset').assign(match_id=match_id)
                             for match_id in match_ids], ignore_index=True)
    all_windows = filter_ball_zones(attach_ball_zones(all_windows, zones), third, channel)
    all_windows = all_windows.loc[all_windows.defending_team.eq(team)
                                  & all_windows.defending_phase.isin(phases)]
    total_windows = len(all_windows)
    organized_windows = int(all_windows.organized.sum())
    metric_columns[0].metric('Matches', len(match_ids), border=True)
    metric_columns[1].metric('Structure Type', cases.base_structure.nunique(), border=True)
    metric_columns[2].metric('All source windows', total_windows, border=True,
                             help='Organized and unorganized opponent passing windows with an explicit classification, '
                                  'after the match, defending phase, and ball-position filters.')
    metric_columns[3].metric('Organized source windows', organized_windows, border=True)
    metric_columns[4].metric('Organized %', f'{100 * organized_windows / total_windows:.1f}%'
                             if total_windows else 'N/A', border=True)
    if cases.empty:
        st.info('No windows match the selected defending phases and ball-position filters.')
        st.stop()
    gap_columns = sorted(c for c in cases if c.startswith('line_gap_') and c.endswith('mean_m'))
    scope = scope_key([team, sorted(match_ids), sorted(phases), state, third, channel,
                       st.session_state.get('selection_generation', 0)])
    selections = []
    with plots:
        counts = (cases.groupby(['base_structure', 'defensive_activity']).size().unstack(fill_value=0)
                  .reindex(columns=['active', 'passive'], fill_value=0))
        totals = counts.sum(axis=1).sort_values(ascending=False, kind='stable')
        counts = counts.loc[totals.index]
        figure = go.Figure()
        for activity, label, color in [('passive', 'Passive (no pressing recorded)', '#7A9DCF'),
                                        ('active', 'Active (pressing recorded)', '#D48681')]:
            figure.add_trace(go.Bar(
                x=counts[activity].tolist(), y=counts.index.tolist(), orientation='h',
                name=label, marker_color=color,
                customdata=[[f'{structure}-{activity}', float(100 * counts.loc[structure, activity] / totals[structure])]
                            for structure in counts.index],
                hovertemplate=('Structure %{y}<br>' + activity.title() + ': %{x:,} windows'
                               '<br>%{customdata[1]:.1f}% of this formation<extra></extra>'),
                selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=.3)),
            ))
        for structure, total in totals.items():
            figure.add_annotation(x=int(total), y=structure, text=f'{total:,}',
                                  showarrow=False, xanchor='left', xshift=5)
        figure.update_layout(
            barmode='stack', clickmode='event+select',
            legend=dict(orientation='h', traceorder='normal', y=1.02, x=0, yanchor='bottom'),
            height=max(300, 30 * len(counts) + 75), margin=dict(l=15, r=45, t=30, b=45),
            xaxis=dict(title='Frequency (windows)', range=[0, float(totals.max()) * 1.15], tickformat=',d'),
            yaxis=dict(title='Defensive structure', type='category', autorange='reversed',
                       categoryorder='array', categoryarray=counts.index.tolist(), automargin=True),
            plot_bgcolor='#ffffff', paper_bgcolor='#ffffff',
        )
        structure_event = st.plotly_chart(figure, key=f'structure_frequency_{scope}', width='stretch',
                                         on_select='rerun', selection_mode='points',
                                         config={'displaylogo': False})
        selections.append(selected_structure_window_ids(structure_event, cases))
        st.caption('Consecutive windows in the same continuous phase of play with the same '
                   'defensive structure label and passive/active status are merged, including '
                   'gaps between passes. Each merged window is counted once in the frequency '
                   'plot and shown once in the window explorer. Summary counts above refer '
                   'to the original source windows.')
        st.subheader('Defensive features · parallel coordinates')
        st.caption('Only selected windows are shown; features with no measurements are hidden. '
                   'Each line represents one window. Drag vertically along an axis to filter; '
                   'ranges across axes are combined. Double-click an axis to clear its range. '
                   'Click a line to show that window on the pitch. '
                   'Each axis has its own scale; hover over a line for the window details.')
        features = [(column, f'L{column.split("_")[2]}–L{int(column.split("_")[2]) + 1} gap', 'm')
                    for column in gap_columns if cases[column].notna().any()]
        if not features:
            st.info('No complete adjacent red-line pairs in this selection. Compactness and line height are still available.')
        features += [('compactness_hull_area_m2', 'Hull area', 'm²'),
                     ('center_back_distance_m', 'CB distance', 'm'),
                     ('defensive_line_height_m', 'Line height', 'm')]
        structure_ids = selections[0] if selections else None
        parallel_ids, clicked_window = parallel_coordinates(
            cases, features, key=f'parallel_{scope}', highlighted=structure_ids)
        selections.append(parallel_ids)
        with st.expander('How the features are measured'):
            st.markdown('''- **Line gap:** longitudinal distance between the mean depths of adjacent inferred red lines. Groups use the animation’s fixed, window-based membership; single-player groups count as lines. Distances are averaged over complete frames within each window.
- **Compactness:** mean convex hull area across frames containing ten located outfield defenders.
- **Center-back distance:** mean straight-line distance between the two central players in the last (deepest) red line. Players are selected by their mean lateral distance from the pitch center over the window, using the animation’s fixed line membership. Only frames with valid coordinates for both players are used; fewer than two players or unavailable line membership yields no measurement.
- **Active/passive structures:** active means at least one recorded pressing, counter-press, or recovery-press engagement during the window; passive means none recorded.
- **Defending phase:** the provider’s out-of-possession phase recorded on the passing window; missing labels appear as Unknown.
- **Defensive line height:** average of the provider’s start/end values, requiring both; this is an endpoint approximation.
- All frames fall within the passing-possession window. No missing values are imputed.
- Across different structures, the same red-line number may represent different tactical groups.''')
    selected = intersection_windows(cases, selections)
    epv_window = render_epv_analysis(selected, activity_filter=True, selection_scope=scope)
    if epv_window is not None:
        clicked_window = epv_window
    with moment_panel:
        if selected.empty:
            st.info('No windows satisfy all selections. Clear a selection or broaden the sidebar filters.')
            return
        pitch = st.container()
        selected = ordered_windows(selected)
        navigation_scope = scope_key([scope, selected.window_id.tolist()])
        navigation_key = f'window_{navigation_scope}'
        if navigation_key not in st.session_state:
            st.session_state[navigation_key] = 0
        clicked_key = f'clicked_{navigation_scope}'
        if clicked_window is not None and clicked_window != st.session_state.get(clicked_key):
            clicked_positions = selected.index[selected.window_id.eq(clicked_window)]
            if len(clicked_positions):
                st.session_state[navigation_key] = int(clicked_positions[0])
        st.session_state[clicked_key] = clicked_window
        current_index = st.session_state[navigation_key]
        row = selected.iloc[st.session_state[navigation_key]]
        playback_start = row.frame_start
        playback_end = row.frame_end
        match_id = int(row.match_id)
        tables = parsed_match(match_id, file_signature(DATA, match_id))
        metadata = json.loads((DATA / f'{match_id}_meta.json').read_text())
        slices = [tables[name].loc[tables[name].period.eq(row.period)
                                  & tables[name].frame.between(playback_start, playback_end)]
                  for name in ('tracking', 'goalkeepers')]
        interval = pd.concat(slices, ignore_index=True)
        if interval.empty:
            pitch.info('No tracking frames are available for this window.')
            return
        opponent_id = next(metadata[side]['id'] for side in ('home_team', 'away_team') if metadata[side]['name'] != team)
        related = tables['events'].loc[tables['events'].event_type.eq('player_possession')
                                      & tables['events'].team_id.eq(opponent_id)
                                      & tables['events'].period.eq(row.period)
                                      & tables['events'].frame_start.ge(row.frame_start)
                                      & tables['events'].frame_end.le(row.frame_end)]
        source_bounds = set(row.source_windows)
        related = related.loc[[bounds in source_bounds for bounds in
                               zip(related.frame_start, related.frame_end)]]
        animation = animation_html(interval, tables['lineup'], metadata, team, row.base_structure,
                                   ball=tables['ball'], events=tables['events'], phases=tables['phases'],
                                   window_duration=(row.frame_end - row.frame_start) / 10,
                                   window_epv=window_epv_for(related), organized=True, raw_html=True,
                                   defensive_activity=row.defensive_activity,
                                   window_bounds=(int(row.frame_start), int(row.frame_end)),
                                   example_navigation=(current_index, len(selected)))
        with pitch:
            result = animation_component()(
                data={'html': animation}, key=f'animation_{navigation_scope}_{current_index}',
                on_navigate_change=lambda: None)
            if result.navigate in (-1, 1):
                st.session_state[navigation_key] = max(
                    0, min(len(selected) - 1, current_index + result.navigate))
                st.rerun()



if __name__ == '__main__':
    st.logo(str(ROOT / 'assets' / 'dse-logo.png'), size='large')
    st.markdown('<style>' + (ROOT / 'assets' / 'app.css').read_text() + '</style>',
                unsafe_allow_html=True)
    page = st.navigation([
        st.Page(main, title='Team', default=True),
        st.Page('pages/1_All_Matches_Analysis.py', title='Overall',
                url_path='All_Matches_Analysis'),
    ])
    page.run()
