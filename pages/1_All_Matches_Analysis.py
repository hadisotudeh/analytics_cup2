"""Pooled formation analysis, independent of team-explorer selections."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from streamlit_app import DATA, analysis_match_features, render_epv_analysis
from src.streamlit_explorer import match_catalog
from src.all_matches_analysis import analysis_signature, analysis_source_version


def main():
    st.set_page_config(page_title='All Matches · EPV Danger', page_icon='⚽', layout='wide')
    st.title('All matches · Defensive structures and EPV Danger')
    catalog = match_catalog(DATA)
    if catalog.empty:
        st.info('No complete matches are available in data/.')
        return
    st.caption(f'All {len(catalog)} matches · both defending teams · independent of team-explorer filters.')
    if len(catalog) != 20:
        st.warning(f'Expected 20 matches; {len(catalog)} complete matches are currently available.')
    frames = []
    source_version = analysis_source_version()
    progress = st.progress(0, text='Preparing all matches…')
    for index, match_id in enumerate(catalog.match_id):
        frames.append(analysis_match_features(match_id, analysis_signature(DATA, match_id), source_version))
        progress.progress((index + 1) / len(catalog),
                          text=f'Prepared match {index + 1} of {len(catalog)}')
    progress.empty()
    cases = pd.concat(frames, ignore_index=True)
    if cases.empty:
        st.info('No organized defensive windows are available.')
        return
    excluded = {'defending_set_play', 'chaotic', 'defending_transition', 'defending_quick_break'}
    cases = cases.loc[~cases.defending_phase.isin(excluded)].copy()
    if cases.empty:
        st.info('No organized defensive windows remain after phase exclusions.')
        return
    st.caption('Organized passing windows, excluding set plays, chaotic phases, transitions and quick breaks. '
               'Consecutive windows with the same formation and activity within a continuous phase are merged '
               'and counted once. Windows without EPV Danger still count in the frequency plot.')
    st.subheader('Defensive structure frequency')
    counts = (cases.groupby(['base_structure', 'defensive_activity']).size().unstack(fill_value=0)
              .reindex(columns=['passive', 'active'], fill_value=0))
    totals = counts.sum(axis=1).sort_values(ascending=False, kind='stable')
    counts = counts.loc[totals.index]
    figure = go.Figure()
    for activity, label, color in [('passive', 'Passive (no pressing recorded)', '#7A9DCF'),
                                    ('active', 'Active (pressing recorded)', '#D48681')]:
        figure.add_trace(go.Bar(
            x=counts[activity].tolist(), y=counts.index.tolist(), orientation='h',
            name=label, marker_color=color,
            hovertemplate='Formation %{y}<br>%{x:,} windows<extra>' + label + '</extra>'))
    for structure, total in totals.items():
        figure.add_annotation(x=int(total), y=structure, text=f'{total:,}',
                              showarrow=False, xanchor='left', xshift=5)
    figure.update_layout(barmode='stack', height=max(350, 30 * len(counts) + 100),
                         legend=dict(orientation='h', y=1.02, yanchor='bottom'),
                         margin=dict(l=15, r=45, t=45, b=45),
                         xaxis=dict(title='Frequency (merged windows)', tickformat=',d',
                                    range=[0, float(totals.max()) * 1.15]),
                         yaxis=dict(title='Defensive structure', type='category',
                                    autorange='reversed', categoryorder='array',
                                    categoryarray=counts.index.tolist()))
    st.plotly_chart(figure, width='stretch', key='all_matches_frequency')
    st.caption(f'{len(cases):,} windows across {cases.match_id.nunique()} matches '
               f'and {cases.defending_team.nunique()} defending teams.')
    render_epv_analysis(cases, activity_filter=True)


if __name__ == '__main__':
    main()
