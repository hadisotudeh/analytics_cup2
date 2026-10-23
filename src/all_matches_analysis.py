"""Event-only data preparation for pooled formation/EPV analysis.

Tracking and geometry are deliberately not loaded: neither chart needs them.
"""
import json
from pathlib import Path

import pandas as pd

from src.defense_animation import window_epv_for
from src.organized_defense_viewer import formation_label, passing_moments
from src.cache import cached_match_result
from src.streamlit_explorer import consecutive_window_groups


EVENT_COLUMNS = {
    'event_id', 'team_id', 'period', 'frame_start', 'frame_end', 'player_id',
    'event_type', 'event_subtype', 'end_type', 'organised_defense',
    'defensive_structure', 'team_out_of_possession_phase_type',
    'associated_player_possession_event_id', 'player_in_possession_id',
    'possession_epv_delta_for', 'possession_epv_for_start', 'possession_epv_for_end',
    'pass_epv_delta_for', 'pass_reception_epv_for',
}
PHASE_COLUMNS = {'period', 'frame_start', 'frame_end', 'team_in_possession_id',
                 'team_out_of_possession_phase_type'}
OUTPUT_COLUMNS = ['match_id', 'defending_team', 'period', 'frame_start', 'frame_end',
                  'base_structure', 'defensive_activity', 'defensive_structure',
                  'defending_phase', 'source_window_count', 'epv_danger']


def analysis_signature(data_dir, match_id):
    """Only event, phase and metadata changes invalidate these summaries."""
    return tuple((Path(data_dir) / f'{match_id}_{suffix}').stat().st_mtime_ns
                 for suffix in ('meta.json', 'dynamic_events.csv', 'phases_of_play.csv'))


def analysis_source_version():
    return tuple(Path(__file__).with_name(name).stat().st_mtime_ns for name in
                 ('all_matches_analysis.py', 'streamlit_explorer.py',
                  'organized_defense_viewer.py', 'defense_animation.py'))


def build_source_windows(match_id, events, metadata):
    """Classify source possessions identically for the team and pooled views."""
    possessions = events.loc[events.event_type.eq('player_possession')]
    epv_groups = dict(tuple(possessions.groupby(['team_id', 'period', 'frame_start', 'frame_end'])))
    pressing = events.loc[events.event_type.eq('on_ball_engagement')
                          & events.event_subtype.isin(['pressing', 'counter_press', 'recovery_press'])]
    linked = dict(tuple(pressing.groupby('associated_player_possession_event_id')))
    rows = []
    for attack, defense in [('home_team', 'away_team'), ('away_team', 'home_team')]:
        attack_id, defense_id = metadata[attack]['id'], metadata[defense]['id']
        moments = passing_moments(events, attack_id)
        moments = moments.loc[moments.organised_defense.astype(str).str.lower().isin(['true', '1', '1.0'])
                              & moments.period.notna() & moments.frame_start.notna()
                              & moments.frame_end.ge(moments.frame_start)]
        for (period, start, end), group in moments.groupby(['period', 'frame_start', 'frame_end']):
            first = group.iloc[0]
            engagement_ids = set()
            for event_id in group.event_id.unique():
                engagements = linked.get(event_id)
                if engagements is not None:
                    qualifying = engagements.loc[
                        engagements.period.eq(period) & engagements.team_id.eq(defense_id)
                        & engagements.frame_start.le(end) & engagements.frame_end.ge(start)
                        & engagements.player_in_possession_id.isin(group.player_id)]
                    engagement_ids.update(qualifying.event_id)
            formation = formation_label(first.defensive_structure) or 'Unlabeled'
            activity = 'active' if engagement_ids else 'passive'
            rows.append(dict(match_id=match_id, defending_team=metadata[defense]['name'],
                             period=period, frame_start=start, frame_end=end,
                             base_structure=formation, defensive_activity=activity,
                             defensive_structure=f'{formation}-{activity}',
                             defending_phase=first.team_out_of_possession_phase_type
                             if pd.notna(first.team_out_of_possession_phase_type) else 'Unknown',
                             n_pressing_engagements=len(engagement_ids),
                             team_out_of_possession_phase_type=first.team_out_of_possession_phase_type,
                             time_start=str(epv_groups[attack_id, period, start, end].iloc[0].get('time_start', '')),
                             epv_danger=window_epv_for(epv_groups[attack_id, period, start, end])['total']))
    if not rows:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    cases = pd.DataFrame(rows)
    cases['epv_danger'] = pd.to_numeric(cases.epv_danger, errors='coerce')
    return cases


def build_analysis_windows(match_id, events, phases, metadata):
    """Merge the same source classifications without loading tracking geometry."""
    cases = build_source_windows(match_id, events, metadata)
    if cases.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    merged = []
    for group in consecutive_window_groups(cases, events, phases, metadata):
        members = cases.loc[group].sort_values(['frame_start', 'frame_end'])
        row = members.iloc[0].to_dict()
        row.update(frame_end=members.frame_end.max(), source_window_count=len(members),
                   epv_danger=members.epv_danger.sum(min_count=len(members)))
        merged.append(row)
    return pd.DataFrame(merged, columns=OUTPUT_COLUMNS)


def cached_analysis_windows(data_dir, cache_dir, match_id, signature, source_version):
    def build():
        data = Path(data_dir)
        events = pd.read_csv(data / f'{match_id}_dynamic_events.csv',
                             usecols=lambda column: column in EVENT_COLUMNS, low_memory=False)
        phases = pd.read_csv(data / f'{match_id}_phases_of_play.csv', usecols=list(PHASE_COLUMNS))
        metadata = json.loads((data / f'{match_id}_meta.json').read_text())
        return build_analysis_windows(match_id, events, phases, metadata)
    return cached_match_result(cache_dir, match_id, signature, source_version, build)
