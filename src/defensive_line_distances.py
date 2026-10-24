"""Window-level spacing between the same inferred groups drawn as red lines."""
import numpy as np
import pandas as pd

from src.defense_animation import defensive_line_groups
from src.organized_defense_viewer import defense_moments

PAIR_COLUMNS = [
    'match_id', 'defending_team', 'defensive_structure', 'period', 'frame_start', 'frame_end',
    'line_pair', 'back_group', 'front_group', 'back_players', 'front_players',
    'mean_gap_m', 'median_gap_m', 'std_gap_m', 'min_gap_m', 'max_gap_m',
    'valid_frames', 'expected_frames', 'frame_coverage', 'crossing_frame_fraction',
]
AUDIT_COLUMNS = ['match_id', 'defending_team', 'defensive_structure', 'period',
                 'frame_start', 'frame_end', 'red_lines', 'status']


def window_line_distances(window, lineup, defending_team, formation):
    """Mean absolute longitudinal separation of adjacent red-line mean depths.

    Membership is exactly the animation's window-mean grouping. Single-player
    groups count as lines at that player's depth. Pairwise frames
    require every member of both groups to be observed with finite x and y.
    """
    groups = defensive_line_groups(window, lineup, defending_team, formation)
    lines = [(i + 1, members) for i, members in enumerate(groups) if members]
    if len(lines) < 2:
        return [], len(lines), 'invalid_grouping' if not groups else 'fewer_than_two_red_lines'
    positions = (window.loc[window.team_name.eq(defending_team)]
                 .replace([np.inf, -np.inf], np.nan).dropna(subset=['x', 'y'])
                 .drop_duplicates(['period', 'frame', 'player_id']))
    depths = positions.pivot(index='frame', columns='player_id', values='x')
    results = []
    for number, ((back_index, back), (front_index, front)) in enumerate(zip(lines, lines[1:]), start=1):
        complete = depths.reindex(columns=back + front).dropna()
        signed = complete[front].mean(axis=1) - complete[back].mean(axis=1)
        gap = signed.abs()
        results.append(dict(
            line_pair=f'Red line {number} → {number + 1}',
            back_group=back_index, front_group=front_index,
            back_players=len(back), front_players=len(front),
            mean_gap_m=gap.mean(), median_gap_m=gap.median(), std_gap_m=gap.std(ddof=0),
            min_gap_m=gap.min(), max_gap_m=gap.max(), valid_frames=len(gap),
            crossing_frame_fraction=signed.lt(0).mean() if len(signed) else np.nan,
        ))
    return results, len(lines), 'ok' if any(r['valid_frames'] for r in results) else 'no_complete_pair_frames'


def match_line_distances(match_id, tables, metadata):
    """One row per window/adjacent red-line pair, plus one audit row per window."""
    tracking, lineup, events = tables['tracking'], tables['lineup'], tables['events']
    pairs, audits = [], []
    for attack, defense in [('home_team', 'away_team'), ('away_team', 'home_team')]:
        team = metadata[defense]['name']
        moments = defense_moments(events, metadata[attack]['id'])
        moments = moments.drop_duplicates(['period', 'frame_start', 'frame_end', 'formation'])
        team_tracking = tracking.loc[tracking.team_name.eq(team)]
        periods = {period: rows.sort_values('frame') for period, rows in team_tracking.groupby('period')}
        for moment in moments.itertuples():
            period = periods.get(moment.period, tracking.iloc[:0])
            frame_values = period.frame.to_numpy()
            left = np.searchsorted(frame_values, moment.frame_start, side='left')
            right = np.searchsorted(frame_values, moment.frame_end, side='right')
            window = period.iloc[left:right]
            result, line_count, status = window_line_distances(window, lineup, team, moment.formation)
            identity = dict(match_id=match_id, defending_team=team, defensive_structure=moment.formation,
                            period=moment.period, frame_start=moment.frame_start, frame_end=moment.frame_end)
            audits.append(dict(identity, red_lines=line_count, status=status))
            expected = int(moment.frame_end - moment.frame_start + 1)
            pairs.extend(dict(identity, **row, expected_frames=expected,
                              frame_coverage=row['valid_frames'] / expected) for row in result)
    return pd.DataFrame(pairs, columns=PAIR_COLUMNS), pd.DataFrame(audits, columns=AUDIT_COLUMNS)
