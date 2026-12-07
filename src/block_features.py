"""Shape and movement of the defensive block just before a window's pass.

Positions are averaged over the first second of the window (capped at its end, so before the pass).
Movement is the displacement over the second before the possession starts. Lines are the app's
red-line grouping (src/defensive_lines.py), computed on that first second only and without
single-player lines, because SkillCorner only counts two or more players as a line.
"""
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, Delaunay

from src.defense_animation import average_defender_positions
from src.defensive_lines import line_groups


def hull_geometry(points):
    """Convex hull area, layer ratio (hull of the players inside it / outer hull) and the
    largest Delaunay triangle, for an (n, 2) array of player positions."""
    hull = ConvexHull(points)
    inner = np.delete(points, hull.vertices, axis=0)
    inner_area = ConvexHull(inner).volume if len(inner) >= 3 else 0.
    corners = points[Delaunay(points).simplices]
    sides_a, sides_b = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    triangles = np.abs(sides_a[:, 0] * sides_b[:, 1] - sides_a[:, 1] * sides_b[:, 0]) / 2
    return dict(hull_area_m2=hull.volume, layer_ratio=inner_area / hull.volume,
                largest_triangle_m2=triangles.max())


def largest_lateral_gap(line):
    return np.diff(np.sort(line.y.to_numpy())).max()


def line_features(positions, groups):
    """Size, holes and gaps of the block, from each outfield defender's average position."""
    back, middle = positions.loc[groups[0]], positions.loc[groups[1]]
    return dict(block_width_m=np.ptp(positions.y), block_length_m=np.ptp(positions.x),
                **hull_geometry(positions.to_numpy()),
                line_gap_m=middle.x.mean() - back.x.mean(),
                lateral_gap_back_m=largest_lateral_gap(back),
                lateral_gap_middle_m=largest_lateral_gap(middle),
                second_gap_m=positions.loc[groups[2]].x.mean() - middle.x.mean() if len(groups) > 2 else np.nan)


def attackers_between_lines(attackers, positions, groups):
    """Attackers deeper than the midfield line, ahead of the back line and within the block's width."""
    # Attackers face the other way: negate them into the defending team's direction.
    attackers = -attackers.groupby('player_id')[['x', 'y']].mean()
    back_x, middle_x = positions.loc[groups[0]].x.mean(), positions.loc[groups[1]].x.mean()
    return int((attackers.x.between(back_x, middle_x)
                & attackers.y.between(positions.y.min(), positions.y.max())).sum())


def movement_features(earlier, groups, fps):
    """Forward speed of the back and midfield lines, and how much the defenders move as one,
    over the frames before the possession."""
    if earlier.frame.nunique() < 2:
        return {}
    first, last = (earlier.loc[earlier.frame.eq(f)].set_index('player_id')[['x', 'y']]
                   for f in (earlier.frame.min(), earlier.frame.max()))
    speed = (last - first).dropna() / ((earlier.frame.max() - earlier.frame.min()) / fps)
    mean_step = speed.mean().to_numpy()
    cosines = speed.to_numpy() @ mean_step / (np.linalg.norm(speed, axis=1) * np.linalg.norm(mean_step) + 1e-6)
    return dict(back_line_forward_ms=speed.x.reindex(groups[0]).mean(),
                middle_line_forward_ms=speed.x.reindex(groups[1]).mean(),
                directional_consensus=cosines.mean())


def window_lines(rows, lineup, team, formation):
    """The defending team's lines of two or more players, from their mean depth over `rows`."""
    return line_groups(average_defender_positions(rows, lineup, team).x, formation)


def window_block_features(start, before, lineup, team, formation, fps):
    """Features for one window from its first-second rows and the rows of the second before it."""
    defenders = start.loc[start.team_name.eq(team)]
    groups = window_lines(defenders, lineup, team, formation)
    if len(groups) < 2:
        return {}
    positions = defenders.groupby('player_id')[['x', 'y']].mean()
    return dict(**line_features(positions, groups),
                attackers_between_lines=attackers_between_lines(start.loc[start.team_name.ne(team)], positions, groups),
                **movement_features(before.loc[before.team_name.eq(team)], groups, fps))


def block_features(windows, tracking, lineup, seconds=1, fps=10):
    """Add the block features to every window; windows without two lines of 2+ get missing values."""
    rows = {}
    for period, period_windows in windows.groupby('period'):
        period_tracking = tracking.loc[tracking.period.eq(period)].sort_values('frame')
        frames = period_tracking.frame.to_numpy()
        between = lambda a, b: period_tracking.iloc[np.searchsorted(frames, a):np.searchsorted(frames, b, side='right')]
        for index, window in period_windows.iterrows():
            start = between(window.frame_start, min(window.frame_start + seconds * fps - 1, window.frame_end))
            before = between(window.frame_start - seconds * fps, window.frame_start)
            rows[index] = window_block_features(start, before, lineup, window.defending_team,
                                                window.base_structure, fps)
    return windows.join(pd.DataFrame.from_dict(rows, orient='index'))
