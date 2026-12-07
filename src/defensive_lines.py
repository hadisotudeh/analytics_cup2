"""Defensive lines, the gap between them, and passes that get through them, from positions alone.

Nothing here reads SkillCorner tables, so the functions work with any tracking source. Orient the
positions so that x grows away from the defending team's own goal (own goal at negative x, as in a
team-oriented kloppy dataset), and give the defending outfield players only, without the goalkeeper.

    depth = frame.set_index('player_id').x        # one frame, or each player's mean over a second
    gap = line_gap(depth, '4-4-2')                # metres from the back line to the next line

Lines follow the formation: the deepest players fill the back line, the next ones the next line, and
so on. A line of one player (the lone 6 in a 4-1-4-1, a lone striker) is skipped, because a line in
SkillCorner's line breaks, as in most coaching language, needs two or more players.
"""
import re

import numpy as np


def line_groups(depth, formation):
    """Player ids per line, back to front, from a Series of player id -> x and a formation such as
    '4-4-2'. Returns [] if the formation is not a pattern of line sizes or does not fit the players."""
    label = re.sub(r'\.0$', '', str(formation).strip()).replace('-', '')
    if not re.fullmatch(r'[1-9]{2,5}', label):
        return []
    sizes = [int(digit) for digit in label]
    if len(depth) != sum(sizes):
        return []
    players = depth.sort_values(kind='stable').index.tolist()
    bounds = np.cumsum([0] + sizes)
    return [players[start:end] for start, end in zip(bounds[:-1], bounds[1:]) if end - start >= 2]


def line_gap(depth, formation):
    """Metres between the back line and the next line of two or more players (NaN without two lines)."""
    groups = line_groups(depth, formation)
    return depth[groups[1]].mean() - depth[groups[0]].mean() if len(groups) >= 2 else np.nan


def played_through(pass_from, pass_to, line):
    """True where a pass starts in front of a line and ends behind it; all three are x values in the
    defending team's orientation (for example the midfield line's mean x at the moment of the pass)."""
    return (np.asarray(pass_from) > np.asarray(line)) & (np.asarray(pass_to) < np.asarray(line))
