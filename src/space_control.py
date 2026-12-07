"""Space control: which team would reach each spot first, and where the back line leaves the least
dangerous space.

A simple pitch control model (time to intercept, after Spearman 2018 and Shaw's simplified version):
each player reacts for REACTION_S, drifting with his current velocity, then runs straight at
TOP_SPEED_MS. A spot belongs to the attack with a probability that rises with how much later the
defence arrives. Attackers in an offside position are left out. All positions are in the defending
team's orientation: its own goal at x = -52.5.

Dangerous space weights each spot by SkillCorner's EPV of possessions that start there, so space
near goal counts more than space near halfway.
"""
import json

import numpy as np
import pandas as pd

from src.block_features import window_lines
from src.danger_within_structure import parsed_tables, team_sign
from src.project import DATA

REACTION_S, TOP_SPEED_MS, SIGMA_S = .7, 5., .45
CELL_M, ZONE_M = 2., 5.
HALF_LENGTH, HALF_WIDTH = 52.5, 34.
GRID = np.array(np.meshgrid(np.arange(-HALF_LENGTH + CELL_M / 2, HALF_LENGTH, CELL_M),
                            np.arange(-HALF_WIDTH + CELL_M / 2, HALF_WIDTH, CELL_M), indexing='ij')).reshape(2, -1).T
BACK_LINE_STEPS = range(-6, 9)


def first_arrival(positions, velocities, cells):
    """Earliest time (s) at which any of the players reaches each cell."""
    start = positions + velocities * REACTION_S
    return REACTION_S + np.linalg.norm(cells[None] - start[:, None], axis=2).min(axis=0) / TOP_SPEED_MS


def attack_control(attack, defence, cells):
    """Probability per cell that the attack gets there first; `attack` and `defence` are
    (positions, velocities) pairs of (n, 2) arrays."""
    if not len(attack[0]):
        return np.zeros(len(cells))
    lead = first_arrival(*defence, cells) - first_arrival(*attack, cells)
    return 1 / (1 + np.exp(-np.pi / np.sqrt(3) / SIGMA_S * lead))


def onside(attackers_x, defenders_x, ball_x):
    """Attackers who may receive: offside is deeper than both the second-last defender (goalkeeper
    included) and the ball, in the defending team's half."""
    second_last = np.sort(defenders_x)[1]
    return ~((attackers_x < second_last) & (attackers_x < ball_x) & (attackers_x < 0))


def staying_onside(attackers, defenders_x, ball_x, was_onside):
    """Attackers who were onside but would be caught by a moved line stand level with it instead."""
    x = attackers[:, 0].copy()
    x[was_onside & ~onside(x, defenders_x, ball_x)] = np.sort(defenders_x)[1]
    return np.column_stack([x, attackers[:, 1]])


def epv_by_cell(possessions):
    """SkillCorner EPV at the start of possessions, averaged per 5 m zone of x and |y| in the
    attacking team's view, for every grid cell (in the defending team's view, so mirrored)."""
    def zones(x, y):
        return (np.clip((np.asarray(x) + HALF_LENGTH) // ZONE_M, 0, 2 * HALF_LENGTH // ZONE_M).astype(int),
                np.clip(np.abs(np.asarray(y)) // ZONE_M, 0, HALF_WIDTH // ZONE_M).astype(int))
    possessions = possessions.dropna(subset=['x_start', 'y_start', 'possession_epv_for_start'])
    zx, zy = zones(possessions.x_start, possessions.y_start)
    epv = pd.DataFrame(dict(zx=zx, zy=zy, epv=possessions.possession_epv_for_start.to_numpy()))
    by_zone, by_depth = epv.groupby(['zx', 'zy']).epv.mean(), epv.groupby('zx').epv.mean()
    cx, cy = zones(-GRID[:, 0], -GRID[:, 1])
    value = by_zone.reindex(pd.MultiIndex.from_arrays([cx, cy])).to_numpy()
    # A zone without possessions (a corner of the pitch) takes the average of its depth.
    return np.where(np.isnan(value), by_depth.reindex(cx).to_numpy(), value)


def space(attack, defence, ball_x, back_x, midfield_x, value):
    """Attack-controlled m2 between the back line and the midfield line and behind the back line,
    and EPV-weighted control behind the midfield line, for one frame."""
    keep = onside(attack[0][:, 0], defence[0][:, 0], ball_x)
    behind_midfield = GRID[:, 0] < midfield_x
    control = attack_control((attack[0][keep], attack[1][keep]), defence, GRID[behind_midfield]) * CELL_M ** 2
    between = GRID[behind_midfield, 0] > back_x
    return dict(space_between_m2=control[between].sum(), space_behind_m2=control[~between].sum(),
                dangerous_space=(control * value[behind_midfield]).sum())


def players_at(rows, frame, fps):
    """Positions and velocities (over the last 0.2 s) per player at `frame`, indexed by player id."""
    now = rows.loc[rows.frame.eq(frame)].drop_duplicates('player_id').set_index('player_id')[['x', 'y']]
    earlier = rows.loc[rows.frame.eq(frame - 2)].drop_duplicates('player_id').set_index('player_id')[['x', 'y']]
    velocity = ((now - earlier.reindex(now.index)) * fps / 2).fillna(0.)
    return now.dropna(), velocity.reindex(now.dropna().index)


def window_space(windows, tables, metadata, value, fps=10):
    """Space measures per window (mean of its first frame and the frame 0.5 s later), and the back-line
    step from BACK_LINE_STEPS that leaves the least dangerous space at its first frame: with the
    attackers where they are, and with attackers stepping back to stay onside."""
    tracking, keepers, ball = tables['tracking'], tables['goalkeepers'], tables['ball'].dropna(subset=['x'])
    rows = {}
    for index, w in windows.iterrows():
        period = tracking.loc[tracking.period.eq(w.period)]
        groups = window_lines(period.loc[period.frame.between(w.frame_start, min(w.frame_start + fps - 1, w.frame_end))],
                              tables['lineup'], w.defending_team, w.base_structure)
        if len(groups) < 2:
            continue
        sign = team_sign(metadata, w.defending_team, w.period)
        measures, steps = [], {}
        for frame in (w.frame_start, w.frame_start + fps // 2):
            near = period.loc[period.frame.between(frame - 2, frame)]
            own = pd.concat([near.loc[near.team_name.eq(w.defending_team)],
                             keepers.loc[keepers.period.eq(w.period) & keepers.frame.between(frame - 2, frame)
                                         & keepers.team_name.eq(w.defending_team)]])
            defence, defence_velocity = players_at(own, frame, fps)
            attack, attack_velocity = players_at(near.loc[near.team_name.ne(w.defending_team)], frame, fps)
            # Attackers are stored in their own direction: turn them into the defending team's.
            attack, attack_velocity = -attack, -attack_velocity
            if not (defence.index.isin(groups[0]).any() and defence.index.isin(groups[1]).any()) or len(defence) < 2:
                break
            ball_now = ball.loc[ball.period.eq(w.period) & ball.frame.eq(frame)]
            ball_x = float(ball_now.x.iloc[0]) * sign if len(ball_now) else -w.start_x
            back, midfield = defence.index.isin(groups[0]), defence.index.isin(groups[1])
            midfield_x = defence.x[midfield].mean()

            was_onside = onside(attack.x.to_numpy(), defence.x.to_numpy(), ball_x)

            def measure(step, stay_onside=False):
                shifted = defence.to_numpy() + np.where(back[:, None], [step, 0.], 0.)
                attackers = (staying_onside(attack.to_numpy(), shifted[:, 0], ball_x, was_onside) if stay_onside
                             else attack.to_numpy())
                return space((attackers, attack_velocity.to_numpy()), (shifted, defence_velocity.to_numpy()),
                             ball_x, defence.x[back].mean() + step, midfield_x, value)
            measures.append(measure(0))
            if frame == w.frame_start:
                allowed = [step for step in BACK_LINE_STEPS if defence.x[back].mean() + step <= midfield_x - 2]
                steps = {variant: {step: measure(step, variant == 'onside')['dangerous_space'] for step in allowed}
                         for variant in ('', 'onside')}
        if len(measures) == 2 and steps and 0 in steps['']:
            row = pd.DataFrame(measures).mean().to_dict()
            for variant, by_step in steps.items():
                best, suffix = min(by_step, key=by_step.get), '_onside' if variant else ''
                row |= {f'best_step{suffix}_m': best, f'dangerous_space_best{suffix}': by_step[best]}
            rows[index] = row | {'dangerous_space_now': steps[''][0]}
    return pd.DataFrame.from_dict(rows, orient='index')


def match_space(match_id, windows, value):
    """window_space for one match's windows (rows of the analysed cases with the same match_id)."""
    metadata = json.loads((DATA / f'{match_id}_meta.json').read_text(encoding='utf-8'))
    return window_space(windows, parsed_tables(match_id), metadata, value)
