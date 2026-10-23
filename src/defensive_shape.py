"""Per-frame defensive geometry over the selected passing intervals."""
import numpy as np
import pandas as pd

from src.passing_features import convex_hull_area


def _frame_geometry(tracking, moments):
    """Compute geometry once per observed frame within any selected window."""
    for period, windows in moments.groupby('period'):
        points = tracking.loc[tracking.period.eq(period)].sort_values(['frame', 'player_id'])
        starts = windows.frame_start.sort_values().to_numpy()
        ends = windows.sort_values('frame_start').frame_end.cummax().to_numpy()
        frames = points.frame.to_numpy()
        idx = np.searchsorted(starts, frames, side='right') - 1
        points = points.loc[(idx >= 0) & (frames <= ends[np.maximum(idx, 0)])]
        points = points.drop_duplicates(['frame', 'player_id'])
        xy_all = points[['x', 'y']].to_numpy(dtype=float)
        period_rows = []
        for frame, indices in points.groupby('frame', sort=False).indices.items():
            xy = xy_all[indices]
            xy = xy[np.isfinite(xy).all(axis=1)]
            if len(xy) == 10:
                period_rows.append((frame, convex_hull_area(xy), np.ptp(xy[:, 1]), np.ptp(xy[:, 0])))
        yield period, pd.DataFrame(period_rows, columns=['frame', 'area', 'width', 'depth'], dtype=float).set_index('frame')
