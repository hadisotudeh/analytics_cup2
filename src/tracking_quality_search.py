"""Rank local player trajectories by maximum interior position smoothing residual."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


def search_tracking_quality(data_dir, window_length=13, polyorder=2, duration_seconds=10.0):
    """Search complete uniform segments; return best eligible interval per player/period.

    Rank by maximum Euclidean residual (metres), excluding half a filter window
    at each segment/plot edge. Both detected and extrapolated positions are used.
    Missing/nonfinite positions and timestamp gaps split segments; no interpolation.
    """
    results = []
    for path in sorted(Path(data_dir).glob('*_tracking.jsonl')):
        match_id = int(path.name.split('_')[0])
        meta = json.loads(path.with_name(f'{match_id}_meta.json').read_text())
        players = {p['id']: p for p in meta['players']}
        tracks = {}
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                if row.get('period') is None or not row.get('timestamp'):
                    continue
                h, m, s = map(float, row['timestamp'].split(':'))
                t = 3600*h + 60*m + s
                for p in row['player_data']:
                    if p.get('x') is None or p.get('y') is None:
                        continue
                    tracks.setdefault((row['period'], p['player_id']), []).append(
                        (t, p['x'], p['y'], float(p.get('is_detected') is True), row['frame']))
        for (period, player_id), values in tracks.items():
            a = np.asarray(values, dtype=float)
            if len(a) < window_length:
                continue
            dt = float(np.median(np.diff(a[:, 0])))
            if dt <= 0:
                continue
            n = int(round(duration_seconds / dt)) + 1
            if n < window_length:
                continue
            valid = np.isfinite(a[:, 1:3]).all(axis=1)
            cuts = np.flatnonzero((~np.isclose(np.diff(a[:, 0]), dt, atol=1e-6)) |
                                  (~valid[:-1]) | (~valid[1:])) + 1
            best = None
            half = window_length // 2
            for segment in np.split(a, cuts):
                if len(segment) < n or not np.isfinite(segment).all():
                    continue
                smooth = savgol_filter(segment[:, 1:3], window_length, polyorder, axis=0, mode='interp')
                distance = np.linalg.norm(smooth - segment[:, 1:3], axis=1)
                peak = half + int(np.argmax(distance[half:-half]))
                start = max(0, min(peak - n//2, len(segment) - n))
                sample = segment[start:start+n]
                # Recompute exactly the plotted window; rank only its interior.
                sm = savgol_filter(sample[:, 1:3], window_length, polyorder, axis=0, mode='interp')
                residual = np.linalg.norm(sm - sample[:, 1:3], axis=1)
                local_peak = half + int(np.argmax(residual[half:-half]))
                score = float(residual[local_peak])
                if best is None or score > best['max_interior_deviation_m']:
                    best = dict(match_id=match_id, period=int(period), player_id=int(player_id),
                        player_name=players.get(player_id, {}).get('short_name', str(player_id)),
                        match_name=f"{meta['home_team']['short_name']} vs {meta['away_team']['short_name']}",
                        start_seconds=float(sample[0, 0]), end_seconds=float(sample[-1, 0]),
                        peak_seconds=float(sample[local_peak, 0]), peak_frame=int(sample[local_peak, 4]),
                        max_interior_deviation_m=score,
                        median_interior_deviation_m=float(np.median(residual[half:-half])),
                        detected_fraction=float(sample[:, 3].mean()),
                        peak_is_detected=bool(sample[local_peak, 3]), sampling_interval_s=dt,
                        window_length=window_length, polyorder=polyorder)
            if best:
                results.append(best)
        print(f'Scanned {match_id}: {len(results)} eligible player/period candidates so far', flush=True)
    if not results:
        raise ValueError('No complete eligible tracking intervals found.')
    return pd.DataFrame(results).sort_values('max_interior_deviation_m', ascending=False).reset_index(drop=True)


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    ranking = search_tracking_quality(root / 'data')
    ranking.to_csv(root / 'outputs/tracking_quality_search.csv', index=False)
    print(ranking.head(10).to_string(index=False))
