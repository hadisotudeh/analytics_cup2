"""Parallel coordinates with selected-window summaries and linked range filters."""
from pathlib import Path
from functools import lru_cache
import hashlib
import json
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v2 as components

@lru_cache(maxsize=8)
def _chart_for_source(source):
    version = hashlib.sha256(source.encode()).hexdigest()[:12]
    return components.component(f'defense_parallel_coordinates_{version}', js=source)


def parallel_payload(cases, features, highlighted=None):
    if highlighted is not None:
        cases = cases.loc[cases.window_id.isin(highlighted)].copy()
    axes = []
    values = {}
    for column, label, unit in features:
        numeric = pd.to_numeric(cases[column], errors='coerce').replace([np.inf, -np.inf], np.nan)
        values[column] = numeric
        valid = numeric.dropna()
        if valid.empty:
            continue
        low, high = float(valid.min()), float(valid.max())
        if low == high:
            padding = max(abs(low) * .05, 1.)
            low, high = low - padding, high + padding
        axes.append(dict(key=column, label=label, unit=unit, low=low, high=high,
                         quartiles=valid.quantile([.25, .5, .75]).tolist(),
                         count=len(valid), missing=int(numeric.isna().sum())))
    rows = []
    for position, row in enumerate(cases.itertuples()):
        rows.append(dict(id=row.window_id,
                         label=f'{row.match_label} · {row.defensive_structure} · frames {row.frame_start}–{row.frame_end}',
                         highlighted=highlighted is None or row.window_id in highlighted,
                         values=[None if pd.isna(values[a['key']].iloc[position])
                                 else float(values[a['key']].iloc[position]) for a in axes]))
    return dict(axes=axes, rows=rows)


def parallel_selected_ids(cases, ranges):
    """Intersect inclusive brushes; missing values fail only on brushed axes."""
    if not ranges:
        return None
    mask = pd.Series(True, index=cases.index)
    for column, bounds in ranges.items():
        if column not in cases or len(bounds) != 2:
            continue
        low, high = sorted(float(value) for value in bounds)
        values = pd.to_numeric(cases[column], errors='coerce')
        mask &= np.isfinite(values) & values.between(low, high)
    return set(cases.loc[mask, 'window_id'])


def parallel_coordinates(cases, features, key, highlighted=None):
    # A different structure selection starts with fresh, applicable feature brushes.
    if highlighted is not None:
        selection_key = hashlib.sha256(json.dumps(sorted(highlighted)).encode()).hexdigest()[:12]
        key = f'{key}_{selection_key}'
    payload = parallel_payload(cases, features, highlighted)
    if not payload['axes']:
        st.info('No feature measurements are available for this selection.')
        return None, None
    payload['ranges'] = st.session_state.get(key, {}).get('ranges', {})
    # Read on each rerun so imported modules cannot retain outdated chart styles.
    chart = _chart_for_source(Path(__file__).with_suffix('.js').read_text())
    result = chart(data=payload, key=key, default={'ranges': {}},
                    on_ranges_change=lambda: None, on_window_click_change=lambda: None)
    return parallel_selected_ids(cases, result.ranges), result.window_click
