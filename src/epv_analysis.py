"""Descriptive window-level associations with EPV Danger."""
import numpy as np
import pandas as pd


def finite_numeric(values):
    return pd.to_numeric(values, errors='coerce').replace([np.inf, -np.inf], np.nan)


def structure_association(cases, category):
    data = cases[[category, 'epv_danger']].copy()
    data['epv_danger'] = finite_numeric(data.epv_danger)
    data = data.dropna()
    summary = data.groupby(category).epv_danger.agg(
        windows='count', mean='mean', median='median', std='std')
    total = ((data.epv_danger - data.epv_danger.mean()) ** 2).sum()
    eta_squared = float('nan')
    if len(summary) >= 2 and total > 0:
        between = (summary.windows * (summary['mean'] - data.epv_danger.mean()) ** 2).sum()
        eta_squared = float(np.clip(between / total, 0, 1))
    return data, summary, eta_squared


def feature_correlations(cases, features, method):
    rows = []
    for column, label, _ in features:
        pair = cases[[column, 'epv_danger']].apply(finite_numeric).dropna()
        valid = len(pair) >= 3 and pair[column].nunique() > 1 and pair.epv_danger.nunique() > 1
        # Rank explicitly so Spearman does not require an additional dependency.
        values = pair.rank(method='average') if method == 'Spearman' else pair
        coefficient = values[column].corr(values.epv_danger) if valid else float('nan')
        rows.append({'Feature': label, 'Correlation': coefficient, 'Paired windows': len(pair)})
    return pd.DataFrame(rows)
