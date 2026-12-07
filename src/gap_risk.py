"""Gradient-boosted trees and a small neural network that predict whether a defence gets played
through, and the shape of the gap's effect inside a fitted model.

Both get every input at once and may find curves and interactions the logistic models of
src/danger_within_structure.py cannot. Their settings are fixed, not tuned, so a held-out score is
not flattered by a search over settings.
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.danger_within_structure import leave_one_match_out

TREE_SETTINGS = dict(learning_rate=.05, max_iter=200, max_depth=3, min_samples_leaf=50,
                     l2_regularization=1., early_stopping=False, random_state=0)
NETWORK_SETTINGS = dict(hidden_layer_sizes=(32, 16), alpha=1e-3, early_stopping=True, validation_fraction=.1,
                        max_iter=500, random_state=0)


def risk_model(categories, numbers):
    """Trees on the raw columns; categories become codes the trees split as categories, and missing
    values go down their own branch."""
    return make_pipeline(
        ColumnTransformer([('categories', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=np.nan),
                            list(categories)),
                           ('numbers', 'passthrough', list(numbers))]),
        HistGradientBoostingClassifier(categorical_features=list(range(len(categories))), **TREE_SETTINGS))


def network_model(categories, numbers, **changes):
    """A small neural network on one-hot categories and standardised numbers (missing ones get the
    median); `changes` replace some of NETWORK_SETTINGS."""
    return make_pipeline(
        ColumnTransformer([('categories', OneHotEncoder(handle_unknown='ignore'), list(categories)),
                           ('numbers', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), list(numbers))]),
        MLPClassifier(**NETWORK_SETTINGS | changes))


def held_out_risk(cases, target, categories, numbers, model=risk_model):
    """Chance of `target` for each window from a `model` (trees by default) fitted on all other matches."""
    return leave_one_match_out(cases, target, list(categories) + list(numbers),
                               lambda: model(categories, numbers), classify=True)


def accumulated_local_effect(predict, data, column, edges):
    """Average prediction at each of `edges` of `column`, built from local steps only.

    Windows between two neighbouring edges are moved to both edges and the change is averaged, so no
    window is pushed far from the values of `column` it was observed with (unlike a partial
    dependence curve, which would combine a 20 m gap with the block length of a 9 m one). The
    curve is anchored so that its average over these windows equals their average prediction.
    """
    edges = np.asarray(edges, dtype=float)
    inside = data[data[column].between(edges[0], edges[-1])]
    bins = np.clip(np.searchsorted(edges, inside[column], side='right') - 1, 0, len(edges) - 2)
    steps = np.zeros(len(edges) - 1)
    for k in range(len(edges) - 1):
        rows = inside[bins == k]
        if len(rows):
            steps[k] = (predict(rows.assign(**{column: edges[k + 1]})) - predict(rows.assign(**{column: edges[k]}))).mean()
    curve = np.concatenate([[0.], np.cumsum(steps)])
    middles = (curve[:-1] + curve[1:]) / 2
    return curve - np.average(middles, weights=np.bincount(bins, minlength=len(edges) - 1)) + predict(inside).mean()
