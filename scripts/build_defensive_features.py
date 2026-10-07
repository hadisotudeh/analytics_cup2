"""Rebuild notebook feature/correlation outputs from cached matches, without CSV exports."""
import ast
import base64
import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from src.data_parser import SkillCorner
from src.defensive_shape import (
    match_shape_cases, encode_shape_features, numeric_shape_features,
    CORRELATION_NUMERIC_FEATURES, CATEGORICAL_FEATURES,
)
from src.feature_correlation import plot_correlation


def display_table(table):
    return {'output_type': 'display_data', 'metadata': {},
            'data': {'text/html': [table.to_html()], 'text/plain': [table.to_string()]}}


def main():
    data = Path('data')
    output = Path('outputs')
    output.mkdir(exist_ok=True)
    parser = SkillCorner(data_dir=data)
    results = []
    for path in sorted(data.glob('*_meta.json')):
        match_id = int(path.name.split('_')[0])
        names = ('metadata', 'lineup', 'tracking', 'events', 'phases', 'goalkeepers', 'ball')
        tables = dict(zip(names, parser.load(match_id), strict=True))
        cases = match_shape_cases(match_id, tables, json.loads(path.read_text()))
        results.append(cases)
        print(f'{match_id}: {len(cases)} windows, {cases.geometry_valid_frames.sum():,} valid frame samples', flush=True)
        del tables
    cases = pd.concat(results, ignore_index=True)
    selected = cases.loc[cases.geometry_valid_frames.gt(0)]
    features = encode_shape_features(selected)
    numeric = numeric_shape_features(selected)
    assert numeric.columns.is_unique
    assert set(CORRELATION_NUMERIC_FEATURES).issubset(numeric.columns)
    assert not any(c.startswith(tuple(CATEGORICAL_FEATURES)) or c == 'duration' for c in numeric)
    assert cases.geometry_frame_coverage.between(0, 1).all()
    fig, corr, counts = plot_correlation(numeric)
    expected = numeric.corr(min_periods=3)
    pd.testing.assert_frame_equal(corr, expected.loc[corr.index, corr.columns])
    observed = numeric.notna().astype('int64')
    expected_counts = observed.T @ observed
    pd.testing.assert_frame_equal(counts, expected_counts.loc[corr.index, corr.columns])
    image_path = output / 'defensive_feature_correlation.png'
    fig.savefig(image_path, dpi=300, bbox_inches='tight')

    # Persist actual computed displays in the notebook, leaving tables in-memory only.
    path = Path('submission.ipynb')
    notebook = json.loads(path.read_text())
    extraction = next(c for c in notebook['cells'] if c['cell_type'] == 'code'
                      and 'shape_cases = pd.concat' in ''.join(c['source']))
    matrix = next(c for c in notebook['cells'] if c['cell_type'] == 'code'
                  and 'correlation_figure, feature_correlations' in ''.join(c['source']))
    extraction['execution_count'] = None
    extraction['outputs'] = [
        {'output_type': 'stream', 'name': 'stdout', 'text': [
            f'Computed {features.shape[1]} encoded features for {len(features):,} windows across {selected.match_id.nunique()} matches\n',
            f'Excluded {len(cases) - len(selected):,} windows by geometry coverage\n']},
        display_table(selected[['geometry_valid_frames', 'geometry_expected_frames', 'geometry_frame_coverage']].describe().round(3)),
    ]
    matrix['execution_count'] = None
    matrix['outputs'] = [
        {'output_type': 'display_data', 'metadata': {}, 'data': {
            'image/png': base64.b64encode(image_path.read_bytes()).decode(),
            'text/plain': [f'{numeric.shape[1]} numeric features, ordered by correlation strength']}},
        {'output_type': 'stream', 'name': 'stdout', 'text': ['Observed moments per feature pair:\n']},
        display_table(counts),
    ]
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            ast.parse(''.join(cell['source']))
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n')
    print(f'Updated notebook: {len(numeric):,} windows, {numeric.shape[1]} numeric features. No CSV exports.', flush=True)
    print(numeric[CORRELATION_NUMERIC_FEATURES].notna().mean().mul(100).round(1).to_string(), flush=True)


if __name__ == '__main__':
    main()
