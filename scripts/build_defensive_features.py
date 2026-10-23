"""Precompute app caches: python -m scripts.build_defensive_features [MATCH_ID ...]."""
import argparse
import json
from time import perf_counter

from src.cache import cached_match_result
from src.data_parser import SkillCorner
from src.project import ROOT, DATA, feature_source_version
from src.streamlit_explorer import build_match_features, file_signature, match_catalog


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('match_ids', nargs='*', type=int, help='Default: all complete local matches')
    args = cli.parse_args()
    catalog = match_catalog(DATA)
    match_ids = args.match_ids or catalog.match_id.tolist()
    if not match_ids:
        cli.error('No complete local matches. Run the Streamlit app to download the data first.')
    unknown = set(match_ids) - set(catalog.match_id)
    if unknown:
        cli.error(f'Missing match data: {sorted(unknown)}. Download it using the app first.')
    version = feature_source_version()
    parser_version = (ROOT / 'src/data_parser.py').stat().st_mtime_ns
    for match_id in match_ids:
        started = perf_counter()
        signature = file_signature(DATA, match_id)
        def parse():
            parser = SkillCorner(DATA)
            try:
                return dict(zip(('metadata', 'lineup', 'tracking', 'events', 'phases', 'goalkeepers', 'ball'),
                                parser.load(match_id), strict=True))
            finally:
                parser.session.close()
        def build():
            tables = cached_match_result(ROOT / '.cache/parsed_matches', match_id,
                                         signature, parser_version, parse)
            metadata = json.loads((DATA / f'{match_id}_meta.json').read_text())
            return build_match_features(match_id, tables, metadata)
        cases = cached_match_result(ROOT / '.cache/defense_features', match_id, signature, version, build)
        print(f'{match_id}: {len(cases):,} windows, {perf_counter() - started:.2f}s', flush=True)


if __name__ == '__main__':
    main()
