"""Project paths and feature-cache dependencies shared by the app and CLI."""
import ast
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
LOGOS = ROOT / 'assets' / 'club_logos'
EXCLUDED_PHASES = frozenset({'defending_set_play', 'chaotic', 'defending_transition', 'defending_quick_break'})


def feature_source_version():
    # Playback markup does not affect extracted geometry. Keep the shared
    # animation geometry helpers in the fingerprint, excluding the renderer.
    animation_tree = ast.parse((ROOT / 'src/defense_animation.py').read_text())
    animation_tree.body = [node for node in animation_tree.body
                           if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                           or node.name != 'animation_html']
    geometry_version = hashlib.sha256(ast.dump(animation_tree).encode()).hexdigest()
    return tuple((ROOT / 'src' / name).stat().st_mtime_ns for name in
                 ['streamlit_explorer.py', 'all_matches_analysis.py', 'defensive_shape.py', 'defensive_line_distances.py',
                  'organized_defense_viewer.py', 'passing_features.py', 'data_parser.py']) + (geometry_version,)

