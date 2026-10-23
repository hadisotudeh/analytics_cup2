"""Streamlit bridge for the animation's example navigation controls."""
from functools import lru_cache
import hashlib
from pathlib import Path

import streamlit.components.v2 as components


@lru_cache(maxsize=8)
def _component(source):
    version = hashlib.sha256(source.encode()).hexdigest()[:12]
    return components.component(f'defense_animation_navigation_{version}', js=source)


def animation_component():
    return _component(Path(__file__).with_suffix('.js').read_text())
