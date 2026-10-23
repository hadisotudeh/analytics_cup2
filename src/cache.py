"""Atomic disk caching shared by parsed tables and computed features."""
import hashlib
import json
import os
from pathlib import Path
import pickle
import tempfile


def cached_match_result(cache_dir, match_id, signature, version, build):
    """Reuse a local result until its input files or implementation change."""
    cache_dir = Path(cache_dir)
    digest = hashlib.sha256(json.dumps([signature, version]).encode()).hexdigest()[:16]
    path = cache_dir / f'{match_id}_{digest}.pkl'
    if path.exists():
        try:
            with path.open('rb') as source:
                return pickle.load(source)
        except (OSError, ValueError, EOFError, pickle.UnpicklingError):
            pass
    result = build()
    cache_dir.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=cache_dir, delete=False) as output:
            temporary = Path(output.name)
            pickle.dump(result, output, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return result
