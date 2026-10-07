"""Selectable per-window gap strip, synced with the notebook's moment filters."""
from pathlib import Path
import anywidget
import traitlets


class GapStrip(anywidget.AnyWidget):
    _esm = Path(__file__).with_name('gap_strip.js')
    points = traitlets.List(traitlets.Dict()).tag(sync=True)
    selection = traitlets.List(traitlets.Float(), default_value=[]).tag(sync=True)
    threshold = traitlets.Dict(default_value={}).tag(sync=True)
    title = traitlets.Unicode('').tag(sync=True)
    axis_label = traitlets.Unicode('Gap (m)').tag(sync=True)
    message = traitlets.Unicode('').tag(sync=True)
    disabled = traitlets.Bool(False).tag(sync=True)

    @traitlets.validate('selection')
    def validate_selection(self, proposal):
        import math
        values = proposal['value']
        if len(values) not in (0, 2) or any(not math.isfinite(v) for v in values):
            raise traitlets.TraitError('Selection must be empty or contain two finite bounds.')
        return sorted(values)
