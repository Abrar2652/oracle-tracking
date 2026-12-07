"""GCN-Track reimplementation."""
import numpy as _np

# motmetrics still calls np.asfarray, removed in NumPy 2.0
if not hasattr(_np, "asfarray"):
    _np.asfarray = lambda a, dtype=_np.float64: _np.asarray(a, dtype=dtype)
