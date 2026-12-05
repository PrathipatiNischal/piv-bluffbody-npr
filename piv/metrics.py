"""Error statistics of a PIV result against the known displacement field."""

from __future__ import annotations

import numpy as np


def errors(result, field):
    """Measured minus true displacement at each valid window centre (pixels)."""
    tu, tv = field(result.x, result.y)
    ok = ~result.masked & ~np.isnan(result.u)
    return result.u[ok] - tu[ok], result.v[ok] - tv[ok]


def summary(result, field):
    eu, ev = errors(result, field)
    mag = np.hypot(eu, ev)
    return {
        "vectors": int(mag.size),
        "replaced_pct": 100.0 * result.outliers[~result.masked].mean(),
        "rms_error_px": float(np.sqrt(np.mean(eu**2 + ev**2))),
        "bias_u_px": float(eu.mean()),
        "bias_v_px": float(ev.mean()),
        "p95_error_px": float(np.percentile(mag, 95)),
    }
