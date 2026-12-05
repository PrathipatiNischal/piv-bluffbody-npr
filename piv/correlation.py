"""FFT cross-correlation PIV.

One pass splits both images into interrogation windows, cross-correlates each pair
with FFTs, finds the correlation peak and refines it to sub-pixel accuracy with a
three-point Gaussian fit. Later passes shift the windows by the previous estimate
(discrete window offset), so the remaining displacement is small and the
windows can shrink without losing particle pairs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates

from .validation import normalised_median_test, replace_outliers


@dataclass
class PIVResult:
    x: np.ndarray  # window centres, pixels
    y: np.ndarray
    u: np.ndarray  # displacement, pixels per frame
    v: np.ndarray
    snr: np.ndarray  # peak-to-peak ratio of the final pass
    outliers: np.ndarray  # True where the final pass replaced a vector
    masked: np.ndarray  # True where the window falls mostly inside a solid body


def window_centres(shape, window, step):
    h, w = shape
    xs = np.arange(window / 2, w - window / 2 + 1e-9, step)
    ys = np.arange(window / 2, h - window / 2 + 1e-9, step)
    return np.meshgrid(xs, ys)


def _gauss3(cm, c0, cp):
    """Sub-pixel offset of a peak from three neighbouring correlation values (Gaussian fit)."""
    eps = 1e-12
    lm, l0, lp = np.log(max(cm, eps)), np.log(max(c0, eps)), np.log(max(cp, eps))
    den = 2 * (lm - 2 * l0 + lp)
    return 0.0 if den == 0 else (lm - lp) / den


def _peak(corr, exclude=2):
    """Integer peak, sub-pixel offset and peak-to-peak signal-to-noise ratio."""
    n = corr.shape[0]
    j0, i0 = np.unravel_index(np.argmax(corr), corr.shape)
    p1 = corr[j0, i0]
    if 0 < i0 < n - 1 and 0 < j0 < n - 1:
        di = _gauss3(corr[j0, i0 - 1], p1, corr[j0, i0 + 1])
        dj = _gauss3(corr[j0 - 1, i0], p1, corr[j0 + 1, i0])
    else:
        di = dj = 0.0
    masked = corr.copy()
    masked[max(0, j0 - exclude): j0 + exclude + 1, max(0, i0 - exclude): i0 + exclude + 1] = -np.inf
    p2 = masked.max()
    snr = p1 / p2 if p2 > 0 else np.inf
    return i0 + di, j0 + dj, snr


def _xcorr(a, b):
    """Circular cross-correlation of two equal square windows, zero shift at the centre."""
    a = a - a.mean()
    b = b - b.mean()
    fa = np.fft.rfft2(a)
    fb = np.fft.rfft2(b)
    c = np.fft.irfft2(np.conj(fa) * fb, s=a.shape)
    c = np.fft.fftshift(c)
    norm = np.sqrt((a * a).sum() * (b * b).sum())
    return c / norm if norm > 0 else c


def _sample(img, xc, yc, n):
    """Square window of size n centred on (xc, yc), bilinearly interpolated for non-integer centres."""
    half = (n - 1) / 2
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    return map_coordinates(img, [yy + yc - half, xx + xc - half], order=1, mode="constant", cval=0.0)


def piv_pass(a, b, window=32, step=16, predictor=None, solid=None):
    """One correlation pass. `predictor` is (x, y, u, v) from a previous pass, or None."""
    X, Y = window_centres(a.shape, window, step)
    U = np.zeros_like(X)
    V = np.zeros_like(X)
    S = np.zeros_like(X)
    M = np.zeros(X.shape, dtype=bool)
    if predictor is not None:
        px, py, pu, pv = predictor
        from scipy.interpolate import RegularGridInterpolator

        gu = RegularGridInterpolator((py[:, 0], px[0, :]), pu, bounds_error=False, fill_value=None)
        gv = RegularGridInterpolator((py[:, 0], px[0, :]), pv, bounds_error=False, fill_value=None)
        pts = np.column_stack([Y.ravel(), X.ravel()])
        U0 = gu(pts).reshape(X.shape)
        V0 = gv(pts).reshape(X.shape)
    else:
        U0 = np.zeros_like(X)
        V0 = np.zeros_like(X)

    c = window // 2  # zero-displacement index after fftshift
    for j in range(X.shape[0]):
        for i in range(X.shape[1]):
            xc, yc = X[j, i], Y[j, i]
            if solid is not None:
                yy, xx = np.mgrid[yc - c: yc + c, xc - c: xc + c]
                if solid(xx, yy).mean() > 0.5:
                    M[j, i] = True
                    U[j, i] = V[j, i] = np.nan
                    continue
            # Round the predictor to whole pixels and split it between the two windows,
            # keeping both on whole-pixel positions so no image interpolation is needed.
            du, dv = np.round(U0[j, i]), np.round(V0[j, i])
            ua, va = np.floor(du / 2), np.floor(dv / 2)
            wa = _sample(a, xc - ua, yc - va, window)
            wb = _sample(b, xc + (du - ua), yc + (dv - va), window)
            pi, pj, snr = _peak(_xcorr(wa, wb))
            U[j, i] = du + (pi - c)
            V[j, i] = dv + (pj - c)
            S[j, i] = snr
    return X, Y, U, V, S, M


def piv_multipass(a, b, windows=(64, 32), overlap=0.5, solid=None, validate=True, threshold=2.0):
    """Run several passes with shrinking windows; validate between passes and after the last."""
    pred = None
    out = None
    for k, n in enumerate(windows):
        step = max(1, int(round(n * (1 - overlap))))
        X, Y, U, V, S, M = piv_pass(a, b, n, step, predictor=pred, solid=solid)
        bad = np.zeros_like(M)
        if validate:
            bad = normalised_median_test(U, V, threshold=threshold) & ~M
            U, V = replace_outliers(U, V, bad)
        # The predictor must be defined everywhere, so fill masked windows for interpolation.
        Uf, Vf = np.where(M, 0.0, U), np.where(M, 0.0, V)
        pred = (X, Y, Uf, Vf)
        out = PIVResult(X, Y, U, V, S, bad, M)
    return out
