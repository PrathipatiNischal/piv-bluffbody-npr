"""Spurious-vector detection and replacement.

The normalised median test (Westerweel and Scarano, 2005) compares each vector with the
median of its eight neighbours, normalised by the neighbours' own scatter, so the same
threshold works in quiet and in strongly sheared regions.
"""

from __future__ import annotations

import numpy as np


def _neighbours(F, j, i):
    """Valid (non-NaN) values of the up-to-eight neighbours of F[j, i]."""
    out = []
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            if dj == 0 and di == 0:
                continue
            jj, ii = j + dj, i + di
            if 0 <= jj < F.shape[0] and 0 <= ii < F.shape[1] and not np.isnan(F[jj, ii]):
                out.append(F[jj, ii])
    return np.array(out)


def normalised_median_test(U, V, threshold=2.0, eps=0.1):
    """Return a boolean array, True where a vector fails the test.

    r = |u0 - u_med| / (median(|u_i - u_med|) + eps), applied to each component;
    eps (pixels) stands for the random correlation error and stops division by ~0.
    """
    bad = np.zeros(U.shape, dtype=bool)
    for j in range(U.shape[0]):
        for i in range(U.shape[1]):
            if np.isnan(U[j, i]):
                continue
            r = 0.0
            for F in (U, V):
                nb = _neighbours(F, j, i)
                if nb.size < 3:
                    continue
                med = np.median(nb)
                rm = np.median(np.abs(nb - med))
                r = max(r, abs(F[j, i] - med) / (rm + eps))
            bad[j, i] = r > threshold
    return bad


def replace_outliers(U, V, bad, iterations=3):
    """Replace flagged vectors by the median of their valid neighbours, repeating if needed."""
    U = U.copy()
    V = V.copy()
    U[bad] = np.nan
    V[bad] = np.nan
    todo = bad.copy()
    for _ in range(iterations):
        if not todo.any():
            break
        for j, i in zip(*np.nonzero(todo)):
            nu = _neighbours(U, j, i)
            nv = _neighbours(V, j, i)
            if nu.size >= 2:
                U[j, i] = np.median(nu)
                V[j, i] = np.median(nv)
                todo[j, i] = False
    return U, V
