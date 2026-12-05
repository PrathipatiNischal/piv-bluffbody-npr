"""Synthetic particle images with a known displacement field.

Particles are Gaussian spots (the usual model for a diffraction-limited particle image).
Frame B is rendered from the same particles moved through the field with a second-order
(midpoint) step, so curved flows are reproduced accurately over one frame.
"""

from __future__ import annotations

import numpy as np


def _render(xp, yp, intensity, shape, diameter):
    """Sum Gaussian particle images onto a float image. Diameter is the e^-2 diameter in pixels."""
    h, w = shape
    img = np.zeros(shape, dtype=float)
    sigma = diameter / 4.0
    half = int(np.ceil(3 * sigma))
    offs = np.arange(-half, half + 1)
    for x, y, a in zip(xp, yp, intensity):
        ix, iy = int(round(x)), int(round(y))
        xs, ys = ix + offs, iy + offs
        okx = (xs >= 0) & (xs < w)
        oky = (ys >= 0) & (ys < h)
        if not okx.any() or not oky.any():
            continue
        gx = np.exp(-((xs[okx] - x) ** 2) / (2 * sigma**2))
        gy = np.exp(-((ys[oky] - y) ** 2) / (2 * sigma**2))
        img[np.ix_(ys[oky], xs[okx])] += a * np.outer(gy, gx)
    return img


def make_image_pair(
    field,
    shape=(512, 512),
    density=0.02,
    diameter=2.6,
    noise=0.02,
    seed=0,
):
    """Return (image_a, image_b) for a displacement field.

    Parameters
    ----------
    field     callable (x, y) -> (dx, dy) in pixels, optionally with .solid(x, y)
    shape     image size (rows, cols)
    density   particles per pixel (0.01 to 0.05 is typical for good PIV)
    diameter  particle-image diameter in pixels (2 to 3 px avoids peak locking)
    noise     standard deviation of additive Gaussian noise, relative to peak intensity
    """
    rng = np.random.default_rng(seed)
    h, w = shape
    margin = 20
    n = int(density * (h + 2 * margin) * (w + 2 * margin))
    xp = rng.uniform(-margin, w + margin, n)
    yp = rng.uniform(-margin, h + margin, n)
    if hasattr(field, "solid"):
        keep = ~field.solid(xp, yp)
        xp, yp = xp[keep], yp[keep]
    intensity = rng.uniform(0.6, 1.0, xp.size)

    # Midpoint step: displacement evaluated half-way along the particle path.
    dx1, dy1 = field(xp, yp)
    dx, dy = field(xp + 0.5 * dx1, yp + 0.5 * dy1)

    a = _render(xp, yp, intensity, shape, diameter)
    b = _render(xp + dx, yp + dy, intensity, shape, diameter)
    if noise > 0:
        a += rng.normal(0, noise, shape)
        b += rng.normal(0, noise, shape)
    if hasattr(field, "solid"):
        yy, xx = np.mgrid[0:h, 0:w]
        body = field.solid(xx.astype(float), yy.astype(float))
        a[body] = 0.0
        b[body] = 0.0
    return np.clip(a, 0, None), np.clip(b, 0, None)
