"""Analytic displacement fields in pixel units (displacement over one inter-frame time).

All fields take arrays x, y (pixels, image coordinates with y pointing down) and
return the displacement (dx, dy) in pixels. A field may also mark a solid region
with `solid(x, y)`, where no particles are seeded and no vectors are expected.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class UniformFlow:
    """Every particle moves by the same (dx, dy)."""

    dx: float = 3.3
    dy: float = 1.7

    def __call__(self, x, y):
        return np.full_like(x, self.dx, dtype=float), np.full_like(y, self.dy, dtype=float)

    def solid(self, x, y):
        return np.zeros_like(x, dtype=bool)


@dataclass
class LambOseenVortex:
    """Lamb-Oseen vortex: solid-body rotation in the core, decaying outside.

    Tangential displacement u_theta(r) = Gamma / (2 pi r) * (1 - exp(-r^2 / rc^2)).
    `peak` is the largest tangential displacement in pixels, reached near r = 1.12 rc.
    """

    cx: float
    cy: float
    rc: float = 40.0
    peak: float = 6.0

    def __call__(self, x, y):
        rx, ry = x - self.cx, y - self.cy
        r2 = rx**2 + ry**2
        r2 = np.where(r2 == 0, 1e-12, r2)
        # Scale Gamma so that max(u_theta) = peak (the maximum sits at r/rc ~ 1.1209).
        rm = 1.1209 * self.rc
        gamma = self.peak * 2 * np.pi * rm / (1 - np.exp(-(rm**2) / self.rc**2))
        ut_over_r = gamma / (2 * np.pi * r2) * (1 - np.exp(-r2 / self.rc**2))
        return -ry * ut_over_r, rx * ut_over_r

    def solid(self, x, y):
        return np.zeros_like(x, dtype=bool)


@dataclass
class CylinderFlow:
    """Inviscid potential flow past a circular cylinder of radius R (a bluff body without a wake).

    Free stream U (pixels per frame) along +x. Relative to the centre:
        u = U [1 - R^2 (x^2 - y^2) / r^4],   v = -U * 2 R^2 x y / r^4
    The fastest flow, 2U, is at the top and bottom of the cylinder.
    """

    cx: float
    cy: float
    R: float = 50.0
    U: float = 4.0

    def __call__(self, x, y):
        rx, ry = x - self.cx, y - self.cy
        r2 = rx**2 + ry**2
        inside = r2 < self.R**2
        r4 = np.where(inside, 1.0, r2**2)
        k = self.R**2
        u = self.U * (1 - k * (rx**2 - ry**2) / r4)
        v = -self.U * (2 * k * rx * ry / r4)
        return np.where(inside, 0.0, u), np.where(inside, 0.0, v)

    def solid(self, x, y):
        return (x - self.cx) ** 2 + (y - self.cy) ** 2 < self.R**2
