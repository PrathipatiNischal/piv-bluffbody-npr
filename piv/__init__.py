"""A small, readable PIV toolkit validated on synthetic images with a known answer.

Modules
-------
flows        analytic displacement fields (uniform, Lamb-Oseen vortex, potential flow past a cylinder)
synthetic    synthetic particle-image pairs rendered from a displacement field
correlation  FFT cross-correlation PIV with multi-pass window offsetting and sub-pixel peak fitting
validation   signal-to-noise test, normalised median test and outlier replacement
metrics      error statistics against the known field
"""

from .correlation import piv_multipass, piv_pass
from .flows import CylinderFlow, LambOseenVortex, UniformFlow
from .synthetic import make_image_pair
from .validation import normalised_median_test, replace_outliers

__all__ = [
    "CylinderFlow",
    "LambOseenVortex",
    "UniformFlow",
    "make_image_pair",
    "normalised_median_test",
    "piv_multipass",
    "piv_pass",
    "replace_outliers",
]
