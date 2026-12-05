"""Cross-check with OpenPIV: process a synthetic cylinder image pair with OpenPIV and
compare its displacements with this repository's own multi-pass result and the exact field.

Usage:  python scripts/openpiv_tutorial.py [image_a.tif image_b.tif]
With two image paths it processes your own pair instead (no exact field is then known).
Needs the optional dependency:  pip install openpiv
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from openpiv import filters, pyprocess, tools, validation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from piv import CylinderFlow, make_image_pair, piv_multipass  # noqa: E402

WINDOW, OVERLAP, SEARCH = 32, 16, 32
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

if len(sys.argv) == 3:
    a = tools.imread(sys.argv[1]).astype(float)
    b = tools.imread(sys.argv[2]).astype(float)
    field = None
else:
    field = CylinderFlow(200, 256, R=56, U=4)
    a, b = make_image_pair(field, shape=(512, 640), seed=2)

u, v, s2n = pyprocess.extended_search_area_piv(
    a.astype(np.float32), b.astype(np.float32),
    window_size=WINDOW, overlap=OVERLAP, dt=1.0, search_area_size=SEARCH,
    sig2noise_method="peak2peak",
)
x, y = pyprocess.get_coordinates(image_size=a.shape, search_area_size=SEARCH, overlap=OVERLAP)
flags = validation.sig2noise_val(s2n, threshold=1.2)
u, v = filters.replace_outliers(u, v, flags, method="localmean", max_iter=3, kernel_size=2)
# Before tools.transform_coordinates, OpenPIV's v is in image coordinates (positive down),
# the same convention as this repository.
v_img = v

fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
ax.quiver(x, y, u, -v_img, color="#13233a", scale=120, width=0.0025)  # quiver's y axis points up
ax.set_aspect("equal")
ax.invert_yaxis()
ax.set_title("OpenPIV, single pass, 32 px windows")
fig.savefig(OUT / "openpiv_vector_field.png", dpi=150)
print(f"OpenPIV: {u.size} vectors, {flags.mean() * 100:.1f}% flagged by the signal-to-noise test")

if field is not None:
    # Compare both methods away from the body, where every window is fully seeded:
    # centres more than R + 32 px from the cylinder axis.
    def far(xx, yy):
        return np.hypot(xx - field.cx, yy - field.cy) > field.R + 32

    tu, tv = field(x, y)
    ok = far(x, y)
    rms_openpiv = np.sqrt(np.nanmean(((u - tu) ** 2 + (v_img - tv) ** 2)[ok]))
    ours = piv_multipass(a, b, (64, 32), solid=field.solid)
    tu2, tv2 = field(ours.x, ours.y)
    ok2 = far(ours.x, ours.y) & ~ours.masked
    rms_ours = np.sqrt(np.nanmean(((ours.u - tu2) ** 2 + (ours.v - tv2) ** 2)[ok2]))
    print(
        "RMS error against the exact field, away from the body: "
        f"OpenPIV single pass (32 px) {rms_openpiv:.3f} px; this repository, 64 -> 32 px, {rms_ours:.3f} px"
    )
