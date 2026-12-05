"""Fast checks that the PIV pipeline recovers known displacements."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from piv import CylinderFlow, LambOseenVortex, UniformFlow, make_image_pair, piv_multipass  # noqa: E402
from piv.correlation import _gauss3  # noqa: E402
from piv.metrics import summary  # noqa: E402
from piv.validation import normalised_median_test, replace_outliers  # noqa: E402


@pytest.mark.parametrize("dx,dy", [(3.3, 1.7), (-2.4, 0.6), (0.0, -4.2)])
def test_uniform_shift_is_recovered(dx, dy):
    field = UniformFlow(dx, dy)
    a, b = make_image_pair(field, shape=(192, 192), seed=3)
    r = piv_multipass(a, b, (64, 32))
    s = summary(r, field)
    assert s["rms_error_px"] < 0.1
    assert abs(s["bias_u_px"]) < 0.05 and abs(s["bias_v_px"]) < 0.05


def test_multipass_beats_single_pass_in_a_vortex():
    field = LambOseenVortex(160, 160, rc=35, peak=5)
    a, b = make_image_pair(field, shape=(320, 320), seed=4)
    single = summary(piv_multipass(a, b, (64,)), field)["rms_error_px"]
    multi = summary(piv_multipass(a, b, (64, 32)), field)["rms_error_px"]
    assert multi < single


def test_cylinder_body_is_masked_and_flow_speeds_up_at_the_shoulders():
    field = CylinderFlow(160, 160, R=40, U=3)
    a, b = make_image_pair(field, shape=(320, 320), seed=5)
    r = piv_multipass(a, b, (64, 32), solid=field.solid)
    assert r.masked.any()
    assert np.isnan(r.u[r.masked]).all()
    # Potential flow reaches 2U at the top and bottom of the cylinder.
    j = np.argmin(np.abs(r.y[:, 0] - (160 - 52)))
    i = np.argmin(np.abs(r.x[0, :] - 160))
    assert r.u[j, i] > 1.3 * field.U


def test_gaussian_peak_fit_is_exact_for_a_sampled_gaussian():
    x0 = 0.3
    g = lambda x: np.exp(-((x - x0) ** 2) / 2.0)  # noqa: E731
    assert _gauss3(g(-1), g(0), g(1)) == pytest.approx(x0, abs=1e-9)


def test_median_test_flags_and_replaces_a_planted_outlier():
    U = np.full((7, 7), 2.0) + np.random.default_rng(0).normal(0, 0.05, (7, 7))
    V = np.zeros((7, 7))
    U[3, 3] = 9.0
    bad = normalised_median_test(U, V)
    assert bad[3, 3] and bad.sum() == 1
    U2, _ = replace_outliers(U, V, bad)
    assert U2[3, 3] == pytest.approx(2.0, abs=0.1)
