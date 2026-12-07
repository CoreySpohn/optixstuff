"""Verification of detector response parameters and cell-integrated diffusion."""

import math

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.leaves import check_tree
from hwoutils.testing import ulps

import optixstuff as ox


@vv.case("detector-readout", "code-verification")
@pytest.mark.parametrize("oversample", [1, 3, 4])
def test_cell_integrated_diffusion(precision, oversample):
    """Compare with Gaussian cell masses on a fixed four-pixel radius.

    Args:
        precision: Active floating-point dtype.
        oversample: Number of cells per detector pixel along each axis.
    """
    sigma = 0.75
    response = ox.PixelResponse(diffusion_sigma_px=jnp.asarray(sigma, dtype=precision))
    ky, kx = eqx.filter_jit(lambda r: r.subpixel_kernel(oversample))(response)
    radius = 4 * oversample
    edges = (np.arange(-radius, radius + 2) - 0.5) / oversample
    masses = np.diff([math.erf(x / (sigma * math.sqrt(2))) for x in edges])
    expected = masses / masses.sum()
    assert ky.dtype == precision
    assert ky.shape == (2 * radius + 1,)
    np.testing.assert_array_equal(ky, kx)
    np.testing.assert_array_equal(ky, ky[::-1])
    # Each cell subtracts two CDF values of magnitude at most one.
    unit = jnp.asarray(1, dtype=precision)
    np.testing.assert_allclose(ky, expected, rtol=0, atol=float(ulps(4, unit)))
    assert abs(ky.sum() - 1) <= ulps(2, unit)


@vv.case("detector-readout", "code-verification")
def test_absent_and_zero_diffusion(precision):
    """An absent width skips sampling, while zero width is an exact impulse.

    Args:
        precision: Active floating-point dtype.
    """
    assert ox.PixelResponse().subpixel_kernel(2) is None
    for oversample in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="positive integer"):
            ox.PixelResponse(0.5).subpixel_kernel(oversample)

    def center(sigma):
        return ox.PixelResponse(diffusion_sigma_px=sigma).subpixel_kernel(2)[0][8]

    value, tangent = jax.jit(jax.value_and_grad(center))(jnp.zeros((), dtype=precision))
    assert value == 1
    assert tangent == 0
    assert jax.grad(center)(jnp.asarray(0.5, dtype=precision)) < 0
    sigma = jnp.asarray(0.5, dtype=precision)
    plain = ox.PixelResponse(sigma).subpixel_kernel(4)[0]
    for factor in (np.int32(4), np.uint32(4), np.int8(4)):
        other = ox.PixelResponse(sigma).subpixel_kernel(factor)[0]
        assert other.dtype == plain.dtype
        np.testing.assert_array_equal(other, plain)


@vv.case("detector-readout", "code-verification")
@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("diffusion_sigma_px", -0.1, "non-negative"),
        ("diffusion_sigma_px", np.nan, "finite"),
        ("diffusion_sigma_px", [0.1, 0.2], "scalar"),
        ("ipc_kernel", np.ones((2, 2)), "3, 3"),
        ("ipc_kernel", [[0, -0.1, 0], [0, 1.1, 0], [0, 0, 0]], "non-negative"),
        ("ipc_kernel", np.full((3, 3), np.inf), "finite"),
        ("ipc_kernel", np.full((3, 3), 0.1), "sum"),
    ],
)
def test_response_refusals(precision, field, value, message):
    """Reject nonphysical concrete parameters before they enter a fit.

    Args:
        precision: Active floating-point dtype.
        field: Parameter supplied to the response constructor.
        value: Invalid value of the parameter.
        message: Expected validation diagnostic.
    """
    with pytest.raises(ValueError, match=message):
        ox.PixelResponse(**{field: jnp.asarray(value, dtype=precision)})


@vv.case("detector-readout", "code-verification")
def test_unit_sum_tolerance(precision):
    """A few rounding errors in the active dtype fit the declared tolerance.

    Args:
        precision: Active floating-point dtype.
    """
    eps = np.finfo(precision).eps
    kernel = jnp.zeros((3, 3), dtype=precision).at[1, 1].set(1 + 2 * eps)
    ox.PixelResponse(ipc_kernel=kernel)
    with pytest.raises(ValueError, match="sum"):
        ox.PixelResponse(ipc_kernel=kernel.at[1, 1].set(1 + 64 * eps))


@vv.case("detector-readout", "code-verification")
@pytest.mark.parametrize(
    "head",
    [
        ox.IdealDetector,
        ox.PoissonDetector,
        ox.Detector,
        ox.GaussianDetector,
        ox.DeliveredVarianceDetector,
        ox.EMCCDDetector,
    ],
)
def test_detector_response_leaves(precision, head):
    """Every detector accepts the response and exposes both strong fit leaves.

    Args:
        precision: Active floating-point dtype.
        head: Concrete detector class.
    """
    response = ox.PixelResponse(0.5, [[0, 0, 0], [0, 1, 0], [0, 0, 0]])
    detector = head(pixel_scale_arcsec=1, shape=(3, 3), pixel_response=response)
    leaves = jax.tree.leaves(detector.pixel_response)
    assert len(leaves) == 2 and all(leaf.dtype == precision for leaf in leaves)
    assert check_tree(detector) == ()
    assert detector.pixel_response is response
