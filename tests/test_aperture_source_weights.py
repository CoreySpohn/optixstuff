"""The share of each pixel that a circle covers."""

import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testbudget import compiles
from hwoutils.testing import ulps
from jax.test_util import check_grads
from scipy.special import j0, j1

from optixstuff.apertures import Circular
from optixstuff.grids import Frame, PixelGrid

FRAME = Frame(500, 6, "circumscribed")


@pytest.mark.parametrize("radius", [0.0, -0.7, np.nan, np.inf])
def test_a_circle_refuses_a_bad_radius(radius):
    """Fails if a radius that is no positive number is accepted."""
    with pytest.raises(ValueError, match="radius_lod must be finite"):
        Circular(radius)


def test_the_places_of_one_grid_share_one_program():
    """Fails if each place compiles its own program, or float32 weights are poor.

    The second set of places, some beyond the grid, compiles nothing. The differences
    of the primitive cancel near the edge of the circle, so float32 weights are within
    2e-4 of the float64 ones (measured 5e-5).
    """
    grid = PixelGrid.focal(61, 0.2, FRAME)
    places = np.random.default_rng(3).uniform(-10, 70, (24, 2))
    compiles.install()
    first = [Circular(0.7).weights_on(grid, place) for place in places[:4]]
    before = compiles.compile_count()
    rest = [Circular(0.7).weights_on(grid, place) for place in places[4:]]
    assert compiles.compile_count() == before
    for place, wide in zip(places, first + rest, strict=True):
        narrow = Circular(0.7).weights_on(grid, jnp.asarray(place, jnp.float32))
        assert narrow.weights.dtype == jnp.float32
        np.testing.assert_allclose(narrow.weights, wide.weights, rtol=0, atol=2e-4)


@vv.case("aperture-weights", "code-verification")
def test_aperture_area_is_exact():
    """Fails if the disk counts centers or renormalizes clipped pixels.

    Four primitive differences and a short sum cost 32 roundings at the
    area scale. The corner and tangent cases have known geometric areas.
    """
    grid = PixelGrid.focal(9, 0.25, FRAME)
    for radius in (0.5, 0.7):
        rule = Circular(radius)
        area = np.pi * (radius / grid.step) ** 2
        for center in ((4, 4), (3.5, 4.5), (4.125, 3.75)):
            aperture = rule.weights_on(grid, center)
            assert not aperture.clipped
            np.testing.assert_allclose(
                aperture.weights.sum(), area, rtol=0, atol=ulps(32, area)
            )
    small = Circular(0.125)
    half = small.weights_on(grid, (-0.5, 4))
    assert half.clipped
    np.testing.assert_allclose(
        half.weights.sum(), np.pi / 8, rtol=0, atol=ulps(8, half.weights.sum())
    )
    quarter = small.weights_on(grid, (3.5, 4.5))
    np.testing.assert_allclose(
        quarter.weights[4:6, 3:5],
        np.pi / 16,
        rtol=0,
        atol=ulps(8, quarter.weights.max()),
    )
    assert not small.weights_on(grid, (0, 0)).clipped
    outside = small.weights_on(grid, (-1, 3))
    assert outside.clipped and outside.weights.sum() == 0


def test_aperture_scales_with_wavelength():
    """Fails if the aperture ignores the wavelength or takes a skewed grid.

    A split unit disk with half its area in each pixel gives two equal
    weights, within 16 roundings.
    """
    pitch = FRAME.lod_to_arcsec(500)
    grid = PixelGrid((1, 2), 0.5, 0, ((0, pitch), (-pitch, 0)), "arcsec", frame=FRAME)
    rule = Circular(0.5)
    aperture = rule.weights_on(grid, (0.5, 0), wavelength_nm=500.0)
    w = np.pi / 8
    np.testing.assert_allclose(
        aperture.weights, [[w, w]], rtol=0, atol=ulps(16, aperture.weights.max())
    )
    double = rule.weights_on(grid, (0.5, 0), wavelength_nm=1000)
    assert double.clipped and double.weights.sum() > aperture.weights.sum()
    with pytest.raises(ValueError, match="wavelength"):
        rule.weights_on(grid, (0, 0))
    for basis in (((1, 0), (0, 2)), ((1, 1), (0, 1))):
        skew = PixelGrid((2, 2), 0, 0, basis, "lod", frame=FRAME)
        with pytest.raises(ValueError, match="conformal"):
            rule.weights_on(skew, (0, 0))
    with pytest.raises(ValueError, match="shape"):
        rule.weights_on(grid, (0,))


def test_aperture_weights_continuous_in_centre():
    """Fails if saturated square roots poison the moving boundary gradient.

    At smooth edges central differences have O(h**2) error. A 1e-7 bound
    covers subtraction of two nearly equal areas at step 1e-5.
    """
    grid = PixelGrid.focal(7, 0.25, FRAME)

    def measurement(x):
        return Circular(0.5).weights_on(grid, (x, 3.24)).weights[3, 5]

    step = 1e-5
    x = 3.12
    diff = (measurement(x + step) - measurement(x - step)) / (2 * step)
    np.testing.assert_allclose(jax.grad(measurement)(x), diff, rtol=0, atol=1e-7)
    assert diff > 0
    check_grads(
        measurement, (x,), order=2, modes=("fwd", "rev"), eps=1e-4, atol=1e-4, rtol=1e-4
    )


def test_detection_kernel():
    """Fails if the half-lambda/D aperture is replaced by a center mask.

    Test-only hard and sigmoid expressions at the previous sharpness.
    The three effective pixel counts differ by much more than rounding.
    """
    grid = PixelGrid.focal(7, 0.25, FRAME)
    axis = jnp.arange(-3, 4, dtype=jnp.asarray(0.0).dtype)
    distance = jnp.hypot(axis[:, None], axis)
    hard = (distance <= 2).astype(axis.dtype)
    soft = jax.nn.sigmoid(10 * (2 - distance))
    exact = Circular(0.5).weights_on(grid, (3, 3))
    for weights in (hard, soft, exact.weights):
        print(
            "area, squared weights, boundary",
            float(weights.sum()),
            float((weights**2).sum()),
            float(weights[3, 5]),
        )
    assert hard.sum() == 13 and soft.sum() < exact.weights.sum() < hard.sum()
    assert soft[3, 5] == 0.5 and 0 < exact.weights[3, 5] < 0.5


@vv.case("aperture-weights", "code-verification")
@vv.seam("optixstuff", "photomancy")
def test_seam_detection_throughput_states_radius():
    """Fails if the detection and photometry radii are interchanged.

    Compare Airy encircled energy at each stated radius. Allow two
    pitch-squared units for midpoint intensity sampling of the smooth
    core and partially covered boundary cells. The radius swap costs
    over 0.1 of the total flux.
    """
    pitch = 1 / 64
    grid = PixelGrid.focal(96, pitch, FRAME)
    x = (np.arange(96) - 47.5) * pitch
    z = np.pi * np.hypot(x, x[:, None])
    image = np.pi / 4 * (2 * j1(z) / z) ** 2 * pitch**2
    for radius in (0.5, 0.7):
        w = Circular(radius).weights_on(grid, (47.5, 47.5))
        fraction = np.sum(image * np.asarray(w.weights))
        expected = 1 - j0(np.pi * radius) ** 2 - j1(np.pi * radius) ** 2
        print("Airy radius, captured fraction, analytic", radius, fraction, expected)
        np.testing.assert_allclose(fraction, expected, rtol=0, atol=2 * pitch**2)
