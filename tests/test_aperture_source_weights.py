"""Source-centred circular aperture weights come from one compiled program."""

import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import arcsec2rad
from hwoutils.testbudget import compiles
from hwoutils.testing import ulps
from jax.test_util import check_grads
from scipy.special import j0, j1

from optixstuff.apertures import Circular
from optixstuff.grids import Frame, Image, Measure, PixelGrid

FRAME = Frame(500, 6, "circumscribed")
#: (shape, pixel step in lambda/D, radius in lambda/D): a 3.5 pixel and a 7 pixel disk.
#: The last grid is larger than the source window, so sources move the window origin.
GEOMETRIES = [((13, 13), 0.2, 0.7), ((21, 17), 0.1, 0.7), ((61, 61), 0.2, 0.7)]
#: Bound as a fraction of the peak weight, the same form in both dtypes.
BOUND = {np.dtype(np.float64): 1e-12, np.dtype(np.float32): 2e-4}


def _image(shape, step, dtype):
    grid = PixelGrid.regular(shape, step, "lod", frame=FRAME)
    return Image(
        jnp.ones(shape, dtype=dtype),
        grid,
        (),
        Measure.integral(),
        "stellar_flux_fraction",
    )


def _offsets(step, n=24):
    """Source positions inside, on the edge of and far outside the grid."""
    rng = np.random.default_rng(3)
    inside = rng.uniform(-8, 8, (n, 2)) * step
    return [
        (0.0, 0.0),
        (-9.0 * step, 7.0 * step),
        (30.0 * step, 2.0 * step),
        (-40.0 * step, -40.0 * step),
        *map(tuple, inside),
    ]


def _lane_dtypes():
    """The dtypes this precision lane can run: float32 always, float64 under x64."""
    return (np.float32, np.float64) if jax.config.jax_enable_x64 else (np.float32,)


@pytest.mark.parametrize(("shape", "step", "radius"), GEOMETRIES)
def test_compiled_weights_match_the_op_by_op_body(shape, step, radius):
    """Fails if compiling the source-centred body changes the weights.

    Disabling jit runs the same body one operation at a time, which is the
    former per-source path; the two differ only by fusion and contraction of
    the exact circle-square primitive. The bound is a fraction of the peak
    weight. The float32 bound is 2e-4 (observed 5e-5): the primitive differences
    cancel near the circle edge, so the float32 weights themselves are only that
    close to the float64 ones, and the compiled body is no further from them than the
    op-by-op body (checked below against float64). Each lane runs the dtypes it
    supports, so no lane skips.
    """
    rule = Circular(radius)
    for dtype in _lane_dtypes():
        image = _image(shape, step, dtype)
        truth = _image(shape, step, np.float64 if jax.config.jax_enable_x64 else dtype)
        bound = BOUND[np.dtype(dtype)]
        worst = worst_truth_compiled = worst_truth_eager = 0.0
        for position in _offsets(step):
            compiled = np.asarray(rule.weights(image, position))
            with jax.disable_jit():
                eager = np.asarray(rule.weights(image, position))
            reference = np.asarray(rule.weights(truth, position), dtype=np.float64)
            scale = max(float(np.max(np.abs(eager))), 1e-300)
            worst = max(worst, float(np.max(np.abs(compiled - eager))) / scale)
            worst_truth_compiled = max(
                worst_truth_compiled, float(np.max(np.abs(compiled - reference)))
            )
            worst_truth_eager = max(
                worst_truth_eager, float(np.max(np.abs(eager - reference)))
            )
            assert compiled.dtype == np.dtype(dtype)
            assert compiled.shape == shape
        print(f"{np.dtype(dtype)}: max |compiled - op-by-op| / peak = {worst:.3e}")
        assert worst <= bound
        assert worst_truth_compiled <= 1.5 * worst_truth_eager + bound / 20


def test_sources_of_one_grid_share_one_program():
    """Fails if each source offset compiles its own eager programs.

    Cold, the weights of 28 source offsets on one grid cost a handful of
    compiles (the weights program and the host-side image arithmetic); the
    per-source path before compiling the body cost dozens. A second set of
    offsets, including ones that move the window origin, costs none.
    """
    shape, step, radius = GEOMETRIES[-1]
    rule = Circular(radius)
    image = _image(shape, step, jnp.zeros(()).dtype)
    compiles.install()
    jax.clear_caches()
    before = compiles.compile_count()
    for position in _offsets(step):
        jax.block_until_ready(rule.weights(image, position))
    cold = compiles.compile_count() - before
    print(f"cold compiles: {cold}")
    assert cold <= 4, f"{cold} compiles for one grid of sources"
    before = compiles.compile_count()
    for position in _offsets(step, n=40)[::-1]:
        jax.block_until_ready(rule.weights(image, position))
    assert compiles.compile_count() - before == 0


@vv.case("coronagraph-table-contract", "code-verification")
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
                aperture.sum_w, area, rtol=0, atol=ulps(32, aperture.sum_w)
            )
    small = Circular(0.125)
    half = small.weights_on(grid, (-0.5, 4))
    assert half.clipped
    np.testing.assert_allclose(half.sum_w, np.pi / 8, rtol=0, atol=ulps(8, half.sum_w))
    quarter = small.weights_on(grid, (3.5, 4.5))
    np.testing.assert_allclose(
        quarter.weights[4:6, 3:5],
        np.pi / 16,
        rtol=0,
        atol=ulps(8, quarter.weights.max()),
    )
    assert not small.weights_on(grid, (0, 0)).clipped
    outside = small.weights_on(grid, (-1, 3))
    assert outside.clipped and outside.sum_w == 0


def test_aperture_noise_and_angular_scale():
    """Fails if variance uses unsquared weights or drops covariance.

    A split unit disk with half its area in each pixel gives two equal
    weights. The angular Jacobian and contractions allow 16 roundings.
    """
    pitch = FRAME.lod_to_arcsec(500)
    grid = PixelGrid((1, 2), 0.5, 0, ((0, pitch), (-pitch, 0)), "arcsec", frame=FRAME)
    rule = Circular(0.5)
    aperture = rule.weights_on(grid, (0.5, 0), wavelength_nm=500.0)
    w = np.pi / 8
    np.testing.assert_allclose(
        aperture.sum_w2, 2 * w * w, rtol=0, atol=ulps(16, aperture.sum_w2)
    )
    solid = aperture.solid_angle_sr(grid)
    np.testing.assert_allclose(
        solid, 2 * w * (pitch * arcsec2rad) ** 2, rtol=0, atol=ulps(16, solid)
    )
    double = rule.weights_on(grid, (0.5, 0), wavelength_nm=1000)
    assert double.clipped and double.sum_w > aperture.sum_w
    pixels = jnp.array([[2.0, 4.0]])
    flux, var = aperture.moments(pixels, variance=pixels + 1)
    np.testing.assert_allclose(flux, 6 * w, rtol=0, atol=ulps(16, flux))
    np.testing.assert_allclose(var, 8 * w * w, rtol=0, atol=ulps(16, var))
    _, corr = aperture.moments(
        pixels, covariance_action=lambda x: x @ jnp.array([[3, 1], [1, 5]])
    )
    np.testing.assert_allclose(corr, 10 * w * w, rtol=0, atol=ulps(16, corr))
    with pytest.raises(ValueError, match="covariance_action"):
        aperture.moments(pixels)
    with pytest.raises(ValueError, match="wavelength"):
        rule.weights_on(grid, (0, 0))
    for basis in (((1, 0), (0, 2)), ((1, 1), (0, 1))):
        skew = PixelGrid((2, 2), 0, 0, basis, "lod", frame=FRAME)
        with pytest.raises(ValueError, match="conformal"):
            rule.weights_on(skew, (0, 0))
    with pytest.raises(ValueError, match="shape"):
        rule.weights_on(grid, (0,))


@pytest.mark.float64_only(reason="central differences on subpixel displacements")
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
    assert hard.sum() == 13 and soft.sum() < exact.sum_w < hard.sum()
    assert soft[3, 5] == 0.5 and 0 < exact.weights[3, 5] < 0.5


@vv.case("coronagraph-table-contract", "code-verification")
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
