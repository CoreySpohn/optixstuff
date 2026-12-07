"""Registration of conservative pixel footprints under a traced center shift."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.precision import PrecisionError
from hwoutils.testing import ulps

from optixstuff.grids import (
    Image,
    Measure,
    PixelGrid,
    footprint_overlap,
    integrate_footprints,
)


@pytest.mark.parametrize(
    "source,target",
    [
        (
            PixelGrid.regular((12, 12), 0.25, "pixel"),
            PixelGrid.regular((3, 3), 1, "pixel"),
        ),
        (
            PixelGrid.regular((17, 13), 0.25, "pixel"),
            PixelGrid((5, 4), 1.5, 2, ((0.7, 0), (0, 0.625)), "pixel"),
        ),
    ],
    ids=["four-to-one", "anisotropic"],
)
@pytest.mark.parametrize("shift", [(0.3, -0.45), (1.0, 2.25), (-0.7, 0.15)])
def test_traced_weights_match_host(source, target, shift, precision):
    """Both builds agree within sixteen unit-weight ulps for these small grids.

    The host forms absolute edges and the traced build forms edge-to-center
    distances, so each rounds the same exact interval algebra differently.

    Args:
        source: Grid supplying the integrated pixels.
        target: Grid collecting their flux.
        shift: Target-center displacement in (dy, dx) order.
        precision: Float dtype selected by the precision lane.
    """
    traced = jax.jit(lambda s: footprint_overlap(source, target, center_shift=s).axes)
    actual = traced(jnp.asarray(shift, dtype=precision))
    expected = footprint_overlap(source, target, center_shift=shift).axes
    for weights, reference in zip(actual, expected, strict=True):
        assert weights.dtype == precision
        np.testing.assert_allclose(
            weights, reference, rtol=0, atol=ulps(16, precision.type(1))
        )


def _interval_weights_and_slopes(size, width, shift):
    """Integrate each unit pixel up to each moving edge in centered coordinates.

    Args:
        size: Number of unit source pixels.
        width: Width of the single target pixel in source pixels.
        shift: Displacement of the target grid center in target pixels.

    Returns:
        Overlap lengths and their derivatives with respect to shift.
    """
    centers = np.arange(size) - (size - 1) / 2
    lo, hi = width * (np.array([-0.5, 0.5]) - shift)
    left = centers - 0.5
    lengths = np.clip(hi - left, 0, 1) - np.clip(lo - left, 0, 1)
    # Both edges move at -width. The lower edge removes flux as it advances.
    at_lo = (left < lo) & (lo < left + 1)
    at_hi = (left < hi) & (hi < left + 1)
    return lengths, width * (at_lo.astype(float) - at_hi)


@pytest.mark.float64_only(reason="resolve roundoff in the central difference")
def test_integrated_pixel_shift_gradient():
    """The pixel integral and its two slopes follow the moving edges.

    The closest edge is 1/32 source pixel from a kink. A 1/128 target-pixel
    step moves either edge by less than that, so each difference is exact
    in real arithmetic. Subtraction amplifies flux roundoff by 1/step.
    """
    source = PixelGrid.regular((9, 11), 1, "pixel")
    height, width = 1.5, 2.5
    target = PixelGrid((1, 1), 0, 0, ((width, 0), (0, height)), "pixel")
    pixels = np.random.default_rng(0).random(source.shape)
    image = Image(jnp.asarray(pixels), source, (), Measure.integral(), "ph")
    shift = np.array([0.1875, -0.125])

    def flux(s):
        overlap = footprint_overlap(source, target, center_shift=s)
        return integrate_footprints(image, overlap).data.sum()

    value, grad = jax.jit(jax.value_and_grad(flux))(jnp.asarray(shift))
    wy, dwy = _interval_weights_and_slopes(source.shape[0], height, shift[0])
    wx, dwx = _interval_weights_and_slopes(source.shape[1], width, shift[1])
    expected = wy @ pixels @ wx
    slopes = [dwy @ pixels @ wx, wy @ pixels @ dwx]
    # The footprint area bounds the flux for pixel values drawn in [0, 1).
    atol = float(ulps(8, height * width))
    np.testing.assert_allclose(value, expected, atol=atol, rtol=0)
    np.testing.assert_allclose(grad, slopes, atol=atol, rtol=0)

    step = 1 / 128
    central = [
        (flux(tuple(shift + delta)) - flux(tuple(shift - delta))) / (2 * step)
        for delta in step * np.eye(2)
    ]
    np.testing.assert_allclose(grad, central, atol=atol / step, rtol=0)


def test_zero_shift_preserves_aligned_block_integrals(precision):
    """A traced zero integrates the same 4x4 tiles as the host block path.

    Args:
        precision: Float dtype selected by the precision lane.
    """
    source = PixelGrid.regular((12, 12), 0.25, "pixel")
    target = PixelGrid.regular((3, 3), 1, "pixel")
    pixels = np.arange(144, dtype=precision).reshape(source.shape)
    image = Image(pixels, source, (), Measure.integral(), "ph")
    host = footprint_overlap(source, target)
    assert host.blocks == (4, 4)
    assert host.axes is None
    assert host.sparse is None
    expected = integrate_footprints(image, host).data
    np.testing.assert_array_equal(expected, pixels.reshape(3, 4, 3, 4).sum(axis=(1, 3)))

    @jax.jit
    def traced(s):
        overlap = footprint_overlap(source, target, center_shift=s)
        return integrate_footprints(image, overlap).data

    np.testing.assert_allclose(
        traced(jnp.zeros(2, dtype=precision)),
        expected,
        atol=0,
        rtol=ulps(2, precision.type(1)),
    )


def test_traced_shift_rejects_rotation():
    """A rotated target requires polygon clipping on the host."""
    source = PixelGrid.regular((3, 3), 1, "pixel")
    c = 2**-0.5
    target = PixelGrid((1, 1), 0, 0, ((c, -c), (c, c)), "pixel")
    with pytest.raises(ValueError, match="axis-aligned"):
        jax.jit(lambda s: footprint_overlap(source, target, center_shift=s))(
            jnp.zeros(2)
        )


def test_traced_shift_rejects_grid_sequence():
    """A sequence of two target grids requires a concrete shift."""
    grid = PixelGrid.regular((3, 3), 1, "pixel")
    with pytest.raises(ValueError, match="sequence"):
        jax.jit(lambda s: footprint_overlap(grid, (grid, grid), center_shift=s))(
            jnp.zeros(2)
        )


@pytest.mark.parametrize("shift", [(0.1,), (0, np.nan)])
def test_invalid_concrete_shift(shift):
    """Host geometry requires two finite shift components.

    Args:
        shift: Malformed target-center displacement.
    """
    grid = PixelGrid.regular((3, 3), 1, "pixel")
    with pytest.raises(ValueError, match="center_shift"):
        footprint_overlap(grid, grid, center_shift=shift)


def test_concrete_shift_moves_every_grid():
    """Each sequence segment integrates its own translated target in row order."""
    source = PixelGrid.regular((7, 7), 1, "pixel")
    pixels = np.arange(49, dtype=np.float32).reshape(source.shape)
    image = Image(pixels, source, (), Measure.integral(), "ph")
    a = PixelGrid.regular((1, 2), 1, "pixel", center=(0, 1))
    b = PixelGrid.regular((2, 1), 0.5, "pixel", center=(1, 0))
    cells = footprint_overlap(source, (a, b), center_shift=(0.25, -0.5))
    moved_a = PixelGrid.regular(a.shape, 1, "pixel", center=(-0.5, 1.25))
    moved_b = PixelGrid.regular(b.shape, 0.5, "pixel", center=(0.5, 0.25))
    expected = np.concatenate(
        [
            integrate_footprints(image, footprint_overlap(source, grid)).data.ravel()
            for grid in (moved_a, moved_b)
        ]
    )
    np.testing.assert_array_equal(integrate_footprints(image, cells), expected)


def test_edge_kink_uses_midpoint_gradient():
    """At exact edge alignment autodiff returns the midpoint of one-sided slopes.

    Increasing dx moves the target left. Below zero it exchanges right-pixel
    flux for center-pixel flux, and above zero it exchanges center for left.
    The binary step stays in the adjacent linear pieces on both sides.
    """
    source = PixelGrid.regular((1, 3), 1, "pixel")
    target = PixelGrid.regular((1, 1), 1, "pixel")
    image = Image(jnp.array([[2.0, 3.0, 9.0]]), source, (), Measure.integral(), "ph")

    def flux(dx):
        overlap = footprint_overlap(source, target, center_shift=(0.0, dx))
        return integrate_footprints(image, overlap).data[0, 0]

    step = 0.125
    left = (flux(0.0) - flux(-step)) / step
    right = (flux(step) - flux(0.0)) / step
    np.testing.assert_array_equal([left, right], [3 - 9, 2 - 3])
    grad = jax.jit(jax.grad(flux))(0.0)
    assert np.isfinite(grad)
    np.testing.assert_array_equal(grad, (left + right) / 2)


def test_traced_shift_keeps_flat_output_for_one_grid_sequence():
    """A one-grid sequence keeps its flat cell axis under a traced shift."""
    source = PixelGrid.regular((4, 4), 1, "pixel")
    target = PixelGrid.regular((2, 2), 2, "pixel")
    image = Image(jnp.ones(source.shape), source, (), Measure.integral(), "ph")

    @jax.jit
    def collect(s):
        overlap = footprint_overlap(source, [target], center_shift=s)
        return integrate_footprints(image, overlap)

    assert collect(jnp.zeros(2)).shape == (4,)


@pytest.mark.float32_only(reason="host edges near 500 are rounded at 1e-13 in float64")
def test_traced_weights_stay_accurate_on_a_large_grid(precision):
    """Edge-to-center distances come from the host, so weights keep unit accuracy.

    Rounding absolute edge positions near 500 to float32 would cost about 6e-5
    per weight, hundreds of ulps. The binary64 host build is the reference.

    Args:
        precision: Float dtype selected by the precision lane.
    """
    source = PixelGrid.regular((512, 512), 1, "pixel")
    target = PixelGrid.regular((128, 128), 4, "pixel")
    shift = (0.3, -0.45)
    traced = jax.jit(lambda s: footprint_overlap(source, target, center_shift=s).axes)
    actual = traced(jnp.asarray(shift, dtype=precision))
    expected = footprint_overlap(source, target, center_shift=shift).axes
    for weights, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(
            weights, reference, rtol=0, atol=ulps(8, precision.type(1))
        )


@pytest.mark.parametrize("bad", [np.zeros(2, bool), np.zeros(2, complex)])
def test_shift_rejects_non_real_dtype(bad):
    """Neither a concrete nor a traced shift may be silently cast to real.

    Args:
        bad: Boolean or complex pair.
    """
    grid = PixelGrid.regular((3, 3), 1, "pixel")
    with pytest.raises(ValueError, match="real numbers"):
        footprint_overlap(grid, grid, center_shift=bad)
    with pytest.raises(ValueError, match="real numbers"):
        jax.jit(lambda s: footprint_overlap(grid, grid, center_shift=s))(bad)


@pytest.mark.parametrize("scale", [0.125, 0.1, 0.7])
def test_zero_shift_on_aligned_blocks_gives_the_midpoint_gradient(scale):
    """Decimal plate scales that miss alignment by roundoff still sit on the kink.

    The one-sided slopes at an aligned three-to-one pair are -3 (moving the
    footprint left) and 0, so the midpoint is -1.5 whatever the plate scale.

    Args:
        scale: Source pixel size, decimal or dyadic.
    """
    source = PixelGrid.regular((27, 27), scale, "pixel")
    target = PixelGrid(
        (9, 9), 4, 4, tuple(tuple(3 * v for v in row) for row in source.basis), "pixel"
    )
    assert footprint_overlap(source, target).blocks == (3, 3)
    pixels = np.zeros(source.shape)
    pixels[1, 3] = 1.0
    image = Image(jnp.asarray(pixels), source, (), Measure.integral(), "ph")

    def flux(dx):
        overlap = footprint_overlap(source, target, center_shift=(0.0, dx))
        return integrate_footprints(image, overlap).data[0, 0]

    grad = jax.grad(flux)(0.0)
    np.testing.assert_allclose(grad, -1.5, rtol=0, atol=float(ulps(4, 1.5)))


def test_collected_image_keeps_the_nominal_grid_eagerly_and_traced():
    """A concrete and a traced shift label the collected image alike."""
    source = PixelGrid.regular((3, 3), 1, "pixel")
    target = PixelGrid.regular((1, 1), 1, "pixel")
    image = Image(jnp.ones(source.shape), source, (), Measure.integral(), "ph")
    eager = integrate_footprints(
        image, footprint_overlap(source, target, center_shift=(0.0, 1.0))
    )
    assert eager.grid == target
    traced = jax.jit(
        lambda s: integrate_footprints(
            image, footprint_overlap(source, target, center_shift=s)
        )
    )(jnp.array([0.0, 1.0]))
    assert traced.grid == target


def test_traced_weights_follow_the_requested_dtype(precision):
    """The requested storage dtype is honored, and an unsupported one raises.

    Args:
        precision: Float dtype selected by the precision lane.
    """
    source = PixelGrid.regular((5, 5), 1, "pixel")
    target = PixelGrid.regular((3, 3), 0.75, "pixel")
    shift = jnp.array([0.2, -0.1], dtype=precision)
    traced = jax.jit(
        lambda s: footprint_overlap(source, target, dtype=np.float32, center_shift=s)
    )
    assert traced(shift).axes[0].dtype == np.float32
    with pytest.raises(PrecisionError):
        jax.jit(
            lambda s: footprint_overlap(
                source, target, dtype=np.float16, center_shift=s
            )
        )(shift)


def test_traced_shift_accepts_a_roundoff_identity_between_rotated_grids():
    """Two identical rotated grids relate by an identity, up to rounding."""
    c = 0.8
    grid = PixelGrid((6, 6), 2.5, 2.5, ((0.6, c), (-c, 0.6)), "pixel")
    weights = jax.jit(lambda s: footprint_overlap(grid, grid, center_shift=s).axes)(
        jnp.zeros(2)
    )
    for axis in weights:
        np.testing.assert_allclose(axis, np.eye(6), atol=float(ulps(4, 1.0)))
