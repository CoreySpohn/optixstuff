"""Conservative footprint integration and partial-coverage regressions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.leaves import require_tree
from hwoutils.testing import ulps

from optixstuff.grids import (
    Frame,
    Image,
    Measure,
    PixelGrid,
    SkyOrientation,
    footprint_overlap,
    integrate_footprints,
)


@pytest.mark.parametrize("flat", [False, True], ids=["axes", "sparse"])
def test_footprint_weights_use_checked_narrowing(flat):
    """An overlap below half the least float32 subnormal must be refused."""
    source = PixelGrid.regular((1, 1), 1, "arcsec", center=(0, 0))
    target = PixelGrid((1, 1), 0, 0, ((1e-46, 0), (0, 1)), "arcsec")
    with pytest.raises(ValueError, match="underflow"):
        footprint_overlap(source, [target] if flat else target, dtype=np.float32)


def _integral(data, step=1.0):
    return Image(
        data,
        PixelGrid.regular(data.shape[-2:], step, "pixel"),
        (),
        Measure.integral(),
        "ph",
    )


@pytest.mark.parametrize("row,col", [(0, 0), (3, 4), (4, 4), (5, 5), (11, 11)])
def test_downsampling_integrates_every_source_pixel(row, col):
    """Fails if a 3x reduction discards an impulse or multiplies its flux by 9."""
    source = _integral(jnp.zeros((12, 12)).at[row, col].set(7.0), 0.25)
    target = PixelGrid.regular((4, 4), 0.75, "pixel")
    result = integrate_footprints(source, footprint_overlap(source.grid, target))
    expected = np.zeros((4, 4))
    expected[row // 3, col // 3] = 7
    np.testing.assert_array_equal(result.data, expected)


def test_clipped_rotated_cell_and_disjoint_grid_sequence(precision):
    """Fails if a rotated square is collected by its enclosing rectangle, or
    the sparse overlap holds NumPy or weakly typed weights.

    The two unit squares differ by 45 degrees. Four isosceles triangles
    of leg 1 - 1/sqrt(2) are outside their intersection.
    """
    source = _integral(jnp.array([[1.0]]))
    c = 2**-0.5
    diamond = PixelGrid((1, 1), 0, 0, ((c, -c), (c, c)), "pixel")
    area = 1 - 2 * (1 - c) ** 2
    one = footprint_overlap(source.grid, diamond)
    np.testing.assert_allclose(
        integrate_footprints(source, one).data,
        [[area]],
        atol=ulps(9, precision.type(1.0)),
        rtol=0,
    )
    distant = PixelGrid.regular((1, 2), 1, "pixel", center=(10, 10))
    overlap = footprint_overlap(source.grid, (source.grid, diamond, distant))
    # The sparse triples are strong leaves: indices stay int32.
    require_tree(overlap)
    assert [a.dtype for a in overlap.sparse] == [jnp.int32, jnp.int32, precision]
    got = jax.jit(integrate_footprints)(source, overlap)
    np.testing.assert_allclose(
        got, [1, area, 0, 0], atol=ulps(9, precision.type(1.0)), rtol=0
    )


def test_rebin_partial_coverage():
    """Fails if the integrator renormalizes cropped source pixels."""
    source = _integral(jnp.array([[1.0, 2.0, 3.0, 4.0]]))
    target = PixelGrid.regular((1, 2), 1.5, "pixel")
    result = integrate_footprints(source, footprint_overlap(source.grid, target))
    np.testing.assert_array_equal(result.data, [[2.5, 5.0]])


@pytest.mark.parametrize("vary_source", [False, True], ids=["target", "source"])
def test_traced_pitch_matches_host(vary_source, precision):
    """Fails if a traced basis reaches NumPy or drops partial edge pixels.

    The target reflects y and extends past the source. Allow 16 weight ulps for
    the ratio and edge arithmetic across eight source pixels, and 32 at
    peak flux for the two matrix products.
    """
    pixels = np.random.default_rng(0).random((7, 8)).astype(precision)

    def read(pitch):
        src, dst = (pitch, 1.7) if vary_source else (1.0, pitch)
        source = PixelGrid.regular(pixels.shape, src, "pixel")
        target = PixelGrid((5, 4), 1.5, 2, ((dst, 0), (0, -1.125 * dst)), "pixel")
        image = Image(pixels, source, (), Measure.integral(), "ph")
        overlap = footprint_overlap(source, target, dtype=precision)
        return image, overlap

    pitch = precision.type(1.1 if vary_source else 1.7)
    # Both objects must survive a trace boundary with the same live pitch.
    image, overlap = jax.jit(read)(pitch)
    result = jax.jit(integrate_footprints)(image, overlap).data
    fixed, reference_overlap = read(float(pitch))
    expected = integrate_footprints(fixed, reference_overlap).data
    for weights, reference in zip(overlap.axes, reference_overlap.axes, strict=True):
        assert weights.dtype == precision
        np.testing.assert_allclose(
            weights, reference, rtol=0, atol=ulps(16, precision.type(1))
        )
    np.testing.assert_allclose(result, expected, rtol=0, atol=ulps(32, expected.max()))


def test_traced_wavelength_and_shift(precision):
    """Fails if unit conversion hides diagonal structure or loses the shift.

    Allow 16 unit-weight ulps for conversion and shifted edges within
    five source pixels. Request float32 even with a float64 wavelength.
    """
    frame = Frame(500, 6, "circumscribed")
    source = PixelGrid.focal(9, 0.3, frame)
    detector = PixelGrid.regular((4, 3), 0.01, "arcsec")

    def weights(wavelength, shift):
        target = detector.to_lod(wavelength, frame)
        return footprint_overlap(
            source, target, center_shift=shift, dtype=np.float32
        ).axes

    shift = np.array([0.25, -0.375], dtype=precision)
    actual = jax.jit(weights)(precision.type(550), shift)
    expected = weights(550.0, shift)
    for axis, reference in zip(actual, expected, strict=True):
        assert axis.dtype == np.float32
        np.testing.assert_allclose(
            axis, reference, rtol=0, atol=ulps(16, np.float32(1))
        )


def test_footprint_pitch_gradient(precision):
    """Fails if a pitch change detaches the moving edges from the flux.

    At pitch 1.25 the nearest kink is 1/8 source pixel away. A 1/64 pitch
    step moves edges by at most 3/128 pixel. Flux is locally quadratic, so
    the central difference is exact apart from rounding. Allow eight ulps
    at the total flux scale for the sums, amplified by the inverse step.
    """
    pixels = np.random.default_rng(0).random((7, 8)).astype(precision)
    image = _integral(pixels)

    def flux(pitch):
        target = PixelGrid.regular((3, 3), pitch, "pixel")
        overlap = footprint_overlap(image.grid, target)
        return integrate_footprints(image, overlap).data.sum()

    pitch, step = 1.25, 1 / 64
    gradient = jax.jit(jax.grad(flux))(precision.type(pitch))
    central = (flux(pitch + step) - flux(pitch - step)) / (2 * step)
    np.testing.assert_allclose(
        gradient, central, rtol=0, atol=ulps(8, flux(pitch)) / step
    )


@pytest.mark.parametrize(
    "case,reason",
    [
        ("rotation", "axis-aligned"),
        ("traced_angle", "axis-aligned"),
        ("shear", "axis-aligned"),
        ("sequence", "sequence"),
    ],
)
def test_unsupported_traced_geometry(case, reason):
    """Fails if a traced map silently drops cross terms or flattens a sequence."""
    source = PixelGrid.regular((5, 5), 1, "pixel", orientation=SkyOrientation(0))

    @jax.jit
    def weights(pitch):
        angle = {"rotation": 30, "traced_angle": pitch}.get(case, 0)
        basis = ((pitch, pitch / 4 if case == "shear" else 0), (0, pitch))
        grid = PixelGrid(
            (3, 3), 1, 1, basis, "pixel", orientation=SkyOrientation(angle)
        )
        cells = (source, grid) if case == "sequence" else grid
        return footprint_overlap(source, cells).axes

    with pytest.raises(ValueError, match=reason):
        weights(1.5)


def test_diagonal_footprint_storage():
    """Fails if a non-integer read stores all cell-by-source pixel pairs."""
    source = PixelGrid.regular((256, 256), 1, "pixel")
    target = PixelGrid.regular((64, 64), 3.9, "pixel")
    overlap = footprint_overlap(source, target)
    assert [leaf.shape for leaf in jax.tree.leaves(overlap)] == [(64, 256), (64, 256)]


def test_rebin_noninteger_ratio_and_gradient():
    """Fails if non-integer tiling loses flux or detaches it from gradients, or
    the per-axis overlap holds NumPy weights."""
    source = _integral(jnp.arange(225.0).reshape(15, 15))
    target = PixelGrid.regular((6, 6), 2.5, "pixel")
    overlap = footprint_overlap(source.grid, target)
    require_tree(overlap)
    assert overlap.axes is not None
    result = integrate_footprints(source, overlap)
    assert result.measure == Measure.integral()
    np.testing.assert_array_equal(result.data.sum(), source.data.sum())
    grad = jax.grad(lambda im: integrate_footprints(im, overlap).data.sum())(source)
    np.testing.assert_array_equal(grad.data, 1.0)
    fine = PixelGrid.regular((30, 30), 0.5, "pixel")
    refined = integrate_footprints(source, footprint_overlap(source.grid, fine))
    expected = np.repeat(np.repeat(source.data, 2, 0), 2, 1) / 4
    np.testing.assert_array_equal(refined.data, expected)


def test_footprints_preserve_storage_precision():
    """Fails if storage dtype rounds pixel edges or high precision weights leak."""
    for dtype, width in ((jnp.float16, 4096), (jnp.bfloat16, 512), (jnp.float32, 15)):
        source = _integral(jnp.ones((1, width), dtype=dtype))
        target = PixelGrid.regular((1, 1), 1.0, "pixel")
        result = integrate_footprints(source, footprint_overlap(source.grid, target))
        np.testing.assert_array_equal(result.data, [[1.0]])
        assert result.data.dtype == dtype
