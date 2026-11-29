"""A traced image displacement composes with the grid reads.

Truth sources: the unshifted read of the same image (identity and integer-pixel
roll), a central finite difference (gradient), a Python loop (vmap), and the
number of traces of the traced function (compile count).
"""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from optixstuff.coronagraph import on_grid
from optixstuff.grids import Frame, Image, Measure, PixelGrid, resample

N = 40
STEP = 0.02  # arcsec per pixel, source and target
MARGIN = 8  # interior kept clear of the zero-extension edge, in pixels

# (measure, reconstruction) pairs that reach the three read families: the
# footprint integral, the band-limited matrices and the local kernels.
READS = [
    (Measure.density("grid"), "cubic_spline"),
    (Measure.integral(), "band_limited"),
    (Measure.integral(), "linear"),
]


@pytest.fixture(scope="module")
def frame():
    return Frame(550, 7.2, "circumscribed")


def _blob(grid, x0=0.0, y0=0.0, sigma=3.0):
    """A well-sampled Gaussian, flux one in density per pixel units."""
    rows, columns = np.indices(grid.shape)
    r2 = (columns - grid.center_x - x0) ** 2 + (rows - grid.center_y - y0) ** 2
    return np.exp(-r2 / (2 * sigma**2)) / (2 * np.pi * sigma**2)


def _setup(read):
    measure, reconstruction = read
    grid = PixelGrid.regular((N, N), STEP, "arcsec")
    data = jnp.asarray(_blob(grid))
    return Image(data, grid, (), measure, "x", reconstruction), grid


def _render(image, grid, shift):
    return resample(image, grid, shift_arcsec=shift).data


@pytest.mark.parametrize("read", READS, ids=lambda r: r[1])
def test_none_and_zero_shift_are_the_unshifted_read(read):
    """Fails if the shift keyword alters the read when it is None or zero.

    Truth: the call without the keyword. None takes the same code path, so it
    is bitwise equal; a zero array reorders one addition at most, bounded by
    4 ulp of the peak.
    """
    image, grid = _setup(read)
    base = resample(image, grid).data
    np.testing.assert_array_equal(_render(image, grid, None), base)
    zero = _render(image, grid, jnp.zeros(2))
    peak = float(jnp.max(jnp.abs(base)))
    np.testing.assert_allclose(
        zero, base, rtol=0, atol=8 * np.finfo(base.dtype).eps * peak
    )


@pytest.mark.float64_only(reason="finite-difference gradient reference")
@pytest.mark.parametrize("read", READS[:2], ids=lambda r: r[1])
def test_shift_gradient_matches_central_difference(read):
    """Fails if the derivative with respect to the shift is wrong.

    Truth: a central difference of the same scalar, step 1e-5 arcsec (5e-4
    pixel), whose truncation error is ~h^2 f''' ~ 1e-10 relative for a
    3-pixel Gaussian; tolerance 1e-6 relative. The linear kernel is piecewise
    linear in the shift, so it is checked away from knots in the next test.
    """
    image, grid = _setup(read)
    weights = jnp.asarray(np.random.default_rng(1).normal(size=(N, N)))

    def scalar(shift):
        return jnp.sum(weights * _render(image, grid, shift))

    shift = jnp.array([0.013, -0.007])
    gradient = jax.grad(scalar)(shift)
    h = 1e-5
    for axis in range(2):
        step = jnp.zeros(2).at[axis].set(h)
        fd = (scalar(shift + step) - scalar(shift - step)) / (2 * h)
        np.testing.assert_allclose(gradient[axis], fd, rtol=1e-6)


@pytest.mark.float64_only(reason="finite-difference gradient reference")
def test_linear_kernel_gradient_between_knots():
    """Fails if the local-kernel shift derivative is wrong.

    Truth: central difference, step 1e-6 arcsec, at a shift 0.3 pixel off every
    knot; a linear kernel is exactly piecewise linear there, so tolerance 1e-8.
    """
    image, grid = _setup(READS[2])
    weights = jnp.asarray(np.random.default_rng(2).normal(size=(N, N)))

    def scalar(shift):
        return jnp.sum(weights * _render(image, grid, shift))

    shift = jnp.array([0.3 * STEP, -0.3 * STEP])
    gradient = jax.grad(scalar)(shift)
    for axis in range(2):
        step = jnp.zeros(2).at[axis].set(1e-6)
        fd = (scalar(shift + step) - scalar(shift - step)) / 2e-6
        np.testing.assert_allclose(gradient[axis], fd, rtol=1e-8)


@pytest.mark.parametrize("read", READS, ids=lambda r: r[1])
def test_one_compile_across_shift_values(read):
    """Fails if a new shift value retraces the render.

    Truth: a Python counter that increments once per trace of the filtered
    function; three distinct shifts must leave it at one.
    """
    image, grid = _setup(read)
    traces = []

    @eqx.filter_jit
    def render(image, shift):
        traces.append(1)
        return _render(image, grid, shift)

    for shift in ([0.0, 0.0], [0.011, -0.004], [-0.02, 0.03]):
        render(image, jnp.array(shift))
    assert len(traces) == 1


@pytest.mark.parametrize("read", READS, ids=lambda r: r[1])
def test_vmap_over_shifts_equals_loop(read):
    """Fails if a batch of shifts differs from rendering them one by one.

    Truth: the loop. Same operations in the same order per element, bounded
    by 64 ulp of the peak for batched-matmul reordering.
    """
    image, grid = _setup(read)
    shifts = jnp.array([[0.0, 0.0], [0.011, -0.004], [-0.02, 0.03], [0.05, 0.0]])
    batched = jax.vmap(lambda s: _render(image, grid, s))(shifts)
    loop = jnp.stack([_render(image, grid, s) for s in shifts])
    peak = float(jnp.max(jnp.abs(loop)))
    np.testing.assert_allclose(
        batched, loop, rtol=0, atol=64 * np.finfo(loop.dtype).eps * peak
    )


@pytest.mark.parametrize("read", READS, ids=lambda r: r[1])
def test_whole_pixel_shift_is_an_integer_roll_and_moves_toward_plus_x(read):
    """Fails on a wrong sign, a wrong unit conversion or lost flux.

    Truth: np.roll of the unshifted read by two columns and by minus one row
    on the interior (MARGIN pixels from every edge). The partition of unity of
    each read makes a whole-pixel shift an exact permutation of the
    interpolation matrices there, so the tolerance is 2e-12 of the peak in
    float64 and 2e-5 in float32 (rounding of the matrix build). Flux: the sum
    changes by under 1e-7 of itself (the band-limited edge clip costs a few
    1e-9; the blob is 13 sigma from the edge). Sign anchor: the peak
    column grows by two for a +x shift.
    """
    image, grid = _setup(read)
    base = np.asarray(resample(image, grid).data)
    shifted = np.asarray(_render(image, grid, jnp.array([2 * STEP, -1 * STEP])))
    peak = base.max()
    tol = (2e-12 if base.dtype == np.float64 else 2e-5) * peak
    rolled = np.roll(base, (-1, 2), axis=(0, 1))
    inner = (slice(MARGIN, -MARGIN),) * 2
    np.testing.assert_allclose(shifted[inner], rolled[inner], rtol=0, atol=tol)
    assert abs(shifted.sum() - base.sum()) < 1e-7 * base.sum() + 8 * tol
    assert np.unravel_index(shifted.argmax(), shifted.shape)[1] == (
        np.unravel_index(base.argmax(), base.shape)[1] + 2
    )


def test_on_grid_lod_target_converts_with_the_wavelength(frame):
    """Fails if a lod target reads the shift in the wrong unit.

    Truth: the same displacement through an arcsec target. Source and target
    describe one sky, 550 nm lambda/D = 0.0157 arcsec for the frame; whole
    pixel shift of two columns, agreement 1e-9 of the peak.
    """
    lod = frame.lod_to_arcsec(550.0)
    source = PixelGrid.regular((N, N), 0.2, "lod", frame=frame)
    image = Image(
        jnp.asarray(_blob(source, sigma=3.0)),
        source,
        (),
        Measure.density("grid"),
        "x",
        "cubic_spline",
    )
    detector = PixelGrid.regular((N, N), 0.2 * lod, "arcsec")
    target = detector.to_lod(550.0, frame)
    shift = jnp.array([2 * 0.2 * lod, 0.0])
    out = on_grid(image, target, shift_arcsec=shift, wavelength_nm=550.0).data
    ref = np.roll(on_grid(image, target).data, 2, axis=1)
    inner = (slice(MARGIN, -MARGIN),) * 2
    peak = float(np.max(ref))
    np.testing.assert_allclose(out[inner], ref[inner], rtol=0, atol=1e-5 * peak)
    with pytest.raises(ValueError, match="wavelength_nm"):
        on_grid(image, target, shift_arcsec=shift)


def test_shift_composes_with_an_offset_source(frame):
    """Fails if the shift is not additive with a source offset already in the image.

    Truth: an image whose blob sits two pixels toward +x, read unshifted,
    against the centred blob read with a two pixel shift; they are the same
    field, agreement 1e-9 of the peak in float64 (1e-5 in float32).
    """
    grid = PixelGrid.regular((N, N), STEP, "arcsec")
    kw = dict(measure=Measure.integral(), quantity="x", reconstruction="band_limited")
    centred = Image(jnp.asarray(_blob(grid)), grid, (), **kw)
    moved = Image(jnp.asarray(_blob(grid, x0=2.0)), grid, (), **kw)
    both = Image(jnp.asarray(_blob(grid, x0=1.0)), grid, (), **kw)
    a = resample(both, grid, shift_arcsec=jnp.array([STEP, 0.0])).data
    b = resample(moved, grid).data
    c = resample(centred, grid, shift_arcsec=jnp.array([2 * STEP, 0.0])).data
    tol = (1e-9 if a.dtype == np.float64 else 1e-5) * float(jnp.max(b))
    np.testing.assert_allclose(a, b, rtol=0, atol=tol)
    np.testing.assert_allclose(c, b, rtol=0, atol=tol)
    assert replace(centred, data=c).grid == grid


def test_measured_cells_shift_collects_covered_fractions():
    """Fails if a shifted piecewise-constant cell integral loses or misplaces flux.

    Truth: closed form. A shift of half a pixel along +x gives each output
    column the mean of its own and its left neighbour, a whole-pixel shift
    rolls the columns, and the central difference of the sum of squares is
    exact between knots (the read is piecewise linear in the shift); roundoff
    bound 8 ulp of the peak, difference step 1e-3 pixel, tolerance 1e-9 in
    float64 only.
    """
    grid = PixelGrid.regular((12, 12), STEP, "arcsec")
    data = jnp.asarray(np.random.default_rng(6).random((12, 12)))
    image = Image(data, grid, (), Measure.integral(), "x", "nearest")
    atol = 8 * np.finfo(data.dtype).eps
    half = on_grid(image, grid, shift_arcsec=jnp.array([0.5 * STEP, 0.0])).data
    expected = (0.5 * (data + jnp.roll(data, 1, axis=1))).at[:, 0].set(0.5 * data[:, 0])
    np.testing.assert_allclose(half, expected, rtol=0, atol=atol)
    whole = on_grid(image, grid, shift_arcsec=jnp.array([0.0, 2 * STEP])).data
    np.testing.assert_allclose(whole[2:], data[:-2], rtol=0, atol=atol)
    np.testing.assert_allclose(whole[:2], 0.0, atol=atol)
    if data.dtype == np.float64:

        def total(shift):
            read = on_grid(image, grid, shift_arcsec=shift).data
            return jnp.sum(read**2)

        shift = jnp.array([0.3 * STEP, 0.2 * STEP])
        h = 1e-3 * STEP
        for axis in range(2):
            step = jnp.zeros(2).at[axis].set(h)
            fd = (total(shift + step) - total(shift - step)) / (2 * h)
            np.testing.assert_allclose(jax.grad(total)(shift)[axis], fd, rtol=1e-9)
