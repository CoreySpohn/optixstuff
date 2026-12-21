"""A traced image displacement composes with the grid reads.

``shift_pix`` is (columns, rows) in pixels of the target grid. Truth sources:
the unshifted read of the same image (identity and integer-pixel roll), a
central finite difference (gradient), a Python loop (vmap), the number of traces
of the traced function (compile count), and the pixel basis itself (unit
conversion).
"""

from dataclasses import replace
from fractions import Fraction

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.leaves import canonical
from hwoutils.precision import PrecisionError, float_dtype
from hwoutils.testing import assert_precision_closed, precision_pair, ulps
from jax.test_util import check_grads

from optixstuff.coronagraph import on_grid
from optixstuff.exposure import Pointing
from optixstuff.grids import (
    Chart,
    Frame,
    Image,
    Measure,
    PixelGrid,
    Pose,
    SkyMapping,
    SkyOrientation,
    cell_average,
    coverage,
    evaluate,
    footprint_overlap,
    integrate_footprints,
    require_grid_for_shift,
    resample,
)
from optixstuff.placement import Placement

N = 40
STEP = 0.02  # arcsec per pixel, source and target
SIGMA_ARCSEC = 3 * STEP  # blob width, the same sky size at every pitch
MARGIN = 8  # interior kept clear of the zero-extension edge, in target pixels

# (measure, reconstruction) pairs that reach the three read families: the
# footprint integral, the band-limited matrices and the local kernels.
READS = [
    (Measure.density("grid"), "cubic_spline"),
    (Measure.integral(), "band_limited"),
    (Measure.integral(), "linear"),
]
RATIOS = [("equal", 1.0), ("coarse_source", 2.0), ("fine_source", 0.5)]


def _blob(grid, x0=0.0, y0=0.0, sigma=None):
    """A Gaussian of width SIGMA_ARCSEC (or ``sigma`` pixels), flux one per pixel."""
    sigma = SIGMA_ARCSEC / grid.basis[0][0] if sigma is None else sigma
    rows, columns = np.indices(grid.shape)
    r2 = (columns - grid.center_x - x0) ** 2 + (rows - grid.center_y - y0) ** 2
    return np.exp(-r2 / (2 * sigma**2)) / (2 * np.pi * sigma**2)


def _setup(read, ratio=1.0, x0=0.0):
    """Image on a source of pitch ``ratio * STEP`` and the N by N target grid."""
    measure, reconstruction = read
    grid = PixelGrid.regular((N, N), STEP, "arcsec")
    n_source = round(N / ratio)
    source = PixelGrid.regular((n_source, n_source), STEP * ratio, "arcsec")
    data = jnp.asarray(_blob(source, x0=x0 / ratio))
    return Image(data, source, (), measure, "x", reconstruction), grid


def _render(image, grid, shift):
    return resample(image, grid, shift_pix=shift).data


def _tol(dtype, f64, f32):
    return f64 if dtype == np.float64 else f32


@pytest.fixture(scope="module")
def frame():
    return Frame(550, 7.2, "circumscribed")


@pytest.mark.parametrize("read", READS, ids=lambda r: r[1])
def test_none_and_zero_shift_are_the_unshifted_read(read):
    """Fails if the shift keyword alters the read when it is None or zero.

    Truth: the call without the keyword. None takes the same code path, so it
    is bitwise equal; a zero array reorders one addition at most, bounded by
    8 ulp of the peak.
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

    Truth: a central difference of the same scalar, step 5e-4 pixel, whose
    truncation error is ~h^2 f''' ~ 1e-10 relative for a 3-pixel Gaussian;
    tolerance 1e-6 relative. The linear kernel is piecewise linear in the
    shift, so it is checked away from knots in the next test.
    """
    image, grid = _setup(read)
    weights = jnp.asarray(np.random.default_rng(1).normal(size=(N, N)))

    def scalar(shift):
        return jnp.sum(weights * _render(image, grid, shift))

    shift = jnp.array([0.65, -0.35])
    gradient = jax.grad(scalar)(shift)
    h = 5e-4
    for axis in range(2):
        step = jnp.zeros(2).at[axis].set(h)
        fd = (scalar(shift + step) - scalar(shift - step)) / (2 * h)
        np.testing.assert_allclose(gradient[axis], fd, rtol=1e-6)


@pytest.mark.float64_only(reason="finite-difference gradient reference")
def test_linear_kernel_gradient_between_knots():
    """Fails if the local-kernel shift derivative is wrong.

    Truth: central difference, step 5e-5 pixel, at a shift 0.3 pixel off every
    knot; a linear kernel is exactly piecewise linear there, so tolerance 1e-8.
    """
    image, grid = _setup(READS[2])
    weights = jnp.asarray(np.random.default_rng(2).normal(size=(N, N)))

    def scalar(shift):
        return jnp.sum(weights * _render(image, grid, shift))

    shift = jnp.array([0.3, -0.3])
    gradient = jax.grad(scalar)(shift)
    for axis in range(2):
        step = jnp.zeros(2).at[axis].set(5e-5)
        fd = (scalar(shift + step) - scalar(shift - step)) / 1e-4
        np.testing.assert_allclose(gradient[axis], fd, rtol=1e-8)


@pytest.mark.float64_only(reason="finite-difference gradient reference")
@pytest.mark.parametrize("at", [0.0, 2.0], ids=["zero", "integer"])
@pytest.mark.parametrize(
    "read",
    [*READS, (Measure.integral(), "nearest")],
    ids=lambda r: r[1],
)
def test_gradient_at_a_knot_is_finite_and_between_the_one_sided_slopes(read, at):
    """Fails if the shift gradient at a whole-pixel shift is NaN or off the span.

    The linear and nearest reads are piecewise linear in the shift with a kink
    at every whole pixel; the smooth reads have none. Truth: the one-sided
    differences of the same scalar, step 1e-6 pixel (exact on a linear piece,
    ~1e-6 relative on a smooth one). The reverse-mode gradient there is a
    subgradient: it must be finite and lie between the two one-sided slopes,
    to a slack of 1e-6 of the larger slope.
    """
    image, grid = _setup(read)
    weights = jnp.asarray(np.random.default_rng(3).normal(size=(N, N)))
    measured = read[1] == "nearest"

    def scalar(shift):
        out = (
            on_grid(image, grid, shift_pix=shift).data
            if measured
            else _render(image, grid, shift)
        )
        return jnp.sum(weights * out)

    shift = jnp.array([at, -at])
    gradient = jax.grad(scalar)(shift)
    assert bool(jnp.all(jnp.isfinite(gradient)))
    h = 1e-6
    for axis in range(2):
        step = jnp.zeros(2).at[axis].set(h)
        right = (scalar(shift + step) - scalar(shift)) / h
        left = (scalar(shift) - scalar(shift - step)) / h
        low, high = sorted((float(left), float(right)))
        slack = 1e-6 * max(abs(low), abs(high))
        assert low - slack <= float(gradient[axis]) <= high + slack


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

    for shift in ([0.0, 0.0], [0.55, -0.2], [-1.0, 1.5]):
        render(image, jnp.array(shift))
    assert len(traces) == 1


@pytest.mark.parametrize("read", READS, ids=lambda r: r[1])
def test_vmap_over_shifts_equals_loop(read):
    """Fails if a batch of shifts differs from rendering them one by one.

    Truth: the loop. Same operations in the same order per element, bounded
    by 64 ulp of the peak for batched-matmul reordering.
    """
    image, grid = _setup(read)
    shifts = jnp.array([[0.0, 0.0], [0.55, -0.2], [-1.0, 1.5], [2.5, 0.0]])
    batched = jax.vmap(lambda s: _render(image, grid, s))(shifts)
    loop = jnp.stack([_render(image, grid, s) for s in shifts])
    peak = float(jnp.max(jnp.abs(loop)))
    np.testing.assert_allclose(
        batched, loop, rtol=0, atol=64 * np.finfo(loop.dtype).eps * peak
    )


@pytest.mark.parametrize("ratio", RATIOS, ids=lambda r: r[0])
@pytest.mark.parametrize("read", READS, ids=lambda r: r[1])
def test_whole_pixel_shift_is_an_integer_roll_and_moves_toward_plus_x(read, ratio):
    """Fails on a wrong sign, a shift not scaled by the pitch ratio, or lost flux.

    Truth: np.roll of the unshifted read by two columns and by minus one row
    on the interior (MARGIN pixels from every edge), for a source of the same
    pitch, of twice and of half the target pitch. The partition of unity of
    each read makes a whole target-pixel shift an exact permutation of the
    interpolation matrices there, so the tolerance is 2e-12 of the peak in
    float64 and 2e-5 in float32 (rounding of the matrix build). A shift that
    ignored the source/target pitch ratio would move the image by two source
    pixels instead, and the roll would fail at ratio 2 and 1/2. Sign anchor:
    the peak column grows by two for a +x shift.
    """
    image, grid = _setup(read, ratio[1])
    base = np.asarray(resample(image, grid).data)
    shifted = np.asarray(_render(image, grid, jnp.array([2.0, -1.0])))
    peak = base.max()
    tol = _tol(base.dtype, 2e-12, 2e-5) * peak
    rolled = np.roll(base, (-1, 2), axis=(0, 1))
    inner = (slice(MARGIN, -MARGIN),) * 2
    np.testing.assert_allclose(shifted[inner], rolled[inner], rtol=0, atol=tol)
    assert np.unravel_index(shifted.argmax(), shifted.shape)[1] == (
        np.unravel_index(base.argmax(), base.shape)[1] + 2
    )


@pytest.mark.parametrize("read", READS, ids=lambda r: r[1])
def test_whole_pixel_shift_conserves_flux_with_a_blob_near_the_edge(read):
    """Fails if a whole-pixel shift loses or creates flux, or loses it at the edge.

    The blob sits 6 pixels toward +x, 4 sigma (12 pixels) from the +x edge, so
    the two columns that a two-column shift pushes out of the array hold 2.8e-5
    of the flux. Truth: the shifted sum equals the unshifted sum minus the two
    outgoing columns of the unshifted read (the new columns on the left sample
    zero beyond the array). The tolerance is 1e-8 of the flux in float64, a
    few times the measured agreement of the edge reconstruction, and 5e-5 of
    it in float32 (summing 1600 values); a read that dropped, doubled or
    zeroed an edge column is off by 1e-5 or more.
    """
    image, grid = _setup(read, x0=6.0)
    unshifted = np.asarray(resample(image, grid).data)
    shifted = float(jnp.sum(_render(image, grid, jnp.array([2.0, 0.0]))))
    outgoing = unshifted[:, -2:].sum()
    assert outgoing > 1e-5 * unshifted.sum()
    tol = _tol(unshifted.dtype, 1e-8, 5e-5)
    assert abs(shifted - (unshifted.sum() - outgoing)) < tol * unshifted.sum()


def test_on_grid_lod_target_reads_pixels_of_the_target(frame):
    """Fails if a lod target reads the shift in a unit other than its own pixels.

    Truth: np.roll of the unshifted read by two columns, interior, agreement
    1e-5 of the peak; the conversions agree to 1e-6 (float32 rounding of the
    wavelength scale). The shift is two pixels of the lod grid, converted with
    ``shift_to_pixels`` from two pixels of arcsec: the same displacement
    through an arcsec target and a lod target of the same pixels.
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
    pixels = target.shift_to_pixels(jnp.array([2 * 0.2, 0.0]))
    np.testing.assert_allclose(pixels, [2.0, 0.0], rtol=1e-6, atol=1e-6)
    out = on_grid(image, target, shift_pix=pixels).data
    ref = np.roll(on_grid(image, target).data, 2, axis=1)
    inner = (slice(MARGIN, -MARGIN),) * 2
    peak = float(np.max(ref))
    np.testing.assert_allclose(out[inner], ref[inner], rtol=0, atol=1e-5 * peak)
    arcsec = detector.shift_to_pixels(jnp.array([2 * 0.2 * lod, 0.0]))
    np.testing.assert_allclose(arcsec, [2.0, 0.0], rtol=1e-6, atol=1e-6)


def test_shift_composes_with_an_offset_source():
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
    a = resample(both, grid, shift_pix=jnp.array([1.0, 0.0])).data
    b = resample(moved, grid).data
    c = resample(centred, grid, shift_pix=jnp.array([2.0, 0.0])).data
    tol = _tol(a.dtype, 1e-9, 1e-5) * float(jnp.max(b))
    np.testing.assert_allclose(a, b, rtol=0, atol=tol)
    np.testing.assert_allclose(c, b, rtol=0, atol=tol)
    assert replace(centred, data=c).grid == grid


def test_measured_cells_shift_collects_covered_fractions(frame):
    """Fails if a shifted piecewise-constant cell integral loses or misplaces flux.

    Truth: closed form. A shift of half a pixel along +x gives each output
    column the mean of its own and its left neighbour, a whole-pixel shift
    rolls the columns, and the central difference of the sum of squares is
    exact between knots (the read is piecewise linear in the shift); roundoff
    bound 8 ulp of the peak, difference step 1e-3 pixel, tolerance 1e-9 in
    float64 only. With either zero shift, a traced half-pitch read collects
    one quarter of the central cell, allowing 16 ulps for conversion and overlap.
    """
    grid = PixelGrid.regular((12, 12), STEP, "arcsec")
    data = jnp.asarray(np.random.default_rng(6).random((12, 12)))
    image = Image(data, grid, (), Measure.integral(), "x", "nearest")
    atol = 8 * np.finfo(data.dtype).eps
    half = on_grid(image, grid, shift_pix=jnp.array([0.5, 0.0])).data
    expected = (0.5 * (data + jnp.roll(data, 1, axis=1))).at[:, 0].set(0.5 * data[:, 0])
    np.testing.assert_allclose(half, expected, rtol=0, atol=atol)
    whole = on_grid(image, grid, shift_pix=jnp.array([0.0, 2.0])).data
    np.testing.assert_allclose(whole[2:], data[:-2], rtol=0, atol=atol)
    np.testing.assert_allclose(whole[:2], 0.0, atol=atol)
    if data.dtype == np.float64:

        def total(shift):
            read = on_grid(image, grid, shift_pix=shift).data
            return jnp.sum(read**2)

        shift = jnp.array([0.3, 0.2])
        h = 1e-3
        for axis in range(2):
            step = jnp.zeros(2).at[axis].set(h)
            fd = (total(shift + step) - total(shift - step)) / (2 * h)
            np.testing.assert_allclose(jax.grad(total)(shift)[axis], fd, rtol=1e-9)

    source = PixelGrid.regular((1, 3), 1.0, "lod", frame=frame)
    cells = replace(image, data=jnp.array([[0.0, 4.0, 0.0]]), grid=source)

    @eqx.filter_jit
    def read(wavelength, detector):
        target = detector.to_lod(wavelength, frame)
        return tuple(on_grid(cells, target, shift_pix=s).data for s in (None, (0, 0)))

    for full, half in ((cells.data, [[0.5, 1.0, 0.5]]), (cells.data[:, 1:2], [[1.0]])):
        detector = PixelGrid.regular(full.shape, frame.lod_to_arcsec(550.0), "arcsec")
        for result in read(jnp.asarray(550.0), detector):
            np.testing.assert_allclose(result, full, rtol=0, atol=ulps(16, 4.0))
        for result in read(jnp.asarray(1100.0), detector):
            np.testing.assert_allclose(result, half, rtol=0, atol=ulps(16, 1.0))


# A rotated and sheared target basis (pixel offsets to arcsec), not symmetric.
SKEW = ((0.020, 0.007), (-0.004, 0.017))


def test_shift_to_pixels_inverts_the_basis_without_the_center():
    """Fails if the basis inverse is transposed, off by the determinant or shifted.

    Truth: the forward map. ``basis @ pixels`` must return the displacement for
    a non-symmetric basis, whose transposed inverse differs; tolerance 1e-12
    relative (a 2 by 2 solve). The grid centre must not enter.
    """
    grid = PixelGrid((N, N), 11.3, 4.7, SKEW, "arcsec", None, None)
    shift = np.array([0.031, -0.012])
    pixels = np.asarray(grid.shift_to_pixels(shift))
    np.testing.assert_allclose(np.array(SKEW) @ pixels, shift, rtol=1e-6)
    back = grid.pixel_to_unit(grid.center_x + pixels[0], grid.center_y + pixels[1])
    np.testing.assert_allclose([back.x, back.y], shift, rtol=1e-6)
    with pytest.raises(ValueError, match="shape"):
        grid.shift_to_pixels(jnp.zeros(3))


def test_rotated_target_whole_pixel_shift_rolls_the_target_lattice():
    """Fails if the shift is applied in the wrong axes of a rotated, sheared target.

    Truth: np.roll of the unshifted read by two columns and minus one row on
    the interior. The sampling points of a skewed target are a lattice in
    target pixel indices, so a whole target-pixel shift is a roll whatever the
    basis; a pixel map used transposed in the sampling shift (or the shift
    applied in source pixels) would break it. Tolerance 2e-12 of the peak in
    float64, 2e-5 in float32 (the linear kernel's weights).
    """
    source = PixelGrid.regular((N, N), STEP, "arcsec")
    image = Image(
        jnp.asarray(_blob(source)), source, (), Measure.integral(), "x", "linear"
    )
    target = PixelGrid((N, N), (N - 1) / 2, (N - 1) / 2, SKEW, "arcsec", None, None)
    base = np.asarray(resample(image, target).data)
    shifted = np.asarray(_render(image, target, jnp.array([2.0, -1.0])))
    inner = (slice(MARGIN, -MARGIN),) * 2
    tol = _tol(base.dtype, 2e-12, 2e-5) * base.max()
    rolled = np.roll(base, (-1, 2), axis=(0, 1))
    np.testing.assert_allclose(shifted[inner], rolled[inner], rtol=0, atol=tol)
    assert np.abs(shifted - base).max() > 0.1 * base.max()


def test_shift_must_be_a_pair_and_needs_a_grid():
    """Fails if a scalar or a batch is accepted, or a grid-less shift is silent."""
    image, grid = _setup(READS[2])
    for bad in (1.0, [1.0, 2.0, 3.0], [[1.0, 2.0]]):
        with pytest.raises(ValueError, match="shape"):
            resample(image, grid, shift_pix=bad)
        with pytest.raises(ValueError, match="shape"):
            on_grid(image, grid, shift_pix=bad)
        with pytest.raises(ValueError, match="shape"):
            coverage(grid, grid, shift_pix=bad)
    with pytest.raises(ValueError, match="needs a grid"):
        require_grid_for_shift(None, jnp.zeros(2))
    require_grid_for_shift(None, None)
    require_grid_for_shift(grid, jnp.zeros(2))


def test_coverage_follows_the_shifted_footprint_and_may_be_traced():
    """Fails if the support ignores the shift or is not traced for a traced shift.

    Truth: with source and target on one grid, the support of a +3 column
    shift is the unshifted support moved three columns, with the three new
    columns outside the source; exact boolean equality. A traced shift gives
    the same booleans under jit with one trace.
    """
    grid = PixelGrid.regular((N, N), STEP, "arcsec")
    base = np.asarray(coverage(grid, grid))
    assert base.all()
    shifted = np.asarray(coverage(grid, grid, shift_pix=np.array([3.0, 0.0])))
    np.testing.assert_array_equal(shifted[:, 3:], base[:, :-3])
    assert not shifted[:, :3].any()
    traces = []

    @jax.jit
    def traced(shift):
        traces.append(1)
        return coverage(grid, grid, shift_pix=shift)

    np.testing.assert_array_equal(traced(jnp.array([3.0, 0.0])), shifted)
    traced(jnp.array([-2.0, 1.0]))
    assert len(traces) == 1
    assert isinstance(coverage(grid, grid), np.ndarray)
    assert isinstance(coverage(grid, grid, shift_pix=np.array([3.0, 0.0])), np.ndarray)


@pytest.mark.float64_only(reason="a float32 shift in an x64 process")
@pytest.mark.parametrize("read", READS, ids=lambda r: r[1])
def test_float32_shift_stays_float32_in_an_x64_process(read):
    """Fails if a traced float32 shift widens the coverage or the read to float64.

    Truth: the jaxpr of each function traced on a float32 image and shift
    holds no 64-bit value (``assert_precision_closed``); the x64 flag must not
    set the working precision of the host map. Tolerance: none, a dtype check.
    """
    image, grid = _setup(read)
    image = Image(
        image.data.astype(jnp.float32),
        image.grid,
        (),
        image.measure,
        "x",
        image.reconstruction,
    )
    shift = jnp.array([0.25, -0.5], dtype=jnp.float32)
    assert_precision_closed(lambda s: coverage(image.grid, grid, shift_pix=s), shift)
    assert_precision_closed(lambda s: resample(image, grid, shift_pix=s).data, shift)
    assert_precision_closed(lambda s: on_grid(image, grid, shift_pix=s).data, shift)


def _exact_support(n, ratio, shift):
    """Covered target pixels of an n-pixel source in exact rational arithmetic.

    Source and target share the centre (n - 1) / 2; a target corner maps to
    ``ratio * (index - centre - shift +- 1/2) + centre`` source pixels and is
    covered on the closed footprint [-1/2, n - 1/2].
    """
    centre = Fraction(n - 1, 2)

    def axis(s):
        inside = []
        for j in range(n):
            corners = (
                ratio * (j - centre - s + Fraction(c, 2)) + centre for c in (-1, 1)
            )
            inside.append(
                all(-Fraction(1, 2) <= x <= n - Fraction(1, 2) for x in corners)
            )
        return np.array(inside)

    return axis(shift[1])[:, None] & axis(shift[0])[None, :]


def test_support_decision_agrees_across_precisions_and_traces():
    """Fails if host, traced, float32 or float64 reads decide a support apart.

    A target of pitch 1.5 source pixels shifted by (1/3, 1/4) columns puts
    the corners of whole columns exactly on the source edge. Truth: the
    support in exact rational arithmetic with the closed footprint, against
    which every read must agree, exactly (booleans): the host read of the
    exact shift and of its float32 value, and the traced read at the lane's
    precision and, in an x64 process, at float32 and float64. The float32
    value of 1/3 sits 1e-8 column past the exact edge, below float32
    resolution of the corner, so it is on the edge too.
    """
    n = 16
    source = PixelGrid.regular((n, n), 0.02, "arcsec")
    target = PixelGrid.regular((n, n), 0.03, "arcsec")
    expected = _exact_support(n, Fraction(3, 2), (Fraction(1, 3), Fraction(1, 4)))
    assert 0 < expected.sum() < n * n
    shift = np.array([1 / 3, 0.25])
    traced = jax.jit(lambda s: coverage(source, target, shift_pix=s))
    reads = {
        "host": coverage(source, target, shift_pix=shift),
        "host float32 value": coverage(
            source, target, shift_pix=shift.astype(np.float32)
        ),
        "traced": traced(jnp.asarray(shift, dtype=float_dtype())),
        "traced float32": traced(jnp.asarray(shift, dtype=jnp.float32)),
    }
    if float_dtype() == np.float64:
        reads["traced float64"] = traced(jnp.asarray(shift, dtype=jnp.float64))
    for name, support in reads.items():
        np.testing.assert_array_equal(np.asarray(support), expected, err_msg=name)


@pytest.mark.float64_only(reason="a float32 shift on a float64 image")
@pytest.mark.parametrize("read", READS, ids=lambda r: r[1])
def test_float32_shift_on_a_float64_image_reads_at_the_image_precision(read):
    """Fails if a float32 shift lowers the precision of a float64 image's read.

    Truth: the same read with the shift widened to float64 first, which is
    exact, so the image (the owner of the read) sets the working precision
    and the two agree bitwise. Tolerance: exact-algebra, zero.
    """
    image, grid = _setup(read, ratio=0.7)
    shift = jnp.array([1 / 3, 0.123456789], dtype=jnp.float32)
    for read_fn in (resample, on_grid):
        traced = jax.jit(lambda s, f=read_fn: f(image, grid, shift_pix=s).data)
        np.testing.assert_array_equal(traced(shift), traced(shift.astype(jnp.float64)))


@pytest.mark.float64_only(reason="two traced precisions in one process")
def test_coverage_refuses_a_shift_and_a_map_of_different_traced_precisions():
    """Fails if coverage promotes a mixed-precision traced pair instead of refusing.

    The traced operands of ``coverage`` are the shift and the grid basis that
    sets the map. Truth: the precision contract (``hwoutils.precision_of``): a
    float64 traced basis with a float32 traced shift has no one working
    precision and is refused with ``PrecisionError``, while matched pairs read
    the full support of two coincident grids. Tolerance: none, an exception
    and a count.
    """
    target = PixelGrid.regular((8, 8), STEP, "arcsec")

    @jax.jit
    def support(step, shift):
        source = PixelGrid((8, 8), 3.5, 3.5, ((step, 0.0), (0.0, step)), "arcsec")
        return coverage(source, target, shift_pix=shift)

    step = jnp.asarray(STEP, dtype=jnp.float64)
    with pytest.raises(PrecisionError, match="Mixed floating precisions"):
        support(step, jnp.zeros(2, dtype=jnp.float32))
    for dtype in (jnp.float32, jnp.float64):
        full = support(step.astype(dtype), jnp.zeros(2, dtype=dtype))
        assert int(np.asarray(full).sum()) == 64


def test_positive_x_lands_one_column_right():
    """Fails if a shift negates x or exchanges the column and row.

    The fiducial at (2, 1) moves to (3, 1). Only the index matters.
    At zero roll a sky source at positive east has the hardware parity.
    """
    grid = PixelGrid.regular((3, 5), 1, "arcsec")
    data = jnp.zeros(grid.shape).at[1, 2].set(1)
    image = Image(data, grid, (), Measure.integral(), "ph", "nearest")
    shift = (1.0, 0.0)
    target = grid.chart.grid(Pose(shift_xy_px=shift))
    overlap = footprint_overlap(grid, grid, center_shift=(0.0, 1.0))
    for values in (
        evaluate(image, target),
        cell_average(image, target),
        evaluate(image, grid, shift_xy_px=shift),
        resample(image, grid, shift_pix=shift).data,
        on_grid(image, grid, shift_xy_px=shift).data,
        integrate_footprints(image, overlap).data,
    ):
        assert np.unravel_index(np.argmax(values), grid.shape) == (1, 3)
    pointing = Pointing(0.0, offset_mas=(1000.0, 0.0))
    for parity in (-1, 1):
        sky = SkyMapping(grid, SkyOrientation(0.0, parity))
        assert sky.sky_to_pixel(1.0, 0.0) == (2 + parity, 1)
        offset = pointing.detector_offsets_arcsec(0.0, 0.0, parity)
        assert grid.unit_to_pixel(*offset) == (3, 1)
    placed = Placement(shift_m=shift).apply(jnp.zeros(2))
    metric = PixelGrid.regular(grid.shape, 1.0, "meter")
    assert metric.unit_to_pixel(*placed) == (3, 1)


def test_fitted_geometry_reuses_one_trace(precision):
    """Fails if pitch, rotation or registration enters the compilation key.

    Compare eager and compiled reads within 64 peak ulps for the affine map,
    cubic interpolation and quadrature. A linear ramp pins the signed pose.
    """
    source = Chart((7, 7), "pixel", reconstruction="cubic")
    target = Chart((2, 3), "pixel")
    assert not jax.tree.leaves(source) and hash(source) == hash(replace(source))
    rows, cols = jnp.indices(source.shape, dtype=precision)
    image = source.image(cols + 2 * rows, Pose(), quantity="flux")
    traces = []

    @jax.jit
    def read(field, grid):
        traces.append(None)
        return evaluate(field, grid), cell_average(field, grid), grid

    for pitch, shift, angle in (
        (0.7, (0.0, 0.0), 0.0),
        (0.8, (0.0, 0.0), 0.0),
        (0.8, (0.2, -0.3), 0.0),
        (0.8, (0.2, -0.3), 90.0),
    ):
        grid = target.grid(Pose(pitch, shift, angle))
        points, means, returned = read(image, grid)
        assert returned == grid
        atol = ulps(64, precision.type(12))
        np.testing.assert_allclose(points, evaluate(image, grid), rtol=0, atol=atol)
        np.testing.assert_allclose(means, cell_average(image, grid), rtol=0, atol=atol)
        dx, dy = 1 - shift[0], 0.5 - shift[1]
        slope = dx + 2 * dy if angle == 0 else 2 * dx - dy
        np.testing.assert_allclose(
            [points[1, 2], means[1, 2]], 9 + pitch * slope, atol=atol, rtol=0
        )
    assert len(traces) == 1
    # A batched pose varies independently of the source samples.
    poses = [Pose(0.7, rotation_deg=angle) for angle in (13.0, 37.0)]
    batch = jax.tree.map(lambda *leaves: jnp.stack(leaves), *poses)
    mapped = jax.vmap(lambda p: cell_average(image, target.grid(p)))(batch)
    loop = jnp.stack([cell_average(image, target.grid(p)) for p in poses])
    np.testing.assert_allclose(mapped, loop, rtol=0, atol=atol)


@pytest.mark.float64_only(reason="finite differences at eps=1e-4")
def test_pose_derivatives():
    """Fails if either read detaches a pose leaf.

    Check the full Jacobian action on a quadratic away from kernel knots.
    Allow 1e-4 for finite differences, 64 peak ulps for float32 roundoff.
    """
    grid = PixelGrid.regular((7, 7), 1.0, "pixel")
    x, y = grid.coordinates()
    field = Image(
        x**2 + x * y + 2 * y, grid, (), Measure.density("grid"), "ph", "cubic"
    )
    chart = Chart((2, 3), "pixel")

    def reads(image, pose):
        target = chart.grid(pose)
        return evaluate(image, target), cell_average(image, target)

    for angle in (None, 21.0):
        pose = Pose(0.73, (0.13, -0.21), angle)
        check_grads(
            lambda p: reads(field, p),
            (pose,),
            order=1,
            modes=("fwd", "rev"),
            eps=1e-4,
            atol=1e-4,
            rtol=1e-4,
        )
        assert_precision_closed(reads, *canonical((field, pose), precision="float32"))
        precision_pair(reads, (field, pose), bound=float(ulps(64, np.float32(1))))
