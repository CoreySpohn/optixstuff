"""Frames, the time that they take, and where a telescope points."""

from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.conversions import arcsec_to_mas
from hwoutils.testing import ulps

import optixstuff as ox
from optixstuff.grids import PixelGrid

PLAN = ox.FramePlan(10.0, 2)


def test_frames_for_time(precision):
    """Fails if tolerance rounds down, subframes vanish, or JIT casts to integer.

    NumPy products in the working dtype give exact counts from the first
    covering candidate. The discrete count derivative is exactly zero.
    """
    dtype = precision
    integer = np.array(3.0, dtype=dtype)
    ratios = np.array(
        [
            0.0,
            0.1,
            1.0,
            3.0,
            np.nextafter(integer, -np.inf, dtype=dtype),
            np.nextafter(integer, np.inf, dtype=dtype),
        ],
        dtype=np.dtype(dtype),
    )
    plan = eqx.filter_jit(ox.frames_for_time)(
        jnp.array(ratios), jnp.array(1.0, dtype=dtype)
    )
    np.testing.assert_array_equal(plan.n_frames, [0, 1, 1, 3, 3, 4])
    assert jnp.issubdtype(plan.n_frames.dtype, jnp.floating)
    rng = np.random.default_rng(0)
    frame = rng.uniform(0.01, 100.0, 2000)
    duration = rng.uniform(0.0, 1000.0, 2000) * frame
    duration[:1000] = (
        rng.integers(1, 1000, 1000)
        * frame[:1000]
        * (1 + rng.uniform(-2e-12, 2e-12, 1000))
    )
    frame, duration = frame.astype(dtype), duration.astype(dtype)
    ceiling = np.ceil(duration / frame)
    candidates = ceiling[:, None] + np.array([-1.0, 0.0, 1.0], dtype=dtype)
    covers = (candidates >= 1) & (candidates * frame[:, None] >= duration[:, None])
    expected = np.min(np.where(covers, candidates, np.inf), axis=1)
    np.testing.assert_array_equal(
        ox.frames_for_time(duration, frame).n_frames, expected
    )
    derivative = jax.vmap(jax.grad(lambda t: ox.frames_for_time(t, 1.0).n_frames))
    np.testing.assert_array_equal(derivative(jnp.array(ratios)), 0.0)

    with pytest.raises(ValueError, match=r"scalar.*\(W,\)"):
        ox.frames_for_time(jnp.ones((2, 1)), frame)
    with pytest.raises(ValueError, match=r"scalar.*\(W,\)"):
        ox.frames_for_time(jnp.ones(1), jnp.ones(2))


@pytest.mark.parametrize(
    "make_plan",
    [ox.frames_for_time, eqx.filter_jit(ox.frames_for_time)],
    ids=["eager", "jit"],
)
def test_frames_for_invalid_and_zero_time(make_plan):
    """Exact frame-plan rules catch invalid requests reported as zero frames."""
    times = jnp.array([jnp.nan, jnp.inf, -jnp.inf, -1.0, 0.0])
    plan = make_plan(times, jnp.array(1.0))
    expected = [np.nan, np.nan, np.nan, np.nan, 0.0]
    np.testing.assert_array_equal(plan.n_frames, expected)
    np.testing.assert_array_equal(plan.live_time_s, expected)


@pytest.mark.parametrize(
    ("time_s", "frame_time_s", "expected"),
    [(655360.25, 1.0, 655361), (0.3, 0.1, 3), (0.7, 0.1, 7)],
)
def test_frames_cover_the_request_in_the_working_dtype(
    precision, time_s, frame_time_s, expected
):
    """Hand values give exact counts and catch tolerant or division-only rounding."""
    request = jnp.asarray(time_s, dtype=precision)
    plan = ox.frames_for_time(request, jnp.asarray(frame_time_s, dtype=precision))
    assert plan.n_frames == expected
    assert plan.live_time_s >= request
    assert (plan.n_frames - 1) * plan.frame_time_s < request


def test_frames_cover_a_request_past_the_float32_integer_range():
    """Exact float32 products catch a count step that cannot advance past 2**24.

    3963.617431640625 s at 0.00021 s needs more than 2**24 frames, where adding
    one frame rounds back to the same float32 count; the plan must still cover
    the request and its next lower representable count must not.
    """
    request = np.float32(3963.617431640625)
    frame = np.float32(0.00021)
    for make_plan in (ox.frames_for_time, eqx.filter_jit(ox.frames_for_time)):
        plan = make_plan(jnp.float32(request), jnp.float32(frame))
        count = np.float32(plan.n_frames)
        assert count > 2**24
        assert count * frame >= request
        assert np.nextafter(count, np.float32(-np.inf)) * frame < request


def test_frame_plan_validates_concrete_values_only():
    """Exact value checks catch invalid concrete fields and validation of tracers."""
    for frame_time_s, n_frames, field in (
        (-1, 1, "frame_time_s"),
        (0, 1, "frame_time_s"),
        (np.inf, 1, "frame_time_s"),
        (1 + 1j, 1, "frame_time_s"),
        (1, 2.5, "n_frames"),
        (1, -1, "n_frames"),
        (1, np.inf, "n_frames"),
        (1, 1 + 1j, "n_frames"),
    ):
        with pytest.raises(ValueError, match=field):
            ox.FramePlan(frame_time_s, n_frames)
    assert np.isnan(ox.FramePlan(1, np.nan).n_frames)
    plan = jax.jit(ox.FramePlan)(-1.0, 2.5)
    assert plan.frame_time_s == -1
    assert plan.n_frames == 2.5


def test_gates_with_a_read_between_frames(precision):
    """Fails if the span omits the last frame or counts a read after it.

    Closed form from the stated gates ``[0, 10]`` and ``[14, 24]``: span 24 s,
    not the 28 s of occupied time. ``ulps(2, expected)`` for the algebra.
    """
    for read in (4.0, jnp.array(4.0)):
        span = PLAN.collection_span_s(read_time_s=read, overlaps_read=False)
        np.testing.assert_allclose(span, 24.0, rtol=float(ulps(2, 1.0)), atol=0)
        assert span.dtype == precision
    clock = SimpleNamespace(read_time_s=4.0, overlaps_read=False)
    assert float(PLAN.occupied_time_s(clock)) == 28.0
    clock.overlaps_read = True
    assert float(PLAN.occupied_time_s(clock)) == PLAN.live_time_s == 20.0
    single = ox.FramePlan(10.0, 1)
    np.testing.assert_allclose(
        single.collection_span_s(read_time_s=4.0, overlaps_read=False), 10.0
    )


def test_gates_when_the_read_overlaps_collection():
    """Fails if an overlapped read still separates the gates.

    Closed form: gates ``[0, 10]`` and ``[10, 20]``, span 20 s,
    whatever the read time. ``ulps(2, expected)``.
    """
    for read in (4.0, 0.0):
        span = PLAN.collection_span_s(read_time_s=read, overlaps_read=True)
        np.testing.assert_allclose(span, 20.0, rtol=float(ulps(2, 1.0)), atol=0)


def test_no_collection_has_no_span():
    """Fails if zero frames or a NaN count return a number. Exact."""
    for count in (0, np.nan):
        plan = ox.FramePlan(10.0, count)
        for overlaps in (False, True):
            span = plan.collection_span_s(read_time_s=4.0, overlaps_read=overlaps)
            assert np.isnan(span)


def test_plans_of_several_exposures_and_whole_counts():
    """Fails if exposures share a span, or integer counts lose their value.

    Closed form for each: frame times 10 and 20 s with counts 2 and 3 and a 4 s
    read give spans ``1 * 14 + 10 = 24`` and ``2 * 24 + 20 = 68`` s. A count of
    ``2**24 + 1`` stays an exact integer in the plan and gives ``n`` seconds of
    1 s frames within two roundings.
    """
    plan = ox.FramePlan([10.0, 20.0], [2, 3])
    assert jnp.issubdtype(plan.n_frames.dtype, jnp.integer)
    span = plan.collection_span_s(read_time_s=4.0, overlaps_read=False)
    np.testing.assert_allclose(span, [24.0, 68.0], rtol=float(ulps(2, 1.0)), atol=0)
    big = ox.FramePlan(1.0, 2**24 + 1)
    assert int(big.n_frames) == 2**24 + 1
    got = big.collection_span_s(read_time_s=0.0, overlaps_read=True)
    np.testing.assert_allclose(got, 2**24 + 1, rtol=float(ulps(2, 1.0)), atol=0)


def test_span_under_transforms_when_the_read_does_not_overlap():
    """Fails if the span breaks under jit, vmap or grad, or its slopes are wrong.

    Closed form ``(n - 1) * (t + r) + t``: the derivative is ``n`` in the
    frame time and ``n - 1`` in the read time. ``ulps(2, expected)``.
    """
    n = 5

    def span(t, r):
        plan = ox.FramePlan(t, n)
        return plan.collection_span_s(read_time_s=r, overlaps_read=False)

    tol = dict(rtol=float(ulps(2, 1.0)), atol=0)
    np.testing.assert_allclose(jax.jit(span)(10.0, 4.0), 4 * 14 + 10, **tol)
    times = jnp.array([10.0, 20.0, 30.0])
    np.testing.assert_allclose(
        jax.vmap(span, in_axes=(0, None))(times, 4.0),
        4 * (times + 4) + times,
        **tol,
    )
    np.testing.assert_allclose(jax.grad(span, argnums=0)(10.0, 4.0), n, **tol)
    np.testing.assert_allclose(jax.grad(span, argnums=1)(10.0, 4.0), n - 1, **tol)


def test_span_under_transforms_when_the_read_overlaps():
    """Fails if an overlapped span depends on the read or loses its frame slope.

    Closed form ``n * t``: the derivative is ``n`` in the frame time
    and zero in the read time. ``ulps(2, expected)``.
    """
    n = 5

    def span(t, r):
        plan = ox.FramePlan(t, n)
        return plan.collection_span_s(read_time_s=r, overlaps_read=True)

    tol = dict(rtol=float(ulps(2, 1.0)), atol=0)
    np.testing.assert_allclose(jax.jit(span)(10.0, 4.0), n * 10.0, **tol)
    times = jnp.array([10.0, 20.0])
    np.testing.assert_allclose(
        jax.vmap(span, in_axes=(0, None))(times, 4.0), n * times, **tol
    )
    np.testing.assert_allclose(jax.grad(span, argnums=0)(10.0, 4.0), n, **tol)
    assert jax.grad(span, argnums=1)(10.0, 4.0) == 0.0


@pytest.mark.parametrize(
    ("roll_deg", "east_pixels", "north_pixels", "offset_pixels", "dx", "dy"),
    [
        (0, 0, 0, (1, 2), 1, 2),
        (0, 1, 0, None, -1, 0),
        (0, 0, 1, None, 0, 1),
        (90, 0, 0, (1, 2), 1, 2),
    ],
)
def test_pointing_detector_pixel_sign(
    roll_deg, east_pixels, north_pixels, offset_pixels, dx, dy
):
    """Sky rotation precedes translation along the detector axes, each its own step."""
    scale_arcsec = 0.05
    cx, cy = 4.5, 3.0
    grid = PixelGrid.regular((7, 10), scale_arcsec, "arcsec", center=(cx, cy))
    offset_mas = None
    if offset_pixels is not None:
        offset_mas = [arcsec_to_mas(step * scale_arcsec) for step in offset_pixels]
    pointing = ox.Pointing(roll_deg, offset_mas)
    x, y = jax.jit(
        lambda p: p.detector_offsets_arcsec(
            east_pixels * scale_arcsec, north_pixels * scale_arcsec, parity=-1
        )
    )(pointing)
    pixel = tuple(float(v) for v in grid.unit_to_pixel(x, y))
    assert pixel == pytest.approx((cx + dx, cy + dy))


def test_pointing_float_leaves(precision):
    """Roll and offset trace as strong floats in the working dtype."""
    pointing = ox.Pointing(15, (1, -2))
    roll, offset = jax.tree.leaves(pointing)
    assert roll.shape == ()
    assert offset.shape == (2,)
    assert roll.dtype == offset.dtype == precision
    assert not roll.weak_type
    assert not offset.weak_type
    assert ox.Pointing(15).offset_mas is None
    assert len(jax.tree.leaves(ox.Pointing(15))) == 1


def test_a_roll_that_changes_is_read_at_an_instant():
    """Fails if a turning telescope is read as one that holds still, or is wrapped."""
    turning = ox.Pointing(350.0, (1.0, 2.0), roll_stop_deg=370.0)
    half = turning.at(0.5)
    assert half.roll_deg == 360.0 and half.roll_stop_deg is None
    np.testing.assert_array_equal(half.offset_mas, turning.offset_mas)
    still = ox.Pointing(15.0)
    assert still.at(0.5) is still
    with pytest.raises(ValueError, match="one instant"):
        turning.detector_offsets_arcsec(0.1, 0.2, parity=-1)


def test_pointing_requires_two_offset_components():
    """Reject offsets that cannot represent one detector (x, y) pair."""
    with pytest.raises(ValueError, match="offset_mas must have shape"):
        ox.Pointing(0, (1, 2, 3))
