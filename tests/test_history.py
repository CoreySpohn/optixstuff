"""A known history of the wavefront: what a window of it holds."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from optixstuff.history import WavefrontHistory

pytestmark = pytest.mark.float64_only(reason="windows add up to 1e-12")
NAMES = ("focus", "ripple", "coma")
TIMES_S = np.array([0.0, 100.0, 250.0, 300.0, 700.0, 1000.0])
RNG = np.random.default_rng(4)
TABLE = RNG.normal(size=(6, 3))
FIELD = RNG.normal(size=8) + 1j * RNG.normal(size=8)
RESPONSE = RNG.normal(size=(3, 8)) + 1j * RNG.normal(size=(3, 8))
KINDS = {"linear": (TIMES_S, TABLE), "bins": (TIMES_S, TABLE[:-1])}


def light_of(nm):
    """The light of a field that is linear in the modes, for rows of coefficients."""
    return np.abs(FIELD + np.asarray(nm) @ RESPONSE) ** 2


def light_over(history, start_s, stop_s):
    """The light of a window, as an optic makes it from a mean and a scatter."""
    seen = history.over(start_s, stop_s)
    moved = jnp.abs(seen.spread_nm.T @ RESPONSE) ** 2
    return jnp.abs(FIELD + seen.mean_nm @ RESPONSE) ** 2 + moved.sum(axis=0)


@pytest.mark.parametrize("held", KINDS)
@pytest.mark.parametrize("window", [(30.0, 910.0), (110.0, 140.0), (250.0, 700.0)])
def test_the_light_of_a_window_is_the_mean_of_the_light_between_the_samples(
    held, window
):
    """Fails if the mean, the scatter or a weight at the end of a window is wrong.

    The integral by hand: the light of every row, on lines or in bins, at 200,000
    instants. Windows with one, some and most of the samples in them.
    """
    times_s, table = KINDS[held]
    start_s, stop_s = window
    at = start_s + (np.arange(200_000) + 0.5) / 200_000 * (stop_s - start_s)
    rows = light_of(table)
    if held == "bins":
        true = rows[np.searchsorted(times_s, at, side="right") - 1].mean(axis=0)
    else:
        true = np.array([np.interp(at, times_s, row).mean() for row in rows.T])
    history = WavefrontHistory(NAMES, times_s, table, held)
    np.testing.assert_allclose(light_over(history, *window), true, rtol=2e-5)


@pytest.mark.parametrize("held", KINDS)
def test_two_parts_make_the_whole_and_an_instant_is_a_sample(held):
    """Fails if a window counts a sample twice, or an instant is not what was given."""
    history = WavefrontHistory(NAMES, *KINDS[held], held)
    whole, one, two = (
        light_over(history, *w) for w in ((30.0, 910.0), (30.0, 260.0), (260.0, 910.0))
    )
    np.testing.assert_allclose((230 * one + 650 * two) / 880, whole, rtol=1e-12)
    for row, time_s in enumerate((0.0, 100.0, 250.0)):
        now = history.over(time_s, time_s)
        np.testing.assert_allclose(now.mean_nm, TABLE[row], rtol=1e-12)
        np.testing.assert_allclose(now.spread_nm, 0.0, atol=1e-12)


def _paths(kind, count, times_s, rng):
    """Modes against time: a few turns, or a walk that forgets in 3000 s."""
    if kind == "turns":
        pace = rng.uniform(0.2, 1.0, (count, 1, 3)) / 6000.0
        phase = rng.uniform(0.0, 2 * np.pi, (count, 1, 3))
        return np.sqrt(2) * np.sin(2 * np.pi * pace * times_s[:, None] + phase)
    keep = np.exp(-(times_s[1] - times_s[0]) / 3000.0)
    kicks = rng.normal(size=(len(times_s), count, 3))
    path = [kicks[0]]
    for kick in kicks[1:]:
        path.append(keep * path[-1] + np.sqrt(1 - keep**2) * kick)
    return np.stack(path, axis=1)


@pytest.mark.parametrize("kind", ["turns", "walk"])
def test_coarse_samples_are_right_on_average(kind):
    """Fails if starlight is lost between two samples.

    Samples every 2000 s of modes that change in that time. A line between the modes,
    and not between the light, loses 17 percent of the starlight for the turns and 12
    percent for the walk.
    """
    fine_s = np.arange(0.0, 12001.0, 20.0)
    paths = _paths(kind, 400, fine_s, np.random.default_rng(3))
    inside = (fine_s >= 1000.0) & (fine_s <= 11000.0)
    true = light_of(paths[:, inside]).mean()

    @jax.jit
    @jax.vmap
    def seen(table):
        history = WavefrontHistory(NAMES, fine_s[::100], table, "linear")
        return light_over(history, 1000.0, 11000.0)

    np.testing.assert_allclose(seen(paths[:, ::100]).mean(), true, rtol=0.02)


def test_a_fit_can_move_the_whole_table():
    """Fails if a factor, an offset or a shift in time is not what it says."""
    plain = WavefrontHistory(NAMES, TIMES_S, TABLE, "linear")
    moved = dataclasses.replace(
        plain, scale=1.1, offset_nm=jnp.array([0.0, 0.5, -0.2]), shift_s=40.0
    )
    by_hand = WavefrontHistory(
        NAMES, TIMES_S + 40.0, 1.1 * TABLE + np.array([0.0, 0.5, -0.2]), "linear"
    )
    np.testing.assert_allclose(
        light_over(moved, 100.0, 800.0), light_over(by_hand, 100.0, 800.0), rtol=1e-12
    )

    # Fails if compressing a zero spread drops curvature in the fitted scale.
    # These two bins have unit mean square and no mean.
    def power(scale):
        history = WavefrontHistory(
            ["focus"], [0.0, 1.0, 2.0], [[-1.0], [1.0]], "bins", scale=scale
        )
        return jnp.sum(history.over(0.0, 2.0).spread_nm ** 2)

    np.testing.assert_array_max_ulp(jax.hessian(power)(0.0), 2.0, maxulp=16)


@pytest.mark.parametrize("window", [(130.0, 910.0), (110.0, 140.0)])
def test_the_slopes_of_a_window_are_those_of_its_light(window):
    """Fails if a fit of the history goes the wrong way.

    The second window lies between two samples, so its scatter has one direction, and
    one mode never moves. Their roots have none of the usual slopes.
    """
    still = jnp.asarray(TABLE).at[:, 1].set(0.3)

    def light(x):
        history = WavefrontHistory(
            NAMES,
            TIMES_S,
            still,
            "linear",
            scale=1 + x[0],
            offset_nm=x[1:4],
            shift_s=100 * x[4],
        )
        return light_over(history, window[0] + 100 * x[5], window[1])

    slope, back = jax.jacfwd(light)(jnp.zeros(6)), jax.jacrev(light)(jnp.zeros(6))
    steps = 1e-5 * np.eye(6)
    true = np.stack([(light(s) - light(-s)) / 2e-5 for s in steps], axis=-1)
    np.testing.assert_allclose(slope, true, atol=1e-6 * np.abs(true).max())
    np.testing.assert_allclose(back, true, atol=1e-6 * np.abs(true).max())


def test_a_window_that_the_table_does_not_hold_is_no_number():
    """Fails if the history goes on beyond its end, in a program or before it.

    Or if a window that ends before it starts passes for the instant of its start.
    """
    history = WavefrontHistory(NAMES, TIMES_S, TABLE, "linear", shift_s=50.0)
    over = eqx.filter_jit(history.over)
    for window in ((40.0, 100.0), (900.0, 1060.0), (700.0, 500.0), (1100.0, 0.0)):
        assert np.all(np.isnan(over(*window).mean_nm))
        with pytest.raises(
            ValueError, match="history of the wavefront from 50 to 1050"
        ):
            history.require_covers(*window, "the exposure 'late'")
    for window in ((50.0, 1050.0), (50.0, 1050.0 * (1 + 1e-16))):
        assert np.all(np.isfinite(over(*window).mean_nm))
        history.require_covers(*window, "the exposure 'all of it'")
    # Rounding puts all of a very short window beyond the end, where the last row is.
    last = 1050.0 * (1 + np.array([1, 3]) * np.finfo(float).eps / 1.05)
    mean = over(*last).mean_nm
    np.testing.assert_allclose(mean, over(1050.0, 1050.0).mean_nm, rtol=1e-12)


def test_a_table_says_what_its_rows_are():
    """Fails if a row for the wrong kind of time, or a table without times, passes."""
    with pytest.raises(ValueError, match="say what a row of the history is"):
        WavefrontHistory(NAMES, TIMES_S, TABLE)
    with pytest.raises(ValueError, match="one row per bin"):
        WavefrontHistory(NAMES, TIMES_S, TABLE, "bins")
    with pytest.raises(ValueError, match="have to grow"):
        WavefrontHistory(NAMES, TIMES_S[::-1], TABLE, "linear")
    with pytest.raises(ValueError, match="repeat"):
        WavefrontHistory(("a", "a", "b"), TIMES_S, TABLE, "linear")
    with pytest.raises(ValueError, match="one number each"):
        WavefrontHistory(NAMES, TIMES_S, TABLE, "linear", scale=[1.0, 2.0, 3.0])


def test_short_window_on_a_long_linear_ramp():
    """The mean of a linear ramp is its midpoint, even late in the ramp."""
    history = WavefrontHistory(["tilt"], [0.0, 1e6], [[0.0], [1.0]], "linear")
    start, stop = 900000.0, 900000.000001
    result = history.over(start, stop)
    mean = (start + stop) / 2e6
    np.testing.assert_allclose(result.mean_nm, [mean], rtol=1e-13)
    np.testing.assert_allclose(
        np.sum(result.spread_nm**2), mean * (1 - mean), rtol=1e-13
    )
