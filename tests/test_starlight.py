"""The moments of starlight against real normal coefficients written out one by one."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from optixstuff.starlight import Ripples, Starlight, spread_power, wave_axis

pytestmark = pytest.mark.float64_only(reason="fourth powers of fields")
MODES, UNKNOWN, SAMPLES, PLACES = 3, 2, 2, 2
TAU_S = np.array([300.0, 900.0, 900.0, np.inf, 500.0])
# Two pupils of one telescope, drawn on different samples, and their ripples.
PUPILS = (
    (np.arange(-1.5, 2) * 0.7, np.arange(-1, 2) * 0.7),
    (np.arange(5) * 0.5 - 1.1, np.arange(4) * 0.5 - 0.6),
)
AXIS = wave_axis(PUPILS)


def power_at(cycles_per_m):
    """Path in nm^2 and amplitude per square of a cycle per meter, two errors."""
    path = jnp.stack([50 / (1 + cycles_per_m), 80 * jnp.exp(-cycles_per_m)])
    return jnp.stack((path, 1e-4 * path[::-1]))


def draw_field(rng, *shape):
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


def view(rng, pixels, points, wavelength_nm, pupil):
    """One view of the star with random fields, and wavelengths of its own."""
    x_m, y_m = pupil
    answer = draw_field(rng, 1, SAMPLES, points, len(y_m), len(x_m))
    return Starlight(
        3 * draw_field(rng, SAMPLES, points),
        draw_field(rng, MODES, SAMPLES, points),
        Ripples.across(jnp.asarray(answer), pupil, jnp.asarray(AXIS)),
        *spread_power(power_at, jnp.asarray(AXIS)),
        wavelength_nm,
        rng.normal(size=(PLACES, pixels, points)),
        TAU_S,
    )


def real_columns(light, pupil):
    """The field of every coefficient at each place, ``(coefficients, S * G, P)``.

    Every pair of opposite frequencies has a cosine and a sine across the pupil, and
    each of them an error of path and one of amplitude.
    """
    fields, memories = list(np.asarray(light.modes)), list(TAU_S[:MODES])
    turn = 2j * np.pi / np.asarray(light.wavelength_nm)[:, None]
    answer = np.asarray(light.ripples.answer)
    for f_y in AXIS:
        for f_x in AXIS:
            if f_y < 0 or (f_y == 0 and f_x <= 0):
                continue
            power = np.asarray(power_at(np.hypot(f_x, f_y)))
            power = np.sqrt(2 * power) * (AXIS[1] - AXIS[0])
            phase = 2 * np.pi * (f_y * pupil[1][:, None] + f_x * pupil[0])
            for wave in (np.cos(phase), np.sin(phase)):
                field = (answer * wave).sum((-2, -1))
                for u in range(UNKNOWN):
                    fields += [power[0, u] * turn * field, power[1, u] * field]
                    memories += [TAU_S[MODES + u]] * 2
    return at_places(light, np.array(fields)), np.array(memories)


def at_places(light, field):
    there = np.einsum("...sj,gpj->...sgp", field, np.asarray(light.read))
    return there.reshape(*field.shape[:-2], -1, there.shape[-1])


def test_every_term_and_sign():
    """Fails if a term, a sign, a count of pairs, a color, a twin or a memory is wrong.

    Light is ``|F|**2 + z @ slope + z @ curve @ z`` in real normal ``z``. The slopes of
    two pixels give one covariance, and their curves the other, each with the
    correlations that its coefficients have after a lag.
    """
    rng = np.random.default_rng(0)
    here = view(rng, 4, 5, [500.0, 550.0], PUPILS[0])
    there = view(rng, 3, 4, [700.0, 800.0], PUPILS[1])
    lag_s = 200.0
    tau_s, settle_s, parts = map(np.asarray, here.covariance(there))
    assert not np.any(settle_s)
    found = np.tensordot(np.exp(-lag_s / tau_s).prod(axis=1), parts, 1)

    slopes, curves = [], []
    for light, pupil in zip((here, there), PUPILS, strict=True):
        fields, memories = real_columns(light, pupil)
        known = at_places(light, np.asarray(light.known))
        slopes.append(2 * np.einsum("cp,zcp->pz", known.conj(), fields).real)
        curves.append(np.einsum("ycp,zcp->pyz", fields.conj(), fields).real)
    alike = np.exp(-lag_s / memories)
    expected = slopes[0] * alike @ slopes[1].T
    pairs = np.outer(alike, alike)
    expected += 2 * np.einsum("pyz,yz,qyz->pq", curves[0], pairs, curves[1])
    np.testing.assert_allclose(found, expected, rtol=1e-11)
    *_, back = there.covariance(here)
    np.testing.assert_allclose(back, np.swapaxes(parts, 1, 2), rtol=1e-9)
    light = np.einsum("pzz->pz", curves[0])[:, MODES:].reshape(4, -1, UNKNOWN, 2)
    np.testing.assert_allclose(here.unknown(), light.sum((1, 3)).T, rtol=1e-11)


def test_a_star_that_is_known_does_not_vary():
    """Fails if exact optics that hold still have no covariance."""
    light = view(np.random.default_rng(0), 4, 3, [500.0, 550.0], PUPILS[0])
    known = Starlight(
        light.known,
        light.modes[:0],
        Ripples.none(SAMPLES, 3),
        *jnp.zeros((2, 0, 1, 1)),
        light.wavelength_nm,
        light.read,
        jnp.zeros(0),
    )
    memories_s, settle_s, parts = known.covariance(known)
    assert memories_s.shape == settle_s.shape == (0, 2)
    assert parts.shape == (0, 4, 4)


def test_an_error_that_is_not_there_has_a_slope():
    """Fails if a power of zero makes the derivatives of all others unknown."""
    rng = np.random.default_rng(0)
    light = view(rng, 2, 3, [500.0, 550.0], PUPILS[0])

    def total(size):
        path = light.path_nm2 * jnp.array([size, 0.0])[:, None, None]
        there = eqx.tree_at(lambda x: x.path_nm2, light, path)
        return jnp.sum(there.covariance(there)[-1] ** 2)

    slope = jax.grad(total)(1.0)
    found = (total(1 + 1e-5) - total(1 - 1e-5)) / 2e-5
    np.testing.assert_allclose(slope, found, rtol=1e-6)
    assert np.isnan(total(jnp.nan)), "a power that is not a number is not zero"
