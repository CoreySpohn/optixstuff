"""One mirror as ripples: their sizes, their power and their maps."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from optixstuff.wavefront_error import PowerLawWavefrontError, WavefrontError
from optixstuff.wavefront_error_map import WavefrontErrorMap

AXES = tuple(6.0 * ((np.arange(n) + 0.5) / n - 0.5) for n in (20, 24))  # meters


def power_law(slope=2.5, amplitude_rms=0.02):
    ends = 0.5 / 6.0, 40 / 6.0
    return PowerLawWavefrontError.from_rms(
        3.0, slope, ends, jnp.inf, amplitude_rms=amplitude_rms
    )


@pytest.mark.parametrize("slope", [0.0, 2.0, 2.5])
def test_the_rms_of_a_power_law_is_the_power_under_it(slope):
    """Fails if the flat part, the ring or the case of a logarithm is lost."""
    error, (low, high) = power_law(slope), (0.5 / 6.0, 40 / 6.0)
    f = np.geomspace(1e-5, high, 400_001)
    path, amplitude = (np.asarray(x) for x in error.at(f))
    for power, rms in ((path, 3.0), (amplitude, 0.02)):
        total = np.trapezoid(2 * np.pi * f * power, f)
        np.testing.assert_allclose(np.sqrt(total), rms, rtol=1e-4)
    np.testing.assert_allclose(error.at(low / 9)[0], error.at(low)[0], rtol=1e-12)
    np.testing.assert_allclose(error.at(1.0)[0] / error.at(2.0)[0], 2**slope, 1e-12)
    assert error.at(high * 1.001)[0] == 0


def test_a_table_and_a_power_law_give_a_mirror_the_same_errors():
    """Fails if a map reads its statistic other than by ``at``."""
    law = power_law()
    f = np.geomspace(0.5 / 6.0, 40 / 6.0, 2001)
    table = WavefrontError(*law.at(f), jnp.inf, f)
    one, other = (WavefrontErrorMap.zeros(x, 6.0, 8).deviations for x in (law, table))
    np.testing.assert_allclose(one, other, rtol=1e-5)


def test_the_ripples_hold_the_power_of_the_errors():
    """The variances of all ripples add to the power under the square they fill.

    Fails if a cell, or the opposite frequency, is counted twice or not at all.
    """
    even = WavefrontError(2.0, 3e-4, jnp.inf)
    unknown = WavefrontErrorMap.zeros(even, 6.0, 8)
    # Cosine and sine of variance s^2 make a map of variance s^2.
    whole = np.sum(np.square(unknown.deviations), axis=1)
    np.testing.assert_allclose(whole, np.array([2.0, 3e-4]) * (16 / 6.0) ** 2, 1e-12)
    maps = [np.stack(unknown.draw(jax.random.key(i)).on(AXES)) for i in range(200)]
    # 200 maps of some hundred independent values each.
    np.testing.assert_allclose(np.mean(np.square(maps), axis=(0, 2, 3)), whole, 0.02)


def test_a_map_is_the_sum_of_its_waves():
    """Fails if x and y, cosine and sine, or path and amplitude change places."""
    unknown = WavefrontErrorMap.zeros(power_law(), 6.0, 6).draw(jax.random.key(1))
    x, y = np.meshgrid(*AXES)
    turn = 2 * np.pi * np.tensordot(unknown.cycles_per_m, np.stack((x, y)), 1)
    waves = np.stack((np.cos(turn), np.sin(turn)))
    sizes = np.asarray(unknown.ripples) * np.asarray(unknown.deviations)[:, None]
    wanted = np.einsum("pcf,cfyx->pyx", sizes, waves)
    np.testing.assert_allclose(np.stack(unknown.on(AXES)), wanted, atol=1e-12)
    alone = WavefrontErrorMap.zeros(power_law(), 6.0, 6, path_only=True)
    assert alone.ripples.shape[0] == 1
    assert not np.any(alone.draw(jax.random.key(1)).on(AXES)[1])


@pytest.mark.parametrize("path_only", [False, True])
def test_the_numbers_of_a_kind_move_and_the_mirror_stays(path_only):
    """Fails if a logarithm counts for the power, or a mirror changes with its kind."""
    law = power_law()
    other = law.moved(path=np.log(2.0), amplitude=np.log(3.0), slope=-0.5)
    middle = law.at_cycles_per_m
    before, after = (np.asarray(x.at(middle)) for x in (law, other))
    np.testing.assert_allclose(after / before, (4.0, 9.0), rtol=1e-12)
    np.testing.assert_allclose(other.slope, 2.0)
    table = WavefrontError([1.0, 2.0], [3.0, 4.0], jnp.inf, [0.1, 9.0])
    more = table.moved(path=np.log(2.0))
    np.testing.assert_allclose(more.path_nm2, (4.0, 8.0), rtol=1e-12)
    np.testing.assert_allclose(more.amplitude, table.amplitude)

    blank = WavefrontErrorMap.zeros(law, 6.0, 8, path_only=path_only)
    assert blank.numbers == (("path", "slope") if path_only else law.numbers)
    one = blank.draw(jax.random.key(2))
    same = one.under(other)
    assert same.statistic is other
    size = np.max(np.abs(one.on(AXES)[0]))
    np.testing.assert_allclose(same.on(AXES), one.on(AXES), atol=1e-12 * size)


def test_a_compiled_function_makes_a_map_and_a_law():
    """Fails if a check of a known number asks a traced one."""

    @jax.jit
    def path(ripples, nm2):
        law = PowerLawWavefrontError(nm2, 0.0, 2.0, jnp.inf, (0.1, 5.0), settle_s=3.0)
        return WavefrontErrorMap(law, ripples, 6.0, 6).on(AXES)[0]

    blank = WavefrontErrorMap.zeros(power_law(), 6.0, 6).draw(jax.random.key(1))
    one, four = (path(blank.ripples, nm2) for nm2 in (1.0, 4.0))
    np.testing.assert_allclose(four, 2 * one, rtol=1e-12)


def test_wrong_shapes_and_ranges_are_refused():
    """Fails if ripples of another set of frequencies go through."""
    law = power_law()
    unknown = WavefrontErrorMap.zeros(law, 6.0, 8)
    with pytest.raises(ValueError, match="have ripples of shape"):
        WavefrontErrorMap(law, unknown.ripples, 6.0, 9)
    with pytest.raises(ValueError, match="waves must be"):
        WavefrontErrorMap.zeros(law, 6.0, 3)
    with pytest.raises(ValueError, match="diameter_m"):
        WavefrontErrorMap.zeros(law, 0.0, 8)
    with pytest.raises(ValueError, match="errors that stay"):
        WavefrontErrorMap.zeros(WavefrontError(1.0, 0.0, 3e4), 6.0, 8)
    with pytest.raises(ValueError, match="lower one first"):
        PowerLawWavefrontError(1.0, 0.0, 2.0, jnp.inf, (2.0, 1.0))
    with pytest.raises(ValueError, match="path_nm2"):
        PowerLawWavefrontError(-1.0, 0.0, 2.0, jnp.inf, (1.0, 2.0))
    with pytest.raises(ValueError, match="tau_s"):
        PowerLawWavefrontError(1.0, 0.0, 2.0, 0.0, (1.0, 2.0))
