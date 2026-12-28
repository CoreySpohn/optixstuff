"""Statements about errors of a wavefront, turned into a spectrum on the pupil."""

import numpy as np
import pytest
from hwoutils.testing import ulps

from optixstuff.wavefront_error import WavefrontError, changing_light


def test_an_rms_is_the_power_under_the_spectrum():
    """Fails if the rms, the slope or the ends of the range are lost."""
    error = WavefrontError.from_rms(8.0, 2.5, (0.2, 3.0), 3600.0, amplitude_rms=0.01)
    f = np.linspace(1e-4, 4.0, 400_001)
    path, amplitude = (np.asarray(x) for x in error.at(f))
    for power, rms in ((path, 8.0), (amplitude, 0.01)):
        total = np.sum(2 * np.pi * f * power) * (f[1] - f[0])
        np.testing.assert_allclose(np.sqrt(total), rms, rtol=1e-3)
        assert power[f < 0.199].max() == power[f > 3.001].max() == 0
    at = np.searchsorted(f, [0.5, 1.0])
    np.testing.assert_allclose(path[at[0]] / path[at[1]], 2**2.5, rtol=0.01)
    ends = np.asarray(error.cycles_per_m, dtype=np.float32)
    assert np.all(np.diff(ends) > 0), "the ends are still there in 32 bits"


@pytest.mark.parametrize("share", [0.01, 0.6, 1.0])
def test_the_light_that_changes_is_found_from_two_images(share):
    """Fails if the change is taken as linear: at a share of one that is 2 too small.

    One pixel sees light that stays and light that changes. The scatter of the
    difference of two images, turned back, gives the light that changes.
    """
    rng = np.random.default_rng(0)
    lag_s, tau_s, light, draws = 2000.0, 3000.0, 3e-9, 400_000
    kept = np.exp(-lag_s / tau_s)
    normal = lambda: (rng.normal(size=draws) + 1j * rng.normal(size=draws)) / 2**0.5  # noqa: E731
    stays, first, fresh = normal(), normal(), normal()
    later = kept * first + np.sqrt(1 - kept**2) * fresh
    images = [
        np.abs(np.sqrt(light * (1 - share)) * stays + np.sqrt(light * share) * moved)
        ** 2
        for moved in (first, later)
    ]
    change = np.std(images[1] - images[0])
    # Rounding of the draws may ask for a little more than all of the light.
    found = changing_light(change * 0.999, light, lag_s, tau_s)
    np.testing.assert_allclose(found, share * light, rtol=0.03)
    assert changing_light(0.0, 0.0, lag_s, tau_s) == 0, "a pixel without light"


def test_what_cannot_be_is_refused():
    """Fails if a change that no light can make, or a spectrum below 0, goes through."""
    with pytest.raises(Exception, match="differ by more"):
        changing_light(1e-9, 1e-9, 60.0, 3600.0)
    with pytest.raises(ValueError, match="path_nm2"):
        WavefrontError(-1.0, 0.0, 60.0)
    with pytest.raises(ValueError, match="one for each frequency"):
        WavefrontError([1.0, 2.0], [1.0, 2.0], 60.0)
    for places in ([2.0, 1.0], [1.0, np.inf], [1.0, np.nan]):
        with pytest.raises(ValueError, match="increasing"):
            WavefrontError([1.0, 2.0], [1.0, 2.0], 60.0, places)
    with pytest.raises(ValueError, match="cycles_per_m"):
        WavefrontError([1.0, 2.0], [1.0, 2.0], 60.0, [-1.0, 1.0])


def test_an_error_that_settles_changes_less_between_two_images():
    """Fails if the settling time of an error is not read, or is read as its memory."""
    lag_s, tau_s, light, change = 300.0, 3000.0, 3e-9, 1e-10
    rough = changing_light(change, light, lag_s, tau_s)
    at_once = changing_light(change, light, lag_s, tau_s, settle_s=1e-6)
    np.testing.assert_allclose(at_once, rough, rtol=1e-6)
    # With equal times an error keeps (1 + u) exp(-u) of itself, u = lag / time.
    u = lag_s / tau_s
    kept = (1 + u) * np.exp(-u)
    smooth = changing_light(change, light, lag_s, tau_s, settle_s=tau_s)
    left = np.sqrt(light**2 - change**2 / 2)
    expected = change**2 / 2 / (light + left) / (1 - kept)
    np.testing.assert_allclose(smooth, expected, rtol=1e-12)
    # A short lag has lost u^2/2 - u^3/3, which one less the correlation rounds away.
    u = 1e-9
    lost = u**2 * (0.5 - u / 3)
    tiny = changing_light(np.sqrt(lost), 1.0, u, 1.0, settle_s=1.0)
    np.testing.assert_allclose(tiny, 0.25, rtol=0, atol=ulps(16, tiny.dtype.type(0.25)))
    assert WavefrontError(1.0, 0.0, tau_s, settle_s=90.0).settle_s == 90.0
    with pytest.raises(ValueError, match="settle_s"):
        WavefrontError(1.0, 0.0, tau_s, settle_s=0.0)


@pytest.mark.parametrize("lag, memory", [(0.0, 1.0), (1.0, np.inf)])
def test_dark_pixel_cannot_change_even_when_nothing_is_forgotten(lag, memory):
    """Nonnegative components of zero total light are both zero."""
    assert changing_light(0.0, 0.0, lag, memory) == 0
