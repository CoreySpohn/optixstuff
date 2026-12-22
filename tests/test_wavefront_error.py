"""Statements about errors of a wavefront, turned into a spectrum on the pupil."""

import numpy as np
import pytest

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


def test_what_cannot_be_is_refused():
    """Fails if a change that no light can make, or a spectrum below 0, goes through."""
    with pytest.raises(Exception, match="differ by more"):
        changing_light(1e-9, 1e-9, 60.0, 3600.0)
    with pytest.raises(ValueError, match="path_nm2"):
        WavefrontError(-1.0, 0.0, 60.0)
    with pytest.raises(ValueError, match="one for each frequency"):
        WavefrontError([1.0, 2.0], [1.0, 2.0], 60.0)
    with pytest.raises(ValueError, match="increase"):
        WavefrontError([1.0, 2.0], [1.0, 2.0], 60.0, [2.0, 1.0])
