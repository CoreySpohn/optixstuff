"""Public access to the detector rate summation rules."""

import jax.numpy as jnp
import numpy as np
from test_detector_head_support import make_detector, rates

import optixstuff as ox
from optixstuff import detector as detector_module


def test_public_rate_totals_match_detector_mean():
    """Both exports use the same broadcast and accumulation as detector moments."""
    total_for_moments = detector_module.moment_rate
    total_for_draws = detector_module.per_pixel_rate
    assert {"moment_rate", "per_pixel_rate"} <= set(ox.__all__)
    assert ox.moment_rate is total_for_moments
    assert ox.per_pixel_rate is total_for_draws

    rate = rates(
        jnp.array([[[2**30, 2**30 + 256]]], dtype=jnp.int32),
        star_leakage=jnp.array(2**30, dtype=jnp.int32),
        local_zodi=jnp.array(-(2**31) + 1024, dtype=jnp.int32),
    )
    detector = make_detector(ox.Detector, (1, 2))
    mean, _ = detector.mean_and_variance(rate, ox.FramePlan(1.0, 1))
    np.testing.assert_array_equal(mean, [[[1024.0, 1280.0]]])
    for total in (total_for_moments, total_for_draws):
        for result in (total(rate), total(rate, dtype=mean.dtype)):
            assert result.dtype == mean.dtype
            np.testing.assert_array_equal(
                np.asarray(result).view(np.uint8), np.asarray(mean).view(np.uint8)
            )
