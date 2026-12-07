"""The shipped contract checks reject deliberately broken detectors."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_detector_head_support import bound, make_detector, rates
from test_detector_head_testing import ToyDetector

import optixstuff as ox
from optixstuff import testing

pytestmark = pytest.mark.float64_only(
    reason="observation binding and likelihood use float64"
)


class WrongNormalization(ToyDetector):
    """Add a constant to every score."""

    has_information = False
    has_factor = False

    def log_prob(self, observation, rates, **kwargs):
        return super().log_prob(observation, rates, **kwargs) + 0.05


class WrongVariance(ToyDetector):
    """Report twice the variance of the law that draws."""

    def mean_and_variance(self, rates, plan, **kwargs):
        mean, variance = super().mean_and_variance(rates, plan, **kwargs)
        return mean, 2 * variance


class IgnoresUpstreamStatus(ToyDetector):
    """Drop the status word that arrives with the rates."""

    has_information = False
    has_factor = False

    def status(self, observation, rates, **kwargs):
        return super().status(
            observation, eqx.tree_at(lambda r: r.status, rates, jnp.int32(0)), **kwargs
        )


def _toy(cls):
    return make_detector(cls, backend=make_detector(ox.IdealDetector))


def _lanes(cls):
    detector = _toy(cls)
    observation = bound(detector, [[[1.0]]], ox.FramePlan(1.0, 2))
    images = jnp.array([[[[1.0]]], [[[-1.0]]], [[[2.0]]], [[[2.0]]]])
    word = ox.OUT_OF_CALIBRATION_DOMAIN | ox.OUT_OF_LINEAR_RANGE
    return (
        detector,
        observation,
        rates,
        images,
        jnp.array([0, 0, 0, word], dtype=jnp.int32),
        [0, ox.INFEASIBLE_RATE, 0, word],
    )


def test_unbroken_toy_passes_every_check():
    testing.check_status_lanes(*_lanes(ToyDetector))


def test_wrong_normalization_fails():
    detector = _toy(WrongNormalization)
    observation = bound(detector, [[[2.0]]], ox.FramePlan(1.0, 2))
    with pytest.raises(AssertionError, match="normalization"):
        testing.check_likelihood_normalization(
            detector, observation, rates([[[1.8]]]), (np.arange(80),)
        )


def _moments(detector):
    return testing.check_draw_moments(
        detector,
        rates([[[1.8]]]),
        ox.FramePlan(1.0, 2),
        key=jax.random.key(5),
        draw_count=2**17,
        mean_tail_level=1e-6,
        variance_tail_level=1e-6,
    )


def test_wrong_variance_fails():
    _moments(_toy(ToyDetector))
    with pytest.raises(AssertionError, match="block variance"):
        _moments(_toy(WrongVariance))


def test_status_dropped_across_lanes_fails():
    with pytest.raises(AssertionError):
        testing.check_status_lanes(*_lanes(IgnoresUpstreamStatus))


class CountsMaskedPixels(ToyDetector):
    """Add a constant at every masked pixel to both the pixel and joint scores."""

    has_information = False
    has_factor = False

    def pixel_log_prob(self, observation, rates, **kwargs):
        pixel = super().pixel_log_prob(observation, rates, **kwargs)
        return jnp.where(observation.valid, pixel, 0.5)

    def log_prob(self, observation, rates, **kwargs):
        masked = jnp.sum(~observation.valid)
        return super().log_prob(observation, rates, **kwargs) + 0.5 * masked


def _masked(detector):
    plan = ox.FramePlan(1.0, 2)
    valid = jnp.array([[[True, False, True]]])
    observation = bound(
        detector,
        [[[2.0, np.nan, 3.0]]],
        plan,
        variance=[[[2.0, np.nan, 3.0]]],
        valid=valid,
    )
    return observation


def _check_masked(cls):
    detector = make_detector(
        cls, shape=(1, 3), backend=make_detector(ox.IdealDetector, shape=(1, 3))
    )
    clean = jnp.array([[[0.25, 0.0, 1.5]]])
    bright = rates([[[-1e-3, 1e12, 1.5]]])
    testing.check_masked_likelihood(detector, _masked(detector), rates, clean, bright)


def test_masked_pixels_counted_in_both_scores_fails():
    _check_masked(ToyDetector)
    with pytest.raises(AssertionError):
        _check_masked(CountsMaskedPixels)


def test_integer_grid_is_bound_in_the_observed_dtype():
    detector = _toy(ToyDetector)
    observation = bound(detector, [[[2.0]]], ox.FramePlan(1.0, 2))
    batch = testing.observations_with_values(observation, jnp.arange(5))
    assert batch.observed.dtype == observation.observed.dtype


def test_array_offset_is_a_concrete_pedestal():
    detector = _toy(ToyDetector)
    kwargs = dict(
        key=jax.random.key(5),
        draw_count=2**17,
        mean_tail_level=1e-6,
        variance_tail_level=1e-6,
    )
    plan = ox.FramePlan(1.0, 2)
    for offset in (0.5, jnp.asarray(0.5)):
        testing.check_draw_moments(
            detector, rates([[[1.8]]]), plan, offset=offset, **kwargs
        )
