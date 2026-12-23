"""Count probabilities and physical frame draws for an EMCCD."""

import math
from itertools import pairwise

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.random import poisson
from scipy.integrate import quad, quad_vec
from scipy.special import i0e, i1e, ndtr
from scipy.stats import binom
from test_detector_head_support import bound, make_detector, rates
from test_error_budget_registry import FRAME_RATES, register

import optixstuff as ox
from optixstuff import testing

pytestmark = [
    vv.case("detector-readout", "code-verification"),
]
FRAME_DECISIONS = {
    lam: register(f"H15-{lam}", tails=2, level=1e-4 / len(FRAME_RATES))
    for lam in FRAME_RATES
}


def _detector(threshold, noise, shape=(1, 1), **kwargs):
    """Express the threshold and output read noise in register gains."""
    gain = 64.0
    return make_detector(
        ox.EMCCDDetector,
        shape,
        em_gain=gain,
        threshold_e=threshold * gain,
        read_noise_e_rms=noise * gain,
        **kwargs,
    )


@pytest.mark.parametrize("frames", [16, 256])
def test_h3_binomial_normalizer(frames):
    """At half occupancy every mass is the integer coefficient times 2^-N."""
    detector = _detector(0.0, 0.0, shape=(1, frames + 1))
    counts = np.arange(frames + 1)
    obs = bound(detector, counts[None, None, :], ox.FramePlan(1.0, frames))
    expected = [
        math.log(math.comb(frames, int(k))) - frames * math.log(2) for k in counts
    ]
    testing.check_pixel_normalization(detector, obs, rates([[[math.log(2)]]]), expected)


def _reference(lam, threshold, noise, tolerance):
    """Integrate the register amplitude and Gaussian read error on the host.

    Summing the Poisson-weighted gamma densities analytically gives the
    modified-Bessel density of positive register outputs. Its atom at zero
    has weight exp(-lam). Differentiating both weights under the integral
    gives the derivative in lam. See Hirsch et al. (2013).

    Args:
        lam: Mean register-input electrons per frame, strictly positive.
        threshold: Threshold in register gains.
        noise: Standard deviation of the output noise in register gains.
        tolerance: Relative tolerance for both adaptive integrations.

    Returns:
        Log probabilities of a count and miss, and their two derivatives.
    """
    # Integrate the rarer event directly in the far tail. This preserves its
    # contribution to the log of the common event, even below one ulp of one.
    count = threshold >= lam

    def read_probability(output):
        if noise == 0:
            return float((output > threshold) == count)
        z = (threshold - output) / noise if count else (output - threshold) / noise
        # Factor out the value at the endpoint to resolve small Gaussian tails.
        a = abs(z)
        scale = math.exp(-0.5 * a**2) / math.sqrt(2 * math.pi)
        if scale == 0.0:
            tail = 0.0
        else:
            integral = quad(
                lambda u: math.exp(-u * (a + 0.5 * u)),
                0,
                np.inf,
                epsabs=0,
                epsrel=tolerance,
            )[0]
            tail = scale * integral
        return tail if z >= 0 else 1.0 - tail

    def integrand(output):
        argument = 2 * math.sqrt(lam * output)
        weight = math.exp(-((math.sqrt(output) - math.sqrt(lam)) ** 2))
        density = weight * math.sqrt(lam / output) * i1e(argument)
        derivative = weight * i0e(argument) - density
        return np.array([density, derivative]) * read_probability(output)

    atom = math.exp(-lam) * read_probability(0.0)
    event = np.array([atom, -atom])
    # With noiseless reads the threshold is a jump, and with noisy reads it
    # locates the transition even when the threshold is many gains above zero.
    edges = [0.0, threshold, np.inf] if threshold > 0 else [0.0, np.inf]
    for lower, upper in pairwise(edges):
        event += quad_vec(
            integrand, lower, upper, epsrel=tolerance, epsabs=1e-300, norm="max"
        )[0]
    probability, derivative = event
    direct = (math.log(probability), derivative / probability)
    complement = (math.log1p(-probability), -derivative / (1 - probability))
    counted, missed = (direct, complement) if count else (complement, direct)
    return np.array([counted[0], missed[0], counted[1], missed[1]])


@eqx.filter_jit
def _log_values_and_derivatives(detector, lam):
    def log_values(value):
        log_p, log_q, failed = detector.count_log_probabilities(value)
        return jnp.stack((log_p, log_q)), failed

    values, derivatives, failed = jax.jvp(
        log_values, (lam,), (jnp.ones_like(lam),), has_aux=True
    )
    return jnp.concatenate((values, derivatives)), failed


@pytest.mark.parametrize("threshold", [0.0, 0.5, 5.0, 50.0])
@pytest.mark.parametrize("noise", [0.0, 0.5, 1.0])
def test_h13_reference_integral(threshold, noise, record_property):
    """Compare both log probabilities and slopes, including the split at zero."""
    detector = _detector(threshold, noise)
    lam = np.array([0.01, 1.0, 2.0])
    observed, failed = _log_values_and_derivatives(detector, jnp.asarray(lam))
    assert not np.any(failed)
    references = [
        np.stack([_reference(x, threshold, noise, tol) for x in lam], axis=-1)
        for tol in (2e-9, 2e-12)
    ]
    coarse, fine = references
    refinement = np.max(np.abs((coarse - fine) / fine))
    assert refinement < detector.accuracy / 10
    errors = np.max(np.abs((observed - fine) / fine), axis=-1)
    record_property("reference_refinement", float(refinement))
    record_property("relative_errors", np.asarray(errors).tolist())
    np.testing.assert_array_less(errors, np.nextafter(detector.accuracy, np.inf))


@pytest.mark.parametrize(
    ("threshold", "noise", "lam", "settings", "failed"),
    [
        (0.0, 0.0, 2.0, {}, False),
        (0.0, 0.0, 720.0, {}, True),
        (50.0, 1.0, 2.0, {}, False),
        (1000.0, 0.0, 20.0, {}, True),
        (5.0, 0.0, 2.0, {"max_electrons": 2}, True),
        (5.0, 1.0, 1.0, {"quadrature_order": 2}, True),
        (0.5, 1.0, 0.01, {"max_electrons": 3}, True),
        (698.0, 0.0, 1e-4, {}, True),
    ],
)
def test_h14_accuracy_status(threshold, noise, lam, settings, failed):
    """Propagate the probability error budget through the public joint score."""
    detector = _detector(threshold, noise, **settings)
    plan = ox.FramePlan(1.0, 8)
    observation = bound(detector, np.array([[[1.0]]]), plan)
    rate = rates(jnp.full((1, 1, 1), lam))
    assert bool(detector.status(observation, rate) & ox.HEAD_ACCURACY) == failed
    score = detector.log_prob(observation, rate)
    assert np.isneginf(score) if failed else np.isfinite(score)


@pytest.mark.parametrize(
    ("frames", "lam", "threshold", "noise"),
    [(64, 2.0, 0.5, 0.25), (1_000_000, 40.0, 0.0, 0.0)],
)
def test_h15_saturated_and_one_miss(frames, lam, threshold, noise, record_property):
    """Check both boundary masses even when the hit probability rounds to one."""
    detector = _detector(threshold, noise, shape=(1, 2))
    observation = bound(
        detector, np.array([[[frames, frames - 1]]]), ox.FramePlan(1.0, frames)
    )
    rate = rates(jnp.full((1, 1, 2), lam))
    log_p, log_q = _reference(lam, threshold, noise, 2e-12)[:2]
    expected = np.array(
        [frames * log_p, math.log(frames) + (frames - 1) * log_p + log_q]
    )
    scores = np.asarray(detector.pixel_log_prob(observation, rate)).ravel()
    error = max(abs(np.expm1(scores - expected)))
    record_property("relative_mass_error", error)
    assert error <= detector.accuracy


@eqx.filter_jit
def _count_simulated_frames(detector, key, lam):
    """Count the frames of a simulated register that pass the threshold."""
    input_key, gain_key, read_key = jax.random.split(key, 3)
    electrons = poisson(input_key, lam)
    output = (
        jax.random.gamma(gain_key, jnp.maximum(electrons, 1), dtype=lam.dtype)
        * detector.em_gain
    )
    noise = jax.random.normal(read_key, shape=lam.shape, dtype=lam.dtype)
    read = detector.read_noise_e_rms * noise
    hits = jnp.where(electrons > 0, output, 0.0) + read > detector.threshold_e
    return hits.sum()


@pytest.mark.slow
@pytest.mark.parametrize("lam", FRAME_RATES)
def test_h15_simulated_count_frequency(lam, record_property):
    """Detect a ten-percent relative shift in either direction with 99% power."""
    detector = _detector(0.5, 0.25)
    frames, chunk = 1_000_000, 25_000
    log_p, _, failed = detector.count_log_probabilities(jnp.asarray(lam))
    assert not bool(failed)
    p = float(jnp.exp(log_p))
    level = FRAME_DECISIONS[lam].tail_level
    lower, upper = int(binom.ppf(level, frames, p)), int(binom.isf(level, frames, p))
    power = min(
        binom.cdf(lower - 1, frames, alt) + binom.sf(upper, frames, alt)
        for alt in (0.9 * p, 1.1 * p)
    )
    assert power >= 0.99
    keys = jax.random.split(
        jax.random.key(1515 + FRAME_RATES.index(lam)), frames // chunk
    )
    lam_image = jnp.full((chunk,), lam)
    counts = sum(int(_count_simulated_frames(detector, key, lam_image)) for key in keys)
    record_property("counts", counts)
    record_property("interval", (lower, upper))
    record_property("power", power)
    assert lower <= counts <= upper


def test_h16_noiseless_limit(record_property):
    """Resolve the zero-output atom under a strict threshold."""
    lam = jnp.array([0.0, 0.01, 0.1, 1.0, 2.0])
    log_p, log_q, failed = _detector(0.0, 0.0).count_log_probabilities(lam)
    assert not np.any(failed)
    expected = -np.expm1(-np.asarray(lam))
    probability = np.exp(np.asarray(log_p))
    np.testing.assert_array_max_ulp(probability, expected, maxulp=8)
    np.testing.assert_array_max_ulp(log_q, -np.asarray(lam), maxulp=8)
    record_property(
        "max_probability_ulps",
        np.max(np.abs(probability - expected) / np.spacing(expected)),
    )
    log_p, log_q, failed = _detector(-0.5, 0.0).count_log_probabilities(lam)
    assert not np.any(failed)
    np.testing.assert_array_equal(log_p, np.zeros(lam.shape))
    assert np.all(np.isneginf(log_q))


def test_h16_gaussian_false_counts_and_monotonicity(record_property):
    """At zero input the read-noise tail alone crosses the threshold."""
    noise = 0.5
    thresholds = np.linspace(0, 2.25, num=10)
    probability = []
    expected = ndtr(-thresholds / noise)
    for threshold in thresholds:
        detector = _detector(threshold, noise)
        log_p, _, failed = detector.count_log_probabilities(jnp.array([0.0, 1.0]))
        assert not np.any(failed)
        probability.append(np.exp(np.asarray(log_p)))
    zero_rate, nonzero_rate = np.transpose(probability)
    # exp(log_p) multiplies the relative error of log_p by |log_p|. The log mass
    # carries at most 2 units in its last place (the tail log and the reference
    # algorithm), so the relative error of p is 2 |log_p| 2**-52 and the spacing
    # of p is at least p 2**-53: 4 |log_p| ulps, plus 4 for exp and the reference.
    bound = 4 * np.abs(np.log(expected)) + 4
    assert np.all(np.abs(zero_rate - expected) <= bound * np.spacing(expected))
    assert np.all(np.diff(nonzero_rate) < 0)
    record_property(
        "max_false_count_ulps",
        np.max(np.abs(zero_rate - expected) / np.spacing(expected)),
    )


def test_noiseless_log_hit_near_saturation():
    """A representable log probability and its slope survive rounded unity."""
    lam = jnp.array([40.0, 100.0])
    values, failed = _log_values_and_derivatives(_detector(0.0, 0.0), lam)
    q = np.exp(-np.asarray(lam))
    assert not np.any(failed)
    np.testing.assert_allclose(values[0], np.log1p(-q), atol=0, rtol=1e-14)
    np.testing.assert_allclose(values[2], q / (1 - q), atol=0, rtol=1e-14)


def test_reverse_score_in_a_rare_resolved_tail():
    """The derivative of a rare hit stays finite in a reverse-mode fit."""
    detector = _detector(400.0, 0.0)
    lam = 0.01
    log_p, _, failed = detector.count_log_probabilities(lam)
    assert not bool(failed)
    derivative = jax.jit(jax.grad(lambda x: detector.count_log_probabilities(x)[0]))(
        lam
    )
    reference = _reference(lam, 400, 0, 2e-12)
    np.testing.assert_allclose(
        [log_p, derivative], reference[[0, 2]], atol=0, rtol=detector.accuracy
    )


def test_observed_curvature_at_faint_positive_rate():
    """The empty-frame score approaches the Poisson-mixture curvature at zero."""
    threshold = 0.5
    detector = _detector(threshold, 0.0, max_electrons=4, quadrature_order=2)
    observation = bound(detector, np.zeros((1, 1, 1)), ox.FramePlan(1.0, 1))
    lam = jnp.asarray(1e-18)

    def score(x):
        return detector.log_prob(observation, rates(x))

    curvature, status = jax.jit(
        lambda x: (jax.hessian(score)(x), detector.status(observation, rates(x)))
    )(lam)
    assert status == 0
    # The first two nonempty registers hit with probabilities h and h * (1+t).
    # Hence p'(0) = h, p''(0) = h * (t-1), and (log(1-p))'' = -p'' - p'^2.
    hit_one = math.exp(-threshold)
    expected = hit_one * (1 - threshold) - hit_one**2
    np.testing.assert_allclose(curvature, expected, rtol=detector.accuracy, atol=0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_subnormal_rate_reports_accuracy_before_summing_components(dtype):
    """Fails if scoring or whitening treats a flushed source as an empty frame."""
    detector = _detector(0.0, 0.0, shape=(1, 3), max_electrons=4, quadrature_order=2)
    plan = ox.FramePlan(1.0, 1)
    observation = bound(detector, np.zeros((1, 1, 3)), plan)
    tiny = dtype(1e-310) if dtype == np.float64 else np.finfo(dtype).smallest_subnormal
    flux = rates(
        np.array([[[0, 0, 1]]], dtype=dtype),
        thermal=jnp.asarray([[[tiny, 0, tiny]]], dtype=dtype),
    )

    @eqx.filter_jit
    def evaluate(flux):
        return (
            detector.status(observation, flux),
            detector.log_prob(observation, flux),
            detector.pixel_log_prob(observation, flux),
            detector.residual(observation, flux),
            *detector.mean_and_variance(flux, plan),
            detector.draw(jax.random.key(0), flux, plan),
        )

    status, joint, pixels, residual, *forward = evaluate(flux)
    assert status == (ox.HEAD_ACCURACY if dtype == np.float64 else 0)
    np.testing.assert_array_equal(residual.status, [[[status, 0, 0]]])
    np.testing.assert_array_equal(
        residual.defined, [[[dtype == np.float32, False, True]]]
    )
    np.testing.assert_array_equal(jnp.isnan(residual.residual), ~residual.defined)
    assert np.isneginf(joint) if dtype == np.float64 else np.isfinite(joint)
    expected = -np.inf if dtype == np.float64 else -float(tiny)
    np.testing.assert_array_equal(pixels, [[[expected, 0.0, -1.0]]])
    for value in forward:
        assert value[0, 0, 1] == 0 and np.isfinite(value[0, 0, 2])
    mean, variance, draw = (value[0, 0, 0] for value in forward)
    if dtype == np.float64:
        assert np.all(np.isnan([mean, variance, draw]))
    else:
        np.testing.assert_array_equal(
            [mean, variance, draw], [float(tiny), float(tiny), 0]
        )
