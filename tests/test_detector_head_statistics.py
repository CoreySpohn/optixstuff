"""Calibration of detector draws and expected information at fixed rates."""

import csv

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import cumulative_simpson
from scipy.stats import beta, binom
from test_detector_head_moments import DRAW_CASES, SIGNALS
from test_detector_head_support import (
    bound,
    detector_cases,
    emccd_signal_rate,
    make_detector,
    rates,
)
from test_error_budget_registry import register

import optixstuff as ox

pytestmark = [
    pytest.mark.slow(reason="independent repeated-exposure sampling"),
    pytest.mark.float64_only(reason="bound detector scores require float64"),
]

PIT_COUNT = 2**14
RATIO_COUNT = 2**17
BATCH_COUNT = 33
BATCH_SIZE = 2048

EXACT_NAMES = tuple(name for name, _ in DRAW_CASES if getattr(ox, name).law == "exact")
DISCRETE = {"IdealDetector", "PoissonDetector", "EMCCDDetector"}
PIT_CELLS = [
    (name, field, signal)
    for name, fields in DRAW_CASES
    if name in EXACT_NAMES
    for field in fields
    for signal in SIGNALS
]
PIT_DECISIONS = {
    cell: register(f"H4 {cell}", level=2e-4 / len(PIT_CELLS), tails=2)
    for cell in PIT_CELLS
}
NEGATIVE_CONTROL = register("H5 analog PIT at two electrons", level=5e-5, tails=2)
# The two discrete-pixel rates have three distinct covariance entries.
# The Gaussian rates and offsets have ten.
COVARIANCE_ENTRIES = [
    (name, i, j)
    for name in EXACT_NAMES
    for i, j in zip(*np.triu_indices(2 if name in DISCRETE else 4), strict=True)
]
COVARIANCE_DECISIONS = {
    (name, i, j): register(
        f"H8 {name} {i} {j}", level=2.5e-4 / len(COVARIANCE_ENTRIES), tails=2
    )
    for name, i, j in COVARIANCE_ENTRIES
}


def _hardware(cls, field=None):
    hardware = detector_cases()[cls].copy()
    if field is not None:
        hardware[field] = 1.0 if field == "excess_noise_factor_sq" else 0.0
    return hardware


def _exposure(name, base, plan, field=None, hardware=None):
    cls = getattr(ox, name)
    detector = make_detector(
        cls,
        (1, len(base)),
        **(_hardware(cls, field) if hardware is None else hardware),
    )
    image = jnp.asarray(base).reshape(1, 1, -1)
    variance = (
        jnp.full_like(image, 2.25) if name == "DeliveredVarianceDetector" else None
    )
    observation = bound(detector, jnp.zeros_like(image), plan, variance=variance)
    return detector, observation, rates(image)


@eqx.filter_jit
def _draw(detector, obs, rate, key, count):
    return jax.vmap(lambda k: detector.draw(k, rate, obs.plan, variance=obs.variance))(
        jax.random.split(key, count)
    )


@eqx.filter_jit
def _log_densities(detector, obs, rate, grid):
    def score(row):
        sample = eqx.tree_at(lambda x: x.observed, obs, row)
        return detector.pixel_log_prob(sample, rate)

    return jax.vmap(score)(grid)


def _pit(detector, obs, rate, key, discrete):
    """Evaluate each null CDF from the public pixel mass or density."""
    draw_key, jitter_key = jax.random.split(key)
    samples = np.asarray(_draw(detector, obs, rate, draw_key, PIT_COUNT))
    size = samples.shape[-1]
    samples = samples.reshape(PIT_COUNT, size)
    mean, variance = detector.mean_and_variance(rate, obs.plan, variance=obs.variance)
    if discrete:
        # All PMFs below a realized count must contribute to its transform.
        endpoint = (
            int(obs.plan.n_frames.item())
            if detector.observable == "counted frame"
            else int(samples.max())
        )
        knots = np.broadcast_to(np.arange(endpoint + 1)[:, None], (endpoint + 1, size))
        assert np.all(
            (samples >= 0) & (samples <= endpoint) & (samples == np.floor(samples))
        )
    else:
        z = np.linspace(-12, 12, 4097)[:, None]
        knots = np.asarray(mean).reshape(1, -1) + z * np.sqrt(variance).reshape(1, -1)
    density = np.exp(
        _log_densities(detector, obs, rate, jnp.asarray(knots)[:, None, None, :])
    ).reshape(knots.shape)
    if discrete:
        lower = np.vstack((np.zeros(size), np.cumsum(density, axis=0)[:-1]))
        gathered = samples.astype(int), np.arange(size)
        jitter = np.asarray(jax.random.uniform(jitter_key, samples.shape))
        return lower[gathered] + jitter * density[gathered]
    cdf = cumulative_simpson(density, x=knots, axis=0, initial=0)
    return np.column_stack(
        [np.interp(samples[:, i], knots[:, i], cdf[:, i]) for i in range(size)]
    )


def _uniformity(pit, decision, separation):
    """Bound both KS tails and power at a fixed alternative CDF separation.

    The Dvoretzky-Kiefer-Wolfowitz inequality controls the null KS distance.
    At the point of separation, Hoeffding's one-sided bound controls the miss
    probability. The 2e-6 allowance covers interpolation of the Gaussian CDF:
    linear interpolation error <= max(abs(Phi'')) * (24/4096)**2 / 8,
    with negligible normal tails and fourth-order integration error.
    """
    count = len(pit)
    ordered = np.sort(pit)
    upper = np.arange(1, count + 1) / count
    distance = max(np.max(upper - ordered), np.max(ordered - (upper - 1 / count)))
    accuracy = 2e-6
    critical = np.sqrt(-np.log(decision.tail_level) / (2 * count)) + accuracy
    gap = max(0.0, separation - accuracy - critical)
    miss_bound = np.exp(-2 * count * gap**2)
    assert 1.0 - miss_bound >= 0.99, (decision.name, miss_bound)
    return distance, critical, miss_bound


@pytest.mark.parametrize("name", EXACT_NAMES)
@vv.case("detector-readout", "code-verification")
def test_h4_randomized_pit(name, record_property):
    """Each exact-law PIT detects a CDF discrepancy of at least 0.05."""
    fields = dict(DRAW_CASES)[name]
    frames = 256 if name == "EMCCDDetector" else 1
    plan = ox.FramePlan(1.0, frames)
    key = jax.random.key(4100 + EXACT_NAMES.index(name))
    largest, largest_miss = 0.0, 0.0
    for field in fields:
        detector, obs, rate = _exposure(name, SIGNALS, plan, field)
        if name == "EMCCDDetector":
            rate = rates([[[emccd_signal_rate(detector, s, frames) for s in SIGNALS]]])
        assert detector.law == "exact" and detector.status(obs, rate) == 0
        key, subkey = jax.random.split(key)
        transforms = _pit(detector, obs, rate, subkey, name in DISCRETE)
        for signal, pit in zip(SIGNALS, transforms.T, strict=True):
            decision = PIT_DECISIONS[name, field, signal]
            distance, critical, miss_bound = _uniformity(pit, decision, 0.05)
            assert distance <= critical, (decision.name, distance, critical)
            largest, largest_miss = (
                max(largest, distance),
                max(largest_miss, miss_bound),
            )
    print(f"H4 {name}: max KS {largest:.5f}, miss probability <= {largest_miss:.3g}")
    record_property("max_ks", largest)
    record_property("miss_probability_bound", largest_miss)


@vv.case("detector-readout", "code-verification")
def test_h5_moment_matched_negative_control(record_property):
    """At two electrons the analog zero-count atom has probability exp(-2).

    A continuous Gaussian CDF differs from a CDF with that jump by at least
    half the jump at one side of zero, even with continuous gamma gain.
    """
    detector, obs, rate = _exposure(
        "Detector",
        (2.0,),
        ox.FramePlan(1.0, 1),
        hardware={"excess_noise_factor_sq": 1.4},
    )
    pit = _pit(detector, obs, rate, jax.random.key(5207), discrete=False).ravel()
    distance, critical, miss_bound = _uniformity(pit, NEGATIVE_CONTROL, np.exp(-2) / 2)
    assert distance > critical
    print(
        f"H5 KS {distance:.5f} > {critical:.5f}, miss probability <= {miss_bound:.3g}"
    )
    record_property("ks", distance)
    record_property("miss_probability_bound", miss_bound)


@eqx.filter_jit
def _scores(detector, obs, rate, samples):
    """Differentiate the joint score of each separate exposure."""

    def score(image, offset, draw):
        y = eqx.tree_at(lambda x: x.observed, obs, draw.astype(image.dtype))
        r = eqx.tree_at(lambda x: x.planet, rate, image)
        # A count law has no free offset: its score is flat in it.
        return detector.log_prob(y, r, offset=None if detector.count_law else offset)

    return jax.vmap(jax.grad(score, argnums=(0, 1)), in_axes=(None, None, 0))(
        rate.planet, jnp.zeros_like(rate.planet), samples
    )


@eqx.filter_jit
def _information_matrix(detector, obs, rate):
    info = detector.information(obs, rate)
    shape = rate.planet.shape
    basis = jnp.eye(2 * rate.planet.size)

    def column(vector):
        d_rate, d_offset = vector.reshape(2, *shape)
        if detector.count_law:
            # No offset block: the offset rows and columns are zero.
            rate_part, _ = info.product(d_rate)
            return jnp.stack((rate_part, jnp.zeros_like(rate_part))).ravel()
        return jnp.stack(info.product(d_rate, d_offset)).ravel()

    return jax.vmap(column)(basis).T


@pytest.mark.parametrize("name", EXACT_NAMES)
@vv.case("detector-readout", "code-verification")
def test_h8_score_covariance(name, record_property):
    """Compare the full rate and regular offset covariance to information.

    For each covariance entry Cij the unbiased batch covariance has variance
    <= Cii*Cjj*(15 + 2/(n-1))/n, by Cauchy-Schwarz and marginal kurtoses
    <= 15. Gaussian scores are linear plus quadratic in a standard normal
    variate. Poisson and binomial scores are affine in their count. Batches
    are independent, so Cantelli's inequality on each side followed by a
    binomial majority bound gives a finite-sample interval for their median.
    """
    detector, obs, rate = _exposure(name, (1.5, 3.0), ox.FramePlan(0.25, 4))
    assert detector.status(obs, rate) == 0
    if name in DISCRETE:
        _, var = detector.mean_and_variance(rate, obs.plan)
        # Poisson kurtosis = 3 + 1/var; binomial kurtosis is no larger.
        assert np.all(3 + 1 / np.asarray(var) <= 15)
    samples = _draw(
        detector,
        obs,
        rate,
        jax.random.key(8201 + EXACT_NAMES.index(name)),
        BATCH_COUNT * BATCH_SIZE,
    )
    rate_score, offset_score = _scores(detector, obs, rate, samples)
    scores = np.column_stack(
        [x.reshape(len(samples), -1) for x in (rate_score, offset_score)]
    )
    dimension = 2 if name in DISCRETE else 4
    expected = np.asarray(_information_matrix(detector, obs, rate))[
        :dimension, :dimension
    ]
    batches = scores[:, :dimension].reshape(BATCH_COUNT, BATCH_SIZE, dimension)
    observed = np.median([np.cov(batch.T) for batch in batches], axis=0)
    sigma_bound = np.sqrt((15 + 2 / (BATCH_SIZE - 1)) / BATCH_SIZE)
    majority = BATCH_COUNT // 2 + 1
    worst, least_power = 0.0, 1.0
    for i, j in zip(*np.triu_indices(dimension), strict=True):
        decision = COVARIANCE_DECISIONS[name, i, j]
        q = beta.ppf(decision.tail_level, majority, BATCH_COUNT - majority + 1)
        radius = np.sqrt(1 / q - 1) * sigma_bound
        scale = np.sqrt(expected[i, i] * expected[j, j])
        error = abs(observed[i, j] - expected[i, j]) / scale
        assert error <= radius, (decision.name, error, radius)
        # Against an information entry wrong by half a physical SD product,
        # allowing its reported diagonal scales to be as much as 50% high.
        gap = 0.5 - 1.5 * radius
        assert gap > 0
        miss_one = sigma_bound**2 / (sigma_bound**2 + gap**2)
        power = binom.cdf(majority - 1, BATCH_COUNT, miss_one)
        assert power >= 0.99
        worst, least_power = max(worst, error), min(least_power, power)
    print(f"H8 {name}: max scaled error {worst:.5f}, power >= {least_power:.9f}")
    record_property("max_normalized_covariance_error", worst)
    record_property("minimum_power", least_power)


def test_h9_physical_score_covariance_table(tmp_path, record_property):
    """Record the draw-to-model ratio on each rate diagonal without a cutoff."""
    path = tmp_path / "detector-score-covariance.csv"
    key = jax.random.key(9206)
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "detector",
                "disabled_field",
                "signal_e",
                "score_variance",
                "model_information",
                "ratio",
            )
        )
        for name in ("Detector", "GaussianDetector"):
            for field in dict(DRAW_CASES)[name]:
                detector, obs, rate = _exposure(
                    name, SIGNALS, ox.FramePlan(1.0, 1), field
                )
                key, subkey = jax.random.split(key)
                samples = _draw(detector, obs, rate, subkey, RATIO_COUNT)
                scores, _ = _scores(detector, obs, rate, samples)
                covariance = (
                    np.asarray(scores).reshape(RATIO_COUNT, -1).var(axis=0, ddof=1)
                )
                diagonal = np.diag(_information_matrix(detector, obs, rate))[
                    : len(SIGNALS)
                ]
                for signal, observed, model in zip(
                    SIGNALS, covariance, diagonal, strict=True
                ):
                    writer.writerow(
                        (
                            name,
                            field or "none",
                            signal,
                            observed,
                            model,
                            observed / model,
                        )
                    )
                print(f"H9 {name} {field}: {covariance / diagonal}")
    record_property("score_covariance_csv", str(path))
