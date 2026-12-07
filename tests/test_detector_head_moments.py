"""H2 physical draw moments and the shared error budget."""

from math import ceil, floor, isqrt, log2

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import beta, binom, norm, poisson, skellam
from test_detector_head_support import (
    detector_cases,
    emccd_signal_rate,
    make_detector,
    rates,
)
from test_error_budget_registry import (
    DRAW_CASES,
    H2_LEVEL,
    OFFSETS,
    SIGNALS,
    register,
)

import optixstuff as ox

DRAW_COUNT = 2**17
CELL_COUNT = sum(len(fields) for _, fields in DRAW_CASES) * len(SIGNALS) * len(OFFSETS)
H2_DECISIONS = {
    (name, field, signal, offset, statistic): register(
        f"H2 {name} {field} {signal} {offset} {statistic}",
        tails=2,
        level=H2_LEVEL / (2 * CELL_COUNT),
    )
    for name, fields in DRAW_CASES
    for field in fields
    for signal in SIGNALS
    for offset in OFFSETS
    for statistic in ("mean", "variance")
}


@eqx.filter_jit
def _draws(detector, key, rate, plan, offset, variance):
    keys = jax.random.split(key, DRAW_COUNT)
    return jax.vmap(
        lambda subkey: detector.draw(
            subkey, rate, plan, offset=offset, variance=variance
        )
    )(keys).reshape(-1)


def compound_poisson_fourth_cumulant(shot_mean, excess_noise_factor_sq):
    """Compound-Poisson cumulant equals rate times the fourth raw gain moment."""
    theta = excess_noise_factor_sq - 1
    return shot_mean * (1 + theta) * (1 + 2 * theta) * (1 + 3 * theta)


def _fourth_cumulant(name, hardware, shot_mean):
    if name in ("IdealDetector", "PoissonDetector"):
        return shot_mean
    if name == "Detector":
        return compound_poisson_fourth_cumulant(
            shot_mean, hardware["excess_noise_factor_sq"]
        )
    return 0.0


def _check_discrete_mean(samples, mean, offset, binomial_frames, decision):
    """Check the exact total against the reported offset-inclusive mean."""
    n = samples.size
    count_mean = mean - offset
    assert count_mean >= 0, (decision.name, mean, offset)
    law = (
        poisson(n * count_mean)
        if binomial_frames is None
        else binom(n * binomial_frames, count_mean / binomial_frames)
    )
    lower, upper = law.ppf(decision.tail_level), law.isf(decision.tail_level)
    total = samples.sum() - n * offset
    assert lower <= total <= upper, (decision.name, lower, total, upper)
    return max(law.mean() - lower, upper - law.mean()) / law.std()


def test_poisson_mean_includes_offset(monkeypatch):
    """A detector omitting the pedestal from its mean used to pass H2."""
    detector = make_detector(ox.IdealDetector)
    offset = 3.0
    rate, plan = rates([[[1.0]]]), ox.FramePlan(1.0, 1)
    keys = jax.random.split(jax.random.key(0), 256)
    samples = np.asarray(
        jax.vmap(lambda k: detector.draw(k, rate, plan, offset=offset))(keys)
    ).ravel()
    monkeypatch.setattr(
        ox.IdealDetector, "mean_and_variance", lambda *args, **kwargs: (1.0, 1.0)
    )
    mean, variance = detector.mean_and_variance(rate, plan, offset=offset)
    decision = H2_DECISIONS["IdealDetector", None, 1.0, offset, "mean"]
    old_law = poisson(samples.size * variance)
    total = samples.sum() - samples.size * offset
    assert old_law.ppf(decision.tail_level) <= total <= old_law.isf(decision.tail_level)
    with pytest.raises(AssertionError, match="H2 IdealDetector"):
        _check_discrete_mean(samples, mean, offset, None, decision)
    # A feasible but incorrect reported count mean must also fail the total test.
    with pytest.raises(AssertionError, match="H2 IdealDetector"):
        _check_discrete_mean(samples, offset + 2, offset, None, decision)


def _block_variance_cdf(variance, frames, pairs, limit):
    """CDF of the sum of squared differences of independent pairs, up to limit.

    A Poisson difference is Skellam. For binomial draws the difference PMF is
    the autocorrelation of the count PMF, invariant under p -> 1-p. Thus the
    reported variance alone specifies either null law. All powers are ordinary
    linear convolutions. Nonnegative squares above the cutoff cannot contribute
    to any retained coefficient, so truncation introduces zero tail error.
    """
    d = np.arange(isqrt(limit) + 1)
    if frames is None:
        mass = skellam.pmf(d, variance, variance)
    else:
        q = variance / frames  # p * (1 - p)
        assert 0 < q <= 0.25
        p = 2 * q / (1 + np.sqrt(1 - 4 * q))
        counts = binom.pmf(np.arange(frames + 1), frames, p)
        mass = np.correlate(counts, counts, mode="full")[frames:]
        d = d[: frames + 1]
        mass = mass[: d.size]
    square = np.zeros(limit + 1)
    square[d**2] = mass
    square[1:] *= 2  # Either sign gives the same positive square.
    for _ in range(pairs.bit_length() - 1):
        square = np.convolve(square, square)[: limit + 1]
    return np.minimum(np.cumsum(square), 1.0)


def _discrete_variance_interval(variance, frames, tail_level):
    """Calibrate the lower median of independent block variance estimates.

    Each pair contributes (X-Y)^2/2, an unbiased variance estimate. Group
    enough pairs to expect at least eight squared-difference units per block
    at low rates. For block CDF F, the kth order statistic is <= x exactly
    when Binomial(blocks, F(x)) >= k. Inverting these discrete tails gives
    inclusive integer endpoints. A gain error multiplying variance by f
    multiplies every squared difference by f, including for binomial counts.
    """
    pairs = 1 << max(3, ceil(log2(4 / variance)))
    blocks = DRAW_COUNT // (2 * pairs)
    rank = blocks // 2
    limit = ceil(8 * pairs * variance) + 16
    cdf = _block_variance_cdf(variance, frames, pairs, limit)
    order = beta(rank, blocks - rank + 1)
    lower, upper = np.searchsorted(cdf, [order.ppf(tail_level), order.isf(tail_level)])
    assert 0 < lower <= upper and 2 * upper <= limit

    def rejection_tails(factor):
        below = cdf[ceil(lower / factor) - 1]
        within_upper = cdf[floor(upper / factor)]
        return binom.sf(rank - 1, blocks, below), binom.cdf(
            rank - 1, blocks, within_upper
        )

    null = rejection_tails(1.0)
    assert max(null) <= tail_level, (variance, null)
    powers = tuple(sum(rejection_tails(factor)) for factor in (0.5, 2.0))
    assert min(powers) >= 0.99, (variance, powers)
    return pairs, rank, lower, upper, null, powers


def _check_discrete_variance(samples, variance, frames, decision):
    pairs, rank, lower, upper, _, powers = _discrete_variance_interval(
        variance, frames, decision.tail_level
    )
    differences = samples[::2] - samples[1::2]
    blocks = (differences**2).reshape(-1, pairs).sum(axis=1)
    observed = np.partition(blocks, rank - 1)[rank - 1]
    assert lower <= observed <= upper, (decision.name, lower, observed, upper)
    return min(powers)


@pytest.mark.parametrize("variance", [0.01, 100.5])
def test_discrete_variance_operating_characteristics(variance):
    """Check both gain errors and genuine Poisson rate changes at the endpoints."""
    level = H2_DECISIONS["IdealDetector", None, 0.01, None, "variance"].tail_level
    pairs, rank, lower, upper, null, powers = _discrete_variance_interval(
        variance, None, level
    )
    print(f"Poisson variance {variance}: null tails {null}, gain powers {powers}")
    blocks = DRAW_COUNT // (2 * pairs)
    for factor in (0.5, 2.0):
        cdf = _block_variance_cdf(factor * variance, None, pairs, upper)
        power = binom.sf(rank - 1, blocks, cdf[lower - 1]) + binom.cdf(
            rank - 1, blocks, cdf[upper]
        )
        print(f"Poisson rate factor {factor}: power {power:.16g}")
        assert power >= 0.99


@pytest.mark.slow(reason="131,072 independent exposures for each noise and signal cell")
@pytest.mark.parametrize(
    ("name", "fields"),
    [
        pytest.param(
            name,
            fields,
            id=name,
            marks=pytest.mark.float64_only(reason="EMCCD probabilities require float64")
            if name == "EMCCDDetector"
            else (),
        )
        for name, fields in DRAW_CASES
    ],
)
def test_h2_physical_draw_moments(name, fields, record_property):
    """Check count laws with exact tails and analog moments with cumulant SEs.

    For the unbiased sample variance, n Var(s^2) is the fourth cumulant plus
    2 n V^2 / (n - 1). Cantelli bounds power for the normal intervals against
    a translation of 0.1 population SD or a gain scaling variance by 0.5 or 2.
    """
    cls = getattr(ox, name)
    frames = 256 if name == "EMCCDDetector" else 1
    plan = ox.FramePlan(1.0, frames)
    key = jax.random.key(2700 + [case[0] for case in DRAW_CASES].index(name))
    largest = {"mean": 0.0, "variance": 0.0}
    least_power = 1.0
    for field in fields:
        hardware = detector_cases()[cls].copy()
        if field is not None:
            hardware[field] = 1.0 if field == "excess_noise_factor_sq" else 0.0
        detector = make_detector(cls, **hardware)
        for signal in SIGNALS:
            source = (
                emccd_signal_rate(detector, signal, frames)
                if name == "EMCCDDetector"
                else signal
            )
            rate = rates([[[source]]])
            delivered = (
                jnp.full((1, 1, 1), 2.25)
                if name == "DeliveredVarianceDetector"
                else None
            )
            shot_mean = (
                signal
                + hardware.get("dark_current_e_per_pixel_s", 0)
                + hardware.get("clock_induced_charge_e_per_pixel_frame", 0)
            )
            cumulant = _fourth_cumulant(name, hardware, shot_mean)
            for offset in OFFSETS:
                key, subkey = jax.random.split(key)
                electronic = offset  # a Python float stays concrete for count laws
                moments = detector.mean_and_variance(
                    rate, plan, offset=electronic, variance=delivered
                )
                mean, variance = (float(value.item()) for value in moments)
                samples = np.asarray(
                    _draws(detector, subkey, rate, plan, electronic, delivered),
                    dtype=np.float64,
                )
                if name == "EMCCDDetector":
                    probability = (mean - (offset or 0.0)) / frames
                    cumulant = variance * (1 - 6 * probability * (1 - probability))
                variance_se = np.sqrt(
                    cumulant / DRAW_COUNT + 2 * variance**2 / (DRAW_COUNT - 1)
                )
                discrepancies = {
                    "mean": abs(samples.mean() - mean) / np.sqrt(variance / DRAW_COUNT),
                    "variance": abs(samples.var(ddof=1) - variance) / variance_se,
                }
                for statistic, sigma in discrepancies.items():
                    decision = H2_DECISIONS[name, field, signal, offset, statistic]
                    critical = norm.isf(decision.tail_level)
                    largest[statistic] = max(largest[statistic], sigma)
                    if name in ("IdealDetector", "PoissonDetector", "EMCCDDetector"):
                        count_frames = frames if name == "EMCCDDetector" else None
                        if statistic == "variance":
                            power = _check_discrete_variance(
                                samples, variance, count_frames, decision
                            )
                            least_power = min(least_power, power)
                            continue
                        critical = _check_discrete_mean(
                            samples, mean, offset or 0.0, count_frames, decision
                        )
                    else:
                        assert sigma < critical, decision.name
                    if statistic == "mean":
                        gap = 0.1 * np.sqrt(DRAW_COUNT) - critical
                    else:
                        gap = min(
                            (abs(factor - 1) * variance / variance_se - critical)
                            / factor
                            for factor in (0.5, 2.0)
                        )
                    # Gap is measured from the acceptance boundary, in units
                    # of the alternative's standard error.
                    power = 1 - 1 / (1 + max(gap, 0.0) ** 2)
                    assert power >= 0.99, (decision.name, power)
                    least_power = min(least_power, power)
    print(f"H2 {name}: max standardized errors {largest}")
    record_property("minimum_power", least_power)
    for statistic, sigma in largest.items():
        record_property(f"{name}_{statistic}_max_sigma", sigma)
