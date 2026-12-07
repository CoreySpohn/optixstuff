"""H2 physical draw moments and the shared error budget."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import binom, poisson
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
from optixstuff import testing
from optixstuff.testing import (
    compound_poisson_fourth_cumulant as compound_poisson_fourth_cumulant,
)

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


def _fourth_cumulant(name, hardware, shot_mean):
    if name in ("IdealDetector", "PoissonDetector"):
        return shot_mean
    if name == "Detector":
        return compound_poisson_fourth_cumulant(
            shot_mean, hardware["excess_noise_factor_sq"]
        )
    return 0.0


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
        testing.check_count_draw_mean(
            samples, mean, offset, tail_level=decision.tail_level, label=decision.name
        )
    # A feasible but incorrect reported count mean must also fail the total test.
    with pytest.raises(AssertionError, match="H2 IdealDetector"):
        testing.check_count_draw_mean(
            samples,
            offset + 2,
            offset,
            tail_level=decision.tail_level,
            label=decision.name,
        )


@pytest.mark.parametrize("variance", [0.01, 100.5])
def test_discrete_variance_operating_characteristics(variance):
    """Check both gain errors and genuine Poisson rate changes at the endpoints."""
    level = H2_DECISIONS["IdealDetector", None, 0.01, None, "variance"].tail_level
    pairs, rank, lower, upper, null, powers = testing.count_draw_variance_interval(
        variance, None, level, draw_count=DRAW_COUNT
    )
    print(f"Poisson variance {variance}: null tails {null}, gain powers {powers}")
    blocks = DRAW_COUNT // (2 * pairs)
    for factor in (0.5, 2.0):
        cdf = testing.count_pair_square_sum_cdf(factor * variance, None, pairs, upper)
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
                mean_decision = H2_DECISIONS[name, field, signal, offset, "mean"]
                variance_decision = H2_DECISIONS[
                    name, field, signal, offset, "variance"
                ]
                errors, power = testing.check_draw_moments(
                    detector,
                    rate,
                    plan,
                    key=subkey,
                    draw_count=DRAW_COUNT,
                    mean_tail_level=mean_decision.tail_level,
                    variance_tail_level=variance_decision.tail_level,
                    fourth_cumulant=cumulant,
                    offset=offset,
                    variance=delivered,
                    binomial_frames=frames if name == "EMCCDDetector" else None,
                    label=f"{name} {field} {signal} {offset}",
                )
                for statistic, sigma in errors.items():
                    largest[statistic] = max(largest[statistic], sigma)
                least_power = min(least_power, power)
    print(f"H2 {name}: max standardized errors {largest}")
    record_property("minimum_power", least_power)
    for statistic, sigma in largest.items():
        record_property(f"{name}_{statistic}_max_sigma", sigma)
