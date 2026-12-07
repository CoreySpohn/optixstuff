"""H2 physical draw moments and the shared error budget."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import binom, norm, poisson
from test_detector_head_support import (
    detector_cases,
    emccd_signal_rate,
    make_detector,
    rates,
)
from test_error_budget_registry import (
    DECISIONS,
    H2_LEVEL,
    TOTAL_LEVEL,
    allocated_level,
    register,
)

import optixstuff as ox

SIGNALS = (0.01, 1.0, 100.0)
OFFSETS = (None, 3.0)
DRAW_COUNT = 2**17
DRAW_CASES = (
    ("IdealDetector", (None,)),
    (
        "PoissonDetector",
        (None, "dark_current_e_per_pixel_s", "clock_induced_charge_e_per_pixel_frame"),
    ),
    (
        "Detector",
        (
            None,
            "dark_current_e_per_pixel_s",
            "clock_induced_charge_e_per_pixel_frame",
            "read_noise_e_rms",
            "excess_noise_factor_sq",
        ),
    ),
    (
        "GaussianDetector",
        (
            None,
            "dark_current_e_per_pixel_s",
            "clock_induced_charge_e_per_pixel_frame",
            "read_noise_e_rms",
            "excess_noise_factor_sq",
        ),
    ),
    ("DeliveredVarianceDetector", (None,)),
    (
        "EMCCDDetector",
        (
            None,
            "dark_current_e_per_pixel_s",
            "clock_induced_charge_e_per_pixel_frame",
            "read_noise_e_rms",
        ),
    ),
)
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


def _fourth_cumulant(name, hardware, shot_mean):
    if name in ("IdealDetector", "PoissonDetector"):
        return shot_mean
    if name == "Detector":
        theta = hardware["excess_noise_factor_sq"] - 1
        # Compound Poisson cumulant: lambda times the fourth raw gain moment.
        return shot_mean * (1 + theta) * (1 + 2 * theta) * (1 + 3 * theta)
    return 0.0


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
    """Use exact discrete mean tails and fourth-cumulant variance intervals.

    For the unbiased sample variance, n Var(s^2) is the fourth cumulant plus
    2 n V^2 / (n - 1). Variance and compound-Poisson mean intervals use a
    normal approximation. At the lowest Poisson mean each cell expects over
    1,300 nonzero draws. Power is bounded with Cantelli's inequality against
    a location error of +/-0.1 population standard deviations and against a
    gain error that doubles or halves the population variance. A translation
    preserves the standard error of the mean. Scaling the variance scales
    the standard error of the unbiased variance estimate by the same factor.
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
                electronic = None if offset is None else jnp.asarray(offset)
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
                    if statistic == "mean" and name in (
                        "IdealDetector",
                        "PoissonDetector",
                        "EMCCDDetector",
                    ):
                        total = samples.sum() - DRAW_COUNT * (offset or 0.0)
                        law = (
                            binom(DRAW_COUNT * frames, probability)
                            if name == "EMCCDDetector"
                            else poisson(DRAW_COUNT * variance)
                        )
                        lower = law.ppf(decision.tail_level)
                        upper = law.isf(decision.tail_level)
                        assert lower <= total <= upper, decision.name
                        center = law.mean()
                        critical = max(center - lower, upper - center) / law.std()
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
                    largest[statistic] = max(largest[statistic], sigma)
    print(f"H2 {name}: max standardized errors {largest}")
    record_property("minimum_power", least_power)
    for statistic, sigma in largest.items():
        record_property(f"{name}_{statistic}_max_sigma", sigma)


def test_stochastic_error_budget():
    """All tails share a total level of at most one in a thousand."""
    assert all(decision.tails > 0 for decision in DECISIONS.values())
    assert allocated_level() <= TOTAL_LEVEL
