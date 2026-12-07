"""H2 physical draw moments and the shared error budget."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import norm, poisson
from test_detector_head_support import detector_cases, make_detector, rates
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


@pytest.mark.parametrize(
    ("name", "fields"),
    [
        pytest.param(
            name,
            fields,
            id=name,
            marks=pytest.mark.medium(reason="30 compound Poisson-gamma moment cells")
            if name == "Detector"
            else (),
        )
        for name, fields in DRAW_CASES
    ],
)
def test_h2_physical_draw_moments(name, fields, record_property):
    """Use exact Poisson mean tails and fourth-cumulant variance intervals.

    For the unbiased sample variance, n Var(s^2) is the fourth cumulant plus
    2 n V^2 / (n - 1). Variance and compound-Poisson mean intervals use a
    normal approximation. At the lowest Poisson mean each cell expects over
    1,300 nonzero draws.
    """
    cls = getattr(ox, name)
    plan = ox.FramePlan(1.0, 1.0)
    key = jax.random.key(2700 + [case[0] for case in DRAW_CASES].index(name))
    largest = {"mean": 0.0, "variance": 0.0}
    for field in fields:
        hardware = detector_cases()[cls].copy()
        if field is not None:
            hardware[field] = 1.0 if field == "excess_noise_factor_sq" else 0.0
        detector = make_detector(cls, **hardware)
        for signal in SIGNALS:
            rate = rates([[[signal]]])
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
                discrepancies = {
                    "mean": abs(samples.mean() - mean) / np.sqrt(variance / DRAW_COUNT),
                    "variance": abs(samples.var(ddof=1) - variance)
                    / np.sqrt(
                        cumulant / DRAW_COUNT + 2 * variance**2 / (DRAW_COUNT - 1)
                    ),
                }
                for statistic, sigma in discrepancies.items():
                    decision = H2_DECISIONS[name, field, signal, offset, statistic]
                    if statistic == "mean" and name in (
                        "IdealDetector",
                        "PoissonDetector",
                    ):
                        total = samples.sum() - DRAW_COUNT * (offset or 0.0)
                        law = poisson(DRAW_COUNT * variance)
                        assert (
                            law.ppf(decision.tail_level)
                            <= total
                            <= law.isf(decision.tail_level)
                        ), decision.name
                    else:
                        assert sigma < norm.isf(decision.tail_level), decision.name
                    largest[statistic] = max(largest[statistic], sigma)
    print(f"H2 {name}: max standardized errors {largest}")
    for statistic, sigma in largest.items():
        record_property(f"{name}_{statistic}_max_sigma", sigma)


def test_stochastic_error_budget():
    """All tails share a total level of at most one in a thousand."""
    assert all(decision.tails > 0 for decision in DECISIONS.values())
    assert allocated_level() <= TOTAL_LEVEL
