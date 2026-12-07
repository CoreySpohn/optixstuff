"""H6 and H7 expected information of the bound scoring law."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_detector_head_support import (
    DOCUMENTED,
    PENDING,
    bound,
    detector_cases,
    make_detector,
    rates,
)

import optixstuff as ox

pytestmark = pytest.mark.float64_only(reason="expected information uses float64")
NAMES = sorted(DOCUMENTED - PENDING)


def _case(name):
    cls = getattr(ox, name)
    hardware = detector_cases()[cls]
    if name == "EMCCDDetector":
        # In the strict zero-threshold limit, any input electron is counted.
        hardware = hardware | dict(read_noise_e_rms=0.0, threshold_e=0.0)
    detector = make_detector(cls, (2, 3), **hardware)
    plan = ox.FramePlan(0.75, 4)
    base = np.linspace(0.2, 1.8, 6).reshape(1, 2, 3)
    valid = (
        np.random.default_rng(614)
        .permutation([True, True, True, True, False, False])
        .reshape(base.shape)
    )
    delivered = np.linspace(1.3, 2.9, base.size).reshape(base.shape)
    obs = bound(
        detector, np.full(base.shape, 2.0), plan, variance=delivered, valid=valid
    )
    return detector, obs, base, hardware


def _dense_from_law(name, observation, base, hardware):
    """Build the retained covariance, mean Jacobian and covariance derivatives."""
    valid = np.asarray(observation.valid).ravel()
    size = valid.size
    selection = np.eye(size)[valid]
    zeros = np.zeros_like(selection)
    time, frames = 3.0, 4
    intensity = (
        base.ravel()[valid] + hardware.get("dark_current_e_per_pixel_s", 0)
    ) * time + hardware.get("clock_induced_charge_e_per_pixel_frame", 0) * frames
    if name in ("PoissonDetector", "IdealDetector"):
        jac = np.column_stack((time * selection, zeros))
        return (jac.T / intensity) @ jac, intensity.max() / intensity.min()
    if name == "EMCCDDetector":
        lam = intensity / frames
        missed = np.exp(-lam)
        counted = -np.expm1(-lam)
        # Fisher metric of N Bernoulli trials with d p / d rate = t_frame * q.
        jac = np.column_stack(((time / frames) * missed[:, None] * selection, zeros))
        covariance = counted * missed / frames
        return (jac.T / covariance) @ jac, covariance.max() / covariance.min()
    if name == "DeliveredVarianceDetector":
        jac = np.column_stack((selection, selection))
        covariance = np.diag(np.asarray(observation.variance).ravel()[valid])
        d_covariance = np.zeros((2 * size, valid.sum(), valid.sum()))
    else:
        f2 = hardware["excess_noise_factor_sq"]
        jac = np.column_stack((time * selection, selection))
        covariance = np.diag(
            f2 * intensity + frames * hardware["read_noise_e_rms"] ** 2
        )
        d_covariance = np.stack(
            [np.diag(row) for row in np.column_stack((f2 * time * selection, zeros)).T]
        )
    precision = np.linalg.inv(covariance)
    whitened = precision @ d_covariance
    dense = jac.T @ precision @ jac + 0.5 * np.einsum("iab,jba->ij", whitened, whitened)
    return dense, np.linalg.cond(covariance)


@pytest.mark.parametrize("name", NAMES)
def test_h6_dense_expected_information(name, record_property):
    """Use the dense law on the retained covariance and mixed image directions."""
    detector, observation, base, hardware = _case(name)
    counts = detector.count_law
    information = detector.information(
        observation, rates(base), offset=None if counts else 1.0
    )
    size = base.size
    basis = np.eye(2 * size)
    rng = np.random.default_rng(615)
    directions = np.vstack((basis, rng.normal(size=(3, 2 * size))))

    def product(direction):
        d_rate, d_offset = direction.reshape((2, *base.shape))
        if counts:
            # A count law has no offset block: the direction is refused, and
            # the dense reference has zero offset rows and columns.
            rate_part, none = information.product(d_rate)
            assert none is None
            return jnp.stack((rate_part, jnp.zeros_like(rate_part))).ravel()
        return jnp.stack(information.product(d_rate, d_offset)).ravel()

    result = np.asarray(jax.jit(jax.vmap(product))(directions))
    dense, condition = _dense_from_law(name, observation, base, hardware)
    reference = directions @ dense
    # Inversion and contraction on the retained covariance, bounded by its
    # condition number, with room for the rate and offset contractions.
    tolerance = 32 * condition * np.finfo(np.float64).eps
    scale = np.linalg.norm(dense, ord=np.inf)
    error = np.max(np.abs(result - reference)) / scale
    assert error <= tolerance
    print(f"H6 {name}: scaled error {error:.3g}, covariance condition {condition:.3g}")
    record_property("scaled_error", error)


@pytest.mark.parametrize("name", NAMES)
def test_h7_factor_consistency_and_adjoint(name, record_property):
    """Check the factor product and adjoint to a bounded number of ulps."""
    detector, observation, base, _ = _case(name)
    information = detector.information(observation, rates(base))
    rng = np.random.default_rng(716)
    d_rate, d_offset = rng.normal(size=(2, *base.shape))
    counts = detector.count_law
    if counts:
        d_offset = None
    factor = information.factor(d_rate, d_offset)
    transposed = information.factor_transpose(factor)
    product = information.product(d_rate, d_offset)
    assert (product[1] is None) == (transposed[1] is None) == counts
    np.testing.assert_array_max_ulp(product[0], transposed[0], maxulp=2)
    if not counts:
        np.testing.assert_array_max_ulp(product[1], transposed[1], maxulp=2)
    vector = rng.normal(size=factor.shape)
    cot_rate, cot_offset = information.factor_transpose(vector)
    left = np.vdot(vector, factor)
    right = np.vdot(d_rate, cot_rate)
    if not counts:
        right = right + np.vdot(d_offset, cot_offset)
    scale = np.dot(np.abs(vector).ravel(), np.abs(factor).ravel())
    ulp = np.spacing(scale)
    error_ulps = abs(left - right) / ulp
    assert error_ulps <= 12
    print(f"H7 {name}: adjoint error {error_ulps:.2g} ulps")
    record_property("adjoint_error_ulps", error_ulps)


@pytest.mark.parametrize(
    "name", ["Detector", "GaussianDetector", "DeliveredVarianceDetector"]
)
def test_gaussian_whitener(name):
    """Standard deviations whiten the residual on each retained pixel."""
    detector, observation, base, _ = _case(name)
    rate = rates(base)
    _, variance = detector.mean_and_variance(
        rate, observation.plan, variance=observation.variance
    )
    residual = jnp.where(observation.valid, 2 * jnp.sqrt(variance), jnp.nan)
    whitened = detector.whiten(observation, residual, rate, offset=1.0)
    np.testing.assert_array_max_ulp(
        whitened, np.where(observation.valid, 2.0, 0.0), maxulp=2
    )
