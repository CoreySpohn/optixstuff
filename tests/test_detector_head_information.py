"""Expected information and whitened residuals of the bound scoring law."""

from typing import ClassVar

import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.provenance import build_stamps
from hwoutils.testing import ulps
from jax.scipy.signal import convolve
from scipy import stats
from test_detector_head_support import (
    DOCUMENTED,
    PENDING,
    bound,
    detector_cases,
    make_detector,
    rates,
)

import optixstuff as ox
from optixstuff import testing

pytestmark = pytest.mark.float64_only(reason="expected information uses float64")
NAMES = sorted(DOCUMENTED - PENDING)
CHARGEDUP = ["IntegratingDetector", "OffsetNoiseDetector"]


def _case(name):
    plan = ox.FramePlan(0.75, 4)
    binding = {}
    if name in CHARGEDUP:
        chargedup = pytest.importorskip(
            "chargedup",
            reason="optional chargedup detector",
            exc_type=ModuleNotFoundError,
        )
        testing.check_detector_set(CHARGEDUP, package="chargedup")
        cls = getattr(chargedup, name)
        hardware = {}
        if name == "OffsetNoiseDetector":
            plan = ox.RampPlan(1.0, 2, 1)
            product = dict(readout_pattern="uniform", product_level="native")
            conversion = dict(zero_point_conversion="unit")
            hardware = dict(
                variance_floor=1.0,
                variance_slope=0.0,
                offsets=chargedup.ReadOffsets(0.5, 0.0),
                built_at=build_stamps(**conversion),
                **product,
            )
            binding["built_at"] = build_stamps(**product, **conversion, resampled=False)
    else:
        cls = getattr(ox, name)
        hardware = detector_cases()[cls]
    if name == "EMCCDDetector":
        # In the strict zero-threshold limit, any input electron is counted.
        hardware = hardware | dict(read_noise_e_rms=0.0, threshold_e=0.0)
    detector = make_detector(cls, (2, 3), **hardware)
    base = np.linspace(0.2, 1.8, 6).reshape(1, 2, 3)
    valid = (
        np.random.default_rng(614)
        .permutation([True, True, True, True, False, False])
        .reshape(base.shape)
    )
    delivered = np.linspace(1.3, 2.9, base.size).reshape(base.shape)
    obs = bound(
        detector,
        np.full(base.shape, 2.0),
        plan,
        variance=delivered,
        valid=valid,
        **binding,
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
    size = base.size
    basis = np.eye(2 * size)
    rng = np.random.default_rng(615)
    directions = np.vstack((basis, rng.normal(size=(3, 2 * size))))
    dense, condition = _dense_from_law(name, observation, base, hardware)
    error = testing.check_dense_information(
        detector,
        observation,
        rates(base),
        dense,
        condition,
        directions,
        offset=None if detector.count_law else 1.0,
    )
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


@vv.case("detector-readout", "code-verification")
@pytest.mark.parametrize("name", NAMES + CHARGEDUP)
def test_residual_matches_scoring_law(name):
    """Fails if the score and residual disagree on moments, sign or offset.

    Compare to normalized masses and densities on the retained pixels.
    Allow 32 roundings at the output scale for logs, the sum over four
    pixels and the symmetric inverse square root of the row covariance.
    """
    detector, obs, base, _ = _case(name)
    trial = rates(base)
    offset = None if detector.count_law else 0.25
    result = detector.residual(obs, trial, offset=offset)
    valid = np.asarray(obs.valid)
    data = np.asarray(obs.observed)[valid]
    mean, variance = detector.mean_and_variance(
        trial, obs.plan, offset=offset, variance=obs.variance
    )
    mean, variance = np.asarray(mean)[valid], np.asarray(variance)[valid]
    expected = (data - mean) / np.sqrt(variance)
    if name == "EMCCDDetector":
        score = stats.binom.logpmf(data, 4, mean / 4).sum()
        np.testing.assert_array_max_ulp(variance, mean * (1 - mean / 4), maxulp=8)
    elif detector.count_law:
        score = stats.poisson.logpmf(data, mean).sum()
        np.testing.assert_array_equal(variance, mean)
    elif detector.pixels_independent:
        score = stats.norm.logpdf(data, mean, np.sqrt(variance)).sum()
    else:
        rows = np.nonzero(valid)[1]
        same_row = rows[:, None] == rows[None, :]
        covariance = np.eye(data.size) + 0.5**2 * same_row
        score = stats.multivariate_normal.logpdf(data, mean, covariance)
        values, vectors = np.linalg.eigh(covariance)
        expected = vectors @ ((vectors.T @ (data - mean)) / np.sqrt(values))

    np.testing.assert_array_equal(result.status, 0)
    np.testing.assert_array_equal(result.defined, valid)
    assert np.isnan(np.asarray(result.residual)[~valid]).all()
    np.testing.assert_allclose(
        result.residual[valid],
        expected,
        rtol=0,
        atol=float(ulps(32, abs(expected).max())),
    )
    np.testing.assert_allclose(
        detector.log_prob(obs, trial, offset=offset),
        score,
        rtol=0,
        atol=float(ulps(32, score)),
    )


@vv.case("detector-readout", "code-verification")
def test_undefined_residual_has_zero_derivative():
    """Fails if a masked, infeasible or zero-variance pixel poisons a derivative.

    At four observed and expected counts the Pearson slope is exactly -1/2.
    """
    detector = make_detector(ox.IdealDetector, (1, 4))
    valid = jnp.array([[[True, False, True, True]]])
    obs = bound(detector, [[[4.0, 0.0, 0.0, 0.0]]], ox.FramePlan(1.0, 1), valid=valid)
    base = jnp.array([[[4.0, jnp.nan, -1.0, 0.0]]])

    def residual(image):
        return detector.residual(obs, rates(image)).residual

    value, tangent = jax.jvp(residual, (base,), (jnp.ones_like(base),))
    np.testing.assert_array_equal(value, [[[0.0, np.nan, np.nan, np.nan]]])
    expected = [[[-0.5, 0.0, 0.0, 0.0]]]
    np.testing.assert_array_equal(tangent, expected)
    np.testing.assert_array_equal(jax.grad(lambda x: residual(x).sum())(base), expected)


class _FourNeighbourIPC:
    tap = 0.006

    @property
    def kernel(self):
        a = self.tap
        return jnp.array([[0, a, 0], [a, 1 - 4 * a, a], [0, a, 0]])


class _CoupledGaussian(ox.AbstractGaussianDetector):
    """One frame with four equal IPC taps and five electrons of read noise."""

    law: ClassVar[str] = "exact"
    ipc: ClassVar = _FourNeighbourIPC()

    def mean_and_variance(self, rates, plan, **kwargs):
        charge, shot = super().mean_and_variance(rates, plan, **kwargs)
        kernel = self.ipc.kernel[None]
        return convolve(charge, kernel, "same"), convolve(shot, kernel**2, "same") + 25

    def draw(self, key, rates, plan, *, offset=None, variance=None):
        return self._draw_gaussian(key, rates, plan, offset, variance)


@vv.case("detector-readout", "code-verification")
def test_masked_bright_neighbour_reaches_scored_pixel():
    """Fails if a mask hides required charge, invalid rates or information.

    Score just the neighbour. Allow eight ulps for convolution, log and
    whitening roundoff against the single-pixel Gaussian closed form.
    """
    detector = make_detector(_CoupledGaussian, (5, 5))
    core, neighbour = (0, 2, 2), (0, 2, 3)
    image = jnp.full((1, 5, 5), 100.0).at[core].set(1e6)
    valid = jnp.zeros_like(image, dtype=bool).at[neighbour].set(True)
    a = detector.ipc.tap
    mean = 1000 + a * (1e7 - 1000)
    variance = (1 - 4 * a) ** 2 * 1000 + a**2 * (1e7 + 3000) + 25
    observed = mean + 32
    expected_z = (observed - mean) / np.sqrt(variance)
    obs = bound(
        detector,
        jnp.where(valid, observed, jnp.nan),
        ox.FramePlan(10.0, 1),
        valid=valid,
    )
    trial = rates(image)
    score = detector.log_prob(obs, trial)
    np.testing.assert_array_max_ulp(
        score, -0.5 * (expected_z**2 + np.log(2 * np.pi * variance)), maxulp=8
    )
    result = detector.residual(obs, trial)
    np.testing.assert_array_equal(result.defined, valid)
    np.testing.assert_array_equal(result.status, 0)
    np.testing.assert_array_max_ulp(result.residual[neighbour], expected_z, maxulp=8)
    assert jnp.isnan(result.residual[~valid]).all()
    residual = jnp.where(valid, np.sqrt(variance), jnp.nan)
    np.testing.assert_array_max_ulp(
        detector.whiten(obs, residual, trial), valid.astype(image.dtype), maxulp=8
    )

    direction = jnp.zeros_like(image).at[core].set(1.0)
    info = detector.information(obs, trial)
    slopes = np.array([10 * a / np.sqrt(variance), 10 * a**2 / (np.sqrt(2) * variance)])
    expected = slopes[:, None, None, None] * np.asarray(valid)
    np.testing.assert_array_max_ulp(info.factor(direction), expected, maxulp=8)
    rate, offset = info.product(direction)
    np.testing.assert_array_max_ulp(rate[core], slopes @ slopes, maxulp=8)
    np.testing.assert_array_max_ulp(
        offset, 10 * a / variance * np.asarray(valid), maxulp=8
    )

    # A masked axial neighbour is required, but a diagonal tap is zero.
    for value in (jnp.nan, jnp.inf):
        missing = rates(image.at[core].set(value))
        assert detector.status(obs, missing) == ox.INFEASIBLE_RATE
        assert detector.log_prob(obs, missing) == -jnp.inf
        assert detector.pixel_log_prob(obs, missing)[neighbour] == -jnp.inf
        rejected_pixel = detector.residual(obs, missing)
        np.testing.assert_array_equal(rejected_pixel.status, valid * ox.INFEASIBLE_RATE)
        assert not rejected_pixel.defined.any()
        assert jnp.isnan(rejected_pixel.residual).all()
        np.testing.assert_array_equal(detector.whiten(obs, residual, missing), 0)
        rejected = detector.information(obs, missing)
        assert rejected.status == ox.INFEASIBLE_RATE
        np.testing.assert_array_equal(rejected.factor(direction), 0)

    diagonal = rates(image.at[0, 1, 2].set(jnp.nan))
    assert detector.status(obs, diagonal) == 0
    assert detector.log_prob(obs, diagonal) == score
    np.testing.assert_array_equal(
        detector.residual(obs, diagonal).residual, result.residual
    )
    np.testing.assert_array_equal(
        detector.pixel_log_prob(obs, diagonal), detector.pixel_log_prob(obs, trial)
    )

    # A bright input outside the score must not relax the scored rate floor.
    negative = rates(image.at[neighbour].set(-1.0))
    assert detector.status(obs, negative) == ox.INFEASIBLE_RATE


@vv.regression
@pytest.mark.parametrize("name", [*NAMES, "IntegratingDetector"])
def test_independent_mask_matches_zeroed_rates_bitwise(name):
    """Fails if masked light changes an independent score, residual or information."""
    detector, obs, base, _ = _case(name)

    def evaluate(fill):
        trial = rates(jnp.where(obs.valid, base, fill))
        info = detector.information(obs, trial)
        result = detector.residual(obs, trial)
        whitened = () if detector.count_law else (detector.whiten(obs, base, trial),)
        return jax.tree.leaves(
            (
                detector.log_prob(obs, trial),
                detector.pixel_log_prob(obs, trial),
                result.residual,
                result.defined,
                result.status,
                *whitened,
                *info.product(base, None if detector.count_law else base),
            )
        )

    for actual, zeroed in zip(evaluate(1e6), evaluate(0.0), strict=True):
        assert np.asarray(actual).tobytes() == np.asarray(zeroed).tobytes()


class _BareInformation(ox.AbstractInformation):
    """An operator that declares no word of its own."""


def test_information_declares_its_status_word():
    """Fails if an operator that declares no word lacks a clean int32 scalar status.

    Consumers read ``operator.status`` directly, so the base must supply zero
    and refuse a word that is not a scalar.
    """
    word = _BareInformation().status
    assert word.dtype == jnp.int32 and word.shape == () and word == 0
    assert _BareInformation(status=ox.INFEASIBLE_RATE).status == ox.INFEASIBLE_RATE
    with pytest.raises(ValueError, match="scalar"):
        _BareInformation(status=jnp.zeros(2, dtype=jnp.int32))
