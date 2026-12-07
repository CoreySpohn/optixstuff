"""Detector head capabilities, binding, endpoints and trial status."""

from dataclasses import replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.precision import PrecisionError
from test_detector_head_support import (
    DOCUMENTED,
    PENDING,
    bound,
    check_contract,
    check_detector_set,
    detector_cases,
    make_detector,
    measurement,
    rates,
    replace_leaf,
    stack_observations,
)

import optixstuff as ox

FLOAT64 = pytest.mark.float64_only(
    reason="observation binding and likelihood use float64"
)
NAMES = sorted(DOCUMENTED - PENDING)


def test_h1_documented_implementors():
    """Every concrete optixstuff detector has a contract test case."""
    classes = check_detector_set(DOCUMENTED, pending=PENDING, package="optixstuff")
    assert set(classes) == set(detector_cases())


@FLOAT64
@pytest.mark.parametrize("name", NAMES)
def test_h1_detector_contract(name):
    """Exercise the public API on every discovered detector."""
    cls = getattr(ox, name)
    # Every concrete class states its law family: a declared class variable.
    assert isinstance(cls.count_law, bool)
    assert any(
        "count_law" in vars(base)
        for base in cls.__mro__[:-1]
        if base is not ox.AbstractDetector
    )
    detector = make_detector(cls, **detector_cases()[cls])
    plan = ox.FramePlan(1.0, 2)
    variance = jnp.full((1, 1, 1), 2.0)
    observation = bound(detector, [[[2.0]]], plan, variance=variance)
    check_contract(
        detector,
        observation,
        rates([[[1.8]]]),
        key=jax.random.key(3900 + NAMES.index(name)),
    )


@pytest.mark.float32_only(reason="check the EMCCD binary64 precision guard")
def test_emccd_requires_binary64():
    """Computing threshold probabilities, moments or draws requires binary64."""
    detector = make_detector(ox.EMCCDDetector)
    plan = ox.FramePlan(1.0, 2)
    rate = rates([[[1.0]]])
    with pytest.raises(PrecisionError):
        detector.count_log_probabilities(jnp.asarray(1.0))
    with pytest.raises(PrecisionError):
        detector.mean_and_variance(rate, plan)
    with pytest.raises(PrecisionError):
        detector.draw(jax.random.key(20), rate, plan)


@FLOAT64
@pytest.mark.parametrize("name", NAMES)
def test_h3_normalizes(name, record_property):
    """Sum each mass or integrate each density on two nested grids."""
    cls = getattr(ox, name)
    detector = make_detector(cls, **detector_cases()[cls])
    plan = ox.FramePlan(1.0, 3)
    rate = rates([[[1.0]]])
    variance = jnp.full((1, 1, 1), 2.0) if name == "DeliveredVarianceDetector" else None
    observation = bound(detector, [[[2.0]]], plan, variance=variance)
    mean, var = detector.mean_and_variance(rate, plan, variance=variance)
    mean, sigma = mean.item(), np.sqrt(var.item())
    discrete = name in ("IdealDetector", "PoissonDetector", "EMCCDDetector")
    if name == "EMCCDDetector":
        grids = [np.arange(int(plan.n_frames) + 1)]
    elif discrete:
        grids = [np.arange(80)]
    else:
        grids = [
            np.linspace(mean - 12 * sigma, mean + 12 * sigma, num)
            for num in (1025, 2049)
        ]
    errors = []
    for grid in grids:
        batch = stack_observations(observation, grid[:, None, None, None])
        density = np.exp(
            jax.jit(jax.vmap(lambda obs: detector.log_prob(obs, rate)))(batch)
        )
        total = density.sum() if discrete else np.trapezoid(density, grid)
        errors.append(abs(total - 1))
        assert errors[-1] <= 1e-12
    print(f"H3 {name}: mass error {max(errors):.3g}")
    record_property("max_mass_error", max(errors))


@FLOAT64
@pytest.mark.parametrize("value", [-1.0, 0.5, 4.0])
def test_h3_h17_impossible_counted_frames(value):
    """Counted frames must be whole and within the plan's support."""
    detector = make_detector(ox.EMCCDDetector)
    plan = ox.FramePlan(1.0, 3)
    with pytest.raises(ValueError, match="observed"):
        bound(detector, [[[value]]], plan)


@FLOAT64
def test_h17_counted_frame_binding():
    """The frame count and modeled variance are fixed when binding data."""
    detector = make_detector(ox.EMCCDDetector)
    plan = ox.FramePlan(1.0, 2)
    data = measurement(detector, [[[1.0]]], plan)
    with pytest.raises(ValueError, match="plan"):
        detector.bind(data, ox.RampPlan(1.0, 2, 1))
    with pytest.raises(ValueError, match="variance_source"):
        detector.bind(data, plan, variance_source="delivered")
    with pytest.raises(ValueError, match="n_frames"):
        detector.bind(data, ox.FramePlan(1.0, 0))


@FLOAT64
@pytest.mark.parametrize("name", NAMES)
def test_h10_joint_mask_and_empty(name):
    """Masking precedes scoring, including the relative rate floor."""
    cls = getattr(ox, name)
    detector = make_detector(cls, shape=(1, 3), **detector_cases()[cls])
    plan = ox.FramePlan(1.0, 3)
    valid = [[[True, False, True]]]
    observed = [[[2.0, np.nan, 3.0]]]
    variance = [[[2.0, np.nan, 3.0]]]
    observation = bound(detector, observed, plan, variance=variance, valid=valid)
    assert observation.observed[0, 0, 1] == 0
    if observation.variance is not None:
        assert observation.variance[0, 0, 1] == 1
    score = jax.jit(
        jax.value_and_grad(lambda image: detector.log_prob(observation, rates(image)))
    )
    clean = jnp.array([[[0.25, 0.0, 1.5]]])
    masked_nan = clean.at[0, 0, 1].set(jnp.nan)
    joint, grad = score(masked_nan)
    expected, expected_grad = score(clean)
    assert np.isfinite(joint) and np.all(np.isfinite(grad))
    np.testing.assert_array_equal(joint, expected)
    np.testing.assert_array_equal(grad, expected_grad)
    assert grad[0, 0, 1] == 0
    pixel = detector.pixel_log_prob(observation, rates(masked_nan))
    np.testing.assert_array_max_ulp(joint, jnp.sum(pixel), maxulp=4)

    masked_bright = rates([[[-1e-3, 1e12, 1.5]]])
    assert detector.status(observation, masked_bright) == ox.INFEASIBLE_RATE
    assert detector.log_prob(observation, masked_bright) == -np.inf
    empty = replace_leaf(observation, lambda obs: obs.valid, np.zeros((1, 1, 3), bool))
    value, grad = jax.value_and_grad(
        lambda image: detector.log_prob(empty, rates(image))
    )(masked_nan)
    assert value == 0
    np.testing.assert_array_equal(grad, jnp.zeros_like(grad))


@FLOAT64
@pytest.mark.parametrize(
    "name", ["IdealDetector", "PoissonDetector", "DeliveredVarianceDetector"]
)
def test_h11_direction_of_score(name):
    """The rate derivative follows the sign of the observed residual."""
    detector = make_detector(getattr(ox, name), (1, 3))
    plan = ox.FramePlan(1.0, 2)
    rate = jnp.full((1, 1, 3), 2.0)
    center = 2 if name == "DeliveredVarianceDetector" else 4
    offset = 1.0
    observed = np.array([[[center, center + 1, center + 2]]], dtype=float)
    obs = bound(
        detector,
        observed,
        plan,
        variance=jnp.ones_like(rate),
        pedestal=offset if detector.count_law else None,
    )
    grad = jax.grad(
        lambda x: detector.pixel_log_prob(obs, rates(x), offset=offset).sum()
    )(rate)
    np.testing.assert_array_equal(jnp.sign(grad), [[[-1, 0, 1]]])


@FLOAT64
@pytest.mark.parametrize("name", ["IdealDetector", "PoissonDetector"])
def test_h12_poisson_endpoint(name):
    """Zero intensity is a point mass, with undefined information."""
    detector = make_detector(getattr(ox, name))
    plan = ox.FramePlan(1.0, 2)
    rate = rates([[[0.0]]])
    zero = bound(detector, [[[0]]], plan)
    one = bound(detector, [[[1]]], plan)
    assert detector.log_prob(zero, rate) == 0
    assert detector.log_prob(one, rate) == -np.inf
    assert detector.status(zero, rate) == 0
    assert detector.information(zero, rate).status == ox.INFEASIBLE_RATE


@FLOAT64
@pytest.mark.parametrize(("threshold", "forced_count"), [(0.0, 0), (-1.0, 3)])
def test_h12_binomial_endpoint(threshold, forced_count):
    """With no input or read noise, the strict threshold fixes every frame."""
    detector = make_detector(
        ox.EMCCDDetector, threshold_e=threshold, read_noise_e_rms=0.0
    )
    plan = ox.FramePlan(1.0, 3)
    rate = rates([[[0.0]]])
    forced = bound(detector, [[[forced_count]]], plan)
    impossible = bound(detector, [[[3 - forced_count]]], plan)
    assert detector.status(forced, rate) == 0
    assert detector.log_prob(forced, rate) == 0
    assert detector.log_prob(impossible, rate) == -np.inf
    assert detector.information(forced, rate).status == ox.INFEASIBLE_RATE


@FLOAT64
def test_emccd_electronic_offset_shifts_support():
    """A pedestal translates the measured count and leaves its variance fixed."""
    detector = make_detector(ox.EMCCDDetector, **detector_cases()[ox.EMCCDDetector])
    plan = ox.FramePlan(1.0, 4)
    rate = rates([[[0.5]]])
    raw = bound(detector, [[[1.0]]], plan)
    shifted = bound(detector, [[[3.0]]], plan, pedestal=2.0)
    mean, variance = detector.mean_and_variance(rate, plan)
    shifted_mean, shifted_variance = detector.mean_and_variance(rate, plan, offset=2.0)
    np.testing.assert_array_equal(mean + 2, shifted_mean)
    np.testing.assert_array_equal(variance, shifted_variance)
    assert detector.log_prob(raw, rate) == detector.log_prob(shifted, rate)
    assert detector.log_prob(shifted, rate, offset=2.0) == detector.log_prob(
        shifted, rate
    )
    with pytest.raises(ValueError, match="offset"):
        detector.log_prob(shifted, rate, offset=0.5)
    with pytest.raises(ValueError, match="offset"):
        detector.log_prob(raw, rate, offset=2.0)


@FLOAT64
@pytest.mark.parametrize("name", ["Detector", "GaussianDetector"])
@pytest.mark.parametrize("factor", [1.0, -1.0, np.inf, np.nan])
def test_h12_gaussian_variance_wall(name, factor):
    """Nonpositive model variance returns the wall and a zero rate gradient."""
    detector = make_detector(getattr(ox, name))
    # A proposed leaf can leave its constructor's physical range during a fit.
    detector = replace_leaf(detector, lambda det: det.excess_noise_factor_sq, factor)
    plan = ox.FramePlan(1.0, 2)
    rate = jnp.full((1, 1, 1), float(factor < 0))
    observation = bound(detector, [[[0.0]]], plan)
    assert detector.status(observation, rates(rate)) == ox.INFEASIBLE_RATE
    value, gradient = jax.value_and_grad(
        lambda image: detector.log_prob(observation, rates(image))
    )(rate)
    assert value == -np.inf
    np.testing.assert_array_equal(gradient, jnp.zeros_like(rate))


@FLOAT64
def test_h17_binding_and_variance_quantity():
    """Field names identify refusals and declared standard deviations are squared."""
    detector = make_detector(ox.DeliveredVarianceDetector)
    plan = ox.FramePlan(1.0, 1)
    image = measurement(detector, [[[1.0]]], plan)
    wrong_plan = ox.RampPlan(1.0, 3, 1)
    with pytest.raises(ValueError, match="plan"):
        detector.bind(image, wrong_plan, variance_source="delivered")
    with pytest.raises(ValueError, match="variance_source"):
        detector.bind(image, plan)
    with pytest.raises(ValueError, match="quantity"):
        bound(detector, [[[1.0]]], plan, variance=[[[2.0]]], quantity="photon")
    with pytest.raises(ValueError, match="n_frames"):
        detector.bind(image, ox.FramePlan(1.0, 0), variance_source="delivered")
    for value in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="variance"):
            bound(detector, [[[1.0]]], plan, variance=[[[value]]])
    sigma = replace(
        image.image, quantity="standard_deviation", data=jnp.full((1, 1, 1), 2.0)
    )
    with pytest.raises(ValueError, match="variance"):
        measurement(detector, [[[1.0]]], plan, variance=sigma)
    data = measurement(detector, [[[1.0]]], plan, standard_deviation=sigma)
    observation = detector.bind(data, plan, variance_source="delivered")
    np.testing.assert_array_equal(observation.variance, [[[4.0]]])
    np.testing.assert_array_equal(data.variance, [[[4.0]]])


@FLOAT64
@pytest.mark.parametrize("cls", [ox.GaussianDetector, ox.EMCCDDetector])
def test_h21_status_vmap_lanes(cls):
    """One bad rate and an upstream status produce isolated zero-gradient walls."""
    detector = (
        make_detector(cls, read_noise_e_rms=1.0)
        if cls is ox.GaussianDetector
        else make_detector(cls, **detector_cases()[cls])
    )
    plan = ox.FramePlan(1.0, 2)
    observation = bound(detector, [[[1.0]]], plan)

    def evaluate(image, word):
        def score(x):
            rate = rates(x, status=word)
            return detector.log_prob(observation, rate), detector.status(
                observation, rate
            )

        return jax.value_and_grad(score, has_aux=True)(image)

    images = jnp.array([[[[1.0]]], [[[-1.0]]], [[[2.0]]], [[[2.0]]]])
    word = ox.OUT_OF_CALIBRATION_DOMAIN | ox.OUT_OF_LINEAR_RANGE
    (values, status), grads = jax.jit(jax.vmap(evaluate))(
        images, jnp.array([0, 0, 0, word], dtype=jnp.int32)
    )
    np.testing.assert_array_equal(status, [0, ox.INFEASIBLE_RATE, 0, word])
    assert status.dtype == jnp.int32
    np.testing.assert_array_equal(np.isfinite(values), [True, False, True, False])
    np.testing.assert_array_equal(values[jnp.array([1, 3])], [-np.inf, -np.inf])
    np.testing.assert_array_equal(grads[jnp.array([1, 3])], 0)
    assert np.all(np.isfinite(grads))
    assert np.all(np.asarray(grads)[[0, 2]] != 0)


RAMP_DEFERRED = "Slope variance and physical draws wait for RampDetector"


@pytest.mark.parametrize("row", ["R1", "R2"])
@pytest.mark.xfail(strict=True, raises=NotImplementedError, reason=RAMP_DEFERRED)
def test_deferred_ramp_detector(row):
    """Reserve the slope-variance and physical-draw checks."""
    raise NotImplementedError(f"deferred: {RAMP_DEFERRED}")


@FLOAT64
def test_h1_widens_and_broadcasts_rate_components():
    """Singleton spatial rates can broadcast and cancellation is accumulated wide."""
    detector = make_detector(ox.IdealDetector, (1, 2))
    plan = ox.FramePlan(1.0, 1)
    observation = bound(detector, [[[1, 1]]], plan)
    rate = rates(
        jnp.full((1, 1, 1), 2**24, dtype=jnp.float32),
        star_leakage=jnp.array(1.0, dtype=jnp.float32),
        local_zodi=jnp.array(-(2**24), dtype=jnp.float32),
    )
    assert detector.log_prob(observation, rate) == -2.0


@FLOAT64
def test_h17_calibration_and_provenance():
    """A zero point converts data and variance and becomes part of their stamps."""
    detector = make_detector(ox.DeliveredVarianceDetector, (1, 2))
    plan = ox.FramePlan(1.0, 2)
    data = measurement(
        detector,
        [[[2.0, np.nan]]],
        plan,
        quantity="adu/s",
        variance=[[[3.0, np.nan]]],
        valid=[[[True, False]]],
    )
    zero_point = SimpleNamespace(
        source_quantity="adu/s", target_quantity="electron/s", scale=[2.0]
    )
    first = detector.bind(
        data, plan, variance_source="delivered", zero_point=zero_point
    )
    second = detector.bind(
        data, plan, variance_source="delivered", zero_point=zero_point
    )
    assert first.built_at == second.built_at
    np.testing.assert_array_equal(first.observed, [[[4.0, 0.0]]])
    np.testing.assert_array_equal(first.variance, [[[12.0, 1.0]]])
    np.testing.assert_array_equal(data.variance, [[[3.0, np.nan]]])
    zero_point.scale = 3.0
    third = detector.bind(
        data, plan, variance_source="delivered", zero_point=zero_point
    )
    assert dict(first.built_at)["zero_point"] != dict(third.built_at)["zero_point"]
    assert dict(first.built_at)["data"] == dict(third.built_at)["data"]


@FLOAT64
def test_h21_vmap_independently_bound_observations():
    """Stack exposures with distinct data and provenance before mapping scores."""
    detector = make_detector(ox.GaussianDetector)
    plans = (ox.FramePlan(1.0, 2), ox.FramePlan(3.0, 2))
    observations = (
        bound(detector, [[[1.0]]], plans[0]),
        bound(detector, [[[2.0]]], plans[1]),
    )
    assert observations[0].built_at != observations[1].built_at
    rate = rates([[[0.5]]])
    batch = ox.stack_observations(observations)
    mapped = jax.jit(jax.vmap(lambda obs: detector.log_prob(obs, rate)))(batch)
    expected = [detector.log_prob(obs, rate) for obs in observations]
    np.testing.assert_array_max_ulp(mapped, expected, maxulp=4)


H20_DEFERRED = "Fit-stage selection waits for the downstream Photomancy fitting library"


@pytest.mark.xfail(strict=True, raises=NotImplementedError, reason=H20_DEFERRED)
def test_h20_stage_selection():
    """Reserve the stage selection check for the fit consumer."""
    raise NotImplementedError(f"deferred: {H20_DEFERRED}")


H22_DEFERRED = (
    "Repeated-exposure flux coverage waits for the downstream Photomancy ImageTerm"
)


@pytest.mark.xfail(strict=True, raises=NotImplementedError, reason=H22_DEFERRED)
def test_h22_emccd_flux_coverage():
    """Reserve repeated-exposure fitted flux coverage."""
    raise NotImplementedError(f"deferred: {H22_DEFERRED}")


H24_DEFERRED = (
    "Seven-library migration waits for consumers to adopt the new detector contract"
)


@pytest.mark.xfail(strict=True, raises=NotImplementedError, reason=H24_DEFERRED)
def test_h24_detector_migration():
    """Reserve the seven-library migration check."""
    raise NotImplementedError(f"deferred: {H24_DEFERRED}")
