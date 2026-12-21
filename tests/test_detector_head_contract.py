"""Detector head capabilities, binding, endpoints and trial status."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.precision import PrecisionError
from test_detector_head_support import (
    DOCUMENTED,
    PENDING,
    bound,
    detector_cases,
    make_detector,
    measurement,
    rates,
    replace_leaf,
)

import optixstuff as ox
from optixstuff import testing

FLOAT64 = pytest.mark.float64_only(
    reason="observation binding and likelihood use float64"
)
NAMES = sorted(DOCUMENTED - PENDING)


def test_h1_documented_implementors():
    """Every concrete optixstuff detector has a contract test case."""
    classes = testing.check_detector_set(
        DOCUMENTED, pending=PENDING, package="optixstuff"
    )
    assert set(classes) == set(detector_cases())


@FLOAT64
@pytest.mark.parametrize("name", NAMES)
def test_h1_detector_contract(name):
    """Exercise the public API on every discovered detector."""
    cls = getattr(ox, name)
    detector = make_detector(cls, **detector_cases()[cls])
    plan = ox.FramePlan(1.0, 2)
    variance = jnp.full((1, 1, 1), 2.0)
    observation = bound(detector, [[[2.0]]], plan, variance=variance)
    testing.check_detector_contract(
        detector,
        observation,
        rates([[[1.8]]]),
        key=jax.random.key(3900 + NAMES.index(name)),
        require_count_law_declaration=True,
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
    error = testing.check_likelihood_normalization(detector, observation, rate, grids)
    print(f"H3 {name}: mass error {error:.3g}")
    record_property("max_mass_error", error)


@FLOAT64
@pytest.mark.parametrize("value", [-1.0, 0.5, 4.0])
def test_h3_h17_impossible_counted_frames(value):
    """Counted frames must be whole and within the plan's support."""
    detector = make_detector(ox.EMCCDDetector)
    plan = ox.FramePlan(1.0, 3)
    data = measurement(detector, [[[value]]], plan)
    testing.check_binding_refusal(detector, data, plan, field="observed")


@FLOAT64
def test_h17_counted_frame_binding():
    """Fails if binding changes the recorded frame plan or variance source."""
    detector = make_detector(ox.EMCCDDetector)
    plan = ox.FramePlan(1.0, 2)
    data = measurement(detector, [[[1.0]]], plan)
    testing.check_binding_refusal(detector, data, ox.RampPlan(1.0, 2, 1), field="plan")
    testing.check_binding_refusal(
        detector, data, plan, field="variance_source", variance_source="delivered"
    )
    testing.check_binding_refusal(
        detector, data, ox.FramePlan(1.0, 0), field="n_frames"
    )
    for other in (ox.FramePlan(2.0, 2), ox.FramePlan([1.0], 2)):
        testing.check_binding_refusal(detector, data, other, field="recorded plan")
    # A ramp can have the same two leaves while describing a different acquisition.
    ramp = measurement(detector, [[[1.0]]], ox.RampPlan(1.0, 4, 2))
    testing.check_binding_refusal(detector, ramp, plan, field="recorded plan")


@FLOAT64
@pytest.mark.parametrize("level", [-3.0, 2.5])
def test_recorded_plan_check_ignores_the_exposure_pedestal(level):
    """Fails if a signed exposure pedestal changes the recorded plan comparison."""
    detector = make_detector(ox.EMCCDDetector)
    plan = ox.FramePlan(1.0, 2)
    data = measurement(detector, [[[1.0]]], plan)
    data = replace(data, exposure=replace(data.exposure, pedestal_e_per_s=level))
    assert data.exposure.pedestal_e_per_s.item() == level
    observation = detector.bind(data, ox.FramePlan(1.0, 2))
    np.testing.assert_array_equal(observation.observed, [[[1.0]]])
    testing.check_binding_refusal(
        detector, data, ox.FramePlan(2.0, 2), field="recorded plan"
    )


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
    clean = jnp.array([[[0.25, 0.0, 1.5]]])
    masked_bright = rates([[[-1e-3, 1e12, 1.5]]])
    testing.check_masked_likelihood(detector, observation, rates, clean, masked_bright)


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
    testing.check_point_mass(detector, zero, one, rate)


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
    testing.check_point_mass(detector, forced, impossible, rate)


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
    testing.check_variance_wall(detector, observation, rates, rate)


@FLOAT64
def test_h17_binding_and_variance_quantity():
    """Field names identify refusals and declared standard deviations are squared."""
    detector = make_detector(ox.DeliveredVarianceDetector)
    plan = ox.FramePlan(1.0, 1)
    image = measurement(detector, [[[1.0]]], plan)
    wrong_plan = ox.RampPlan(1.0, 3, 1)
    testing.check_binding_refusal(
        detector, image, wrong_plan, field="plan", variance_source="delivered"
    )
    testing.check_binding_refusal(detector, image, plan, field="variance_source")
    wrong_quantity = measurement(
        detector, [[[1.0]]], plan, variance=[[[2.0]]], quantity="photon"
    )
    testing.check_binding_refusal(
        detector, wrong_quantity, plan, field="quantity", variance_source="delivered"
    )
    testing.check_binding_refusal(
        detector,
        image,
        ox.FramePlan(1.0, 0),
        field="n_frames",
        variance_source="delivered",
    )
    for value in (0, -1, np.nan, np.inf):
        invalid = measurement(detector, [[[1.0]]], plan, variance=[[[value]]])
        testing.check_binding_refusal(
            detector, invalid, plan, field="variance", variance_source="delivered"
        )
    sigma = replace(
        image.image, quantity="standard_deviation", data=jnp.full((1, 1, 1), 2.0)
    )
    testing.check_standard_deviation_binding(detector, image, plan, sigma, [[[4.0]]])


@FLOAT64
@pytest.mark.parametrize(
    "cls", [ox.GaussianDetector, ox.EMCCDDetector, ox.PoissonDetector]
)
def test_h21_status_vmap_lanes(cls):
    """One bad rate and an upstream status produce isolated zero-gradient walls."""
    detector = (
        make_detector(cls, read_noise_e_rms=1.0)
        if cls is ox.GaussianDetector
        else make_detector(cls, **detector_cases()[cls])
    )
    plan = ox.FramePlan(1.0, 2)
    observation = bound(detector, [[[1.0]]], plan)

    images = jnp.array([[[[1.0]]], [[[-1.0]]], [[[2.0]]], [[[2.0]]]])
    word = ox.OUT_OF_CALIBRATION_DOMAIN | ox.OUT_OF_LINEAR_RANGE
    testing.check_status_lanes(
        detector,
        observation,
        rates,
        images,
        jnp.array([0, 0, 0, word], dtype=jnp.int32),
        [0, ox.INFEASIBLE_RATE, 0, word],
    )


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
    testing.check_likelihood_value(detector, observation, rate, expected=-2.0)


@FLOAT64
def test_h21_vmap_independently_bound_observations():
    """Stack exposures with distinct data and provenance before mapping scores."""
    detector = make_detector(ox.GaussianDetector)
    plans = (ox.FramePlan(1.0, 2), ox.FramePlan(3.0, 2))
    observations = (
        bound(detector, [[[1.0]]], plans[0]),
        bound(detector, [[[2.0]]], plans[1]),
    )
    testing.check_stacked_likelihood(detector, observations, rates([[[0.5]]]))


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


@FLOAT64
@pytest.mark.parametrize("name", NAMES)
def test_offset_never_enlarges(name):
    """Moments, independent draws and scores all refuse an extra image axis."""
    cls = getattr(ox, name)
    detector = make_detector(cls, **detector_cases()[cls])
    plan = ox.FramePlan(1.0, 2)
    trial = rates([[[1.0]]])
    obs = bound(detector, [[[1.0]]], plan, variance=jnp.ones((1, 1, 1)))
    offset = jnp.zeros((1, 1, 2))
    with pytest.raises(ValueError, match="offset"):
        detector.mean_and_variance(trial, plan, variance=obs.variance, offset=offset)
    with pytest.raises(ValueError, match="offset"):
        detector.draw(
            jax.random.key(91), trial, plan, variance=obs.variance, offset=offset
        )
    with pytest.raises(ValueError, match="offset"):
        detector.score(obs, trial, offset=offset)
