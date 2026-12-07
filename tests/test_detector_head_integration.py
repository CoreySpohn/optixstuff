"""H18, H19 and H23 public-route and v4 detector regressions."""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import gammaln
from test_detector_head_support import (
    BANDS,
    DOCUMENTED,
    PENDING,
    bound,
    detector_cases,
    make_detector,
    rates,
)

import optixstuff as ox
from optixstuff.rates import RATE_FLOOR_RTOL, floor_rate

FLOAT64 = pytest.mark.float64_only(reason="detector likelihood uses float64")


@FLOAT64
def test_gaussian_read_noise_gradient_at_variance_overflow():
    detector = make_detector(ox.GaussianDetector)
    plan = ox.FramePlan(1.0, 1)
    observation = bound(detector, [[[1.0]]], plan)
    flux = rates([[[1.0]]])

    def score(read):
        trial = eqx.tree_at(lambda det: det.read_noise_e_rms, detector, read)
        return trial.log_prob(observation, flux), trial.status(observation, flux)

    (value, status), slope = jax.value_and_grad(score, has_aux=True)(jnp.asarray(1e308))
    assert value == -np.inf
    assert status & ox.INFEASIBLE_RATE
    assert slope == 0.0


@FLOAT64
def test_emccd_cancelling_components_match_their_total():
    detector = make_detector(ox.EMCCDDetector, threshold_e=0.0)
    plan = ox.FramePlan(1.0, 64)
    obs = bound(detector, [[[40.0]]], plan)
    # Adding one between these two float32 terms loses it before cancellation.
    flux = rates(
        jnp.full((1, 1, 1), 2**24, dtype=jnp.float32),
        star_leakage=jnp.float32(1),
        local_zodi=jnp.float32(-(2**24)),
    )
    unit = rates([[[1.0]]])
    assert detector.log_prob(obs, flux) == detector.log_prob(obs, unit)
    np.testing.assert_array_equal(
        detector.mean_and_variance(flux, plan), detector.mean_and_variance(unit, plan)
    )
    key = jax.random.key(0)
    np.testing.assert_array_equal(
        detector.draw(key, flux, plan), detector.draw(key, unit, plan)
    )


@pytest.mark.parametrize(("peak", "pixel_dtype"), [(1.0, None), (13.0, np.float32)])
def test_floor_agrees_on_both_neighbors_of_the_boundary(precision, peak, pixel_dtype):
    """A scalar scale shares the precision of the rate plane."""
    dtype = precision.type if pixel_dtype is None else pixel_dtype
    boundary = dtype(-RATE_FLOOR_RTOL) * dtype(peak)
    values = jnp.array(
        [
            np.nextafter(boundary, dtype(-np.inf)),
            boundary,
            np.nextafter(boundary, dtype(np.inf)),
            peak,
        ],
        dtype=dtype,
    ).reshape(1, 1, 4)
    clipped, bad = floor_rate(values, peak)
    record, record_bad = rates(values).floor()
    np.testing.assert_array_equal(bad, [[[True, False, False, False]]])
    np.testing.assert_array_equal(record_bad, bad)
    np.testing.assert_array_equal(record.planet, clipped)


@pytest.mark.parametrize("shape", [(1, 0, 2), (1, 3, 0)])
def test_empty_spatial_axis_preserves_moment_shapes(shape):
    detector = make_detector(ox.IdealDetector, shape[1:])
    mean, variance = detector.mean_and_variance(
        rates(jnp.empty(shape)), ox.FramePlan(1.0, 1)
    )
    assert mean.shape == variance.shape == shape


def test_nested_integer_components_accumulate_before_overflow():
    detector = make_detector(ox.IdealDetector)
    count = jnp.int32(2**30)
    nested = rates(count, star_leakage=count, local_zodi=jnp.int32(1), n_pix=1)
    flux = rates(1.0, n_pix=1, variance=nested)
    _, variance = detector.mean_and_variance(flux, ox.FramePlan(1.0, 1))
    np.testing.assert_array_equal(variance, np.array([2**31 + 1], dtype=variance.dtype))


@FLOAT64
@pytest.mark.parametrize("name", [*sorted(DOCUMENTED - PENDING), "delivered_electrons"])
def test_h18_observable_units(name):
    """Photon conversion, rendering and scoring keep their observable units."""
    if name == "delivered_electrons":
        detector = make_detector(ox.DeliveredVarianceDetector, observable="electron")
    else:
        detector = make_detector(getattr(ox, name))
    quadrature = ox.Quadrature.build(BANDS, order=2)
    density = jnp.full((1, 2, 1, 1), 0.04)
    rate = detector.electrons(ox.Rates(quadrature, "photon", planet=density))
    np.testing.assert_array_max_ulp(rate.total(), [[[2.0]]], maxulp=2)
    means = []
    key = jax.random.key(1811)
    variance = (
        jnp.ones((1, 1, 1)) if detector.variance_sources == ("delivered",) else None
    )
    for count in (2, 6):
        plan = ox.FramePlan(1.0, count)
        key, subkey = jax.random.split(key)
        means.append(detector.mean_and_variance(rate, plan, variance=variance)[0])
        drawn = detector.draw(subkey, rate, plan, variance=variance)
        observation = bound(detector, drawn, plan, variance=variance)
        assert observation.observable == detector.observable
        assert np.isfinite(detector.log_prob(observation, rate))
    ratio = 1 if detector.observable == "electron/s" else 3
    np.testing.assert_array_max_ulp(means[1], ratio * means[0], maxulp=2)


@pytest.mark.parametrize("cls", [ox.DeliveredVarianceDetector, ox.EMCCDDetector])
def test_h19_calculator_declines_irreducible_laws(cls):
    """Both public calculator entry points refuse non-reducible detector laws."""
    detector = make_detector(cls)
    rate = rates([3.0], thermal=jnp.array([2.0]), n_pix=2)
    args = dict(
        frame_time_s=1.0,
        post_processing=ox.PostProcessing(background_variance_factor=1),
    )
    for calculator in (ox.snr, ox.exposure_time):
        with pytest.raises(ValueError, match=f"{cls.__name__}.*aperture_reducible"):
            calculator(rate, detector, 5.0, **args)


@pytest.mark.parametrize(
    "cls", [ox.Detector, ox.GaussianDetector, ox.IdealDetector, ox.PoissonDetector]
)
def test_h19_calculator_preserves_aperture_algebra(cls):
    """Compare with the original one-frame variance per live second."""
    hardware = detector_cases()[cls]
    detector = make_detector(cls, **hardware)
    rate = rates([3.0], thermal=jnp.array([2.0]), n_pix=2)
    dark = hardware.get("dark_current_e_per_pixel_s", 0)
    cic = hardware.get("clock_induced_charge_e_per_pixel_frame", 0)
    read = hardware.get("read_noise_e_rms", 0)
    f2 = hardware.get("excess_noise_factor_sq", 1)
    frame_time, duration, background_factor = 2.0, 20.0, 1.5
    per_second = f2 * (5.0 + 2 * dark + 2 * cic / frame_time)
    per_second += 2 * read**2 / frame_time
    per_second += (background_factor - 1) * (per_second - f2 * 3.0)
    expected_snr = 3.0 * duration / np.sqrt(per_second * duration)
    setup = dict(
        frame_time_s=frame_time,
        post_processing=ox.PostProcessing(background_variance_factor=background_factor),
    )
    snr = ox.snr(rate, detector, duration, **setup)
    solution = ox.exposure_time(rate, detector, expected_snr, **setup)
    dtype = np.asarray(snr).dtype
    np.testing.assert_array_max_ulp(
        snr, np.array([expected_snr], dtype=dtype), maxulp=4
    )
    np.testing.assert_array_max_ulp(
        solution.time_s, np.array([duration], dtype=dtype), maxulp=8
    )


@FLOAT64
@pytest.mark.parametrize("fixture_name", ["analog", "readonly", "ideal"])
def test_h23_stored_score(fixture_name, record_property):
    """Compare pixel and masked joint values with the stored binary64 fixture."""
    path = Path(__file__).parent / "data" / "detector_v4sweep_log_prob.npz"
    with np.load(path) as fixture:
        rate = rates(fixture["rates"])
        observed = fixture[f"{fixture_name}_observed"]
        expected = fixture[f"{fixture_name}_log_prob"]
        plan = ox.FramePlan(fixture["exposure_time_s"], fixture["n_frames"])
    cls = ox.IdealDetector if fixture_name == "ideal" else ox.Detector
    hardware = detector_cases()[cls].copy() if fixture_name == "analog" else {}
    if fixture_name == "readonly":
        hardware["read_noise_e_rms"] = 2.0
    detector = make_detector(cls, (3, 4), **hardware)
    valid = np.array(
        [
            [
                [True, True, False, True],
                [True, False, True, True],
                [False, True, True, True],
            ]
        ]
    )
    observation = bound(detector, observed, plan, valid=valid)
    actual = detector.pixel_log_prob(observation, rate)
    joint = detector.log_prob(observation, rate)
    expected_masked = np.where(valid, expected, 0.0)
    if fixture_name == "ideal":
        # The Poisson score subtracts terms near a thousand to leave about four,
        # so libm differences between platforms are rounding of the terms, not of
        # the result: allow 16 units in the last place of the largest term.
        mean = np.asarray(rate.total()) * np.asarray(plan.frame_time_s * plan.n_frames)
        counts = np.asarray(observation.observed)
        terms = np.abs(counts * np.log(mean)) + mean + gammaln(counts + 1)
        slack = 16 * np.spacing(np.where(valid, terms, 0.0))
        np.testing.assert_array_less(np.abs(actual - expected_masked), slack + 1e-300)
        assert abs(joint - expected_masked.sum()) <= slack.sum()
    else:
        np.testing.assert_array_max_ulp(actual, expected_masked, maxulp=2)
        np.testing.assert_array_max_ulp(joint, expected_masked.sum(), maxulp=4)
    pixel_ulps = np.max(
        np.abs(np.asarray(actual)[valid] - expected[valid])
        / np.abs(np.spacing(expected[valid]))
    )
    joint_ulps = abs(joint.item() - expected_masked.sum()) / abs(
        np.spacing(expected_masked.sum())
    )
    print(f"H23 {fixture_name}: pixel {pixel_ulps:.0f}, joint {joint_ulps:.0f} ulps")
    record_property("pixel_ulps", pixel_ulps)
    record_property("joint_ulps", joint_ulps)


def test_h18_band_only_rates_align_to_delivered_pixels():
    """Band-only electron rates and pedestals repeat on the two spatial axes."""
    bands = (*BANDS, ox.Band(500, 550))
    detector = make_detector(ox.DeliveredVarianceDetector, (2, 3))
    rate = ox.Rates(bands, "electron", planet=jnp.array([2.0, 3.0]))
    plan = ox.FramePlan(1.0, 2)
    delivered = jnp.full((2, 2, 3), 2.0)
    mean, variance = detector.mean_and_variance(
        rate, plan, variance=delivered, offset=jnp.array([1.0, 4.0])
    )
    np.testing.assert_array_equal(
        mean, np.broadcast_to(np.array([3.0, 7.0])[:, None, None], delivered.shape)
    )
    np.testing.assert_array_equal(variance, delivered)


def test_ramp_plan_group_count_is_static():
    """The group count fixes treedef identity without becoming a dynamic leaf."""
    plan = ox.RampPlan(0.4, 4, 3)
    assert len(jax.tree.leaves(plan)) == 2
    assert jax.tree.structure(plan) != jax.tree.structure(ox.RampPlan(0.4, 5, 3))
    with pytest.raises(ValueError, match="n_groups"):
        ox.RampPlan(0.4, 4.0, 3)
