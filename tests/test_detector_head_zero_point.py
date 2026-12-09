"""Provenance of the zero-point conversion at the observation binding."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import arcsec2rad
from hwoutils.epoch import Epoch
from hwoutils.provenance import StampMismatchError
from test_detector_head_support import BANDS, make_detector, measurement

import optixstuff as ox
from optixstuff import testing
from optixstuff.spectral import Band

FLOAT64 = pytest.mark.float64_only(
    reason="observation binding and likelihood use float64"
)
OMEGA_SR = (0.01 * arcsec2rad) ** 2


def zero_point(*, photmjsr=4.0, gain=2.0):
    """Build a header-calibrated zero point at the test detector's pixel size."""
    aperture = ox.ReferenceAperture(
        kind="infinite", radius_arcsec=None, annulus_arcsec=None, configuration="cfg"
    )
    return ox.ZeroPoint.build(
        band=Band(400.0, 800.0),
        aperture=aperture,
        nodes_nm=jnp.array([400.0, 500.0, 800.0]),
        weights_nm=jnp.array([2.0, 2.0, 2.0]),
        response=jnp.array([0.5, 0.625, 1.0]),
        reference_node_fractions=jnp.array([1.0, 1.0, 1.0]),
        pixel_solid_angle_sr=OMEGA_SR,
        photmjsr=photmjsr,
        gain=gain,
    )


def delivered(detector, values, variance, *, kind="variance", unit="MJy", **kwargs):
    """Bind a surface-brightness exposure with a delivered uncertainty plane."""
    plan = ox.FramePlan(1.0, 2)
    image = ox.Image(
        jnp.asarray(values),
        detector.grid,
        ("band",),
        ox.Measure.density("sr"),
        unit,
    )
    exposure = ox.Exposure(
        0.0, ox.Pointing(0.0), plan, epoch=Epoch(), instrument="d", bands=BANDS
    )
    return ox.ExposureData(
        image, exposure, **{kind: jnp.asarray(variance)}, **kwargs
    ), plan


@FLOAT64
@pytest.mark.parametrize(
    "case", ["native", "delivered", "pedestal", "calibrated", "calibrated_variance"]
)
def test_bind_masks_nan_before_arithmetic(case):
    """Binding tolerates masked NaNs even when JAX checks every operation."""
    valid = [[[True, False]]]
    values = [[[6.0, np.nan]]]
    variance = [[[8.0, np.nan]]]
    calibration = None
    pedestal = None
    expected = 6.0
    expected_variance = None
    if case in {"native", "pedestal"}:
        detector = make_detector(ox.IdealDetector, (1, 2))
        plan = ox.FramePlan(1.0, 2)
        data = measurement(detector, values, plan, valid=valid)
        if case == "pedestal":
            pedestal, expected = 2.0, 4.0
    else:
        detector = make_detector(ox.DeliveredVarianceDetector, (1, 2))
        if case == "delivered":
            plan = ox.FramePlan(1.0, 2)
            data = measurement(detector, values, plan, variance=variance, valid=valid)
            expected_variance = 8.0
        else:
            if case == "calibrated_variance":
                values = [[[6.0, 11.0]]]
            data, plan = delivered(detector, values, variance, valid=valid)
            calibration = zero_point()
            expected, expected_variance = 3.0, 2.0

    with jax.debug_nans(True):
        observation = detector.bind(
            data,
            plan,
            variance_source=detector.variance_sources[0],
            zero_point=calibration,
            pedestal=pedestal,
        )

    np.testing.assert_array_equal(observation.valid, valid)
    np.testing.assert_array_equal(observation.observed, [[[expected, 0.0]]])
    if expected_variance is None:
        assert observation.variance is None
    else:
        np.testing.assert_array_equal(
            observation.variance, [[[expected_variance, 1.0]]]
        )
    if pedestal is not None:
        np.testing.assert_array_equal(observation.pedestal, [[[pedestal, pedestal]]])


@FLOAT64
def test_h17_calibration_and_provenance():
    """A zero point converts data and variance, sanitizes invalid pixels, and stamps."""
    detector = make_detector(ox.DeliveredVarianceDetector, (1, 2))
    data, plan = delivered(
        detector,
        [[[6.0, np.nan]]],
        [[[8.0, np.nan]]],
        valid=jnp.array([[[True, False]]]),
    )
    first = testing.check_detector_binding(
        detector,
        data,
        plan,
        variance_source="delivered",
        zero_point=zero_point(),
        observed=[[[3.0, 0.0]]],
        variance=[[[2.0, 1.0]]],
    )
    second = detector.bind(
        data, plan, variance_source="delivered", zero_point=zero_point()
    )
    assert first.built_at == second.built_at
    np.testing.assert_array_equal(data.variance, [[[8.0, np.nan]]])
    third = detector.bind(
        data, plan, variance_source="delivered", zero_point=zero_point(gain=4.0)
    )
    assert (
        dict(first.built_at)["zero_point_conversion"]
        != dict(third.built_at)["zero_point_conversion"]
    )
    assert dict(first.built_at)["data"] == dict(third.built_at)["data"]


@FLOAT64
def test_h28_gain_changes_the_stamps_and_the_check():
    """Zero points that differ only in gain are told apart by stamps and the digest."""
    detector = make_detector(ox.DeliveredVarianceDetector, (1, 2))
    data, plan = delivered(detector, [[[6.0, 8.0]]], [[[4.0, 4.0]]])
    first, second = zero_point(gain=2.0), zero_point(gain=4.0)
    differing = {
        label
        for (label, a), (_, b) in zip(first.built_at, second.built_at, strict=True)
        if a != b
    }
    assert differing == {"gain"}  # the detector owns the gain; the stamp records it
    one = detector.bind(data, plan, variance_source="delivered", zero_point=first)
    two = detector.bind(data, plan, variance_source="delivered", zero_point=second)
    facts = dict(one.built_at)
    assert facts["zero_point_conversion"] != dict(two.built_at)["zero_point_conversion"]
    assert "zero_point_stamps" in facts
    assert facts["zero_point_source"] == "str:MJy"
    assert one.check_zero_point(first) == ()
    with pytest.raises(StampMismatchError, match="zero_point_conversion"):
        one.check_zero_point(second)


@FLOAT64
def test_h29_conversion_is_from_data_and_a_zero_point_only():
    """Planes equal ZeroPoint.from_data bit for bit; other objects are refused."""
    detector = make_detector(ox.DeliveredVarianceDetector, (1, 2))
    zp = zero_point()
    data, plan = delivered(detector, [[[6.0, 8.0]]], [[[4.0, 9.0]]])
    observation = detector.bind(data, plan, variance_source="delivered", zero_point=zp)
    for plane, got, raw, unit in (
        ("image", observation.observed, data.image.data, "MJy"),
        ("variance", observation.variance, data.variance, "(MJy)^2"),
    ):
        plane_image = replace(data.image, data=raw, quantity=unit)
        np.testing.assert_array_equal(got, zp.from_data(plane_image, plane).data)
    sigma, plan = delivered(
        detector, [[[6.0, 8.0]]], [[[2.0, 3.0]]], kind="standard_deviation"
    )
    deviation = detector.bind(sigma, plan, variance_source="delivered", zero_point=zp)
    np.testing.assert_array_equal(deviation.variance, observation.variance)
    assert dict(deviation.built_at)["variance_derived_from"] == "str:standard_deviation"

    class Duck:
        scale = 2.0
        source_quantity = "MJy"
        target_quantity = "electron/s"
        data_unit = "MJy/sr"

    for wrong in (Duck(), None):
        with pytest.raises(ValueError, match="ZeroPoint"):
            detector.bind(data, plan, variance_source="delivered", zero_point=wrong)


def test_h30_one_quantity_vocabulary():
    """Every plane word that ExposureData and ZeroPoint read is in the enumeration."""
    assert ox.PLANE_QUANTITIES == ("image", "variance", "standard_deviation")
    for plane in ox.PLANE_QUANTITIES:
        assert ox.plane_power(plane) in (1, 2)
        assert "(" in ox.plane_unit("MJy", plane) or plane == "image"
    with pytest.raises(ValueError, match="plane"):
        ox.plane_power("std")
    import optixstuff.data as data_module

    assert (data_module._VARIANCE, data_module._STANDARD_DEVIATION) == (
        ox.PLANE_QUANTITIES[1:]
    )
    detector = make_detector(ox.DeliveredVarianceDetector, (1, 2))
    data, _ = delivered(detector, [[[6.0, 8.0]]], [[[4.0, 9.0]]])
    with pytest.raises(ValueError, match="plane"):
        zero_point().from_data(data.image, "std")


@FLOAT64
def test_one_zero_point_calibrates_one_band():
    """A scalar conversion refuses an exposure with several bands."""
    detector = make_detector(ox.DeliveredVarianceDetector, (1, 2))
    plan = ox.FramePlan(1.0, 2)
    bands = (ox.Band(450, 500), ox.Band(600, 700))
    image = ox.Image(
        jnp.full((2, 1, 2), 6.0),
        detector.grid,
        ("band",),
        ox.Measure.density("sr"),
        "MJy",
    )
    exposure = ox.Exposure(
        0.0, ox.Pointing(0.0), plan, epoch=Epoch(), instrument="d", bands=bands
    )
    data = ox.ExposureData(image, exposure, variance=jnp.full((2, 1, 2), 4.0))
    with pytest.raises(ValueError, match="one band"):
        detector.bind(data, plan, variance_source="delivered", zero_point=zero_point())


def test_masked_standard_deviation_has_no_gradient_leak():
    """A NaN deviation on a masked pixel leaves the other gradients finite."""
    detector = make_detector(ox.DeliveredVarianceDetector, (1, 2))
    plan = ox.FramePlan(1.0, 2)
    exposure = ox.Exposure(
        0.0, ox.Pointing(0.0), plan, epoch=Epoch(), instrument="d", bands=BANDS
    )
    image = ox.Image(
        jnp.ones((1, 1, 2)),
        detector.grid,
        ("band",),
        ox.Measure.integral(),
        "electron/s",
    )

    def total(sigma):
        data = ox.ExposureData(
            image,
            exposure,
            standard_deviation=sigma,
            valid=jnp.array([[[True, False]]]),
        )
        return jnp.where(data.valid, data.variance, 0.0).sum()

    gradient = jax.grad(total)(jnp.array([[[2.0, jnp.nan]]]))
    assert np.all(np.isfinite(gradient))
