"""Provenance of the zero-point conversion at the observation binding."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import arcsec2rad
from hwoutils.epoch import Epoch
from hwoutils.leaves import canonical
from hwoutils.provenance import StampMismatchError, build_stamps
from test_detector_head_support import BANDS, make_detector, measurement

import optixstuff as ox
from optixstuff import testing
from optixstuff.spectral import Band

FLOAT64 = pytest.mark.float64_only(
    reason="observation binding and likelihood use float64"
)
OMEGA_SR = (0.01 * arcsec2rad) ** 2
CALIBRATION_BAND = Band(400.0, 800.0)


def zero_point(*, photmjsr=4.0, gain=2.0):
    """Build a header-calibrated zero point at the test detector's pixel size."""
    aperture = ox.ReferenceAperture(
        kind="infinite", radius_arcsec=None, annulus_arcsec=None, configuration="cfg"
    )
    return ox.ZeroPoint.build(
        band=CALIBRATION_BAND,
        aperture=aperture,
        nodes_nm=jnp.array([400.0, 500.0, 800.0]),
        weights_nm=jnp.array([2.0, 2.0, 2.0]),
        response=jnp.array([0.5, 0.625, 1.0]),
        reference_node_fractions=jnp.array([1.0, 1.0, 1.0]),
        pixel_solid_angle_sr=OMEGA_SR,
        photmjsr=photmjsr,
        gain=gain,
    )


def delivered(
    detector,
    values,
    variance,
    *,
    kind="variance",
    unit="MJy",
    bands=(CALIBRATION_BAND,),
    **kwargs,
):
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
        0.0, ox.Pointing(0.0), plan, epoch=Epoch(), instrument="d", bands=bands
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
@pytest.mark.parametrize("bands", [BANDS, (ox.Band(450, 500), ox.Band(600, 700))])
def test_one_zero_point_calibrates_one_band(bands):
    """Fails if a scalar conversion accepts multiple bands or a different band."""
    detector = make_detector(ox.DeliveredVarianceDetector)
    shape = (len(bands), 1, 1)
    data, plan = delivered(
        detector, jnp.full(shape, 6.0), jnp.full(shape, 4.0), bands=bands
    )
    with pytest.raises(ValueError, match="one band" if len(bands) > 1 else "band"):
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


@FLOAT64
def test_stack_keeps_detector_stamp():
    """Fails if a stack loses the binding class, mask, calibration or event order."""
    detector = make_detector(ox.DeliveredVarianceDetector)
    zp = zero_point()
    data, plan = delivered(detector, [[[6.0]]], [[[8.0]]])
    a = detector.bind(data, plan, variance_source="delivered", zero_point=zp)
    later = replace(
        data,
        exposure=replace(data.exposure, time_d=2.0),
        valid=jnp.zeros_like(data.valid),
    )
    b = detector.bind(later, plan, variance_source="delivered", zero_point=zp)
    batch = ox.stack_observations((a, b), axis="event")
    assert batch.leading_axes == ("event", "band")
    np.testing.assert_array_equal(batch.valid[:, 0, 0, 0], [True, False])
    np.testing.assert_array_equal(batch.observed[:, 0, 0, 0], [3, 0])
    assert dict(batch.built_at)["detector_class"] == dict(a.built_at)["detector_class"]
    assert batch.child_stamps == (a.built_at, b.built_at)
    with pytest.raises(StampMismatchError):
        batch.check_zero_point(zero_point(gain=4.0))
    old = build_stamps(observations=(a.built_at, b.built_at))
    with pytest.raises(StampMismatchError, match="detector_class"):
        replace(batch, built_at=old)
    # Deserialization can bypass Equinox construction checks.
    stale = replace(batch)
    object.__setattr__(stale, "built_at", old)
    with pytest.raises(StampMismatchError, match="detector_class"):
        stale.check_zero_point(zp)
    with pytest.raises(StampMismatchError, match="detector_class"):
        detector.score(stale, ox.Rates((zp.band,), "electron", planet=1.0))
    with pytest.raises(ValueError, match="exposures"):
        ox.stack_observations((a, b), axis="draw")
    both = ox.stack_observations((batch, batch), axis="draw")
    assert both.leading_axes == ("draw", "event", "band")
    assert both.observed.shape == (2, 2, 1, 1, 1) and both.valid.shape == (2, 1, 1, 1)


@FLOAT64
def test_parity_draw_binding():
    """Fails if a draw duplicates the mask or loses its own variance or stamp."""
    detector = make_detector(ox.DeliveredVarianceDetector)
    zp = zero_point()
    bound = []
    for value in (6.0, 10.0):
        data, plan = delivered(detector, [[[value]]], [[[value + 2]]])
        bound.append(
            detector.bind(data, plan, variance_source="delivered", zero_point=zp)
        )
    first, second = bound
    batch = ox.stack_observations(bound, axis="draw")
    # Test-only copy of the previous draw binding and provenance expression.
    expected = replace(
        first,
        observed=jnp.stack([o.observed for o in bound]),
        variance=jnp.stack([o.variance for o in bound]),
        built_at=tuple(
            sorted(
                (
                    ("detector_class", dict(first.built_at)["detector_class"]),
                    *build_stamps(observations=tuple(o.built_at for o in bound)),
                )
            )
        ),
    )
    assert batch.built_at == expected.built_at
    for attr in ("observed", "variance", "valid"):
        np.testing.assert_array_equal(getattr(batch, attr), getattr(expected, attr))
    with pytest.raises(ValueError, match="masks"):
        ox.stack_observations(
            [first, replace(second, valid=~second.valid)], axis="draw"
        )
    with pytest.raises(ValueError, match="dtypes"):
        ox.stack_observations(
            [first, canonical(second, precision="float32")],
            axis="event",
        )
    with pytest.raises(ValueError, match="grid"):
        detector.bind(
            replace(
                data, image=replace(data.image, grid=replace(detector.grid, center_x=2))
            ),
            plan,
            variance_source="delivered",
            zero_point=zp,
        )


@FLOAT64
def test_obsolete_count_binding():
    """A serialized binding from the former detector module requires rebuilding."""
    detector = make_detector(ox.EMCCDDetector, em_gain=10.0, threshold_e=5.0)
    plan = ox.FramePlan(1.0, 2)
    obs = detector.bind(
        measurement(detector, [[[1.0]]], plan), plan, variance_source="model"
    )
    old = build_stamps(detector_class="optixstuff.detector.EMCCDDetector")
    assert dict(obs.built_at)["detector_class"] != dict(old)["detector_class"]
    object.__setattr__(obs, "built_at", old)
    with pytest.raises(StampMismatchError, match="obsolete EMCCDDetector"):
        detector.log_prob(obs, ox.Rates(BANDS, "electron", planet=1.0))
