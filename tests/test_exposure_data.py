"""Synthetic measured images and their exposure geometry."""

from dataclasses import fields, replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.epoch import Epoch
from hwoutils.provenance import build_stamps
from hwoutils.testing import ulps

from optixstuff import (
    Band,
    Exposure,
    ExposureData,
    FramePlan,
    HostRecords,
    Image,
    Measure,
    PixelGrid,
    Pointing,
    Quadrature,
    stack_exposure_data,
)
from optixstuff.coronagraph import on_grid
from optixstuff.grids import (
    SkyMapping,
    SkyOrientation,
    coverage,
    footprint_overlap,
    integrate_footprints,
    resample,
)

FLOAT64 = pytest.mark.float64_only(reason="requires a float64 standard deviation")


@pytest.fixture(scope="module")
def measurement(precision):
    """Two synthetic bands on a four-by-four detector with 125 mas pixels."""
    grid = PixelGrid.regular((4, 4), 0.125, "arcsec")
    image = Image(
        jnp.ones((2, 4, 4), dtype=precision),
        grid,
        ("band",),
        Measure.integral(),
        "electrons",
    )
    rule = Quadrature.build((Band(500, 550), Band(550, 600)), order=2)
    exposure = Exposure(
        1.0,
        Pointing(0.0),
        FramePlan(2.0, 3),
        epoch=Epoch(2460000.5),
        instrument="eac1",
        bands=rule.bands,
    )
    return ExposureData(image, exposure)


def test_exposure_data_construction(measurement):
    """The array, axis and orientation contracts are checked exactly."""
    image, exposure = measurement.image, measurement.exposure
    mask = np.eye(4, dtype=bool)
    variance = np.full(image.data.shape, 2, dtype=np.int16)
    data = ExposureData(image, exposure, valid=mask, variance=variance)
    assert data.image.data is image.data
    assert measurement.variance is None
    assert measurement.flags is None
    np.testing.assert_array_equal(measurement.valid, np.ones(image.data.shape, bool))
    assert data.valid.dtype == jnp.bool_
    np.testing.assert_array_equal(data.valid, np.broadcast_to(mask, image.data.shape))
    assert data.variance.dtype == image.data.dtype
    np.testing.assert_array_equal(data.variance, variance)
    counts = replace(image, data=jnp.zeros(image.data.shape, dtype=jnp.int32))
    integer_data = ExposureData(counts, exposure)
    assert integer_data.image.data is counts.data
    singular = replace(counts, quantity="electron")
    assert ExposureData(singular, exposure).image.data is counts.data
    np.testing.assert_array_equal(integer_data.target_px(), measurement.target_px())
    with pytest.raises(ValueError, match=r"image\.data"):
        ExposureData(replace(counts, quantity="photons"), exposure)
    count_variance = ExposureData(counts, exposure, variance=variance)
    np.testing.assert_array_equal(count_variance.variance, variance)
    with pytest.raises(ValueError, match="valid"):
        ExposureData(image, exposure, valid=np.ones((4, 4)))
    with pytest.raises(ValueError, match="flags"):
        ExposureData(image, exposure, flags=np.ones(image.data.shape, dtype=np.int8))
    with pytest.raises(ValueError, match="orientation"):
        grid = replace(image.grid, orientation=SkyOrientation(0))
        ExposureData(replace(image, grid=grid), exposure)
    with pytest.raises(ValueError, match="band"):
        ExposureData(replace(image, data=image.data[:1]), exposure)
    with pytest.raises(ValueError, match="leading_axes"):
        ExposureData(replace(image, leading_axes=("wavelength",)), exposure)


@FLOAT64
@pytest.mark.parametrize(
    "deviation",
    [2.0**64 * (1 - 3 * 2.0**-27), np.nextafter(2.0**-75, np.inf)],
    ids=["largest-finite", "smallest-subnormal"],
)
def test_standard_deviation_squared_before_image_cast(measurement, deviation):
    """A single rounding of the float64 square gives the exact float32 bits."""
    image = replace(measurement.image, data=measurement.image.data.astype(jnp.float32))
    sigma = np.full(image.data.shape, deviation, dtype=np.float64)
    variance = ExposureData(
        image, measurement.exposure, standard_deviation=sigma
    ).variance
    assert variance.dtype == jnp.float32
    expected = np.square(sigma).astype(np.float32)
    np.testing.assert_array_equal(
        np.asarray(variance).view(np.uint32), expected.view(np.uint32)
    )


def test_traced_standard_deviation_checks_valid_pixels(measurement):
    """Negative and infinite deviations may occur only at masked pixels under JIT."""

    @eqx.filter_jit
    def variance(sigma, valid):
        return ExposureData(
            measurement.image,
            measurement.exposure,
            standard_deviation=sigma,
            valid=valid,
        ).variance

    sigma = jnp.full_like(measurement.image.data, 2.0).at[0, 0, 0].set(-1)
    sigma = sigma.at[0, 0, 1].set(jnp.inf)
    valid = measurement.valid.at[0, 0, :2].set(False)
    np.testing.assert_array_equal(variance(sigma, valid), np.where(valid, 4.0, np.nan))
    for index in (0, 1):
        with pytest.raises(eqx.EquinoxRuntimeError, match="standard_deviation"):
            variance(sigma, valid.at[0, 0, index].set(True)).block_until_ready()


def test_invalid_flag_bits_define_valid(measurement):
    """A hand-built NumPy bit mask gives exact truth for each flag combination."""
    image, exposure = measurement.image, measurement.exposure
    flags = np.zeros(image.data.shape, dtype=np.uint8)
    flags[0, 0, :] = [0, 1, 2, 3]
    expected = (flags & 2) == 0
    kwargs = dict(flags=flags, flag_names=("warning", "bad"), invalid_flags=("bad",))
    data = ExposureData(image, exposure, **kwargs)
    assert data.flags.dtype == flags.dtype
    np.testing.assert_array_equal(data.flags, flags)
    np.testing.assert_array_equal(data.valid, expected)
    np.testing.assert_array_equal(
        ExposureData(image, exposure, valid=expected, **kwargs).valid, expected
    )
    with pytest.raises(ValueError, match=r"valid.*flags"):
        ExposureData(image, exposure, valid=np.ones((4, 4), bool), **kwargs)


def test_commanded_target_position(measurement):
    """Two 125 mas pixels shift x by two at any roll, within four ULPs."""
    image, exposure = measurement.image, measurement.exposure
    cx, cy = image.grid.center_x, image.grid.center_y
    center = jnp.asarray([cx, cy], dtype=image.data.dtype)
    assert jnp.all(jnp.abs(measurement.target_px() - center) <= ulps(4, center))
    shifted = eqx.tree_at(lambda x: x.pointing, exposure, Pointing(90.0, [250.0, 0.0]))
    expected = jnp.asarray([cx + 2, cy], dtype=image.data.dtype)
    pixels = ExposureData(image, shifted).target_px()
    assert jnp.all(jnp.abs(pixels - expected) <= ulps(4, expected))


def test_absolute_sky_orientation_and_round_trip(measurement):
    """Pointing's parity -1 formula anchors signs. Inversion allows eight ULPs."""
    image, exposure = measurement.image, measurement.exposure
    cx, cy = image.grid.center_x, image.grid.center_y
    assert measurement.sky_to_pixel(0.125, 0.0, -1) == (cx - 1, cy)
    assert measurement.sky_to_pixel(0.0, 0.125, -1) == (cx, cy + 1)
    rotated = eqx.tree_at(
        lambda x: x.pointing, exposure, Pointing(90.0, [125.0, -125.0])
    )
    data = ExposureData(image, rotated)
    # x = -east*cos + north*sin; y = east*sin + north*cos.
    x, _ = data.sky_to_pixel(0.0, 0.125, -1)
    assert x > cx + 1
    sky = jnp.asarray([0.125, -0.25], dtype=image.data.dtype)
    recovered = jnp.stack(
        data.sky_mapping(-1).pixel_to_sky(*data.sky_to_pixel(*sky, -1))
    )
    assert jnp.all(jnp.abs(recovered - sky) <= ulps(8, sky))


def test_roll_is_traced_without_recompiling(measurement):
    """Two rolls share one trace and match eager values within four ULPs."""
    traces = []

    def locate(roll):
        traces.append(None)
        exposure = eqx.tree_at(
            lambda x: x.pointing.roll_deg, measurement.exposure, roll
        )
        return ExposureData(measurement.image, exposure).sky_to_pixel(0.125, -0.125, -1)

    locate_jit = jax.jit(locate)
    for roll in (0.0, 90.0):
        value = jnp.asarray(roll, dtype=measurement.image.data.dtype)
        expected = jnp.stack(locate(value))
        assert jnp.all(
            jnp.abs(jnp.stack(locate_jit(value)) - expected) <= ulps(4, expected)
        )
    assert len(traces) == 3  # Two eager calls and one trace.


@pytest.fixture(scope="module")
def events(measurement):
    """Two events whose masks, rolls and times differ on the same detector."""
    exposure = eqx.tree_at(
        lambda x: (x.pointing, x.time_d),
        measurement.exposure,
        (Pointing(90.0), measurement.exposure.time_d + 1),
    )
    second = ExposureData(measurement.image, exposure, valid=np.eye(4, dtype=bool))
    return measurement, second


def test_crop_origin_is_static_validated_and_carried(events):
    """Fails if the crop origin is lost by take or stack, or a bad one is accepted.

    Truth: an exact tuple of two non-negative integers, carried unchanged by
    ``take`` and ``stack_exposure_data``; stacking crops of different origins
    is refused; a negative, fractional or short origin raises.
    """
    first = events[0]
    assert first.origin_yx == (0, 0)
    cropped = ExposureData(first.image, first.exposure, origin_yx=(3, 7))
    assert cropped.origin_yx == (3, 7)
    stacked = stack_exposure_data((cropped, cropped))
    assert stacked.origin_yx == (3, 7)
    assert stacked.take(1).origin_yx == (3, 7)
    with pytest.raises(ValueError, match="origin_yx"):
        stack_exposure_data((cropped, first))
    for bad in ((-1, 0), (0.5, 1), (1,)):
        with pytest.raises(ValueError, match="origin_yx"):
            ExposureData(first.image, first.exposure, origin_yx=bad)


def test_stack_events_and_take(events):
    """Fails if taking an event loses its arrays, including the signed pedestal."""
    pedestals = jnp.asarray([-2.5, 0.75], dtype=events[0].exposure.time_d.dtype)
    events = tuple(
        replace(data, exposure=replace(data.exposure, pedestal_e_per_s=pedestal))
        for data, pedestal in zip(events, pedestals, strict=True)
    )
    stacked = stack_exposure_data(events)
    assert stacked.image.leading_axes == ("event", "band")
    assert stacked.image.data.shape == (2, 2, 4, 4)
    rolls = jnp.stack([data.exposure.pointing.roll_deg for data in events])
    times = jnp.stack([data.exposure.time_d for data in events])
    np.testing.assert_array_equal(stacked.exposure.pointing.roll_deg, rolls)
    np.testing.assert_array_equal(stacked.exposure.time_d, times)
    assert jnp.array_equal(stacked.exposure.pedestal_e_per_s, pedestals)
    np.testing.assert_array_equal(
        stacked.target_px(), [data.target_px() for data in events]
    )
    with pytest.raises(ValueError, match="take"):
        stacked.sky_to_pixel(0.0, 0.0, -1)
    with pytest.raises(ValueError, match="take"):
        stacked.sky_mapping(-1).pixel_to_sky(0.0, 0.0)
    for index, data in enumerate(events):
        assert eqx.tree_equal(stacked.take(index), data)
    draws = stack_exposure_data((stacked, stacked), axis="draw")
    assert draws.image.leading_axes == ("draw", "event", "band")
    assert eqx.tree_equal(draws.take(-1, axis="draw"), stacked)
    assert eqx.tree_equal(draws.take(1).take(0, axis="draw"), events[1])


def test_stack_accepts_events_for_one_instant_on_different_splits(events):
    """Fails if two epochs for one instant stay unequal metadata and block a stack.

    ``Epoch(2460000.0, 0.5)`` and ``Epoch(2460000.5)`` name one instant. The
    events carry equal treedefs, stack on the event axis, and the stacked
    exposure holds the first event's epoch. Exact.
    """
    first, second = events
    other = replace(second.exposure, epoch=Epoch(2460000.0, 0.5))
    assert first.exposure.epoch == other.epoch
    assert jax.tree.structure(first.exposure) == jax.tree.structure(other)
    moved = replace(second, exposure=other)
    stacked = stack_exposure_data((first, moved))
    assert stacked.exposure.epoch == first.exposure.epoch
    assert stacked.exposure.on_epoch(first.exposure.epoch) is stacked.exposure


@pytest.fixture(scope="module")
def mismatches(measurement):
    """Pairs with one incompatible field for the homogeneous-stack checks."""
    image, exposure = measurement.image, measurement.exposure
    flags = np.zeros(image.data.shape, np.uint8)
    flag_policy = dict(
        flags=flags, flag_names=("warning", "bad"), invalid_flags=("bad",)
    )
    flagged = ExposureData(image, exposure, **flag_policy)
    by_image = {
        "grid": dict(grid=PixelGrid.regular(image.grid.shape, 0.25, "arcsec")),
        "quantity": dict(quantity="photons"),
        "measure": dict(measure=Measure.intensive()),
        "reconstruction": dict(reconstruction="nearest"),
        "dtype": dict(data=image.data.astype(jnp.int32)),
    }
    by_exposure = {
        "bands": dict(bands=exposure.bands[::-1]),
        "instrument": dict(instrument="other"),
        "epoch": dict(epoch=Epoch(2460001.5)),
        "plan": dict(plan=None),
        "offset_mas": dict(pointing=Pointing(0, [0, 0])),
        "exposure leaf shape": dict(plan=FramePlan([2.0, 2.0], 3)),
        "exposure leaf dtype": dict(plan=FramePlan(2.0, 3.0)),
    }
    by_data = {
        "variance": dict(variance=image.data),
        "flags": dict(flags=flags),
        "built_at": dict(built_at=build_stamps(producer="different")),
    }
    by_flag = {
        "flag_names": dict(flag_names=("bad", "warning")),
        "invalid_flags": dict(invalid_flags=("warning",)),
        "flags dtype": dict(flags=flags.astype(np.uint16)),
    }
    return {
        **{
            field: (measurement, ExposureData(replace(image, **change), exposure))
            for field, change in by_image.items()
        },
        **{
            field: (measurement, ExposureData(image, replace(exposure, **change)))
            for field, change in by_exposure.items()
        },
        **{
            field: (measurement, ExposureData(image, exposure, **change))
            for field, change in by_data.items()
        },
        **{
            field: (flagged, ExposureData(image, exposure, **(flag_policy | change)))
            for field, change in by_flag.items()
        },
    }


@pytest.mark.parametrize(
    "field",
    [
        "grid",
        "quantity",
        "measure",
        "reconstruction",
        "dtype",
        "bands",
        "instrument",
        "epoch",
        "plan",
        "offset_mas",
        "exposure leaf shape",
        "exposure leaf dtype",
        "variance",
        "flags",
        "flag_names",
        "invalid_flags",
        "flags dtype",
        "built_at",
    ],
)
def test_stack_refuses_heterogeneous_items(mismatches, field):
    """One differing field must raise and identify item 1 and that field exactly."""
    with pytest.raises(ValueError, match=rf"item 1.*{field}"):
        stack_exposure_data(mismatches[field])


@pytest.mark.parametrize("field", ["shape", "leading_axes"])
def test_draw_stack_refuses_different_event_images(events, field):
    """The field in the error identifies a mismatched image shape or axes."""
    first = stack_exposure_data(events[:1])
    second = stack_exposure_data(events) if field == "shape" else events[0]
    image_field = "data shape" if field == "shape" else field
    with pytest.raises(ValueError, match=rf"item 1: image\.{image_field}"):
        stack_exposure_data((first, second), axis="draw")


def test_stack_refuses_wrong_axis_and_unequal_draw_exposures(events):
    """Fails if invalid axes or draws with unequal exposures are stacked."""
    with pytest.raises(ValueError, match=r"item 1.*exposure"):
        stack_exposure_data(events, axis="draw")
    first = events[0]
    different_pedestal = replace(
        first, exposure=replace(first.exposure, pedestal_e_per_s=-2.5)
    )
    with pytest.raises(ValueError, match=r"item 1.*draw exposure"):
        stack_exposure_data((first, different_pedestal), axis="draw")
    draw = stack_exposure_data((events[0],), axis="draw")
    with pytest.raises(ValueError, match=r"item 0.*leading_axes"):
        stack_exposure_data((draw,), axis="event")
    with pytest.raises(ValueError, match=r"item 0.*leading_axes"):
        stack_exposure_data((draw,), axis="draw")
    with pytest.raises(ValueError, match=r"item 0.*axis"):
        stack_exposure_data(events, axis="band")
    with pytest.raises(ValueError, match="items"):
        stack_exposure_data(())


def test_host_records_are_aligned_and_separate(events):
    """The original file names and event count give exact host alignment."""
    first = HostRecords("event", {"file": ("a.fits",)})
    second = HostRecords("event", {"file": ("b.fits",)})
    combined = HostRecords.concatenate((first, second))
    stacked = stack_exposure_data(events)
    first.require_aligned(events[0])
    combined.require_aligned(stacked)
    assert len(combined) == 2
    assert combined.row(0) == {"file": "a.fits"}
    assert combined.row(1) == {"file": "b.fits"}
    with pytest.raises(ValueError, match="event"):
        HostRecords("event", {"file": ("a", "b", "c")}).require_aligned(stacked)
    with pytest.raises(ValueError, match="columns"):
        HostRecords.concatenate((first, HostRecords("event", {"target": ("b",)})))
    assert {field.name for field in fields(ExposureData)} == {
        "image",
        "variance",
        "valid",
        "flags",
        "exposure",
        "flag_names",
        "invalid_flags",
        "built_at",
        "origin_yx",
    }
    assert all(isinstance(leaf, jax.Array) for leaf in jax.tree.leaves(stacked))


def test_plane_contract(measurement):
    """Fails if a band is silently chosen or a crop relabels the acquisition."""
    image = replace(measurement.image, data=measurement.image.data.at[1].set(7))
    data = replace(measurement, image=image, origin_yx=(1, 3))
    assert data.acquisition_key() == (*measurement.exposure.acquisition_key(), (1, 3))
    with pytest.raises(ValueError, match="band"):
        data.plane(quantity="electrons")
    with pytest.raises(ValueError, match="quantity"):
        data.plane(band=1, quantity="electron/s")
    stacked = stack_exposure_data([data, data])
    plane = stacked.plane(band=1, quantity="electrons")
    assert plane.leading_axes == ("event",)
    for conflict in (
        dict(leading_axes=()),
        dict(measure=Measure.intensive()),
        dict(grid=replace(image.grid, center_y=0)),
    ):
        with pytest.raises(ValueError, match="plane"):
            stacked.plane(band=1, quantity="electrons", **conflict)
    np.testing.assert_array_equal(plane.data, 7)
    assert plane.measure == image.measure and plane.grid == image.grid
    with pytest.raises(ValueError, match="footprint"):
        stack_exposure_data(
            [data, replace(data, image=replace(image, footprint="box"))]
        )


def test_source_lands_at_documented_pixel():
    """Fails if roll, parity, detector pointing or (column,row) is reversed.

    The basis sends a (+2,-1) pixel step to (0.75,-0.5) arcsec. At
    +90 degrees a source (0.5,0.25) contributes (-p/4,0.5) arcsec.
    Floating-point tolerance covers the trigonometric round trip.
    """
    for shape, parity, roll in (((7, 9), -1, 90), ((6, 8), 1, 450)):
        grid = PixelGrid(shape, 3, 4, ((0.5, 0.25), (0.125, 0.75)), "arcsec")
        mapping = SkyMapping(
            grid, SkyOrientation(roll, parity), [0.75 + parity * 0.25, -1]
        )
        xy = mapping.sky_to_pixel(0.5, 0.25)
        np.testing.assert_allclose(xy, [5, 3], rtol=0, atol=float(ulps(16, 5.0)))
        for sky in (
            mapping.pixel_to_sky(*xy),
            [a[3, 5] for a in mapping.sky_coordinates()],
        ):
            np.testing.assert_allclose(
                sky, [0.5, 0.25], rtol=0, atol=float(ulps(16, 1.0))
            )
        with pytest.raises(ValueError, match="unrotated"):
            mapping.sky_axes()
        with pytest.raises(ValueError, match="diagonal"):
            grid.regular_axes()
        impulse = Image(
            jnp.zeros(shape).at[4, 3].set(1),
            grid,
            (),
            Measure.integral(),
            "electron",
            footprint="box",
        )
        moved = integrate_footprints(
            impulse, footprint_overlap(grid, grid, shift_xy_px=(2, -1))
        )
        np.testing.assert_array_equal(moved.data, jnp.zeros(shape).at[3, 5].set(1))
        samples = replace(impulse, footprint=None, reconstruction="nearest")
        for read in (on_grid, resample):
            shifted = read(samples, grid, shift_xy_px=(2, -1))
            np.testing.assert_array_equal(shifted.data, moved.data)
            np.testing.assert_array_equal(
                shifted.data, read(samples, grid, shift_pix=(2, -1)).data
            )
            with pytest.raises(ValueError, match="only"):
                read(samples, grid, shift_pix=(1, 1), shift_xy_px=(1, 1))
        np.testing.assert_array_equal(
            coverage(grid, grid, shift_xy_px=(2, -1)),
            coverage(grid, grid, shift_pix=(2, -1)),
        )


def test_mapping_round_trip(measurement):
    """Fails if half-samples are rounded, or redundant parity and roll disagree."""
    image = measurement.image
    with pytest.raises(ValueError, match="orientation"):
        image.sky_mapping()
    oriented = replace(
        image, grid=replace(image.grid, orientation=SkyOrientation(360, -1))
    )
    mapping = oriented.sky_mapping(roll_deg=0)
    x, y = mapping.sky_axes()
    np.testing.assert_array_equal(x, [3 / 16, 1 / 16, -1 / 16, -3 / 16])
    np.testing.assert_array_equal(y, -x)
    np.testing.assert_array_equal(mapping.sky_to_pixel(0, 0), [1.5, 1.5])
    oriented.sky_mapping(roll_deg=np.spacing(np.float32(360)))
    with pytest.raises(ValueError, match="roll"):
        oriented.sky_mapping(roll_deg=2 * np.spacing(np.float32(360)))
    with pytest.raises(ValueError, match="parity"):
        oriented.sky_mapping(parity=1)
    with pytest.raises(ValueError, match="unoriented"):
        SkyMapping(oriented.grid, SkyOrientation(0))
    with pytest.raises(ValueError, match="finite pair"):
        SkyMapping(image.grid, SkyOrientation(0), [1, np.nan])
    huge = replace(image.grid, center_x=2**24 + 1.5)
    assert huge.regular_axes().x[1] == -(2**24 + 0.5) / 8
