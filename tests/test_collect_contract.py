"""The pixel-integration contract of an abstract detector and the image tags."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import ulps

import optixstuff as ox
from optixstuff.grids import (
    Image,
    Measure,
    PixelGrid,
    footprint_overlap,
    integrate_footprints,
    resample,
)


def _fine(precision, *, measure=None, **tags):
    """A 4 by 6 field on a grid twice as fine as a 2 by 3 target."""
    grid = PixelGrid.regular((4, 6), 0.5, "arcsec")
    data = jnp.arange(24, dtype=precision).reshape(4, 6) + 1
    measure = measure or Measure.density("grid")
    return Image(data, grid, (), measure, "photon/s", "band_limited", **tags)


def test_default_collect_is_the_exact_area_overlap(precision):
    """Fails if the default pixel integral differs from the area overlap.

    The expected values are the 2 by 2 block sums of density times cell area,
    written from primitives; the exact-algebra tolerance is 4 ulps.
    """
    image = _fine(precision)
    target = PixelGrid.regular((2, 3), 1.0, "arcsec")
    detector = ox.IdealDetector(pixel_scale_arcsec=1.0, shape=(2, 3))
    out = detector.collect(image, target)
    blocks = np.asarray(image.data).reshape(2, 2, 3, 2).sum(axis=(1, 3)) * 0.25
    assert out.grid == target
    assert out.measure == Measure.integral()
    assert out.footprint == "box"
    np.testing.assert_array_max_ulp(out.data, blocks.astype(precision), maxulp=4)
    direct = integrate_footprints(image, footprint_overlap(image.grid, target))
    np.testing.assert_array_equal(out.data, direct.data)
    # An integral and the equal density collect to the same pixel values.
    integral = image.integrated()
    np.testing.assert_allclose(
        detector.collect(integral, target).data,
        out.data,
        atol=ulps(4, float(np.max(out.data))),
    )


def test_collect_refusals():
    """Fails if an intensive image, or a box image on another grid, is collected."""
    detector = ox.IdealDetector(pixel_scale_arcsec=1.0, shape=(2, 3))
    target = PixelGrid.regular((2, 3), 1.0, "arcsec")
    intensive = Image(
        jnp.ones((4, 6)),
        PixelGrid.regular((4, 6), 0.5, "arcsec"),
        (),
        Measure.intensive(),
        "1",
    )
    with pytest.raises(ValueError, match="intensive"):
        detector.collect(intensive, target)
    box = Image(
        jnp.ones((2, 3)),
        target,
        (),
        Measure.integral(),
        "photon/s",
        "nearest",
        footprint="box",
    )
    assert detector.collect(box, target) is box
    with pytest.raises(ValueError, match="footprint='box'"):
        detector.collect(box, PixelGrid.regular((1, 3), 1.0, "arcsec"))
    with pytest.raises(ValueError, match="only an integral"):
        Image(
            jnp.ones((2, 3)), target, (), Measure.density("grid"), "x", footprint="box"
        )
    with pytest.raises(ValueError, match="None or 'box'"):
        Image(jnp.ones((2, 3)), target, (), Measure.integral(), "x", footprint="disc")
    # A density view of a box image is no longer a box integral.
    assert box.density("grid").footprint is None


@pytest.mark.parametrize(
    ("cutoff", "message"),
    [
        (None, "must declare"),
        ((0.5, 0.3), "strictly below 0.5"),
        ((0.2, 0.51), "strictly"),
    ],
)
def test_band_limit_refusals(cutoff, message):
    """Fails if an undeclared or sub-Nyquist-violating cutoff reaches a Fourier op."""
    image = _fine(jnp.float32, cutoff_cycles_per_sample=cutoff)
    with pytest.raises(ValueError, match=message):
        ox.require_band_limit(image)
    nearest = Image(image.data, image.grid, (), image.measure, "x", "nearest")
    with pytest.raises(ValueError, match="band_limited"):
        ox.require_band_limit(nearest)
    good = _fine(jnp.float32, cutoff_cycles_per_sample=(0.25, 0.3))
    assert ox.require_band_limit(good) == (0.25, 0.3)
    with pytest.raises(ValueError, match="only a band_limited"):
        Image(
            image.data,
            image.grid,
            (),
            image.measure,
            "x",
            "linear",
            cutoff_cycles_per_sample=(0.2, 0.2),
        )
    with pytest.raises(ValueError, match="finite positive"):
        _fine(jnp.float32, cutoff_cycles_per_sample=(0.2, 0.0))


def test_tags_follow_the_values_and_die_on_resampling():
    """Fails if a tag is lost by a transform of the values or kept after resampling.

    The cutoff describes the grid the samples live on, so every resampling
    drops it; jit, tree maps and a measure change keep it.
    """
    image = _fine(jnp.float32, cutoff_cycles_per_sample=(0.25, 0.3))
    through = jax.jit(lambda im: jax.tree_util.tree_map(lambda x: 2 * x, im))(image)
    assert through.cutoff_cycles_per_sample == (0.25, 0.3)
    assert image.integrated().cutoff_cycles_per_sample == (0.25, 0.3)
    shifted = resample(
        image, PixelGrid.regular((2, 3), 1.0, "arcsec"), reconstruction="linear"
    )
    assert shifted.cutoff_cycles_per_sample is None
    # Metadata written before the tags existed still rebuilds an image.
    old = (image.grid, image.leading_axes, image.measure, image.quantity, "nearest")
    rebuilt = Image.tree_unflatten(old, (image.data,))
    assert rebuilt.footprint is None
    assert rebuilt.cutoff_cycles_per_sample is None


def test_padded_adds_native_margin_without_moving_pixels():
    """Fails if padding moves a pixel, rescales the basis or loses the frame.

    A pixel keeps its sky position: the same coordinate, one margin later in index.
    """
    grid = PixelGrid.regular((4, 6), 0.1, "arcsec", center=(1.0, 2.5))
    padded = grid.padded(3)
    assert padded.shape == (10, 12)
    assert padded.basis == grid.basis
    x, y = grid.pixel_to_unit(jnp.asarray(2.0), jnp.asarray(1.0))
    px, py = padded.pixel_to_unit(jnp.asarray(5.0), jnp.asarray(4.0))
    np.testing.assert_allclose([px, py], [x, y], atol=1e-15)
    assert grid.padded(0) == grid
    with pytest.raises(ValueError, match="nonnegative"):
        grid.padded(-1)


@pytest.mark.parametrize(
    "detector",
    [
        ox.IdealDetector(pixel_scale_arcsec=1.0, shape=(2, 2)),
        ox.Detector(pixel_scale_arcsec=1.0, shape=(2, 2), read_noise_e_rms=1.0),
        ox.EMCCDDetector(pixel_scale_arcsec=1.0, shape=(2, 2)),
    ],
    ids=["ideal", "analog", "emccd"],
)
def test_existing_detectors_keep_their_behaviour(detector):
    """Fails if a contract default changes what an existing detector reports."""
    assert detector.correlated is False
    grid = PixelGrid.regular((2, 2), 1.0, "arcsec")
    image = Image(
        jnp.ones((2, 2)), grid, (), Measure.integral(), "electron/s", "nearest"
    )
    assert detector.charge_rate(image) is image
    assert detector.margin_px() == 0
    fine = Image(
        jnp.arange(16.0).reshape(4, 4) + 1,
        PixelGrid.regular((4, 4), 0.5, "arcsec"),
        (),
        Measure.integral(),
        "electron/s",
        "nearest",
    )
    native = detector.native_rate(fine, grid)
    expected = detector.charge_rate(detector.collect(fine, grid))
    np.testing.assert_array_equal(native.data, expected.data)
    assert native.grid == grid
    assert native.footprint == "box"
    detector.check_zero_point(None)  # no gain or readout state to compare
    values = jnp.asarray([1.0, 391.0])
    np.testing.assert_array_equal(detector.electrons_to_dn(values), values)
    np.testing.assert_array_equal(detector.dn_to_electrons(values), values)


@pytest.mark.parametrize(
    "detector",
    [
        ox.IdealDetector(pixel_scale_arcsec=1.0, shape=(2, 3)),
        ox.Detector(pixel_scale_arcsec=1.0, shape=(2, 3), read_noise_e_rms=2.0),
        ox.GaussianDetector(pixel_scale_arcsec=1.0, shape=(2, 3), read_noise_e_rms=2.0),
    ],
    ids=["ideal", "analog", "gaussian"],
)
def test_charge_rate_is_the_mean_of_the_frame_law_without_dark_and_cic(detector):
    """Fails if the charge rate and the frame-law mean differ for a detector.

    With no dark current and no clock-induced charge the mean integrated electrons
    are the charge rate times the frame time and count (``mean_and_variance``
    states the same quantity), so the two public routes agree to the exact
    algebra tolerance of 4 ulps. A detector that scales the rate in one and not
    the other fails.
    """
    rate = jnp.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.5]])
    grid = PixelGrid.regular((2, 3), 1.0, "arcsec")
    image = Image(rate, grid, (), Measure.integral(), "electron/s", "nearest")
    charge = detector.charge_rate(image).data
    plan = ox.FramePlan(jnp.asarray(10.0), jnp.asarray(3.0))
    rates = ox.Rates(("b",), "electron", planet=rate[None])
    mean, _ = detector.mean_and_variance(rates, plan)
    np.testing.assert_array_max_ulp(
        np.asarray(mean[0]), np.asarray(charge * 30.0), maxulp=4
    )
