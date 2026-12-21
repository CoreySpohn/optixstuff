"""The pixel-integration contract of an abstract detector and the image tags."""

from dataclasses import replace

import ineedvalidation as vv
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


def test_collect_refuses_collected_image():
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

    The cutoff describes the grid the samples live on: jit, tree maps and a
    measure change keep it, and a resampling that undersamples the band
    drops it (the conversion is tested below).
    """
    image = _fine(jnp.float32, cutoff_cycles_per_sample=(0.25, 0.3))
    through = jax.jit(lambda im: jax.tree_util.tree_map(lambda x: 2 * x, im))(image)
    assert through.cutoff_cycles_per_sample == (0.25, 0.3)
    assert image.integrated().cutoff_cycles_per_sample == (0.25, 0.3)
    shifted = resample(
        image, PixelGrid.regular((2, 3), 1.0, "arcsec"), reconstruction="linear"
    )
    assert shifted.cutoff_cycles_per_sample is None
    assert shifted.reconstruction == "linear"
    # Metadata that omits a field is refused, not defaulted.
    old = (image.grid, image.leading_axes, image.measure, image.quantity, "nearest")
    with pytest.raises(ValueError):
        Image.tree_unflatten(old, (image.data,))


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


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (1.0, (0.4, 0.48)),  # 2x coarsening, still below 0.5
        (0.25, (0.1, 0.12)),  # 2x refinement halves the cutoff
        (0.7, (0.28, 0.336)),  # non-integer ratio 1.4
    ],
)
def test_resample_converts_the_band_limit_cutoff(step, expected):
    """Fails if resampling copies the cutoff instead of converting it.

    A field of f cycles per source sample has f * (target pitch / source pitch)
    cycles per target sample (exact for a diagonal pixel map). Source pitch is
    0.5 and the cutoff (0.2, 0.24). Basis: the conversion is closed form, so the
    tolerance is float64 rounding of the pitch ratio.
    """
    image = _fine(jnp.float32, cutoff_cycles_per_sample=(0.2, 0.24))
    out = resample(image, PixelGrid.regular((4, 6), step, "arcsec"))
    assert out.reconstruction == "band_limited"
    np.testing.assert_allclose(out.cutoff_cycles_per_sample, expected, rtol=1e-12)
    # The native grid keeps its tag exactly (on_grid reads route here).
    assert resample(image, image.grid).cutoff_cycles_per_sample == (0.2, 0.24)


def test_undersampling_resample_drops_the_band_limit_tag():
    """Fails if a resample onto a grid that cannot hold the band keeps the tag.

    Cutoff (0.2, 0.24) at 3x coarsening is (0.6, 0.72) >= 0.5: aliased, so the
    result is linear and untagged.
    """
    image = _fine(jnp.float32, cutoff_cycles_per_sample=(0.2, 0.24))
    out = resample(image, PixelGrid.regular((2, 2), 1.5, "arcsec"))
    assert out.reconstruction == "linear"
    assert out.cutoff_cycles_per_sample is None


def test_resample_keeps_a_critically_sampled_band_and_converts_with_the_transpose():
    """Fails if the Nyquist edge is treated as aliased or |M|^T is applied wrongly.

    Source pitch 0.5 and cutoff (0.5, 0.5), as a diffraction-limited image
    sampled at 0.5 lambda/D: the identity resample must stay band_limited with
    the same cutoff, and a 1.01 coarsening (0.505) must drop to linear. For a
    target basis sheared to ((1, 1), (0, 1)) times the source pitch, |M| is
    [[1, 1], [0, 1]] and the target cutoff is |M|^T c = (c0, c0 + c1); with
    c = (0.1, 0.2) that is (0.1, 0.3), not the untransposed (0.3, 0.2).
    Basis: closed form, float64 rounding of the pitch ratio.
    """
    image = _fine(jnp.float32, cutoff_cycles_per_sample=(0.5, 0.5))
    same = resample(image, image.grid)
    assert same.reconstruction == "band_limited"
    assert same.cutoff_cycles_per_sample == (0.5, 0.5)
    coarse = resample(image, PixelGrid.regular((4, 6), 0.505, "arcsec"))
    assert coarse.reconstruction == "linear"
    assert coarse.cutoff_cycles_per_sample is None
    low = _fine(jnp.float32, cutoff_cycles_per_sample=(0.1, 0.2))
    sheared = replace(low.grid, basis=((0.5, 0.5), (0.0, 0.5)))
    out = resample(low, sheared, reconstruction="linear")
    assert out.reconstruction == "band_limited"
    np.testing.assert_allclose(out.cutoff_cycles_per_sample, (0.1, 0.3), rtol=1e-12)


@vv.case("detector-readout", "code-verification")
def test_collected_flux_is_conserved(precision):
    """Fails if a displaced impulse changes flux or moves to the wrong pixel.

    Unit-area block sums and binary shifts are exact for these integers.
    """
    grid = PixelGrid.regular((2, 3), 1, "arcsec")
    fine = grid.refined(2)
    data = np.zeros(fine.shape, dtype=precision)
    data[2, 1] = 7
    image = Image(jnp.asarray(data), fine, (), Measure.integral(), "photon")
    detector = ox.IdealDetector(pixel_scale_arcsec=1, shape=grid.shape)
    np.testing.assert_array_equal(
        detector.collect(image, grid).data, [[0, 0, 0], [7, 0, 0]]
    )
    for overlap in (
        footprint_overlap(fine, grid, shift_xy_px=(2, -1)),
        footprint_overlap(fine, grid, center_shift=(-1, 2)),
    ):
        moved = integrate_footprints(image, overlap)
        assert moved.grid == grid
        np.testing.assert_array_equal(moved.data, [[0, 0, 7], [0, 0, 0]])
    # Test-only old shifted cell integral, evaluated along each fine axis.
    weights = []
    for size, shift in ((4, -0.25), (6, 0.5)):
        positions = 2 * (np.arange(size // 2) - shift) + 0.5
        cells = np.arange(size)
        right = np.minimum(positions[:, None] + 1, cells + 0.5)
        left = np.maximum(positions[:, None] - 1, cells - 0.5)
        weights.append(np.maximum(right - left, 0))
    wy, wx = weights
    shifted = footprint_overlap(fine, grid, shift_xy_px=(0.5, -0.25))
    np.testing.assert_array_equal(
        integrate_footprints(image, shifted).data, wy @ data @ wx.T
    )
    with pytest.raises(ValueError, match="only"):
        footprint_overlap(fine, grid, center_shift=(0, 0), shift_xy_px=(0, 0))


@vv.case("detector-readout", "code-verification")
def test_critical_sampling_is_representable_not_collectable():
    """Fails if reconstruction slack leaks into the strict collection gate."""
    for value in (np.nextafter(0.5, 0), 0.5, np.nextafter(0.5, 1), 0.501):
        cutoff = (0.25, value)
        # Test-only copy of the original resample cutoff gate.
        expected = not np.any(np.asarray(cutoff) > 0.5 * (1 + 32 * np.finfo(float).eps))
        assert ox.can_reconstruct(cutoff) == expected
        image = _fine(jnp.float32, cutoff_cycles_per_sample=cutoff)
        if value < 0.5:
            assert ox.require_band_limit(image) == cutoff
        else:
            with pytest.raises(ValueError, match="strictly"):
                ox.require_band_limit(image)
    for invalid in ((np.nan, 0.2), (-0.1, 0.2), (0.3, np.inf)):
        assert not ox.can_reconstruct(invalid)
