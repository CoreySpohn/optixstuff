"""Tests for optixstuff hardware abstractions."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.epoch import Epoch
from hwoutils.leaves import check_tree
from hwoutils.testing import ulps

import optixstuff as ox
from optixstuff.spectral import Transmission, spectral_breaks


class TestSimplePupil:
    def test_diameter(self, simple_pupil):
        assert simple_pupil.diameter("circumscribed") == 6.0

    def test_area_no_obscuration(self):
        p = ox.SimplePupil(
            circumscribed_diameter_m=2.0, collecting_area_m2=3.141592653589793
        )
        expected = jnp.pi * 1.0**2
        assert jnp.isclose(p.collecting_area_m2, expected)

    def test_area_with_obscuration(self, simple_pupil):
        expected = jnp.pi * 3.0**2 * (1.0 - 0.14**2)
        assert jnp.isclose(simple_pupil.collecting_area_m2, expected)

    def test_area_with_shape_factor(self):
        p = ox.SimplePupil(
            circumscribed_diameter_m=6.0, collecting_area_m2=3.141592653589793 * 9 * 0.9
        )
        expected = jnp.pi * 3.0**2 * 0.9
        assert jnp.isclose(p.collecting_area_m2, expected)

    def test_is_equinox_module(self, simple_pupil):
        assert isinstance(simple_pupil, eqx.Module)


class TestConstantThroughputElement:
    def test_get_throughput(self, throughput_element):
        assert float(throughput_element.get_throughput(500.0)) == pytest.approx(0.8)

    def test_wavelength_independent(self, throughput_element):
        t1 = throughput_element.get_throughput(400.0)
        t2 = throughput_element.get_throughput(900.0)
        assert t1 == t2

    def test_apply(self, throughput_element):
        arr = jnp.ones((10, 10))
        result = throughput_element.apply(arr, 500.0)
        assert jnp.allclose(result, 0.8 * jnp.ones((10, 10)))


def _select(pupil, detector, elements=(), coronagraph=None, **kwargs):
    """Observatory of one configuration "imager", returned as its selected view."""
    observatory = ox.Observatory(
        ox.Telescope(pupil),
        (
            ox.Instrument(
                "imager",
                attenuating_elements=elements,
                coronagraph=coronagraph,
                detector=detector,
                **kwargs,
            ),
        ),
    )
    return observatory.select("imager")


class TestInstrument:
    def test_transmission_elements_compose(self, simple_pupil, simple_detector):
        """Fails if held responses lose knots, attenuation or parameter gradients.

        Exact algebra: at 550 nm the linear response is (0.2+0.8)/2;
        the second element transmits 0.4.

        Floating-point basis. Allow eight operations at unit scale for linear
        interpolation, scalar attenuation and its analytic transpose.
        """
        element = ox.TransmissiveElement(Transmission([500, 600], [0.2, 0.8]))
        path = _select(
            simple_pupil, simple_detector, (element, ox.ConstantThroughput(0.4))
        )
        expected = (0.2 + 0.8) / 2 * 0.4
        np.testing.assert_allclose(
            eqx.filter_jit(lambda p: p.system_throughput(550.0))(path),
            expected,
            rtol=0,
            atol=float(ulps(8, expected)),
        )
        np.testing.assert_array_equal(spectral_breaks(path), [500, 600])
        assert path.instrument.name == "imager"
        np.testing.assert_allclose(
            element.apply(jnp.array([[2.0, 3.0]]), 550),
            jnp.array([[2.0, 3.0]]) * ((0.2 + 0.8) / 2),
            rtol=0,
            atol=float(ulps(8, 1.8)),
        )
        gradient = eqx.filter_grad(lambda p: p.system_throughput(550.0))(path)
        np.testing.assert_allclose(
            gradient.instrument.attenuating_elements[0].transmission.transmission,
            [0.4 / 2, 0.4 / 2],
            rtol=0,
            atol=float(ulps(8, 0.2)),
        )
        assert path.system_throughput(499.0) == 0
        assert path.system_throughput(601.0) == 0

    def test_flux_scale_multiplies_the_effective_area(
        self, simple_pupil, simple_detector, precision
    ):
        """Fails if the scale misses the effective area or defaults to anything but one.

        Basis: exact products of the area, the 0.4 throughput and the scale,
        compared at 0 ULP (a product by exactly one changes no bit); invalid
        scales must raise.
        """
        elements = (ox.ConstantThroughput(0.4),)
        plain = _select(simple_pupil, simple_detector, elements)
        assert float(plain.flux_scale) == 1.0
        area = simple_pupil.collecting_area_m2
        expected = jnp.asarray(area * plain.system_throughput(550.0), dtype=precision)
        np.testing.assert_array_equal(plain.effective_area_m2(550.0), expected)
        scaled = _select(simple_pupil, simple_detector, elements, flux_scale=1.25)
        np.testing.assert_allclose(
            scaled.effective_area_m2(jnp.array([500.0, 600.0])),
            1.25 * area * 0.4 * jnp.ones(2),
            rtol=1e-6,
        )
        for bad in (0.0, -1.0, np.nan, np.inf):
            with pytest.raises(ValueError, match="flux_scale"):
                _select(simple_pupil, simple_detector, elements, flux_scale=bad)
        grad = eqx.filter_grad(lambda i: i.effective_area_m2(550.0))(plain)
        np.testing.assert_allclose(grad.instrument.flux_scale, area * 0.4, rtol=1e-6)

    def test_warm_emission_is_planck_times_emissivity_times_area(
        self, simple_pupil, simple_detector
    ):
        """Fails if the thermal rate drops a factor or is on by default.

        Basis: the closed-form photon radiance 2 c / lambda^4 / expm1(h c /
        (lambda k T)) written from the constants, times emissivity and the
        geometric area, in host float64. Allow eight operations at the
        exponent scale for the divided wavelength-temperature product's
        error amplified by exp, plus eight at unit scale for power,
        normalization and area. The default and zero emissivity are exact.
        """
        from hwoutils.constants import c, h, k_B

        elements = (ox.ConstantThroughput(0.4),)
        wavelength = np.array([500.0, 1000.0, 2000.0])
        assert not np.any(
            _select(simple_pupil, simple_detector, elements).thermal_photon_rate_per_sr(
                wavelength
            )
        )
        warm = ox.WarmEmission(temperature_K=290.0, effective_emissivity=0.638)
        instrument = _select(
            simple_pupil,
            simple_detector,
            elements,
            warm_emission=warm,
            flux_scale=1.7,
        )
        lam_m = wavelength * 1e-9
        exponent = h * c / (lam_m * k_B * 290.0)
        radiance = 2 * c / lam_m**4 / np.expm1(exponent) * 1e-9
        np.testing.assert_allclose(
            instrument.thermal_photon_rate_per_sr(wavelength),
            radiance * 0.638 * simple_pupil.collecting_area_m2,
            rtol=float(ulps(8, 1 + exponent.max())),
            atol=0,
        )
        off = _select(
            simple_pupil,
            simple_detector,
            elements,
            warm_emission=ox.WarmEmission(290.0, 0.0),
        ).thermal_photon_rate_per_sr(wavelength)
        assert not np.any(off)
        for bad in ((0.0, 0.5), (np.nan, 0.5), (290.0, 1.2), (290.0, -0.1)):
            with pytest.raises(ValueError):
                ox.WarmEmission(*bad)

        # One surface, with its emissivity as a number or by wavelength.
        table = Transmission([500.0, 1000.0, 2000.0], [0.638, 0.638, 0.319])
        for emissivity, share in ((0.638, 0.638), (table, [0.638, 0.638, 0.319])):
            np.testing.assert_allclose(
                ox.WarmSurface(290.0, emissivity).photon_radiance(wavelength),
                radiance * np.asarray(share),
                rtol=float(ulps(8, 1 + exponent.max())),
                atol=0,
            )
        for bad in (
            (0.0, 0.5),
            (290.0, 1.2),
            (290.0, [0.1, 0.2]),
            (290.0, Transmission([500.0, 600.0], [0.5, 1.5])),
        ):
            with pytest.raises(ValueError):
                ox.WarmSurface(*bad)

    def test_system_throughput_single_element(self, simple_pupil, simple_detector):
        el = ox.ConstantThroughput(throughput=0.7)
        path = _select(simple_pupil, simple_detector, (el,))
        assert float(path.system_throughput(500.0)) == pytest.approx(0.7)

    def test_system_throughput_two_elements(self, simple_pupil, simple_detector):
        el1 = ox.ConstantThroughput(throughput=0.8)
        el2 = ox.ConstantThroughput(throughput=0.9)
        path = _select(simple_pupil, simple_detector, (el1, el2))
        assert float(path.system_throughput(500.0)) == pytest.approx(0.72)


@pytest.mark.parametrize(
    ("roll_deg", "east_pixels", "north_pixels", "offset_x_pixels", "dx", "dy"),
    [
        (0, 0, 0, 1, 1, 0),
        (0, 1, 0, None, -1, 0),
        (0, 0, 1, None, 0, 1),
        (90, 0, 0, 1, 1, 0),
    ],
)
def test_pointing_detector_pixel_sign(
    roll_deg, east_pixels, north_pixels, offset_x_pixels, dx, dy
):
    """Sky rotation precedes translation along the detector axes."""
    from hwoutils.conversions import arcsec_to_mas

    from optixstuff.grids import PixelGrid

    scale_arcsec = 0.05
    cx, cy = 4.5, 3.0
    grid = PixelGrid.regular((7, 10), scale_arcsec, "arcsec", center=(cx, cy))
    offset_mas = (
        None
        if offset_x_pixels is None
        else (arcsec_to_mas(offset_x_pixels * scale_arcsec), 0.0)
    )
    pointing = ox.Pointing(roll_deg, offset_mas)
    x, y = jax.jit(
        lambda p: p.detector_offsets_arcsec(
            east_pixels * scale_arcsec, north_pixels * scale_arcsec, parity=-1
        )
    )(pointing)
    pixel = tuple(float(v) for v in grid.unit_to_pixel(x, y))
    assert pixel == pytest.approx((cx + dx, cy + dy))


def test_pointing_float_leaves(precision):
    """Roll and offset trace as strong floats in the working dtype."""
    pointing = ox.Pointing(15, (1, -2))
    roll, offset = jax.tree.leaves(pointing)
    assert roll.shape == ()
    assert offset.shape == (2,)
    assert roll.dtype == offset.dtype == precision
    assert not roll.weak_type
    assert not offset.weak_type
    assert ox.Pointing(15).offset_mas is None
    assert len(jax.tree.leaves(ox.Pointing(15))) == 1


def test_a_roll_that_changes_is_read_at_an_instant():
    """Fails if a turning telescope is read as one that holds still, or is wrapped."""
    turning = ox.Pointing(350.0, (1.0, 2.0), roll_stop_deg=370.0)
    half = turning.at(0.5)
    assert half.roll_deg == 360.0 and half.roll_stop_deg is None
    np.testing.assert_array_equal(half.offset_mas, turning.offset_mas)
    still = ox.Pointing(15.0)
    assert still.at(0.5) is still
    with pytest.raises(ValueError, match="one instant"):
        turning.detector_offsets_arcsec(0.1, 0.2, parity=-1)
    with pytest.raises(ValueError, match="its pointing turns"):
        ox.Exposure(
            0.0, turning, epoch=Epoch(), instrument="a", bands=[ox.Band(500.0, 510.0)]
        )


def test_pointing_requires_two_offset_components():
    """Reject offsets that cannot represent one detector (x, y) pair."""
    with pytest.raises(ValueError, match="offset_mas must have shape"):
        ox.Pointing(0, (1, 2, 3))


def test_exposure_is_a_record_of_one_observation(precision):
    """Fails if Exposure loses a field, its ecliptic defaults, or its traced roll.

    The event is a pytree whose roll is an array leaf that vmap can map, and
    the plan may be absent.
    """
    from optixstuff.spectral import Band

    band = Band(500.0, 600.0)
    pointing = ox.Pointing(15)
    exposure = ox.Exposure(
        time_d=3.0, pointing=pointing, epoch=Epoch(), instrument="eac1", bands=(band,)
    )
    assert exposure.pointing is pointing
    assert not hasattr(exposure, "roll_deg")
    assert exposure.plan is None
    assert exposure.pointing.roll_deg == 15.0
    assert check_tree(exposure) == ()
    assert exposure.pointing.roll_deg.dtype == precision
    assert not hasattr(exposure, "ecliptic_latitude_deg")
    assert not hasattr(exposure, "solar_longitude_deg")
    assert exposure.pointing.roll_deg in jax.tree.leaves(exposure)
    rolled = jax.vmap(
        lambda r: (
            eqx.tree_at(lambda e: e.pointing.roll_deg, exposure, r).pointing.roll_deg
            * 2.0
        )
    )(jnp.array([1.0, 2.0]))
    assert rolled.tolist() == [2.0, 4.0]
    planned = eqx.tree_at(
        lambda e: e.plan,
        exposure,
        ox.frames_for_time(60.0, 10.0),
        is_leaf=lambda x: x is None,
    )
    assert float(planned.plan.n_frames) == 6.0


def test_documented_host_surface_is_exported():
    """The performance-record builder and the grid helper are public."""
    from optixstuff.coronagraph import on_grid
    from optixstuff.performance import performance_curves

    for name in (
        "Telescope",
        "Observatory",
        "SelectedInstrument",
        "AbstractPupil",
        "SimplePupil",
        "SegmentedPupil",
        "check_pupil_matches_frame",
        "require_selected",
        "hardware_facts",
        "quadrature_facts",
        "build_facts",
    ):
        assert name in ox.__all__ and callable(getattr(ox, name))
    from optixstuff import observatory

    assert "check_pupil_matches_frame" not in observatory.__all__
    assert not [name for name in dir(ox) if "rimary" in name]
    assert "performance_curves" in ox.__all__
    assert ox.performance_curves is performance_curves
    assert "SpectralSampling" in ox.__all__
    assert callable(on_grid)


def _arcsec_per_lod(wavelength_nm, diameter_m):
    return wavelength_nm * 1e-9 / diameter_m * 180.0 / np.pi * 3600.0


def test_instrument_declares_the_detector_half_diagonal_as_its_field():
    """Fails if the declared field is not the detector half-diagonal in lambda/D.

    Truth: arithmetic from the detector geometry, written out here. A 96 by 128
    detector with 0.2 lambda/D pixels at 550 nm on a 7.2 m aperture has a
    half-diagonal of 0.2 * 80 = 16 lambda/D at 550 nm, and the same angle is
    16 * 550 / 450 lambda/D at the center of a 450 nm band. The result holds
    with a coronagraph (its frame) and without one (the pupil). Tolerance 1e-12
    relative, basis floating-point arithmetic on a few products. The field sizes a
    quadrature, so it is read from the float64 diameter, and 7.2 m is not a float32
    number (a float32 diameter misses by 3e-8). The half-width (12.8 lambda/D at 550
    nm) is 20 percent smaller, far outside it.
    """
    from conftest import table_coronagraph

    from optixstuff.spectral import Band

    diameter = 7.2
    scale = 0.2 * _arcsec_per_lod(550.0, diameter)
    detector = ox.IdealDetector(pixel_scale_arcsec=scale, shape=(96, 128))
    pupil = ox.SimplePupil(circumscribed_diameter_m=diameter, collecting_area_m2=28.0)
    elements = (ox.ConstantThroughput(throughput=1.0),)
    bare = _select(pupil, detector, elements)
    framed = _select(pupil, detector, elements, table_coronagraph(diameter))
    for instrument in (bare, framed):
        for center, expected in ((550.0, 16.0), (450.0, 16.0 * 550.0 / 450.0)):
            band = Band(0.9 * center, 1.1 * center)
            np.testing.assert_allclose(
                instrument.spectral_field_lod(band), expected, rtol=1e-12
            )


def test_quadrature_build_takes_the_instrument_field_when_asked():
    """Fails if the declared field misses the node count or leaks into the default.

    Truth: the same build with the declared value passed as a number, which is
    an identical layout (exact). ``field_lod=None`` reads the instrument and the
    default of zero does not, so the default layout keeps ``order`` nodes per
    piece (exact), and the declared field adds nodes to a band it slides across.
    """
    from optixstuff.spectral import Band, Quadrature

    detector = ox.IdealDetector(
        pixel_scale_arcsec=0.2 * _arcsec_per_lod(550.0, 6.0), shape=(96, 128)
    )
    pupil = ox.SimplePupil(circumscribed_diameter_m=6.0, collecting_area_m2=28.0)
    instrument = _select(pupil, detector, (ox.ConstantThroughput(throughput=1.0),))
    band = Band(495.0, 605.0)
    declared = Quadrature.build((band,), instrument, field_lod=None)
    explicit = Quadrature.build(
        (band,), instrument, field_lod=instrument.spectral_field_lod(band)
    )
    assert declared.pieces == explicit.pieces
    assert declared.nodes_nm.shape[1] > 4
    assert Quadrature.build((band,), instrument).nodes_nm.shape == (1, 4)


def test_exposure_time_is_a_strong_leaf_and_declares_no_reads(precision):
    """Exact dtype basis. Fails if a Python-float time stays a Python number,
    is weakly typed or has another dtype than the active one, or if the
    removed ``reads`` field is accepted again."""
    from optixstuff.spectral import Band

    bands = (Band(500.0, 600.0),)
    exposure = ox.Exposure(
        time_d=1.0,
        pointing=ox.Pointing(0.0),
        epoch=Epoch(),
        instrument="eac1",
        bands=bands,
    )
    assert isinstance(exposure.time_d, jax.Array)
    assert exposure.time_d.dtype == precision
    assert not exposure.time_d.weak_type
    assert exposure.time_d in jax.tree.leaves(exposure)
    with pytest.raises(TypeError):
        ox.Exposure(
            0.0,
            ox.Pointing(0.0),
            epoch=Epoch(),
            instrument="eac1",
            bands=bands,
            reads=("star",),
        )
