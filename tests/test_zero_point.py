"""Code verification of radiometric calibration and the two electron routes."""

import re
from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import Jy, arcsec2rad, c, h, nm2m
from hwoutils.conversions import jy_to_photons_per_nm_per_m2, mjy_per_sr_to_jy
from hwoutils.provenance import StampMismatchError, check_stamps

import optixstuff as ox
from optixstuff import ReferenceAperture, ZeroPoint, check_zero_point, gain_stamps
from optixstuff.spectral import Band, Quadrature, Transmission

BAND = Band(400.0, 800.0)
CONFIGURATION = "imager"
PUPIL_AREA_M2 = 12.0


def _assert_ulps(actual, expected, precision, *, n=16):
    actual = np.asarray(actual)
    expected = np.asarray(expected, dtype=precision)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    np.testing.assert_array_max_ulp(actual, expected, maxulp=n)


def _aperture(kind):
    return ReferenceAperture(
        kind=kind,
        radius_arcsec=0.1 if kind == "circular" else None,
        annulus_arcsec=None,
        configuration=CONFIGURATION,
    )


def _reference_inputs(precision):
    # Response divided by wavelength is constant, so these weights give equal u.
    nodes = jnp.array([400.0, 500.0, 800.0], dtype=precision)
    weights = jnp.array([2.0, 2.0, 2.0], dtype=precision)
    response = jnp.array([0.5, 0.625, 1.0], dtype=precision)
    return nodes, weights, response


def _header(precision, *, photmjsr=4.0, gain=2.0, omega=1e-12, encircled=1.0):
    nodes, weights, response = _reference_inputs(precision)
    return ZeroPoint.build(
        band=BAND,
        aperture=_aperture("infinite" if encircled == 1 else "circular"),
        nodes_nm=nodes,
        weights_nm=weights,
        response=response,
        reference_node_fractions=encircled
        * jnp.array([0.25, 0.5, 0.75], dtype=precision),
        pixel_solid_angle_sr=omega,
        photmjsr=photmjsr,
        gain=gain,
        encircled_fraction=encircled,
    )


def _header_image(value, quantity, precision):
    grid = ox.PixelGrid.regular((1, 2), np.sqrt(1e-12) / arcsec2rad, "arcsec")
    return ox.Image(
        jnp.full((1, 1, 2), value, dtype=precision),
        grid,
        ("exposure",),
        ox.Measure.density("sr"),
        quantity,
        reconstruction="nearest",
    )


def _instrument(*records, flux_scale=1.0, detector=None, elements=()):
    if detector is None:
        detector = ox.Detector(pixel_scale_arcsec=0.1, shape=(1, 2), qe=0.6)
    return ox.Instrument(
        CONFIGURATION,
        detector=detector,
        attenuating_elements=elements,
        flux_scale=flux_scale,
        zero_points=records,
    )


def _selected(*records, **kwargs):
    telescope = ox.Telescope(
        ox.SimplePupil(circumscribed_diameter_m=4.0, collecting_area_m2=PUPIL_AREA_M2)
    )
    return ox.Observatory(telescope, (_instrument(*records, **kwargs),)).select(
        CONFIGURATION
    )


def _planet(selected, image, flux):
    grid = ox.PixelGrid.regular(image.shape[-2:], 0.1, "arcsec")
    fractions = ox.Image(
        image[None], grid, ("source", "node"), ox.Measure.integral(), "fraction"
    )
    rate = ox.contract_node_images(
        fractions,
        flux[None],
        selected.zero_point(BAND).node_gain,
        flux_scale=selected.flux_scale,
    )
    return selected.detector_frame(ox.Rates((BAND,), "electron", planet=rate[None]))


def _chromatic_case(precision):
    nodes = jnp.array([425.0, 510.0, 640.0, 775.0], dtype=precision)
    weights = jnp.array([2.0, 3.0, 5.0, 7.0], dtype=precision)
    response = jnp.array([0.3, 0.8, 0.45, 0.6], dtype=precision)
    fractions = jnp.array([0.35, 0.5, 0.6, 0.45], dtype=precision)
    record = ZeroPoint.build(
        band=BAND,
        aperture=_aperture("infinite"),
        nodes_nm=nodes,
        weights_nm=weights,
        response=response,
        reference_node_fractions=fractions,
        pixel_solid_angle_sr=1e-12,
        electron_rate_per_jy_infinite=160.0,
    )
    # Evaluate the reference algebra on the host from the supplied primitives.
    weights_host = np.asarray(weights, dtype=float)
    tau_w = np.asarray(response, dtype=float) * weights_host
    reference_flux = jy_to_photons_per_nm_per_m2(1.0, np.asarray(nodes, dtype=float))
    node_rates = reference_flux * tau_w
    fraction = np.sum(node_rates * np.asarray(fractions)) / np.sum(node_rates)
    gain = 160.0 * tau_w / (fraction * np.sum(node_rates))
    images = {
        "planet": jnp.array(
            [[0.1, 0.2], [0.2, 0.1], [0.4, 0.3], [0.1, 0.5]], dtype=precision
        )[:, None, :],
        "star_leakage": jnp.array(
            [[0.5, 0.1], [0.3, 0.4], [0.1, 0.3], [0.2, 0.2]], dtype=precision
        )[:, None, :],
    }
    flux = {
        "planet": jnp.array([1.0, 2.0, 5.0, 9.0], dtype=precision),
        "star_leakage": jnp.array([8.0, 6.0, 3.0, 1.0], dtype=precision),
    }
    return _selected(record, flux_scale=1.7), images, flux, gain, weights_host


def _pixel_rates(gain, image, flux, flux_scale):
    image = np.asarray(image, dtype=float)
    flux = np.asarray(flux, dtype=float)
    result = np.zeros((1, *image.shape[1:]))
    for pixel in np.ndindex(image.shape[1:]):
        for q, node_gain in enumerate(gain):
            result[(0, *pixel)] += node_gain * flux[q] * image[(q, *pixel)]
    return flux_scale * result


@vv.case("detector-readout", "code-verification")
@pytest.mark.parametrize("kind, encircled", [("infinite", 1.0), ("circular", 0.8)])
def test_definition_in_the_reference_aperture(kind, encircled, precision):
    """Fails if the aperture scale drops E or T is weighted by the source.

    The one pixel has coverage 1 or 0.8. Its three reference fractions have
    equal reference weights. A source with triple the reference flux at just
    the longest node gives 3 * 0.75 / (0.25 + 0.5 + 0.75) = 1.5 times the
    1 Jy aperture rate. Both rates allow 16 ULP for the node products and sum.

    Args:
        kind: Reference aperture geometry.
        encircled: Aperture fraction and pixel coverage in this fixture.
        precision: Active floating-point dtype.
    """
    nodes, weights, response = _reference_inputs(precision)
    pixel = jnp.array([0.25, 0.5, 0.75], dtype=precision)
    record = ZeroPoint.build(
        band=BAND,
        aperture=_aperture(kind),
        nodes_nm=nodes,
        weights_nm=weights,
        response=response,
        reference_node_fractions=encircled * pixel,
        pixel_solid_angle_sr=1e-12,
        electron_rate_per_jy_infinite=100.0,
        encircled_fraction=encircled,
    )
    selected = _selected(record)
    flat = jy_to_photons_per_nm_per_m2(1.0, nodes)
    aperture_weights = jnp.full((1, 1), encircled, dtype=precision)
    for flux, scale in [(flat, 1.0), (flat * jnp.array([0, 0, 3]), 1.5)]:
        rate = _planet(selected, pixel[:, None, None], flux)
        measured = jnp.sum(aperture_weights * rate.planet)
        _assert_ulps(measured, scale * 100.0 * encircled, precision)
    _assert_ulps(record.electron_rate_per_jy, 100.0 * encircled, precision, n=2)


@vv.case("detector-readout", "code-verification")
def test_build_is_invariant_to_a_very_large_response_scale(precision):
    """Fails if the node-rate sums overflow for a finite overall response scale.

    Each node rate is 0.75 of the largest finite value, so their sum overflows
    unless the build works from rates relative to the largest.

    Args:
        precision: Active floating-point dtype.
    """
    nodes = jnp.array([500.0, 550.0], dtype=precision)
    ones = jnp.ones(2, dtype=precision)
    flat = jy_to_photons_per_nm_per_m2(1.0, nodes)

    def build(response):
        return ZeroPoint.build(
            band=BAND,
            aperture=_aperture("infinite"),
            nodes_nm=nodes,
            weights_nm=ones,
            response=response,
            reference_node_fractions=0.5 * ones,
            pixel_solid_angle_sr=1e-12,
            electron_rate_per_jy_infinite=160.0,
        )

    ordinary = build(ones / flat)
    large = build(0.75 * jnp.finfo(precision).max / flat)
    _assert_ulps(ordinary.reference_fraction, 0.5, precision)
    _assert_ulps(large.reference_fraction, 0.5, precision)
    _assert_ulps(large.node_gain, ordinary.node_gain, precision)


@vv.case("detector-readout", "code-verification")
def test_literal_header_converts_image_variance_and_std(precision):
    """Fails if the header scale is wrong or variance uses the mean conversion.

    PHOTMJSR=4 and gain=2 give k=2, so the three image conversions are exact.
    The absolute zero point allows 4 ULP for the calibration divisions.

    Args:
        precision: Active floating-point dtype.
    """
    record = _header(precision)
    _assert_ulps(record.data_per_electron_rate, 2.0, precision, n=0)
    _assert_ulps(record.electron_rate_per_jy, 500_000.0, precision, n=4)
    for value, quantity, expected, result_quantity, plane in [
        (6.0, "MJy", 3.0, "electron/s", "image"),
        (4.0, "(MJy)^2", 1.0, "(electron/s)^2", "variance"),
        (2.0, "std(MJy)", 1.0, "std(electron/s)", "standard_deviation"),
    ]:
        image = _header_image(value, quantity, precision)
        electrons = record.from_data(image, plane)
        _assert_ulps(
            electrons.data, np.full(image.data.shape, expected), precision, n=0
        )
        assert electrons.measure == ox.Measure.integral()
        assert electrons.quantity == result_quantity
        assert electrons.grid == image.grid
        assert electrons.leading_axes == image.leading_axes
        assert electrons.reconstruction == image.reconstruction
        if quantity == "MJy":
            _assert_ulps(record.to_data(electrons.data), image.data, precision, n=0)


@vv.case("detector-readout", "code-verification")
def test_double_gain_changes_the_absolute_scale(precision):
    """Fails if gain is ignored while the inverse still round-trips.

    Gain 4 gives k=1, so the image, variance and standard deviation convert
    exactly. The two absolute zero points and their factor-of-two relation
    allow 4 ULP for the header arithmetic.

    Args:
        precision: Active floating-point dtype.
    """
    original = _header(precision)
    doubled = _header(precision, gain=4.0)
    image = _header_image(6.0, "MJy", precision)
    electrons = doubled.from_data(image).data
    _assert_ulps(electrons, np.full(image.data.shape, 6.0), precision, n=0)
    _assert_ulps(electrons, 2 * original.from_data(image).data, precision, n=0)
    _assert_ulps(doubled.electron_rate_per_jy, 1_000_000.0, precision, n=4)
    _assert_ulps(
        doubled.electron_rate_per_jy, 2 * original.electron_rate_per_jy, precision, n=4
    )
    _assert_ulps(doubled.to_data(electrons), image.data, precision, n=0)
    assert np.all(np.asarray(electrons) != 3.0)
    assert float(doubled.electron_rate_per_jy) != 500_000.0
    for value, quantity, plane in [
        (4.0, "(MJy)^2", "variance"),
        (2.0, "std(MJy)", "standard_deviation"),
    ]:
        uncertainty = _header_image(value, quantity, precision)
        converted = doubled.from_data(uncertainty, plane).data
        _assert_ulps(converted, uncertainty.data, precision, n=0)
        assert np.all(np.asarray(converted) != 1.0)


@vv.case("detector-readout", "code-verification")
def test_aperture_pairing_preserves_pixel_prediction(precision):
    """Fails if E enters the header identity or gain in only one of Z_A and T.

    Both aperture measures describe the same pixel image. Scaling Z_A and T
    by 0.8 cancels for that pixel (16 ULP). The header identity uses 8 ULP.
    A circular record with the infinite rate and an infinite record with
    E=0.8 must both be rejected.

    Args:
        precision: Active floating-point dtype.
    """
    infinite = _header(precision)
    circular = _header(precision, encircled=0.8)
    jy_in_mjy = 1.0 / mjy_per_sr_to_jy(1.0, 1.0)
    for record, encircled in [(infinite, 1.0), (circular, 0.8)]:
        identity = (
            record.electron_rate_per_jy
            * record.data_per_electron_rate
            * record.pixel_solid_angle_sr
        )
        _assert_ulps(identity, encircled * jy_in_mjy, precision, n=8)
    pixel = jnp.array([0.25, 0.5, 0.75], dtype=precision)[:, None, None]
    flux = jnp.array([1.0, 4.0, 2.0], dtype=precision)
    predicted = _planet(_selected(circular), pixel, flux).planet
    _assert_ulps(predicted, _planet(_selected(infinite), pixel, flux).planet, precision)
    with pytest.raises(ValueError, match=r"(?i)aperture"):
        replace(circular, electron_rate_per_jy=infinite.electron_rate_per_jy)
    # Preserve the calibration identity to isolate the infinite-aperture check.
    with pytest.raises(ValueError):
        replace(circular, aperture=infinite.aperture)


@vv.case("detector-readout", "code-verification")
@pytest.mark.parametrize(
    ("kind", "node_fraction", "encircled", "message"),
    [
        ("infinite", 1.0 + 1e-8, 1.0, "reference_node_fractions"),
        ("circular", 1.0, 1.0 + 1e-8, "encircled_fraction"),
        ("infinite", 1.0, 1.0 - 1e-8, "infinite aperture"),
    ],
    ids=["node-range", "encircled-range", "infinite-aperture"],
)
def test_build_validates_host_fractions(
    kind, node_fraction, encircled, message, precision
):
    """Fails if invalid host fractions are rounded to one before validation.

    Args:
        kind: Reference aperture geometry.
        node_fraction: Host fraction for the first wavelength node.
        encircled: Host encircled fraction.
        message: Expected validation error pattern.
        precision: Active floating-point dtype.
    """
    nodes, weights, response = _reference_inputs(precision)
    with pytest.raises(ValueError, match=message):
        ZeroPoint.build(
            band=BAND,
            aperture=_aperture(kind),
            nodes_nm=nodes,
            weights_nm=weights,
            response=response,
            reference_node_fractions=np.array([node_fraction, 0.5, 0.75]),
            pixel_solid_angle_sr=1e-12,
            electron_rate_per_jy_infinite=100.0,
            encircled_fraction=encircled,
        )


@vv.case("detector-readout", "code-verification")
def test_two_source_colors_are_contracted_once(precision):
    """Fails if color, flux_scale or detector yield is applied twice.

    Independent pixel loops give the truth within 16 ULP for the four-node
    contraction. Preweighted images and a second flux_scale give distinct
    predictions. Thermal is already in electrons and keeps its input scale.
    Thermal-only broadcasting must fill the same detector image for scalar
    and singleton array inputs. Copying the rate is exact (0 ULP).

    Args:
        precision: Active floating-point dtype.
    """
    selected, images, flux, gain, weights = _chromatic_case(precision)
    rates = selected.detector_frame(
        ox.Rates(
            (BAND,),
            "electron",
            thermal=2.5,
            **{
                key: _planet(selected, image, flux[key]).planet
                for key, image in images.items()
            },
        )
    )
    fractions = ox.Image(
        jnp.stack(list(images.values())),
        selected.detector.grid,
        ("source", "node"),
        ox.Measure.integral(),
        "fraction",
    )
    combined = ox.contract_node_images(
        fractions,
        jnp.stack(list(flux.values())),
        selected.zero_point(BAND).node_gain,
        flux_scale=selected.flux_scale,
    )
    # Test-only copy of the former calibrated_electrons contraction.
    old = sum(
        selected.flux_scale
        * jnp.tensordot(selected.zero_point(BAND).node_gain * flux[name], image, axes=1)
        for name, image in images.items()
    )
    _assert_ulps(combined, old, precision)
    for invalid in (
        replace(fractions, leading_axes=("node", "source")),
        replace(fractions, measure=ox.Measure.intensive()),
    ):
        with pytest.raises(ValueError, match="integral"):
            ox.contract_node_images(
                invalid, jnp.stack(list(flux.values())), gain, flux_scale=1
            )
    with pytest.raises(ValueError, match="flux"):
        ox.contract_node_images(fractions, flux["planet"], gain, flux_scale=1)
    assert rates.carrier == "electron"
    assert rates.quadrature is None
    assert rates.bands == (BAND,)
    for name, image in images.items():
        result = getattr(rates, name)
        expected = _pixel_rates(gain, image, flux[name], 1.7)
        _assert_ulps(result, expected, precision)
        preweighted = (
            np.asarray(image) * (weights * np.asarray(flux[name]))[:, None, None]
        )
        twice_color = _pixel_rates(gain, preweighted, flux[name], 1.7)
        twice_scale = 1.7 * expected
        assert np.all(np.asarray(result) < twice_color)
        assert np.all(np.asarray(result) < twice_scale)
    np.testing.assert_array_equal(np.broadcast_to(rates.thermal, (1, 1, 2)), 2.5)
    with pytest.raises(ValueError, match="photon/s/nm"):
        selected.detector.electrons(rates)
    shape = (1, *selected.detector.shape)
    scalar_total, array_total = (
        selected.detector_frame(
            ox.Rates((BAND,), "electron", thermal=jnp.broadcast_to(value, shape))
        ).total()
        for value in (2.5, jnp.array([2.5], dtype=precision))
    )
    _assert_ulps(array_total, np.full((1, 1, 2), 2.5), precision, n=0)
    _assert_ulps(scalar_total, array_total, precision, n=0)


@vv.case("detector-readout", "code-verification")
def test_calibrated_route_matches_photon_route(precision):
    """Fails if the calibrated route repeats or drops area, throughput or yield.

    The flat 1 Jy photon route defines the aperture rate. A non-flat positive
    spectrum then has the same electron pixels on both routes within 16 ULP.

    Args:
        precision: Active floating-point dtype.
    """
    nodes = jnp.array([400.0, 500.0, 800.0], dtype=precision)
    weights = jnp.array([2.0, 3.0, 5.0], dtype=precision)
    quad = Quadrature((BAND,), nodes[None, :], weights[None, :])
    throughput = ox.TransmissiveElement(Transmission(nodes, [0.25, 0.5, 0.75]))
    detector = ox.Detector(
        pixel_scale_arcsec=0.1,
        shape=(1, 2),
        qe_curve=(nodes, [0.75, 0.25, 0.5]),
        survival_fraction=0.875,
    )
    hardware = _selected(detector=detector, elements=(throughput,))
    area = hardware.effective_area_m2(nodes)
    pixels = jnp.array([[0.125, 0.25], [0.375, 0.125], [0.25, 0.5]], dtype=precision)[
        :, None, :
    ]

    def photon_route(flux):
        photons = pixels * (area * flux)[:, None, None]
        return detector.electrons(ox.Rates(quad, "photon", planet=photons[None, ...]))

    flat = jy_to_photons_per_nm_per_m2(1.0, nodes)
    record = ZeroPoint.build(
        band=BAND,
        aperture=_aperture("infinite"),
        nodes_nm=nodes,
        weights_nm=weights,
        response=area * detector.survival_fraction * detector.quantum_efficiency(nodes),
        reference_node_fractions=pixels.sum(axis=(1, 2)),
        pixel_solid_angle_sr=1e-12,
        electron_rate_per_jy_infinite=photon_route(flat).planet.sum(),
    )
    selected = _selected(record, detector=detector, elements=(throughput,))
    spectrum = jnp.array([0.75, 2.5, 7.0], dtype=precision)
    _assert_ulps(
        _planet(selected, pixels, spectrum).planet,
        photon_route(spectrum).planet,
        precision,
    )


@vv.case("detector-readout", "code-verification")
def test_reference_fraction_is_independent_of_source_color(precision):
    """Fails if the source spectrum supplies the reference aperture weighting.

    Equal reference weights give T=(0.2+0.8)/2=0.50. For source/reference
    ratios (1, 3), the mutant gives T=(0.2+3*0.8)/4=0.65. The correct aperture
    rate is 2.6 Z_A and the mutant yields 2 Z_A, so true/mutant is 1.30.
    Allow 16 ULP for the aperture normalization and contraction.

    Args:
        precision: Active floating-point dtype.
    """
    nodes = jnp.array([400.0, 800.0], dtype=precision)
    weights = jnp.array([2.0, 2.0], dtype=precision)
    response = jnp.array([0.5, 1.0], dtype=precision)
    fractions = jnp.array([0.2, 0.8], dtype=precision)
    record = ZeroPoint.build(
        band=BAND,
        aperture=_aperture("circular"),
        nodes_nm=nodes,
        weights_nm=weights,
        response=response,
        reference_node_fractions=fractions,
        pixel_solid_angle_sr=1e-12,
        electron_rate_per_jy_infinite=125.0,
        encircled_fraction=0.8,
    )
    _assert_ulps(record.reference_fraction, 0.50, precision, n=4)
    source = jy_to_photons_per_nm_per_m2(1.0, nodes) * jnp.array([1, 3])
    rate = _planet(_selected(record), fractions[:, None, None], source).planet[0, 0, 0]
    _assert_ulps(rate, 260.0, precision)
    _assert_ulps(rate / 200.0, 1.30, precision)


@vv.case("detector-readout", "code-verification")
def test_zero_flux_has_exact_rate_and_finite_jacobian(precision):
    """Fails if source normalization introduces 0/0 or a zero-flux branch.

    A dark image rate is exactly zero, including with node padding and a
    live star. The derivative at zero equals gain times each node image
    times flux_scale within 16 ULP.

    Args:
        precision: Active floating-point dtype.
    """
    selected, images, flux, gain, _ = _chromatic_case(precision)
    zero = jnp.zeros_like(flux["planet"])

    @eqx.filter_jit
    def rate(view, image, spectrum):
        return _planet(view, image, spectrum).planet

    np.testing.assert_array_equal(rate(selected, images["planet"], zero), 0)
    padded = dict(
        images, planet=jnp.pad(images["planet"][:2], ((0, 2), (0, 0), (0, 0)))
    )
    np.testing.assert_array_equal(rate(selected, padded["planet"], zero), 0)
    mixed = ox.Rates(
        (BAND,),
        "electron",
        planet=rate(selected, padded["planet"], zero),
        star_leakage=rate(selected, padded["star_leakage"], flux["star_leakage"]),
    )
    np.testing.assert_array_equal(mixed.planet, 0)
    assert np.all(np.asarray(mixed.star_leakage) > 0)
    jacobian = jax.jacfwd(rate, argnums=2)(selected, images["planet"], zero)
    expected = 1.7 * np.moveaxis(
        gain[:, None, None] * np.asarray(images["planet"]), 0, -1
    )
    assert np.all(np.isfinite(jacobian))
    _assert_ulps(jacobian, expected[None, ...], precision)


@vv.case("observatory", "code-verification")
def test_check_zero_point_distinguishes_stamp_and_weight_changes(precision):
    """Fails if node order, relative response, path or source weights are ignored.

    Response renormalization and selection of a non-first band row must
    succeed. Each mismatch changes one checked fact and raises exactly.

    Args:
        precision: Active floating-point dtype.
    """
    nodes, weights, response = _reference_inputs(precision)
    path = "imager-reference-optics"
    record = ZeroPoint.build(
        band=BAND,
        aperture=_aperture("infinite"),
        nodes_nm=nodes,
        weights_nm=weights,
        response=response,
        reference_node_fractions=jnp.ones_like(nodes),
        pixel_solid_angle_sr=1e-12,
        electron_rate_per_jy_infinite=100.0,
        path=path,
    )
    other = Band(900.0, 1300.0)
    bands = (other, Band(BAND.low_nm, BAND.high_nm))
    rows = jnp.stack((nodes + 500.0, nodes))
    weight_rows = jnp.stack((2 * weights, weights))
    quad = Quadrature(bands, rows, weight_rows)
    assert check_zero_point(record, quad, 7.3 * response, path) == ()
    with pytest.raises(StampMismatchError):
        check_zero_point(record, quad, response.at[1].multiply(0.5), path)
    reversed_nodes = Quadrature(bands, rows.at[1].set(nodes[::-1]), weight_rows)
    # Preserve the normalized reference rates so only the node stamp can fail.
    with pytest.raises(StampMismatchError):
        check_zero_point(record, reversed_nodes, response * nodes[::-1] / nodes, path)
    with pytest.raises(StampMismatchError):
        check_zero_point(record, quad, response, "other-optics")
    changed = Quadrature(bands, rows, weight_rows.at[1, 1].multiply(2))
    with pytest.raises(StampMismatchError, match="relative response"):
        check_zero_point(record, changed, response, path)
    absent = Quadrature((other,), rows[:1], weight_rows[:1])
    with pytest.raises(ValueError, match=r"400.*800"):
        check_zero_point(record, absent, response, path)


@vv.case("observatory", "code-verification")
def test_zero_point_selection_requires_a_unique_band_record(precision):
    """Fails if lookup falls back to another band or duplicate bands are admitted.

    Selection by value and rejection of missing or duplicate bands are exact.

    Args:
        precision: Active floating-point dtype.
    """
    record = _header(precision)
    selected = _selected(record)
    assert selected.zero_point(Band(400.0, 800.0)) is record
    with pytest.raises(ValueError, match=re.escape(CONFIGURATION)) as exc:
        selected.zero_point(Band(900.0, 1300.0))
    assert re.search(r"900.*1300", str(exc.value))
    with pytest.raises(ValueError):
        _instrument(record, _header(precision, gain=4.0))


@vv.case("detector-readout", "code-verification")
def test_second_header_scales_the_pixel_prediction(precision):
    """Fails if PHOTMJSR or pixel solid angle is lost from the absolute scale.

    The second header gives k=1.5 and its literal zero point. At fixed flux
    and images the predicted rates follow the absolute scale ratio (16 ULP).

    Args:
        precision: Active floating-point dtype.
    """
    base = _header(precision)
    second = _header(precision, photmjsr=3.0, omega=4e-12)
    expected_second = 1e-6 / (1.5 * 4e-12)
    _assert_ulps(second.data_per_electron_rate, 1.5, precision, n=0)
    _assert_ulps(second.electron_rate_per_jy, expected_second, precision, n=4)
    pixels = jnp.array([0.25, 0.5, 0.75], dtype=precision)[:, None, None]
    flux = jnp.array([2.0, 3.0, 7.0], dtype=precision)
    original = _planet(_selected(base), pixels, flux).planet
    predicted = _planet(_selected(second), pixels, flux).planet
    _assert_ulps(predicted, original * (expected_second / 500_000.0), precision)


@vv.case("detector-readout", "code-verification")
def test_detector_frame_accepts_only_integrated_electrons(precision):
    """Fails if the frame alters electron rates or accepts unsupported inputs.

    The valid record passes through with its values unchanged, tagged as the
    detector frame. Photon carriers, spectral electron rates and supplied
    conditions are rejected by type of error.

    Args:
        precision: Active floating-point dtype.
    """
    selected = _selected()
    nodes, weights, _ = _reference_inputs(precision)
    quad = Quadrature((BAND,), nodes[None, :], weights[None, :])
    pixels = jnp.array([[[2.0, 3.0]]], dtype=precision)
    electrons = ox.Rates((BAND,), "electron", planet=pixels)
    framed = selected.detector_frame(electrons)
    assert framed.frame == "detector"
    assert framed.planet.tobytes() == electrons.planet.tobytes()
    with pytest.raises(ValueError, match=r"detector\.electrons"):
        selected.detector_frame(ox.Rates((BAND,), "photon", planet=pixels))
    spectral = ox.Rates(quad, "electron", planet=jnp.repeat(pixels[:, None], 3, axis=1))
    with pytest.raises(ValueError):
        selected.detector_frame(spectral)
    with pytest.raises(NotImplementedError):
        selected.detector_frame(electrons, conditions=object())


@vv.case("detector-readout", "code-verification")
def test_jit_and_vmap_preserve_the_flux_contraction(precision):
    """Fails if calibrated rates read traced values on the host or lose a batch.

    Positive, negative and zero spectra produce finite pixel rates. The
    independent per-spectrum loop allows 16 ULP for the four-node sums.

    Args:
        precision: Active floating-point dtype.
    """
    selected, images, flux, gain, _ = _chromatic_case(precision)
    image = images["planet"]
    spectrum = flux["planet"]
    batch = jnp.stack((spectrum, -spectrum[::-1], jnp.zeros_like(spectrum)))

    @eqx.filter_jit
    def batch_rate(view, node_image, spectra):
        return jax.vmap(lambda vector: _planet(view, node_image, vector).planet)(
            spectra
        )

    actual = batch_rate(selected, image, batch)
    expected = np.stack([_pixel_rates(gain, image, vector, 1.7) for vector in batch])
    assert np.all(np.isfinite(actual))
    _assert_ulps(actual, expected, precision)


def _gain_case(precision, *, photmjsr=4.0, gain=2.5, omega=2e-12, readout=""):
    """A chromatic record whose header gain is not one, and its host primitives."""
    nodes = np.array([425.0, 510.0, 640.0, 775.0])
    weights = np.array([2.0, 3.0, 5.0, 7.0])
    response = np.array([0.3, 0.8, 0.45, 0.6])
    nominal = np.array([0.35, 0.5, 0.6, 0.45])
    record = ZeroPoint.build(
        band=BAND,
        aperture=_aperture("infinite"),
        nodes_nm=jnp.asarray(nodes, precision),
        weights_nm=jnp.asarray(weights, precision),
        response=jnp.asarray(response, precision),
        reference_node_fractions=jnp.asarray(nominal, precision),
        pixel_solid_angle_sr=omega,
        photmjsr=photmjsr,
        gain=gain,
        readout=readout,
    )
    flat = jy_to_photons_per_nm_per_m2(1.0, nodes)
    return record, {
        "q": flat * response * weights,
        "tau_w": response * weights,
        "flat": flat,
        "nominal": nominal,
        "rate_per_jy": gain * 1e-6 / (photmjsr * omega),
        "unit_gain_rate_per_jy": 1e-6 / (photmjsr * omega),
    }


# Live fractions of the reference after the optical path, as three states.
_LIVE = {
    "nominal": np.array([0.35, 0.5, 0.6, 0.45]),
    "clipped": np.array([0.28, 0.41, 0.57, 0.3]),
    "open": np.array([0.4, 0.62, 0.66, 0.5]),
}


@vv.case("detector-readout", "code-verification")
@pytest.mark.parametrize("state", list(_LIVE))
def test_reference_fraction_divides_the_live_throughput_out_once(state, precision):
    """Fails if the throughput is divided out at the nominal state or not once.

    The record is built with a header gain of 2.5, so the electron scale is
    gain * 1e-6 / (PHOTMJSR * pixel area) and cannot cancel against the data
    conversion. For live reference fractions r the host primitives give
    ``G_k = rate_per_jy * tau_k w_k / (t_ref * sum_j q_j)`` with
    ``t_ref = sum_k q_k r_k / sum_k q_k`` and q the flat-F_nu node rates. Two
    checks follow. A flat 1 Jy source with the live fractions as its pixel
    fractions returns exactly the Jy rate, and one on the data scale returns
    1e-6 / pixel area. A coloured source in a pixel holding 0.3 of the live
    fractions matches the host sum. Both use 16 ULP (basis: a four-term
    contraction with a division). Three mutants must each miss the coloured
    check by at least one percent: the nominal fraction not cancelled, the
    fraction multiplied rather than divided, and the gain taken as one.

    Args:
        state: Name of the live fraction vector.
        precision: Active floating-point dtype.
    """
    record, host = _gain_case(precision)
    live = _LIVE[state]
    t_ref = float(np.sum(host["q"] * live) / np.sum(host["q"]))
    updated = record.with_reference_fraction(jnp.asarray(t_ref, precision))
    gains = np.asarray(updated.node_gain, dtype=np.float64)

    def rate(node_gain, source, fractions):
        return np.sum(np.asarray(node_gain, dtype=np.float64) * source * fractions)

    # A flat 1 Jy source through the live path returns the calibrated Jy rate.
    flat_rate = rate(gains, host["flat"], live)
    _assert_ulps(np.asarray(flat_rate, precision), host["rate_per_jy"], precision, n=16)
    _assert_ulps(
        updated.to_data(np.asarray(flat_rate, precision)), 1e-6 / 2e-12, precision, n=16
    )
    assert abs(flat_rate - host["unit_gain_rate_per_jy"]) > 0.5 * flat_rate
    spectrum = np.array([0.5, 2.0, 1.0, 3.0])
    source = host["flat"] * spectrum
    fractions = 0.3 * live
    expected = (
        host["rate_per_jy"]
        * np.sum(host["tau_w"] * source * fractions)
        / (t_ref * np.sum(host["q"]))
    )
    _assert_ulps(
        np.asarray(rate(gains, source, fractions), precision), expected, precision, n=16
    )
    nominal = float(record.reference_fraction)
    mutants = {
        "nominal not cancelled": np.asarray(record.node_gain) / t_ref,
        "multiplied": np.asarray(record.node_gain) * nominal * t_ref,
        "unit gain": gains / 2.5,
    }
    for name, mutant in mutants.items():
        if name == "nominal not cancelled" and abs(nominal - t_ref) < 1e-12:
            continue  # the mutant is the right answer when the state is nominal
        missed = abs(rate(mutant, source, fractions) - expected) / expected
        assert missed > 1e-2, name


@vv.case("detector-readout", "code-verification")
def test_reference_fraction_composes_and_differentiates(precision):
    """Fails if the rescale depends on the history or is not differentiable.

    Applying two live values in turn equals applying the last alone (16
    ULP), the nominal value gives back the built gains (16 ULP), and the
    derivative of the rate with respect to the traced value is minus the rate
    over the value (a 2 ULP relative bound on the quotient, 16 ULP here).
    Values outside (0, 1], non-scalars and 1.0000001 are refused.

    Args:
        precision: Active floating-point dtype.
    """
    record, host = _gain_case(precision)
    first, last = jnp.asarray(0.3, precision), jnp.asarray(0.45, precision)
    chained = record.with_reference_fraction(first).with_reference_fraction(last)
    direct = record.with_reference_fraction(last)
    _assert_ulps(chained.node_gain, direct.node_gain, precision, n=16)
    _assert_ulps(chained.reference_fraction, 0.45, precision, n=0)
    back = record.with_reference_fraction(record.reference_fraction)
    _assert_ulps(back.node_gain, record.node_gain, precision, n=16)
    source = jnp.asarray(host["flat"] * [0.5, 2.0, 1.0, 3.0], precision)
    fractions = jnp.asarray([0.1, 0.2, 0.3, 0.25], precision)

    def rate(t):
        return jnp.sum(record.with_reference_fraction(t).node_gain * source * fractions)

    value, slope = jax.value_and_grad(rate)(last)
    _assert_ulps(slope, -value / last, precision, n=16)
    _assert_ulps(jax.jit(rate)(last), value, precision, n=16)
    for bad in (0.0, -0.1, 1.0 + 1e-5, [0.3, 0.4]):
        with pytest.raises(ValueError, match="reference_fraction"):
            record.with_reference_fraction(jnp.asarray(bad, precision))
    # A sum of fractions can round above one by a few ulps; it is clipped to one.
    eps = float(np.finfo(precision).eps)
    rounded = record.with_reference_fraction(jnp.asarray(1.0 + 4 * eps, precision))
    assert float(rounded.reference_fraction) == 1.0


@vv.case("detector-readout", "code-verification")
def test_stale_gain_is_refused_at_fixed_electron_yield(precision):
    """Fails if a changed live gain or readout passes against the stamped one.

    The electron yield per Jy is held fixed while the live gain doubles, so a
    data image converted with the stamped header gain would put the electrons
    off by the gain ratio: the check must raise rather than let that through.
    A matching gain and readout pass, an equal gain at another readout is
    refused, and a zero point that stamps no gain leaves it unverified. A
    circular-aperture calibration, whose encircled fraction of 0.8 would leave a
    live-throughput prediction 20 percent low, is refused by
    ``with_reference_fraction``.
    The gain comparison is exact (basis: stamps encode the host float).

    Args:
        precision: Active floating-point dtype.
    """
    record, _ = _gain_case(precision, gain=2.5, readout="CDS")

    def compare(gain, readout):
        return check_stamps(
            record.built_at,
            gain_stamps(gain, readout),
            what="zero point",
            labels=("gain", "readout"),
        )

    assert compare(2.5, "CDS") == ()
    assert compare(2.5, "") == ("readout",)  # an unrecorded readout is unverified
    with pytest.raises(StampMismatchError, match="gain"):
        compare(5.0, "CDS")
    with pytest.raises(StampMismatchError, match="readout"):
        compare(2.5, "RAPID")
    other, _ = _gain_case(precision, gain=2.5)
    assert other.built_at != record.built_at
    rate_only = ZeroPoint.build(
        band=BAND,
        aperture=_aperture("infinite"),
        nodes_nm=jnp.asarray([500.0], precision),
        weights_nm=jnp.asarray([1.0], precision),
        response=jnp.asarray([1.0], precision),
        reference_node_fractions=jnp.asarray([0.5], precision),
        pixel_solid_angle_sr=1e-12,
        electron_rate_per_jy_infinite=3.0,
    )
    # A zero point built from an electron rate alone stamps no gain.
    assert dict(rate_only.built_at)["gain"] == "unknown"
    circular = _header(precision, encircled=0.8)
    with pytest.raises(ValueError, match="infinite-aperture"):
        circular.with_reference_fraction(jnp.asarray(0.5, precision))


@vv.case("detector-readout", "code-verification")
def test_one_jy_budget(precision):
    """Fails if a common scale overflows or an inactive slot gains weight.

    Independent photon energy and frequency Jacobian. Eight roundings cover
    the conversions and products, including a suppressed active line.
    """
    row = ox.SpectralRow(BAND, (400, 500, 600, 800), (2, 3, 0, 5))
    response = jnp.array([0.5, 0, jnp.nan, 1], dtype=precision)
    ref = ox.reference_weights_jy(row, response)
    np.testing.assert_array_equal(ref.active, [True, True, False, True])
    wavelength_m = np.array(row.wavelengths_nm) * nm2m
    energy = h * c / wavelength_m
    density = Jy * (c * nm2m / wavelength_m**2) / energy
    widths = np.array([1, 0, 0, 5])
    _assert_ulps(
        jnp.ldexp(ref.weighted_response_nm, ref.exponent), widths, precision, n=8
    )
    _assert_ulps(
        jnp.ldexp(ref.node_rates, ref.exponent), density * widths, precision, n=8
    )

    def absolute(r):
        result = ox.reference_weights_jy(row, r)
        return jnp.ldexp(result.node_rates.sum(), result.exponent)

    _assert_ulps(jax.grad(absolute)(response), density * row.weights_nm, precision, n=8)
    scaled = eqx.filter_jit(ox.reference_weights_jy)
    for scale in (np.finfo(precision).max / 2, np.finfo(precision).tiny * 4):
        extreme = scaled(row, response * scale)
        _assert_ulps(
            extreme.node_rates / extreme.node_rates.sum(),
            [2 / 7, 0, 0, 5 / 7],
            precision,
            n=8,
        )
    with pytest.raises(ValueError, match="positive"):
        ox.reference_weights_jy(row, jnp.zeros(4))
    with pytest.raises(ValueError, match="shape"):
        ox.reference_weights_jy(row, jnp.ones(3))
    with pytest.raises(ValueError, match="response"):
        ox.reference_weights_jy(row, -response)


def test_zero_point_live_fraction_matches_build(precision):
    """Fails if the 1 Jy weights, solid angle or instrument scale are ignored."""
    zp = _header(precision)
    fractions = jnp.array([0.5, 0.25, 0.375], precision)
    live = eqx.filter_jit(ZeroPoint.with_node_fractions)(zp, fractions)

    def original(point, values):
        # Test-only copy of the original live reference reduction.
        q = point.reference_node_rates
        return point.with_reference_fraction(jnp.sum(q * values) / jnp.sum(q))

    old = eqx.filter_jit(original)(zp, fractions)
    np.testing.assert_array_equal(live.node_gain, old.node_gain)
    np.testing.assert_array_equal(
        zp.with_node_fractions(fractions).node_gain, original(zp, fractions).node_gain
    )
    _assert_ulps(live.reference_fraction, 0.375, precision, n=2)
    assert live.same_conversion(zp)
    derivative = jax.grad(lambda f: zp.with_node_fractions(f).reference_fraction)(
        fractions
    )
    _assert_ulps(derivative, np.full(3, 1.0 / 3), precision, n=4)
    # The node sum overflows in the original units, but the ratio is 3/8.
    large = replace(zp, reference_node_rates=jnp.full((3,), np.finfo(precision).max))
    _assert_ulps(
        large.with_node_fractions(fractions).reference_fraction, 0.375, precision, n=4
    )
    assert not live.same_conversion(_header(precision, gain=4))
    assert not live.same_conversion(_header(precision, omega=2e-12))
    assert not live.same_conversion(zp, flux_scale=2)
    assert live.same_conversion(
        _header(precision, photmjsr=4 * (1 + 32 * np.finfo(precision).eps))
    )
    with pytest.raises(ValueError, match="nodes"):
        zp.with_node_fractions(fractions[:2])
    with pytest.raises(ValueError):
        zp.with_node_fractions(fractions.at[0].set(-0.1))
    with pytest.raises(ValueError, match="infinite"):
        _header(precision, encircled=0.8).with_node_fractions(fractions)
