"""Band geometry and quadrature contracts, using small independent primitives."""

from itertools import pairwise

import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import ulps
from hypothesis import given
from hypothesis import strategies as st

from optixstuff.spectral import (
    Band,
    Quadrature,
    SpectralBreaks,
    SpectralResponse,
    SpectralRow,
    Transmission,
    spectral_breaks,
)


@pytest.fixture(autouse=True, scope="module")
def _clear_caches():
    yield
    jax.clear_caches()


@given(lo=st.floats(100, 599), hi=st.floats(600, 2000))
def test_band_operations_preserve_supplied_edges(precision, lo, hi):
    """Fails if partitioning, building, slicing or integrating rounds an endpoint."""
    band = Band(lo, hi)
    for spacing in ("linear", "log"):
        channels = band.split(7, spacing)
        rule = Quadrature.build(channels, order=1)
        assert rule.bands[0].low_nm.hex() == lo.hex()
        assert rule.bands[-1].high_nm.hex() == hi.hex()
        for left, right in pairwise(rule.bands):
            assert left.high_nm.hex() == right.low_nm.hex()
        for i, channel in enumerate(channels):
            row = rule.band(i)
            assert row.bands == (channel,)
            assert (
                float(row.weights()[0, 0]).hex()
                == float(precision.type(channel.width_nm)).hex()
            )
    # Host support is preserved.
    hat = Transmission.from_band(band)
    assert float(hat.low_nm).hex() == lo.hex()
    assert float(hat.high_nm).hex() == hi.hex()
    assert (
        float(hat.integrate(band, order=1)).hex()
        == float(precision.type(hi - lo)).hex()
    )


def test_band_validates_geometry():
    """Fails if invalid edge order or spacing creates unusable quadrature geometry."""
    band = Band(410.1, 987.3)
    assert band == Band(np.float64(410.1), 987.3)
    assert hash(band) == hash(Band(410.1, 987.3))
    for lo, hi in ((0, 1), (2, 1), (1, np.inf), (np.nan, 2)):
        with pytest.raises(ValueError):
            Band(lo, hi)
    with pytest.raises(ValueError):
        band.split(0)
    with pytest.raises(ValueError):
        band.split(3, "invalid")


def test_split_gives_exact_edges_and_channels_is_gone():
    """One edge table gives exact contiguous bands with the original endpoints."""
    band = Band(410.1, 987.3)
    for spacing, space in (("linear", np.linspace), ("log", np.geomspace)):
        edges = space(band.low_nm, band.high_nm, 8)
        edges[0], edges[-1] = band.low_nm, band.high_nm
        expected = tuple(Band(lo, hi) for lo, hi in pairwise(edges))
        assert band.split(7, spacing) == expected
    assert not hasattr(Band, "channels")


def test_split_quadrature_weights_and_piecewise_linear_integral():
    """Fails if kinks are unsplit or padding carries weight.

    Order one exactly integrates each linear segment.
    The primitive is independent: integral(2+x+3*max(x-2,0)), x in 100 nm.

    Floating-point basis. Allow 16 operations for linear evaluation,
    weighting, pairwise sums and division by the width. Weight sums allow four
    spacings in the dtype of the rule.
    """
    bands = (Band(100, 600), Band(200, 300), Band(600, 700))
    knots = np.array([100.0, 200.0, 400.0, 600.0])
    widths = np.array([b.width_nm for b in bands])
    expected = np.array([5150.0, 600.0, 2200.0])
    for order in (1, 3):
        rule = Quadrature.build(bands, order=order, breaks_nm=knots)
        np.testing.assert_array_max_ulp(
            np.asarray(rule.weights().sum(-1)),
            widths.astype(rule.weights().dtype),
            maxulp=4,
        )
        padded = np.asarray(rule.weights()) == 0
        centers = np.broadcast_to(
            np.array([b.center_nm for b in bands])[:, None], padded.shape
        )
        np.testing.assert_array_equal(
            np.asarray(rule.nodes_nm)[padded], centers[padded]
        )
        x = rule.nodes_nm / 100
        values = 2 + x + 3 * jnp.maximum(x - 2, 0)
        np.testing.assert_allclose(
            rule.integrate(values), expected, rtol=float(ulps(16, 1.0)), atol=0
        )
        padded_values = jnp.where(padded, jnp.nan, values)
        np.testing.assert_allclose(
            rule.integrate(padded_values), expected, rtol=float(ulps(16, 1.0)), atol=0
        )
        assert np.isnan(rule.integrate(values.at[0, 0].set(jnp.nan))[0])
        vector = jnp.stack((values, -2 * values), axis=-1)
        result = jax.jit(lambda q, v: q.integrate(v))(rule, vector)
        np.testing.assert_allclose(
            result, expected[:, None] * [1, -2], rtol=float(ulps(16, 1.0)), atol=0
        )
        mean = rule.mean(vector)
        np.testing.assert_allclose(
            mean, result / widths[:, None], rtol=float(ulps(16, 1.0)), atol=0
        )
        row = rule.band(1)
        assert isinstance(row, Quadrature)
        assert row.bands == (bands[1],)
        np.testing.assert_array_equal(row.weights(), rule.weights()[1:2])
        np.testing.assert_array_equal(row.nodes_nm, rule.nodes_nm[1:2])
        np.testing.assert_allclose(
            row.integrate(vector[1:2]), result[1:2], rtol=float(ulps(16, 1.0)), atol=0
        )


def test_smooth_integrand_converges_over_three_orders():
    """Fails if order is ignored or weights have the wrong normalization.

    Truth is exp(2)-exp(1); orders 1,2,4 integrate progressively more terms
    of the exponential series. Each error must fall by >20x, and order four
    is within 1e-9 relative (the degree-eight quadrature remainder).
    """
    errors = []
    exact = np.exp(2) - np.exp(1)
    for order in (1, 2, 4):
        rule = Quadrature.build((Band(100, 200),), order=order)
        value = rule.integrate(jnp.exp(rule.nodes_nm / 100))[0] / 100
        errors.append(abs(float(value) - exact))
    assert errors[1] < errors[0] / 20
    assert errors[2] < errors[1] / 20
    assert errors[2] / exact < 1e-9


def test_monochromatic_selects_an_integrated_rate():
    """Fails if a monochromatic selection scales the supplied integrated rate."""
    rule = Quadrature.monochromatic(537.0)
    assert rule.bands == (Band(537.0, 537.0),)
    assert rule.bands[0].width_nm == 0
    np.testing.assert_array_equal(rule.band(0).nodes_nm, [[537.0]])
    np.testing.assert_array_equal(rule.weights(), [[1.0]])
    rates = jnp.arange(6.0).reshape((1, 1, 2, 3))
    np.testing.assert_array_equal(rule.integrate(rates), rates[:, 0])
    with pytest.raises(ValueError, match="monochromatic"):
        rule.mean(rates)
    with pytest.raises(ValueError, match="monochromatic"):
        Quadrature.build(rule.bands)


def test_polynomial_exactness_with_declared_breaks():
    """Fails if the order-four rule loses degree-seven exactness on any piece.

    Floating-point basis. Allow 32 operations for coordinate offsets amplified
    by the seventh power, weight products and the signed sum.
    """
    band = Band(100.0, 600.0)
    curve = Transmission([200, 400], [1, 1])
    rule = Quadrature.build((band,), curve)
    x = rule.nodes_nm / 100
    values = jnp.where(
        x < 2, (x - 1) ** 7, jnp.where(x < 4, 3 * (x - 2) ** 7, 1 - (x - 4) ** 7)
    )
    exact = 1 / 8 + 3 * 2**8 / 8 + 2 - 2**8 / 8
    np.testing.assert_allclose(
        rule.integrate(values) / 100, [exact], rtol=float(ulps(32, 1.0)), atol=0
    )


def test_spectral_breaks_require_declarations_and_split_one_node_rule_at_kink():
    """Fails if undeclared models are accepted or an interpolation kink is missed.

    Floating-point basis. Allow 24 operations for node narrowing, the
    wavelength differences and two weighted interpolations.
    """
    spectrum = Transmission([500, 537, 580], [1, 3, 2])
    overlapping = Transmission([537, 555], [1, 1])
    assert isinstance(spectrum, SpectralBreaks)
    np.testing.assert_array_equal(spectral_breaks(), [])
    np.testing.assert_array_equal(
        spectral_breaks(overlapping, spectrum), [500, 537, 555, 580]
    )

    class Undeclared:
        wavelengths_nm = (515, 530)

    with pytest.raises(TypeError, match="spectral_breaks_nm"):
        spectral_breaks(Undeclared())

    band = Band(500, 580)
    exact = (1 + 3) * 37 / 2 + (3 + 2) * 43 / 2
    split = Quadrature.build((band,), spectrum, order=1)
    np.testing.assert_allclose(
        split.integrate(spectrum(split.nodes_nm)),
        [exact],
        rtol=float(ulps(24, 1.0)),
        atol=0,
    )
    unsplit = Quadrature.build((band,), order=1)
    assert abs(float(unsplit.integrate(spectrum(unsplit.nodes_nm))[0]) - exact) > 1


def test_log_bands_integrate_quadratic_density():
    """Fails if logarithmic subdivisions lose integrated flux.

    Floating-point basis. Allow 16 operations for wavelength squaring,
    quadrature and wavelength reductions.
    """
    src_edges = Band(600.0, 700.0).split(24, "log")
    q = Quadrature.build(src_edges, order=3)
    values = q.integrate(q.nodes_nm**2)
    exact = (700.0**3 - 600.0**3) / 3
    np.testing.assert_allclose(values.sum(), exact, rtol=float(ulps(16, 1.0)), atol=0)


@vv.case("optical-throughput", "code-verification")
def test_constant_density_unequal_bands():
    """Fails if a flux fraction is integrated as a density or counts padding.

    Binary-exact midpoint weights give 2 and 7 nm of support.
    """
    q = Quadrature.build((Band(500, 502), Band(600, 607)), order=1, breaks_nm=[602])
    assert q.real_counts == (1, 2)
    np.testing.assert_array_equal(q.integrate(jnp.full((2, 2), 3.0)), [6, 21])
    for i, expected in enumerate(((2.0,), (2.0, 5.0))):
        row = q.row(i)
        assert row.band == q.bands[i]
        assert row.layout_digest == q.band(i).layout_digest
        assert row.weights_nm == expected
        assert sum(row.relative_weights) == 1
        assert np.dot(row.relative_weights, [0.5] * len(expected)) == 0.5
    assert q.row(0).wavelengths_nm == (501,)
    with pytest.raises(TypeError, match="concrete"):
        jax.jit(lambda rule: rule.row(0))(q)


@vv.case("optical-throughput", "code-verification")
def test_nonflat_colour_changes_band_image():
    """Fails if an inactive real node is dropped or color is normalized away.

    Test-only copy of the original polychromatic path scale per plane.
    All inputs and products are binary fractions.
    """
    q = Quadrature((Band(500, 504),), [[503, 502, 501]], [[3, 0, 1]])
    row = q.row(0)
    assert row.layout_digest is None
    assert row.wavelengths_nm == (503, 502, 501)
    color = np.array([2, 3, 0.5])
    images = np.array([[1, 0], [1, 1], [0, 1]])
    weights = (3, 0, 1)
    old = sum((w / sum(weights)) * color[k] * images[k] for k, w in enumerate(weights))
    result = (row.relative_weights * color) @ images
    np.testing.assert_array_equal(result, old)
    np.testing.assert_array_equal(result, [1.5, 0.125])


@vv.case("optical-throughput", "code-verification")
def test_line_measure():
    """Fails if a unit-width continuum is mistaken for a line of unit mass."""
    line = Quadrature.monochromatic(501.1)
    continuum = Quadrature.build((Band(501, 502),), order=1)
    assert line.is_monochromatic and not continuum.is_monochromatic
    assert line.row(0).relative_weights == continuum.row(0).relative_weights == (1,)
    for nodes, weights in (((501,), (2,)), ((500,), (1,)), ((501, 501), (1, 0))):
        with pytest.raises(ValueError, match="monochromatic"):
            Quadrature((Band(501, 501),), [nodes], [weights])
    for nodes, weights in (
        ((), ()),
        ((500,), (1, 2)),
        ((0,), (1,)),
        ((np.nan,), (1,)),
        ((500,), (np.inf,)),
        ((500,), (0,)),
        ((500,), (-1,)),
    ):
        with pytest.raises(ValueError):
            SpectralRow(Band(499, 501), nodes, weights)


def test_spectral_tails():
    """Power is interpolated before splitting. Both tails follow the table rule."""
    knots = [400.0, 600.0]
    query = jnp.asarray([300.0, 400.0, 500.0, 600.0, 700.0])
    split = SpectralResponse(knots, [0.0, 1.0], "split", "clamp")
    np.testing.assert_array_equal(split(query), [0.0, 0.0, 0.5, 1.0, 1.0])
    np.testing.assert_array_equal(split.spectral_breaks_nm(), knots)
    weighted = SpectralResponse(knots, [1.0, 3.0], "weighted", "zero")
    np.testing.assert_array_equal(weighted(query), [0.0, 1.0, 2.0, 3.0, 0.0])
    for quantity, outside in (
        ("split", "zero"),
        ("qe", "zero"),
        ("unknown", "zero"),
        ("weighted", "hold"),
    ):
        with pytest.raises(ValueError):
            SpectralResponse(knots, [1.0, 3.0], quantity, outside)
