"""One telescope, named configurations and the derived selected view."""

import dataclasses

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import GaussianTableCoronagraph, make_instrument, make_telescope
from hwoutils import model_paths
from hwoutils.constants import c, h, k_B
from hwoutils.epoch import Epoch
from hwoutils.leaves import as_float_leaf
from hwoutils.provenance import StampMismatchError
from hwoutils.testing import ulps
from orbix.observatory import GeocentricObserver

import optixstuff as ox
from optixstuff.spectral import Band, Quadrature, Transmission

_EPOCH = Epoch(2460000.5, 0.0, "tdb")
AREA = 27.3125  # a distinctive area so that its copies can be counted


def _pupil(diameter_m=6.0, area=AREA, pupil_id=None):
    return ox.SimplePupil(
        circumscribed_diameter_m=diameter_m,
        collecting_area_m2=area,
        pupil_id=pupil_id,
    )


def _detector(**kwargs):
    return ox.IdealDetector(pixel_scale_arcsec=0.01, shape=(64, 96), **kwargs)


def _config(name, elements=(), **kwargs):
    kwargs.setdefault("detector", _detector())
    return ox.Instrument(name, attenuating_elements=elements, **kwargs)


def _two_filters():
    """One telescope, a red and a blue filter configuration, as an Observatory."""
    return ox.Observatory(
        ox.Telescope(_pupil(), attenuating_elements=(ox.ConstantThroughput(0.9),)),
        (
            _config("red", (ox.ConstantThroughput(0.5),)),
            _config("blue", (ox.ConstantThroughput(0.25),), flux_scale=2.0),
        ),
    )


def _with_pupil_id(pupil_id, bound=False, **kwargs):
    """Table coronagraph that declares ``pupil_id``, optionally returning a copy."""

    class Declared(GaussianTableCoronagraph):
        @property
        def pupil_id(self):
            return pupil_id

        if bound:

            def for_telescope(self, telescope):
                super().for_telescope(telescope)
                return jax.tree.map(lambda leaf: leaf, self)

    return Declared(**kwargs)


@vv.case("observatory", "code-verification")
def test_t1_configurations_share_one_collecting_area():
    """Fails if a configuration keeps its own copy of the pupil area.

    Truth: the effective area is linear in the one pupil leaf. Doubling a power
    of two is exact, and the two products below are single roundings, so
    the basis is exact algebra within 2 ULP of the expected value.
    """
    observatory = _two_filters()
    doubled = eqx.tree_at(
        lambda o: o.telescope.pupil.collecting_area_m2, observatory, 2 * AREA
    )
    for name in observatory.names:
        before = observatory.select(name).effective_area_m2(550.0)
        after = doubled.select(name).effective_area_m2(550.0)
        np.testing.assert_allclose(
            after, 2 * before, rtol=0, atol=float(ulps(2, 2 * before))
        )


@vv.case("observatory", "code-verification")
def test_t2_gradient_reaches_the_one_area_leaf():
    """Fails if the area appears twice or its cotangent misses a configuration.

    Truth: d(sum A_i)/dA = sum of the throughput products (telescope 0.9 times
    configuration train times flux scale), a closed form. Basis: exact algebra,
    4 ULP of the expected sum; the leaf count is exact.
    """
    observatory = _two_filters()

    def total(area):
        edited = eqx.tree_at(
            lambda o: o.telescope.pupil.collecting_area_m2, observatory, area
        )
        return sum(
            edited.select(name).effective_area_m2(550.0) for name in edited.names
        )

    expected = 0.9 * 0.5 + 0.9 * 0.25 * 2.0
    np.testing.assert_allclose(
        jax.grad(total)(jnp.asarray(AREA)),
        expected,
        rtol=0,
        atol=float(ulps(4, expected)),
    )
    copies = [leaf for leaf in jax.tree.leaves(observatory) if leaf == AREA]
    assert len(copies) == 1


@vv.case("observatory", "code-verification")
def test_t3_trains_multiply_and_thermal_ignores_them():
    """Fails if a train is dropped from the total or enters the thermal rate.

    Truth: 0.9 * 0.8 in closed form, basis floating-point, 2 ULP. The thermal
    rate is the same expression whatever the trains or the flux scale are, so
    equality is exact.
    """
    warm = ox.WarmEmission(290.0, 0.5)

    def build(telescope_throughput, instrument_throughput, scale):
        return ox.Observatory(
            ox.Telescope(
                _pupil(),
                attenuating_elements=(ox.ConstantThroughput(telescope_throughput),),
            ),
            (
                _config(
                    "a",
                    (ox.ConstantThroughput(instrument_throughput),),
                    warm_emission=warm,
                    flux_scale=scale,
                ),
            ),
        ).select("a")

    base = build(0.9, 0.8, 1.0)
    np.testing.assert_allclose(
        base.system_throughput(550.0), 0.72, rtol=0, atol=float(ulps(2, 0.72))
    )
    np.testing.assert_allclose(
        base.effective_area_m2(550.0),
        AREA * 0.72,
        rtol=0,
        atol=float(ulps(2, AREA * 0.72)),
    )
    thermal = base.thermal_photon_rate_per_sr(jnp.array([800.0, 1200.0]))
    for other in (build(0.3, 0.8, 1.0), build(0.9, 0.1, 1.0), build(0.9, 0.8, 3.0)):
        np.testing.assert_array_equal(
            other.thermal_photon_rate_per_sr(jnp.array([800.0, 1200.0])), thermal
        )


@vv.case("observatory", "code-verification")
def test_t4_thermal_rate_is_planck_times_emissivity_times_area():
    """Fails if the thermal rate drops a factor or reads the throughput.

    Truth: 2 c / lambda^4 / expm1(h c / (lambda k T)) written from the
    constants, in host float64, times emissivity 0.638 and the geometric area.
    Basis: eight operations at the exponent scale (the exponential amplifies
    the error of the wavelength-temperature product) plus eight at unit scale.
    """
    wavelength = np.array([500.0, 1000.0, 2000.0])
    observatory = ox.Observatory(
        ox.Telescope(_pupil(), attenuating_elements=(ox.ConstantThroughput(0.4),)),
        (
            _config(
                "a",
                (ox.ConstantThroughput(0.7),),
                warm_emission=ox.WarmEmission(290.0, 0.638),
                flux_scale=1.7,
            ),
        ),
    )
    lam_m = wavelength * 1e-9
    exponent = h * c / (lam_m * k_B * 290.0)
    radiance = 2 * c / lam_m**4 / np.expm1(exponent) * 1e-9
    np.testing.assert_allclose(
        observatory.select("a").thermal_photon_rate_per_sr(wavelength),
        radiance * 0.638 * AREA,
        rtol=float(ulps(8, 1 + exponent.max())),
        atol=0,
    )


@vv.case("observatory", "code-verification")
def test_t5_telescope_breaks_reach_the_view_and_the_quadrature():
    """Fails if the view or the quadrature drops the telescope's breaks.

    Truth: set algebra on host floats. The telescope declares 500 and 600 nm,
    the configuration declares 520 nm; the view holds all three exactly and the
    band splits at each of them.
    """
    mirror = ox.TransmissiveElement(Transmission([500.0, 600.0], [0.9, 0.9]))
    filt = ox.TransmissiveElement(Transmission([520.0, 700.0], [0.5, 0.5]))
    observatory = ox.Observatory(
        ox.Telescope(_pupil(), attenuating_elements=(mirror,)),
        (_config("a", (filt,)),),
    )
    view = observatory.select("a")
    np.testing.assert_array_equal(
        observatory.telescope.spectral_breaks_nm(), [500.0, 600.0]
    )
    np.testing.assert_array_equal(
        view.spectral_breaks_nm(), [500.0, 520.0, 600.0, 700.0]
    )
    (pieces,) = Quadrature.build((Band(450.0, 650.0),), view).pieces
    edges = {edge for piece in pieces for edge in piece[:2]}
    assert {500.0, 520.0, 600.0} <= edges


@vv.case("observatory", "code-verification")
def test_t6_field_radius_follows_the_configuration_hook():
    """Fails if the view reads the field from anywhere but the instance hook.

    Truth: the released formula written out, half the detector diagonal over
    the lambda/D angle at the band center. Basis: floating-point, 2 ULP. An
    override returning 7.0 must be honored exactly by the view and by
    ``Quadrature.build`` (the same layout as passing 7.0 explicitly).
    """
    detector = _detector()
    band = Band(450.0, 550.0)
    expected = 0.5 * np.hypot(64, 96) * 0.01 / (500.0 * 1e-9 / 6.0 * 180 / np.pi * 3600)
    view = ox.Observatory(ox.Telescope(_pupil()), (_config("a", detector=detector),))
    np.testing.assert_allclose(
        view.select("a").spectral_field_lod(band),
        expected,
        rtol=0,
        atol=float(ulps(2, expected)),
    )

    class Constant(ox.Instrument):
        def spectral_field_lod(self, band, *, selected):
            return 7.0

    custom = ox.Observatory(
        ox.Telescope(_pupil()), (Constant("a", detector=detector),)
    ).select("a")
    assert custom.spectral_field_lod(band) == 7.0
    wide = Band(495.0, 605.0)
    built = Quadrature.build((wide,), custom, field_lod=None)
    assert built.pieces == Quadrature.build((wide,), field_lod=7.0).pieces


class _Served(GaussianTableCoronagraph):
    """The coronagraph a telescope is served: band averaged over 480 to 520 nm."""


class _Raw(GaussianTableCoronagraph):
    """A stored coronagraph that the telescope serves as a different object."""

    def for_telescope(self, telescope):
        super().for_telescope(telescope)
        return _Served(bandpass=Band(480.0, 520.0), band_averaged=True)


def test_hooks_take_the_view_and_read_every_component_from_it():
    """Fails if a hook reads a component from ``self`` or is not handed the view.

    Exact (identity and set membership). The stored coronagraph differs from
    the one the view serves in its breaks and in its band-averaged verdict, so
    a read from ``self`` returns the stored breaks and accepts a wide band. An
    override receives the same view the caller holds.
    """
    seen = []

    class Reader(ox.Instrument):
        def spectral_field_lod(self, band, *, selected):
            seen.append((self.coronagraph, selected))
            return 7.0

    detector = _detector()
    stored = _Raw(bandpass=Band(450.0, 550.0), band_averaged=False)
    observatory = ox.Observatory(
        ox.Telescope(_pupil()),
        (Reader("a", detector=detector, coronagraph=stored),),
    )
    view = observatory.select("a")
    assert view.spectral_field_lod(Band(450.0, 550.0)) == 7.0
    ((own, received),) = seen
    assert own is stored and isinstance(received, ox.SelectedInstrument)
    assert isinstance(received.coronagraph, _Served)
    breaks = view.spectral_breaks_nm()
    assert {480.0, 520.0} <= set(breaks.tolist())
    assert not {450.0, 550.0} & set(breaks.tolist())
    view.check_bands((Band(480.0, 520.0),))
    with pytest.raises(ValueError, match="Observing band"):
        view.check_bands((Band(400.0, 800.0),))
    assert view.attenuating_elements == ()


def test_hooks_refuse_a_bare_instrument_as_the_view():
    """Fails if a hook accepts anything but the view returned by ``select``.

    Exact (a refusal): each of the five hooks raises the shared ``TypeError``
    for an ``Instrument`` passed as ``selected``.
    """
    instrument = _config("a")
    calls = (
        lambda: instrument.spectral_field_lod(Band(450.0, 550.0), selected=instrument),
        lambda: instrument.spectral_breaks_nm(selected=instrument),
        lambda: instrument.effective_area_m2(550.0, selected=instrument),
        lambda: instrument.thermal_photon_rate_per_sr(550.0, selected=instrument),
        lambda: instrument.check_bands((Band(450.0, 550.0),), selected=instrument),
    )
    for call in calls:
        with pytest.raises(TypeError, match=r"Observatory\.select\(name\)"):
            call()


@vv.case("observatory", "code-verification")
def test_t7_curve_only_configuration():
    """Fails if no coronagraph breaks construction, the field or the verdict.

    Truth: with no coronagraph the field uses the circumscribed pupil diameter
    (closed form, 2 ULP) and nothing verifies the prescription.
    """
    observatory = ox.Observatory(ox.Telescope(_pupil(8.0)), (_config("curves"),))
    view = observatory.select("curves")
    assert view.coronagraph is None
    assert view.pupil_match == "unverified"
    expected = 0.5 * np.hypot(64, 96) * 0.01 / (500.0 * 1e-9 / 8.0 * 180 / np.pi * 3600)
    np.testing.assert_allclose(
        view.spectral_field_lod(Band(450.0, 550.0)),
        expected,
        rtol=0,
        atol=float(ulps(2, expected)),
    )


@vv.case("observatory", "code-verification")
def test_t8_frame_mismatch_names_the_configuration():
    """Fails if a coronagraph frame 1 percent off the pupil is accepted.

    Contract test, exact. The diameter is a static host value, so the check is
    never skipped: the same build under ``jit`` with a traced collecting area
    raises at trace time as well.
    """
    coronagraph = GaussianTableCoronagraph(diameter_m=6.06)
    with pytest.raises(ValueError, match="instrument 'imager' coronagraph"):
        ox.Observatory(
            ox.Telescope(_pupil(6.0)), (_config("imager", coronagraph=coronagraph),)
        )

    @jax.jit
    def traced(area):
        pupil = ox.SimplePupil(circumscribed_diameter_m=6.0, collecting_area_m2=area)
        observatory = ox.Observatory(
            ox.Telescope(pupil), (_config("imager", coronagraph=coronagraph),)
        )
        return observatory.select("imager").effective_area_m2(550.0)

    with pytest.raises(ValueError, match="instrument 'imager' coronagraph"):
        traced(jnp.asarray(AREA))


@vv.case("observatory", "code-verification")
def test_t9_multiband_children_are_all_bound():
    """Fails if a multiband product binds only its reference child.

    Contract, exact identity. All children matched returns ``self``. A second
    child whose binding returns a distinct object lands in slot 1 and the first
    child stays in slot 0. A child of the wrong diameter raises when the
    product is bound directly.
    """
    telescope = make_telescope(6.0)
    first = GaussianTableCoronagraph(bandpass=Band(450.0, 550.0))
    plain = ox.MultiBandCoronagraph(
        [first, GaussianTableCoronagraph(bandpass=Band(550.0, 650.0))]
    )
    assert plain.for_telescope(telescope) is plain
    second = _with_pupil_id(None, bound=True, bandpass=Band(550.0, 650.0))
    mixed = ox.MultiBandCoronagraph([first, second])
    result = mixed.for_telescope(telescope)
    assert result is not mixed
    assert result.coronagraphs[0] is first
    assert result.coronagraphs[1] is not second
    assert result.reference_wavelength_nm == mixed.reference_wavelength_nm
    wrong = ox.MultiBandCoronagraph(
        [first, GaussianTableCoronagraph(diameter_m=6.06, bandpass=Band(550.0, 650.0))]
    )
    with pytest.raises(ValueError, match="frame"):
        wrong.for_telescope(telescope)


@vv.case("observatory", "code-verification")
def test_t10_pupil_identity_outcomes():
    """Fails if known, unknown or conflicting identifiers are mixed up.

    The comparison table of the provenance stamps, exact: equal known is
    matched, known different raises with both identifiers, either side unknown
    or both unknown is unverified.
    """

    def verdict(coronagraph_id, pupil_id):
        observatory = ox.Observatory(
            ox.Telescope(_pupil(pupil_id=pupil_id)),
            (_config("a", coronagraph=_with_pupil_id(coronagraph_id)),),
        )
        return observatory.select("a").pupil_match

    assert verdict("v1", "v1") == "matched"
    assert verdict(None, "v1") == "unverified"
    assert verdict("v1", None) == "unverified"
    assert verdict(None, None) == "unverified"
    with pytest.raises(StampMismatchError, match=r"v1.*v2|v2.*v1"):
        verdict("v1", "v2")
    multi = ox.MultiBandCoronagraph(
        [
            _with_pupil_id("v1", bandpass=Band(450.0, 550.0)),
            _with_pupil_id("v1", bandpass=Band(550.0, 650.0)),
        ]
    )
    selected = ox.Observatory(
        ox.Telescope(_pupil(pupil_id="v1")), (_config("a", coronagraph=multi),)
    ).select("a")
    assert selected.pupil_match == "matched"


@vv.case("observatory", "code-verification")
def test_t11_names_and_selection():
    """Fails if a bad or repeated name is accepted or select misroutes.

    Contract, exact. Duplicate, empty, all-digit and bracketed names raise;
    ``select`` of a missing name lists the names; ``select`` works under jit
    and vmap and picks the named configuration, not the first; a lone
    ``Instrument`` raises a ``TypeError`` that shows the tuple form. The
    observer is stated or None, and anything but an orbix observer (a bare
    position array) raises a ``TypeError``.
    """
    telescope = ox.Telescope(_pupil())
    for bad in ("", "7", "a[0]", "a b", "1x"):
        with pytest.raises(ValueError, match="name"):
            _config(bad)
    with pytest.raises(ValueError, match="repeat"):
        ox.Observatory(telescope, (_config("a"), _config("a")))
    with pytest.raises(TypeError, match=r"\(instrument,\)"):
        ox.Observatory(telescope, _config("a"))
    with pytest.raises(ValueError, match="at least one"):
        ox.Observatory(telescope, ())
    with pytest.raises(TypeError, match="AbstractObserver"):
        ox.Observatory(telescope, (_config("a"),), observer=jnp.zeros(3))
    observer = GeocentricObserver()
    assert ox.Observatory(telescope, (_config("a"),), observer).observer is observer
    observatory = _two_filters()
    assert observatory.observer is None
    assert observatory.names == ("red", "blue")
    with pytest.raises(ValueError, match=r"\['red', 'blue'\]"):
        observatory.select("missing")
    assert observatory.select("blue").name == "blue"
    assert observatory.select("blue") is not observatory.select("blue")
    expected = {"red": AREA * 0.9 * 0.5, "blue": AREA * 0.9 * 0.25 * 2.0}
    for name, value in expected.items():
        jitted = eqx.filter_jit(lambda o, n=name: o.select(n).effective_area_m2(550.0))
        np.testing.assert_allclose(
            jitted(observatory), value, rtol=0, atol=float(ulps(4, value))
        )
        scales = jnp.array([1.0, 2.0])
        mapped = jax.vmap(
            lambda s, n=name: (
                eqx.tree_at(lambda o: o.instruments[0].flux_scale, observatory, s)
                .select(n)
                .effective_area_m2(550.0)
            )
        )(scales)
        assert mapped.shape == (2,)


@vv.case("observatory", "code-verification")
def test_t12_the_view_owns_nothing():
    """Fails if the view stores a copy or an owner path points elsewhere.

    Identity checks, exact: the view's accessors return the owners' objects,
    every owner path resolves to the object it names, a private detector per
    configuration and a detector object shared by two configurations both
    select correctly, and a write through one configuration leaves the other.
    """
    shared = _detector()
    private = _detector()
    observatory = ox.Observatory(
        ox.Telescope(_pupil()),
        (
            _config("a", detector=shared),
            _config("b", detector=shared),
            _config("c", detector=private),
        ),
    )
    assert [f.name for f in dataclasses.fields(ox.SelectedInstrument)] == [
        "telescope",
        "instrument",
    ]
    for index, name in enumerate(observatory.names):
        view = observatory.select(name)
        assert view.detector is observatory.instruments[index].detector
        assert view.pupil is observatory.telescope.pupil
        leaves = jax.tree.leaves(view)
        assert len(leaves) == len(jax.tree.leaves(view.telescope)) + len(
            jax.tree.leaves(view.instrument)
        )
        for attribute, owner in (
            ("", view.instrument),
            ("detector", view.detector),
            ("coronagraph", None),
            ("disperser", None),
            ("speckle", None),
            ("warm_emission", None),
            ("flux_scale", view.flux_scale),
            ("pupil", view.pupil),
            ("telescope", view.telescope),
        ):
            path = view.owner_path(attribute)
            canonical = model_paths.canonical_path(observatory, path)
            assert model_paths.resolve(observatory, canonical) is owner
    assert observatory.select("c").owner_path("detector") == "instruments[c].detector"
    assert observatory.select("a").owner_path("pupil") == "telescope.pupil"
    with pytest.raises(ValueError, match="attribute"):
        observatory.select("a").owner_path("primary")
    replaced = eqx.tree_at(
        lambda o: o.instruments[0].detector, observatory, _detector()
    )
    shared_leaves = jax.tree.leaves(shared)
    kept = jax.tree.leaves(replaced.select("b").detector)
    assert all(x is y for x, y in zip(kept, shared_leaves, strict=True))
    changed = jax.tree.leaves(replaced.select("a").detector)
    assert not all(x is y for x, y in zip(changed, shared_leaves, strict=True))


@vv.case("observatory", "code-verification")
def test_t13_speckle_route_keeps_the_released_sign(linear_speckle):
    """Fails if the view returns another field or flips the speckle sign.

    Truth: the intensity change |E + dE|^2 - |E|^2 for the released field
    (computed here from its arrays), basis floating-point with 32 operations at
    the nominal scale, as in the released law test.
    """
    field = linear_speckle
    view = ox.Observatory(
        ox.Telescope(_pupil()), (_config("a", speckle=field),)
    ).select("a")
    assert view.speckle is field
    time = 0.17
    eps = np.array([0.03, -0.02]) + np.array([0.05, 0.04]) * np.sin(
        time * np.array([2.0, 3.0])
    )
    nominal, g = np.asarray(field.response.e_nom[0]), np.asarray(field.response.G[0])
    expected = (
        (np.abs(nominal + np.einsum("m,myx->yx", eps, g)) ** 2 - np.abs(nominal) ** 2)
        * field.grid.pixel_area
        / 7.3
    )
    np.testing.assert_allclose(
        view.speckle.realize(wavelength_nm=500.0, elapsed_s=time).image.data,
        expected,
        rtol=0,
        atol=float(
            ulps(32, np.max(np.abs(nominal) ** 2) * field.grid.pixel_area / 7.3)
        ),
    )


def test_t14_empty_train_dtype_follows_the_wavelength():
    """Fails if an empty train returns a wider or strong one for a narrow input.

    Exact dtype basis. A float32 array gives float32 ones; a Python scalar gives
    a weak one, so it never widens a float32 product.
    """
    telescope = ox.Telescope(_pupil())
    narrow = telescope.throughput(jnp.asarray([500.0, 600.0], dtype=jnp.float32))
    assert narrow.dtype == jnp.float32
    np.testing.assert_array_equal(narrow, [1.0, 1.0])
    scalar = telescope.throughput(550.0)
    assert scalar.weak_type
    assert (scalar * jnp.float32(2)).dtype == jnp.float32
    view = ox.Observatory(telescope, (_config("a"),)).select("a")
    assert view.system_throughput(jnp.float32(550.0)).dtype == jnp.float32


@vv.case("observatory", "code-verification")
def test_t15_pupil_diameters_and_identifier(precision):
    """Fails if a pupil frame carries another diameter than its convention.

    Truth: closed forms. A simple pupil returns the two diameters as given; a
    two-ring segmented pupil with 1.65 m segments and no gap has circumscribed
    diameter 2 hypot(sqrt(3) n p / 2 + a, n p / 2) and inscribed diameter
    2 sqrt((sqrt(3) n p / 2 + a / 2)^2 + (sqrt(3) a / 2)^2) with a = 0.825,
    p = sqrt(3) a. Basis: 16 epsilons of the diameter leaves' working
    precision. The identifier is static,
    defaults to None and rejects an empty string.
    """
    simple = ox.SimplePupil(
        circumscribed_diameter_m=6.0,
        inscribed_diameter_m=5.0,
        collecting_area_m2=20.0,
        pupil_id="p1",
    )
    assert simple.frame(500.0).diameter_m == 6.0
    assert simple.frame(500.0, "inscribed").diameter_m == 5.0
    n, a = 2, 0.825
    p = np.sqrt(3) * a
    segmented = ox.SegmentedPupil(n_rings=n, segment_point_to_point_m=2 * a)
    circ = 2 * np.hypot(np.sqrt(3) * n * p / 2 + a, n * p / 2)
    insc = 2 * np.hypot(np.sqrt(3) * n * p / 2 + a / 2, np.sqrt(3) * a / 2)
    rtol = 16 * np.finfo(jnp.result_type(segmented.diameter("circumscribed"))).eps
    np.testing.assert_allclose(segmented.frame(500.0).diameter_m, circ, rtol=rtol)
    np.testing.assert_allclose(
        segmented.frame(500.0, "inscribed").diameter_m, insc, rtol=rtol
    )
    assert simple.pupil_id == "p1"
    assert segmented.pupil_id is None
    assert (
        ox.SegmentedPupil(
            n_rings=1, segment_point_to_point_m=1.0, pupil_id="seg"
        ).pupil_id
        == "seg"
    )
    assert all("p1" not in repr(leaf) for leaf in jax.tree.leaves(simple))
    for bad in ("", 3):
        with pytest.raises(ValueError, match="pupil_id"):
            ox.SimplePupil(
                circumscribed_diameter_m=6.0, collecting_area_m2=1.0, pupil_id=bad
            )


@vv.case("observatory", "code-verification")
def test_t16_replacing_the_pupil_replaces_the_identity():
    """Fails if the identity is stored away from the pupil it names.

    Contract, exact. Two pupils of equal diameter and different identifiers:
    swapping the pupil with ``eqx.tree_at`` turns a matched coronagraph into a
    ``StampMismatchError`` at ``select``, with no second write.
    """
    coronagraph = _with_pupil_id("v1")
    observatory = ox.Observatory(
        ox.Telescope(_pupil(pupil_id="v1")), (_config("a", coronagraph=coronagraph),)
    )
    assert observatory.select("a").pupil_match == "matched"
    swapped = eqx.tree_at(
        lambda o: o.telescope.pupil, observatory, _pupil(pupil_id="v2")
    )
    with pytest.raises(StampMismatchError, match=r"instruments\[a\]\.coronagraph"):
        swapped.select("a")


@vv.case("observatory", "code-verification")
def test_t17_geometry_reads_follow_the_resolved_detector():
    """Fails if a hook reads the configuration's inline detector.

    Truth: a view double whose resolved detector has another QE break (700 nm)
    and another pixel scale. The view's breaks and field radius follow it, exact
    for the break and floating-point (2 ULP) for the field.
    """

    class Resolved(ox.SelectedInstrument):
        @property
        def detector(self):
            return ox.Detector(
                pixel_scale_arcsec=0.02,
                shape=(64, 96),
                qe_curve=([650.0, 700.0, 750.0], [0.5, 0.9, 0.5]),
            )

    observatory = ox.Observatory(ox.Telescope(_pupil()), (_config("a"),))
    inline = observatory.select("a")
    double = Resolved(observatory.telescope, observatory.instruments[0])
    assert 700.0 not in inline.spectral_breaks_nm()
    assert 700.0 in double.spectral_breaks_nm()
    band = Band(450.0, 550.0)
    np.testing.assert_allclose(
        double.spectral_field_lod(band),
        2 * inline.spectral_field_lod(band),
        rtol=0,
        atol=float(ulps(2, 2 * inline.spectral_field_lod(band))),
    )


@vv.case("observatory", "code-verification")
def test_t18_element_names_are_optional_and_unique_when_given():
    """Fails if unnamed elements collide or a duplicate explicit name passes.

    Contract, exact. Two unnamed mirrors and a nameless filter construct on both
    trains and are addressed by position; a repeated explicit name raises with
    the same message on the telescope and on a configuration.
    """
    mirrors = (ox.ConstantThroughput(0.9), ox.ConstantThroughput(0.9))
    filt = ox.TransmissiveElement(Transmission([500.0, 600.0], [0.5, 0.6]))
    observatory = ox.Observatory(
        ox.Telescope(_pupil(), attenuating_elements=mirrors),
        (_config("a", (*mirrors, filt)),),
    )
    assert observatory.telescope.attenuating_elements[1].name is None
    path = "instruments[a].attenuating_elements[2]"
    assert model_paths.resolve(observatory, path) is filt
    twin = (ox.ConstantThroughput(0.9, name="m"), ox.ConstantThroughput(0.8, name="m"))
    with pytest.raises(ValueError, match="repeat") as on_telescope:
        ox.Telescope(_pupil(), attenuating_elements=twin)
    with pytest.raises(ValueError, match="repeat") as on_configuration:
        _config("a", twin)
    assert str(on_telescope.value) == str(on_configuration.value)


@vv.case("observatory", "code-verification")
def test_t19_thermal_dtype_is_the_same_with_and_without_emission(precision):
    """Fails if zero emission and nonzero emission differ in dtype.

    Exact dtype basis, asserted in each lane: float32 operands, and where x64 is
    available also float64 wavelengths and a float32 wavelength against a strong
    float64 area (the mixed operands that decide the joint dtype). The area is a
    working-precision leaf of the pupil, so the joint dtype is that of the
    wavelength and the stored area. The host field radius is computed eagerly
    as a float.
    """
    cases = [(np.float32, AREA)]
    if precision == np.float64:
        cases += [(np.float64, AREA), (np.float32, np.float64(AREA))]
    warm = ox.WarmEmission(290.0, 0.5)
    for dtype, area in cases:
        wavelength = np.asarray([800.0, 1200.0], dtype=dtype)
        telescope = ox.Telescope(_pupil(area=area))
        off = ox.Observatory(telescope, (_config("a"),)).select("a")
        on = ox.Observatory(telescope, (_config("a", warm_emission=warm),)).select("a")
        zero = off.thermal_photon_rate_per_sr(wavelength)
        emitted = on.thermal_photon_rate_per_sr(wavelength)
        stored = telescope.pupil.collecting_area_m2
        assert zero.dtype == emitted.dtype == jnp.result_type(wavelength, stored, 1.0)
    assert isinstance(off.spectral_field_lod(Band(450.0, 550.0)), float)


def test_make_instrument_fixture_builds_one_imager():
    """Fails if the shared fixture stops building one configuration named imager."""
    observatory = make_instrument(GaussianTableCoronagraph())
    assert observatory.names == ("imager",)
    assert observatory.select("imager").pupil_match == "unverified"


def test_telescope_breaks_are_a_sorted_unique_float64_array():
    """Fails if the telescope returns a tuple or an unsorted or duplicated union.

    Exact. Elements declaring breaks 550 and 500, and 500 and 600, give the
    float64 array ``[500, 550, 600]``; no elements give an empty float64 array;
    the return type matches the selected view's.
    """

    class Broken(ox.ConstantThroughput):
        breaks: tuple = eqx.field(static=True, default=())

        def spectral_breaks_nm(self):
            return np.asarray(self.breaks)

    first = Broken(throughput=0.9, name="a", breaks=(550.0, 500.0))
    second = Broken(throughput=0.9, name="b", breaks=(500.0, 600.0))
    breaks = ox.Telescope(_pupil(), attenuating_elements=(first, second))
    got = breaks.spectral_breaks_nm()
    assert isinstance(got, np.ndarray) and got.dtype == np.float64
    np.testing.assert_array_equal(got, [500.0, 550.0, 600.0])
    empty = ox.Telescope(_pupil()).spectral_breaks_nm()
    assert isinstance(empty, np.ndarray) and empty.dtype == np.float64
    assert empty.shape == (0,)


def _filter_observatory(*passbands):
    """Observatory whose "f" configuration holds one declared filter per entry."""
    elements = tuple(
        ox.TransmissiveElement(
            Transmission.from_band(Band(band.low_nm - 10.0, band.high_nm + 10.0)),
            passband=band,
            name=f"filter{i}",
        )
        for i, band in enumerate(passbands)
    )
    return ox.Observatory(ox.Telescope(_pupil()), (_config("f", elements),))


def test_a_declared_passband_refuses_a_band_that_misses_it():
    """Fails if a band with no overlap passes, a touching edge counts as overlap,
    a sub-band is refused, or an undeclared element is checked.

    Exact comparisons of host floats. A red filter refuses a blue band and a
    band that only touches its edge; a sub-band and a straddling band pass; an
    element with no declared passband never refuses; a passband outside the
    table support is refused at construction.
    """
    red = Band(600.0, 700.0)
    view = _filter_observatory(red).select("f")
    assert view.passbands == (red,)
    sampling = ox.SpectralSampling(Quadrature.build((Band(450.0, 500.0),), order=3))
    blue = ox.Exposure(
        0.0,
        ox.Pointing(0.0),
        epoch=_EPOCH,
        instrument="f",
        bands=(Band(450.0, 500.0),),
    )
    with pytest.raises(ValueError, match="does not overlap the declared passband"):
        sampling.check_event(blue, selected=view)
    assert sampling.check_event(blue) == ("instrument", "layout")
    with pytest.raises(ValueError, match="does not overlap"):
        view.check_passbands((Band(550.0, 600.0),))
    view.check_passbands((Band(620.0, 660.0),))
    view.check_passbands((Band(650.0, 750.0),))
    plain = _two_filters().select("red")
    assert plain.passbands == ()
    plain.check_passbands((Band(450.0, 500.0),))
    with pytest.raises(ValueError, match="outside the table support"):
        ox.TransmissiveElement(
            Transmission.from_band(Band(600.0, 700.0)), passband=Band(500.0, 650.0)
        )
    with pytest.raises(TypeError, match="Band"):
        ox.TransmissiveElement(
            Transmission.from_band(Band(600.0, 700.0)), passband=(600.0, 700.0)
        )


def test_an_exposure_built_from_the_declared_passband_carries_it():
    """Fails if the event band is not the shared passband, or if it is built
    without a declaration.

    Exact. One filter gives its own band; two overlapping filters give the
    intersection; disjoint filters and an undeclared configuration are refused.
    The built event passes the check against its own view.
    """
    pointing = ox.Pointing(0.0)
    obs = _filter_observatory(Band(600.0, 700.0))
    event = obs.exposure("f", 1.0, pointing, epoch=_EPOCH)
    assert event.bands == (Band(600.0, 700.0),)
    assert event.instrument == "f" and event.epoch == _EPOCH
    sampling = ox.SpectralSampling(Quadrature.build(event.bands, order=3))
    sampling.check_event(event, selected=obs.select("f"))
    both = _filter_observatory(Band(600.0, 700.0), Band(650.0, 800.0))
    assert both.exposure("f", 1.0, pointing, epoch=_EPOCH).bands == (
        Band(650.0, 700.0),
    )
    apart = _filter_observatory(Band(600.0, 640.0), Band(650.0, 800.0))
    with pytest.raises(ValueError, match="do not overlap"):
        apart.exposure("f", 1.0, pointing, epoch=_EPOCH)
    with pytest.raises(ValueError, match="declares a passband"):
        _two_filters().exposure("red", 1.0, pointing, epoch=_EPOCH)
    with pytest.raises(ValueError, match="no instrument named"):
        obs.exposure("g", 1.0, pointing, epoch=_EPOCH)


def _lenslet_disperser():
    return ox.LensletDisperser(
        pitch_m=174e-6,
        pixsize_m=13e-6,
        angle_rad=0.4636,
        lam_ref_nm=660.0,
        pix_per_reselt=2.0,
        dispersion_coeffs=jnp.array([100.0, 0.0]),
        psflet_params=jnp.array([0.7]),
        psflet_ref_nm=660.0,
        grid_kind="square",
        n_lenslets=8,
        psflet_kind="gaussian",
        detector_shape=(256, 256),
    )


# What the consumers listed by hand before the view named the set.
def _listed_by_hand(view):
    return {
        view.owner_path("detector"),
        view.owner_path("pupil"),
        "telescope.attenuating_elements",
        f"{view.owner_path()}.attenuating_elements",
        view.owner_path("speckle"),
        view.owner_path("warm_emission"),
        view.owner_path("flux_scale"),
    }


def test_image_reads_equal_the_hand_listed_paths_of_an_imaging_view():
    """Fails if a part of the telescope or the configuration drops out of the reads.

    Exact set equality with the paths the consumers listed by hand: the detector,
    pupil, both element trains, speckle, warm emission and flux scale. The
    coronagraph and an absent disperser are not listed, and every path resolves.
    """
    observatory = _two_filters()
    for name in observatory.names:
        view = observatory.select(name)
        reads = view.image_reads()
        assert len(reads) == len(set(reads))
        assert set(reads) == _listed_by_hand(view)
        for path in reads:
            model_paths.resolve(
                observatory, model_paths.canonical_path(observatory, path)
            )


def test_image_reads_are_owner_qualified_from_the_observatory():
    """Fails if a read is a bare name and not a path from the observatory."""
    view = _two_filters().select("blue")
    for path in view.image_reads():
        assert path.startswith(("telescope.", "instruments[blue]."))


def test_image_reads_list_a_disperser_only_when_the_configuration_has_one():
    """Fails if a present disperser is not read, or an absent one is."""
    plain = _two_filters().select("red")
    assert not any("disperser" in path for path in plain.image_reads())
    observatory = ox.Observatory(
        ox.Telescope(_pupil()), (_config("ifs", disperser=_lenslet_disperser()),)
    )
    view = observatory.select("ifs")
    assert view.owner_path("disperser") in view.image_reads()
    plain.require_imager()
    with pytest.raises(NotImplementedError, match="disperser"):
        eqx.filter_jit(lambda selected: selected.require_imager())(view)


def test_owner_path_names_the_configuration_element_train():
    """Fails if the train of the configuration has no owner path or a wrong one."""
    observatory = _two_filters()
    view = observatory.select("red")
    path = view.owner_path("attenuating_elements")
    assert path == "instruments[red].attenuating_elements"
    train = model_paths.resolve(
        observatory, model_paths.canonical_path(observatory, path)
    )
    assert train is observatory.instruments[0].attenuating_elements


def test_a_leaf_added_to_a_detector_subclass_lies_under_a_read():
    """Fails if a new detector leaf is not covered by the reads."""

    class ExtraDetector(ox.IdealDetector):
        extra: jax.Array | None = eqx.field(default=None, kw_only=True)

        def __init__(self, *, extra=None, **kwargs):
            super().__init__(**kwargs)
            self.extra = extra

    detector = ExtraDetector(
        extra=as_float_leaf(0.5), pixel_scale_arcsec=0.01, shape=(64, 96)
    )
    observatory = ox.Observatory(
        ox.Telescope(_pupil()), (_config("a", detector=detector),)
    )
    view = observatory.select("a")
    leaf = model_paths.join(view.owner_path("detector"), "extra")
    assert model_paths.resolve(observatory, leaf) is detector.extra
    assert any(model_paths.paths_overlap(read, leaf) for read in view.image_reads())


def test_a_field_added_to_an_instrument_subclass_is_read():
    """Fails if a new configuration field needs an edit in a list to be read."""

    class Flatted(ox.Instrument):
        flat: jax.Array | None = eqx.field(default=None, kw_only=True)

    config = Flatted("a", detector=_detector(), flat=jnp.ones((2, 2)))
    view = ox.Observatory(ox.Telescope(_pupil()), (config,)).select("a")
    assert "instruments[a].flat" in view.image_reads()
    assert "instruments[a].name" not in view.image_reads()


class _Surface(ox.AbstractSurface):
    """A minimal surface: one array leaf."""

    values: jax.Array


class _SurfaceUser(GaussianTableCoronagraph):
    """A table coronagraph that declares it takes the telescope surface."""

    consumes_telescope_surface = True


def _surface_user():
    return _SurfaceUser()


def test_telescope_surface_defaults_to_none_is_keyword_only_and_is_read():
    """Fails if the surface leaks into the positional signature or drops from the reads.

    Exact: a default of None, a TypeError for a positional second argument or a
    surface that is not an ``AbstractSurface``, and the path ``telescope.surface``
    in the image reads when set and absent when None.
    """
    assert ox.Telescope(_pupil()).surface is None
    with pytest.raises(TypeError):
        ox.Telescope(_pupil(), (), _Surface(jnp.ones(2)))
    with pytest.raises(TypeError, match="AbstractSurface"):
        ox.Telescope(_pupil(), surface=jnp.ones(3))
    surface = _Surface(jnp.ones(3))
    telescope = ox.Telescope(_pupil(), surface=surface)
    assert telescope.surface is surface
    config = ox.Instrument(
        "red", coronagraph=_surface_user(), detector=_detector(), flux_scale=1.0
    )
    view = ox.Observatory(telescope, (config,)).select("red")
    assert "telescope.surface" in view.image_reads()
    plain = ox.Observatory(ox.Telescope(_pupil()), (_config("red"),)).select("red")
    assert not any("surface" in path for path in plain.image_reads())


def test_a_surface_nothing_consumes_is_refused_at_select():
    """Fails if a surface is silently ignored by a coronagraph that cannot use it.

    Exact: select raises ValueError naming the instrument and the coronagraph
    class for a table coronagraph (flag False), and passes for one that sets
    ``consumes_telescope_surface``; an unset surface refuses nothing.
    """
    telescope = ox.Telescope(_pupil(), surface=_Surface(jnp.ones(3)))
    plain = ox.Instrument(
        "red", coronagraph=_with_pupil_id(None), detector=_detector(), flux_scale=1.0
    )
    with pytest.raises(ValueError, match=r"'red'.*does not consume"):
        ox.Observatory(telescope, (plain,)).select("red")
    user = ox.Instrument(
        "red", coronagraph=_surface_user(), detector=_detector(), flux_scale=1.0
    )
    assert ox.Observatory(telescope, (user,)).select("red").coronagraph is not None
    ox.Observatory(ox.Telescope(_pupil()), (plain,)).select("red")
