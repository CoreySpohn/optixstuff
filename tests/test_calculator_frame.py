"""Calculator regressions for detector-frame photon rates and field status."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import make_telescope
from hwoutils.testing import ulps
from test_calculator import _detector, _rates
from test_discrepancy import AXIS, BANDS, _domain, _record, _selected, _zero_point

import optixstuff as ox


@pytest.mark.parametrize("selected", [False, True], ids=["bare", "selected"])
def test_default_snr_bytes(precision, selected):
    """Pin the aperture S/N for three subtraction settings before frame routing.

    Args:
        precision: Active floating-point dtype.
        selected: Whether to use a selected instrument with no pixel records.
    """
    expected = {
        "float64": [3.601642203604335, 3.5441586996942407, 2.880068670588018],
        "float32": [3.60164213180542, 3.544158697128296, 2.880068778991699],
    }
    rates, detector = _rates(), _detector()
    hardware = detector
    if selected:
        hardware = ox.Observatory(
            make_telescope(), (ox.Instrument("imager", detector=detector),)
        ).select("imager")

    def run(hardware):
        return np.stack(
            [
                ox.snr(
                    rates,
                    hardware,
                    3600.0,
                    frame_time_s=100.0,
                    post_processing=ox.PostProcessing(
                        f, g, background_variance_factor=1.0
                    ),
                )
                for f, g in ((0.0, 0.0), (0.1, 0.0), (0.1, 0.2))
            ]
        )

    results = run(hardware)
    # The pins come from another platform, whose libm rounds the last place
    # differently; the selected route must still equal the bare route bitwise.
    np.testing.assert_allclose(
        results,
        np.array(expected[precision.name], dtype=precision)[:, None],
        rtol=ulps(4, 1.0),
        atol=0,
    )
    assert results.tobytes() == run(detector).tobytes()


@vv.case("detector-readout", "code-verification")
def test_response_changes_photon_snr_and_exposure_time(precision):
    """Compare each pixel with Poisson counts under a known gain and pedestal.

    Four rounding operations cover integration, square root and division.
    Reusing calibrated electron rates must give the same S/N byte for byte,
    and raw electrons, which skip the installed records, are refused.

    Args:
        precision: Active floating-point dtype.
    """
    selected = _selected(
        _record(precision), _record(precision, kind="offset"), head=ox.Detector
    )
    quadrature = ox.Quadrature.build((ox.Band(500, 501),), order=1)
    photons = ox.Rates(
        quadrature, "photon", planet=jnp.full((1, 1, 1, 3), 2.0, dtype=precision)
    )
    kwargs = dict(
        frame_time_s=1.0,
        post_processing=ox.PostProcessing(background_variance_factor=1.0),
    )
    expected_rates = np.array([[[2.0, 3.0, 1.5]]], dtype=precision)
    snr = ox.snr(photons, selected, 1.0, **kwargs)
    np.testing.assert_allclose(snr, np.sqrt(expected_rates), rtol=ulps(4, 1.0), atol=0)
    solved = ox.exposure_time(photons, selected, 2.0, **kwargs)
    assert solved.valid.all()
    np.testing.assert_allclose(
        solved.time_s, 4 / expected_rates, rtol=ulps(4, 1.0), atol=0
    )

    raw = selected.detector.electrons(photons)
    for solve in (ox.snr, ox.exposure_time):
        with pytest.raises(ValueError, match="detector_frame"):
            solve(raw, selected, 1.0, **kwargs)
    electrons = selected.detector_frame(raw)
    assert electrons.frame == "detector"
    assert ox.snr(electrons, selected, 1.0, **kwargs).tobytes() == snr.tobytes()


@vv.case("detector-readout", "code-verification")
def test_calibrated_electrons_merge_field_status(precision):
    """Require exact bitwise union of field and calibration-domain status.

    Args:
        precision: Active floating-point dtype.
    """
    selected = _selected(
        _record(precision, domain=_domain()), zero_point=_zero_point(precision)
    )
    kwargs = dict(band=BANDS[0], thermal_electrons=4.0)
    inside = {AXIS: 0.0}
    assert (
        selected.calibrated_electrons({}, {}, conditions=inside, **kwargs).status == 0
    )
    for conditions, expected in (
        (inside, ox.OUT_OF_LINEAR_RANGE),
        ({AXIS: 2.0}, ox.OUT_OF_LINEAR_RANGE | ox.OUT_OF_CALIBRATION_DOMAIN),
    ):
        rates = selected.calibrated_electrons(
            {}, {}, conditions=conditions, status=ox.OUT_OF_LINEAR_RANGE, **kwargs
        )
        assert rates.status == expected


@vv.case("detector-readout", "code-verification")
def test_calculator_reads_pixel_record_conditions(precision):
    """An out-of-domain trial has undefined S/N and no reachable time.

    Args:
        precision: Active floating-point dtype.
    """
    selected = _selected(_record(precision, domain=_domain()))
    quadrature = ox.Quadrature.build((ox.Band(500, 501),), order=1)
    photons = ox.Rates(
        quadrature, "photon", planet=jnp.ones((1, 1, 1, 3), dtype=precision)
    )
    for coordinate, valid in ((0.0, True), (2.0, False)):
        kwargs = dict(
            frame_time_s=1.0,
            post_processing=ox.PostProcessing(background_variance_factor=1.0),
            conditions={AXIS: coordinate},
        )
        snr = ox.snr(photons, selected, 1.0, **kwargs)
        solved = ox.exposure_time(photons, selected, 1.0, **kwargs)
        assert (np.isnan(snr) == (not valid)).all()
        assert (np.isnan(solved.time_s) == (not valid)).all()
        assert (solved.valid == valid).all()
    # An undefined coordinate is a broken trial, refused under either policy.
    for coordinate in (jnp.nan, jnp.inf):
        kwargs["conditions"] = {AXIS: coordinate}
        solved = ox.exposure_time(photons, selected, 1.0, unverified="allow", **kwargs)
        assert solved.status & ox.NONFINITE
        assert not solved.valid.any() and np.isnan(solved.time_s).all()


def test_variance_status_reaches_electron_snr(precision):
    """A nonzero status word on the variance rates invalidates the S/N.

    Args:
        precision: Active floating-point dtype.
    """
    selected = _selected()
    band = (ox.Band(500, 501),)

    def moment(scale):
        return dict(planet=jnp.full((1,), scale, dtype=precision), n_pix=1)

    electrons = ox.Rates(
        band,
        "electron",
        **moment(2.0),
        variance=ox.Rates(band, "electron", **moment(2.0)),
    )
    kwargs = dict(
        frame_time_s=1.0,
        post_processing=ox.PostProcessing(background_variance_factor=1.0),
    )
    assert np.isfinite(ox.snr(electrons, selected, 1.0, **kwargs)).all()
    flagged = eqx.tree_at(
        lambda r: r.variance.status, electrons, jnp.int32(ox.OUT_OF_LINEAR_RANGE)
    )
    assert np.isnan(ox.snr(flagged, selected, 1.0, **kwargs)).all()
    assert not ox.exposure_time(flagged, selected, 1.0, **kwargs).valid.any()


@vv.case("detector-readout", "code-verification")
def test_calculator_carries_pixel_response_coupling(precision):
    """Inter-pixel coupling spreads the planet rate before the S/N is formed.

    A planet-only photon image on a Poisson-limited head gives S/N equal to the
    square root of the coupled rate times the live time, per detector pixel.
    Fails if electrons that skipped the coupling reach the S/N.

    Args:
        precision: Active floating-point dtype.
    """
    shape = (3, 4)
    taps = np.array([[0, 1, 2], [3, 18, 1], [4, 2, 1]]) / 32
    response = ox.PixelResponse(ipc_kernel=np.asarray(taps, dtype=precision))
    detector = ox.GaussianDetector(
        pixel_scale_arcsec=0.1, shape=shape, pixel_response=response
    )
    selected = ox.Observatory(
        make_telescope(), (ox.Instrument("imager", detector=detector),)
    ).select("imager")
    quadrature = ox.Quadrature.build((ox.Band(500, 501),), order=1)
    planet = np.arange(1, 1 + np.prod(shape), dtype=precision).reshape(shape)
    photons = ox.Rates(quadrature, "photon", planet=jnp.asarray(planet)[None, None])
    kwargs = dict(
        frame_time_s=1.0,
        post_processing=ox.PostProcessing(background_variance_factor=1.0),
    )
    coupled = np.zeros(shape, dtype=precision)
    for i in range(3):
        for j in range(3):
            window = np.zeros(shape, dtype=precision)
            dy, dx = i - 1, j - 1
            window[
                max(0, -dy) : shape[0] - max(0, dy), max(0, -dx) : shape[1] - max(0, dx)
            ] = planet[
                max(0, dy) : shape[0] - max(0, -dy), max(0, dx) : shape[1] - max(0, -dx)
            ]
            coupled += taps[i, j] * window
    snr = ox.snr(photons, selected, 1.0, **kwargs)
    np.testing.assert_allclose(snr, np.sqrt(coupled)[None], rtol=ulps(8, 1.0), atol=0)
    # A bare detector cannot couple its pixels, and raw electrons skipped it.
    raw = detector.electrons(photons)
    for rates, hardware in ((photons, detector), (raw, detector), (raw, selected)):
        with pytest.raises(ValueError, match="detector_frame"):
            ox.snr(rates, hardware, 1.0, **kwargs)
    electrons = selected.detector_frame(raw)
    assert ox.snr(electrons, selected, 1.0, **kwargs).tobytes() == snr.tobytes()


UNVERIFIED_WORDS = (
    ox.NO_LINEAR_BOUND,
    ox.OUT_OF_LINEAR_RANGE | ox.OUT_OF_CALIBRATION_DOMAIN,
)
FATAL_WORDS = (ox.NONFINITE, ox.NO_LINEAR_BOUND | ox.HEAD_ACCURACY, 1 << 6)
POLICY_KWARGS = dict(
    frame_time_s=10.0,
    post_processing=ox.PostProcessing(background_variance_factor=1.0),
)


def _shared_gradient(hardware, policy):
    """Slope of a clean lane's S/N in a time shared with a NaN, NONFINITE lane."""
    poisoned = jnp.asarray([0.0, jnp.nan])
    words = jnp.asarray([0, ox.NONFINITE], dtype=jnp.int32)

    def first(time_s):
        def lane(offset, word):
            rates = eqx.tree_at(
                lambda r: (r.status, r.planet),
                _rates(),
                (word, _rates().planet + offset),
            )
            return ox.snr(rates, hardware, time_s, unverified=policy, **POLICY_KWARGS)[
                0
            ]

        return jax.vmap(lane)(poisoned, words)[0]

    return jax.jit(jax.grad(first))(100.0)


def _flagged(word):
    """The calculator's photon fixture with ``word`` as its trial status."""
    return eqx.tree_at(lambda r: r.status, _rates(), jnp.int32(word))


@vv.case("detector-readout", "code-verification")
def test_calculator_reads_status_without_selected_instrument():
    """Fails if a bare detector lets a flagged record give a finite result.

    The calculator once read the word only through a selected instrument, so
    flagged rates given with the detector alone, as an exposure-time
    calculator passes them, produced a finite S/N and a reachable time.
    Exact.
    """
    detector = _detector()
    for word in (ox.HEAD_ACCURACY, ox.NO_LINEAR_BOUND):
        rates = _flagged(word)
        assert np.isnan(ox.snr(rates, detector, 100.0, **POLICY_KWARGS)).all()
        solved = ox.exposure_time(rates, detector, 5.0, **POLICY_KWARGS)
        assert not solved.valid.any()
        assert np.isnan(solved.time_s).all()


@vv.case("detector-readout", "code-verification")
def test_snr_unverified_policy():
    """Fails if allow admits a fatal bit or changes the number it admits.

    Under reject every nonzero word gives NaN. Under allow an unverified word
    gives the S/N of the clean record, bit for bit, and a fatal word, alone
    or beside unverified bits, still gives NaN. A misspelled policy raises.
    Exact.
    """
    detector = _detector()
    clean = ox.snr(_rates(), detector, 100.0, **POLICY_KWARGS)
    assert np.isfinite(clean).all()
    for word in UNVERIFIED_WORDS + FATAL_WORDS:
        rates = _flagged(word)
        assert np.isnan(ox.snr(rates, detector, 100.0, **POLICY_KWARGS)).all()
        allowed = ox.snr(rates, detector, 100.0, unverified="allow", **POLICY_KWARGS)
        if word in UNVERIFIED_WORDS:
            assert allowed.tobytes() == clean.tobytes()
        else:
            assert np.isnan(allowed).all()
    with pytest.raises(ValueError, match="unverified"):
        ox.snr(_rates(), detector, 100.0, unverified="warn", **POLICY_KWARGS)


@vv.case("detector-readout", "code-verification")
def test_exposure_time_unverified_policy():
    """Fails if a policy drops the word or admits a fatal bit.

    Reject gives NaN and ``valid`` False for any nonzero word; allow gives the
    clean time and validity, bit for bit, for an unverified word and NaN for a
    fatal one. ``ExposureTime.status`` carries the word under both policies.
    Exact.
    """
    detector = _detector()
    clean = ox.exposure_time(_rates(), detector, 5.0, **POLICY_KWARGS)
    assert clean.valid.all() and clean.status == 0
    for word in UNVERIFIED_WORDS + FATAL_WORDS:
        rates = _flagged(word)
        rejected = ox.exposure_time(rates, detector, 5.0, **POLICY_KWARGS)
        allowed = ox.exposure_time(
            rates, detector, 5.0, unverified="allow", **POLICY_KWARGS
        )
        assert rejected.status == allowed.status == word
        assert not rejected.valid.any() and np.isnan(rejected.time_s).all()
        if word in UNVERIFIED_WORDS:
            assert allowed.time_s.tobytes() == clean.time_s.tobytes()
            assert allowed.valid.all()
        else:
            assert not allowed.valid.any() and np.isnan(allowed.time_s).all()


@vv.case("detector-readout", "code-verification")
@pytest.mark.parametrize("selected", [False, True], ids=["bare", "selected"])
def test_calculator_policy_lanes(selected):
    """Fails if a policy leaks across vmap lanes or depends on the hardware type.

    Under ``jit(vmap)`` over one clean, one unverified and one fatal word,
    each lane takes its own outcome, with a bare detector and with a selected
    instrument that has no pixel records. Exact.
    """
    detector = _detector()
    hardware = detector
    if selected:
        hardware = ox.Observatory(
            make_telescope(), (ox.Instrument("imager", detector=detector),)
        ).select("imager")
    words = jnp.asarray([0, ox.NO_LINEAR_BOUND, ox.NONFINITE], dtype=jnp.int32)
    clean = ox.exposure_time(_rates(), hardware, 5.0, **POLICY_KWARGS)
    for policy, admitted in (("reject", [True, False, False]), ("allow", [1, 1, 0])):

        def solve(word, policy=policy):
            rates = eqx.tree_at(lambda r: r.status, _rates(), word)
            return ox.exposure_time(
                rates, hardware, 5.0, unverified=policy, **POLICY_KWARGS
            )

        lanes = eqx.filter_jit(jax.vmap(solve))(words)
        # A NaN rate on a refused lane must not reach an admitted lane's slope.
        assert np.isfinite(_shared_gradient(hardware, policy))
        np.testing.assert_array_equal(lanes.status, words)
        np.testing.assert_array_equal(lanes.valid[:, 0], np.asarray(admitted, bool))
        for lane, ok in enumerate(admitted):
            if ok:
                np.testing.assert_allclose(
                    lanes.time_s[lane], clean.time_s, rtol=float(ulps(4, 1.0))
                )
            else:
                assert np.isnan(lanes.time_s[lane]).all()
