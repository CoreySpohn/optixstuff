"""Aperture S/N and exposure-time algebra through detector statistics."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import ulps

import optixstuff as ox
from optixstuff import Detector, FramePlan, Rates
from optixstuff.detector import _floored
from optixstuff.spectral import Band, Quadrature


def _detector():
    """Chromatic yield with every detector noise term switched on."""
    return Detector(
        shape=(8, 8),
        pixel_scale_arcsec=0.01,
        qe_curve=(jnp.array([500.0, 600.0]), jnp.array([0.9, 0.7])),
        survival_fraction=0.9,
        dark_current_e_per_pixel_s=3e-4,
        clock_induced_charge_e_per_pixel_frame=0.005,
        read_noise_e_rms=0.2,
    )


_BAND = (Band(500.0, 600.0),)
# No residual and each background counted once: the detector variance as it is.
reference = ox.PostProcessing(background_variance_factor=1.0)


def _rates(bands=_BAND):
    """Hand-set aperture photon rates with distinct mean and variance moments."""
    q = Quadrature.build(bands, order=4)
    shape = q.nodes_nm.shape
    slope = 1 + 0.002 * (q.nodes_nm - 550.0)

    def moment(scale, n_pix):
        return dict(
            planet=scale * 2e-4 * slope,
            star_leakage=scale * jnp.full(shape, 1e-4),
            local_zodi=scale * jnp.full(shape, 3e-4),
            exozodi=scale * 2e-4 / slope,
            n_pix=jnp.full(len(bands), n_pix),
        )

    return Rates(
        q,
        "photon",
        **moment(1.0, 17.1),
        variance=Rates(q, "photon", **moment(0.8, 14.6)),
    )


def test_snr_is_detector_statistics_plus_residual_squares():
    """Fails if S/N departs from detector variance or residuals lose time squared.

    Basis: exact algebra against ``detector.mean_and_variance`` at a whole
    number of frames.

    Floating-point basis. Allow 24 operations per relative comparison for
    detector moments, summed noise terms, the square root, and converting S/N
    back to variance.
    """
    rates, detector = _rates(), _detector()
    e = detector.electrons(rates)
    plan = FramePlan(100.0, 36)
    _, base = detector.mean_and_variance(e, plan)
    for f, g in ((0.0, 0.0), (0.1, 0.0), (0.1, 0.2)):
        actual = ox.snr(
            rates,
            detector,
            3600.0,
            frame_time_s=100.0,
            post_processing=ox.PostProcessing(f, g, background_variance_factor=1.0),
        )
        expected = base + (f * e.star_leakage * 3600) ** 2 + (g * e.exozodi * 3600) ** 2
        np.testing.assert_allclose(
            (e.planet * 3600 / actual) ** 2, expected, rtol=float(ulps(24, 1.0)), atol=0
        )
    kwargs = dict(frame_time_s=100.0, post_processing=reference)
    np.testing.assert_allclose(
        ox.snr(rates, detector, 3600.0, **kwargs),
        e.planet * 3600 / jnp.sqrt(base),
        rtol=float(ulps(24, 1.0)),
        atol=0,
    )
    # Electron rates are read as they are; zero time gives zero, not NaN.
    np.testing.assert_allclose(
        ox.snr(e, detector, 3600.0, **kwargs),
        ox.snr(rates, detector, 3600.0, **kwargs),
        rtol=float(ulps(24, 1.0)),
        atol=0,
    )
    np.testing.assert_array_equal(ox.snr(rates, detector, 0.0, **kwargs), [0.0])
    for bad in (-0.01, 1.01, np.nan):
        with pytest.raises(ValueError, match=r"\[0.0, 1.0\]"):
            ox.PostProcessing(bad, 0, background_variance_factor=1.0)
        with pytest.raises(ValueError, match=r"\[0.0, 1.0\]"):
            ox.PostProcessing(0, bad, background_variance_factor=1.0)


@pytest.mark.float64_only(reason="finite-difference gradient reference")
def test_exposure_time_inverts_snr_and_flags_unreachable_targets():
    """Fails if the solved time misses the target or an unreachable one looks valid.

    Basis: exact inverse algebra, 1e-12 relative float64 rounding allowance;
    the derivative is compared with a central difference of step 1e-4, whose
    O(h^2) truncation allows 1e-7 relative.
    """
    rates, detector = _rates(), _detector()
    pp = ox.PostProcessing(0.1, 0.2, background_variance_factor=1.0)
    kwargs = dict(frame_time_s=100.0, post_processing=pp)
    times = jnp.array([100.0, 723.4, 3600.0, 1e5])
    targets = jax.vmap(lambda t: ox.snr(rates, detector, t, **kwargs)[0])(times)

    def solve(target):
        return ox.exposure_time(rates, detector, target, **kwargs)

    solved = jax.jit(jax.vmap(solve))(targets)
    np.testing.assert_allclose(solved.time_s[:, 0], times, rtol=1e-12)
    assert solved.valid.all()

    e = detector.electrons(rates)
    ceiling = e.planet / (0.1 * e.star_leakage)
    assert ox.snr(rates, detector, 1e30, **kwargs)[0] < ceiling[0]
    for target in (ceiling * 1.001, ceiling, jnp.sqrt(ceiling**2 * 1.0)):
        beyond = solve(target)
        assert not beyond.valid.any()
        assert np.isnan(beyond.time_s).all()
    nothing = solve(0.0)
    assert nothing.valid.all()
    np.testing.assert_array_equal(nothing.time_s, [0.0])

    step = 1e-4
    reachable = targets[1]
    slope = jax.grad(lambda t: solve(t).time_s[0])(reachable)
    difference = (
        solve(reachable + step).time_s[0] - solve(reachable - step).time_s[0]
    ) / (2 * step)
    np.testing.assert_allclose(slope, difference, rtol=1e-7)
    # The derivative of an unreachable target is finite (zero), though its time is NaN.
    assert jax.grad(lambda t: solve(t).time_s[0])(ceiling[0] * 2) == 0.0


def test_unknown_rates_stay_unknown():
    """Fails if a NaN rate reaches S/N or a time as a valid-looking number.

    Basis: exact; NaN must propagate to S/N and clear ``valid``.
    """
    rates, detector = _rates(), _detector()
    nan = jnp.full(rates.quadrature.nodes_nm.shape, jnp.nan)
    # The signal comes from the mean record and the noise from its variance.
    for where in (lambda r: r.planet, lambda r: r.variance.local_zodi):
        unknown = eqx.tree_at(where, rates, nan)
        assert jnp.isnan(
            ox.snr(
                unknown, detector, 3600.0, frame_time_s=100.0, post_processing=reference
            )
        ).all()
        solved = ox.exposure_time(
            unknown, detector, 5.0, frame_time_s=100.0, post_processing=reference
        )
        assert not solved.valid.any()
        assert np.isnan(solved.time_s).all()


def test_an_undefined_frame_time_reads_unreachable():
    """Fails if an undefined cadence raises in the internal plan or reads as a number.

    Basis: exact; a NaN, infinite or non-positive frame time (the photon-counting
    cadence of an unsupported or dark aperture) gives NaN S/N and an invalid time,
    eagerly and under jit, instead of a refused FramePlan.
    """
    rates, detector = _rates(), _detector()
    for frame_time_s in (jnp.nan, jnp.inf, 0.0, -1.0):
        kwargs = dict(frame_time_s=frame_time_s, post_processing=reference)
        assert jnp.isnan(ox.snr(rates, detector, 3600.0, **kwargs)).all()
        for solve in (ox.exposure_time, eqx.filter_jit(ox.exposure_time)):
            solved = solve(rates, detector, 5.0, **kwargs)
            assert not solved.valid.any()
            assert np.isnan(solved.time_s).all()


def test_per_band_targets_and_frame_times():
    """Fails if (W,) targets, times or frame times mix bands.

    Each band of a two-band call equals its own one-band call.

    Exact-algebra basis. The per-band and combined paths allow 32 rounding
    operations through the variance or inverse quadratic, including both
    paths' products and sums.
    """
    bands = (Band(500.0, 550.0), Band(550.0, 600.0))
    rates, detector = _rates(bands), _detector()
    pp = ox.PostProcessing(0.05, 0.1, background_variance_factor=1.0)
    target, frame, time = jnp.array([4.0, 6.0]), jnp.array([50.0, 200.0]), 5000.0
    both = ox.exposure_time(
        rates, detector, target, frame_time_s=frame, post_processing=pp
    )
    snrs = ox.snr(rates, detector, time, frame_time_s=frame, post_processing=pp)
    assert both.time_s.shape == snrs.shape == (2,)
    for i, band in enumerate(bands):
        one = _rates((band,))
        single = ox.exposure_time(
            one, detector, target[i], frame_time_s=frame[i], post_processing=pp
        )
        np.testing.assert_allclose(
            both.time_s[i], single.time_s[0], rtol=float(ulps(32, 1.0)), atol=0
        )
        np.testing.assert_allclose(
            snrs[i],
            ox.snr(one, detector, time, frame_time_s=frame[i], post_processing=pp)[0],
            rtol=float(ulps(32, 1.0)),
            atol=0,
        )
    with pytest.raises(ValueError, match="scalar or shape"):
        ox.snr(
            rates,
            detector,
            jnp.ones((2, 2)),
            frame_time_s=100.0,
            post_processing=reference,
        )


def test_background_variance_factor_one_is_the_unscaled_result():
    """Fails if a factor of one changes any number.

    Basis: exact equality (0 ULP) with the hand-built variance, source shot
    noise plus detector terms plus the squared floor, at factor one.
    """
    rates, detector = _rates(), _detector()
    e = detector.electrons(rates)
    _, one_frame = detector.mean_and_variance(e, FramePlan(100.0, 1))
    pp = ox.PostProcessing(0.1, 0.2, background_variance_factor=1.0)
    floor = (0.1 * e.star_leakage) ** 2 + (0.2 * e.exozodi) ** 2
    variance = (one_frame / 100.0) * 3600.0 + floor * 3600.0**2
    np.testing.assert_array_equal(
        ox.snr(rates, detector, 3600.0, frame_time_s=100.0, post_processing=pp),
        e.planet * 3600.0 / jnp.sqrt(variance),
    )
    with pytest.raises(TypeError, match="background_variance_factor"):
        ox.PostProcessing(0.1, 0.2)
    with pytest.raises(TypeError):
        ox.PostProcessing(0.1, 0.2, 1.0)


def test_background_variance_factor_scales_everything_but_the_planet():
    """Fails if the factor touches the planet shot noise or misses a background.

    The reference is the AYO equation ``t = snr**2 (p + m b') / (p**2 - snr**2 f2)``.
    Here ``b'`` is the detector variance rate minus the planet's shot variance rate.

    Floating-point basis. Allow 32 operations for per-component noise, the
    background factor, and the positive inverse quadratic root.
    """
    rates, detector = _rates(), _detector()
    e = detector.electrons(rates)
    _, one_frame = detector.mean_and_variance(e, FramePlan(100.0, 1))
    background = one_frame / 100.0 - e.variance.planet * detector.excess_noise_factor_sq
    f, g, target = 0.05, 0.1, 6.0
    floor = (f * e.star_leakage) ** 2 + (g * e.exozodi) ** 2
    for factor in (1.5, 2.0, 4.0):
        solved = ox.exposure_time(
            rates,
            detector,
            target,
            frame_time_s=100.0,
            post_processing=ox.PostProcessing(f, g, background_variance_factor=factor),
        )
        expected = (
            target**2
            * (
                e.variance.planet * detector.excess_noise_factor_sq
                + factor * background
            )
            / (e.planet**2 - target**2 * floor)
        )
        np.testing.assert_allclose(
            solved.time_s, expected, rtol=float(ulps(32, 1.0)), atol=0
        )
    for bad in (0.99, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="background_variance_factor"):
            ox.PostProcessing(0, 0, background_variance_factor=bad)


def test_ayo_science_time_from_dumped_rates():
    """Fails if a factor of two stops reproducing the community time.

    Basis: electron rates, detector and frame time of a published toy case
    (500 nm, S/N 7, one second photon-counting frames). The AYO equation on
    the same rates gives 424413.4 s; the dump prints seven significant
    figures, so the calculator is held to 1e-6 relative of the stored
    424413.5 s. Without the factor the time is 215336.1 s.
    """
    planet, nf = 7.829059e-03, 5.396355e-11
    leak, zodi, exozodi, dark_cic = 1.798785e-09, 1.935725e-02, 1.091779e-01, 1.33e-01
    snr_target = 7.0
    ayo = (
        snr_target**2
        * (planet + 2 * (leak + zodi + exozodi + dark_cic))
        / (planet**2 - (snr_target * nf) ** 2)
    )
    np.testing.assert_allclose(ayo, 424413.4, rtol=1e-6)
    detector = Detector(
        pixel_scale_arcsec=0.0065,
        shape=(8, 8),
        dark_current_e_per_pixel_s=3e-5,
        clock_induced_charge_e_per_pixel_frame=1.3e-3,
    )
    n_pix = dark_cic / (3e-5 + 1.3e-3 / 1.0)
    rates = Rates(
        (Band(450.0, 550.0),),
        "electron",
        planet=jnp.array([planet]),
        star_leakage=jnp.array([leak]),
        local_zodi=jnp.array([zodi]),
        exozodi=jnp.array([exozodi]),
        n_pix=jnp.array([n_pix]),
    )
    floor = ox.PostProcessing(nf / leak, 0.0, background_variance_factor=2.0)
    time = ox.exposure_time(
        rates, detector, snr_target, frame_time_s=1.0, post_processing=floor
    )
    np.testing.assert_allclose(time.time_s, [424413.5], rtol=1e-6)
    np.testing.assert_allclose(time.time_s, [ayo], rtol=1e-6)
    once = ox.exposure_time(
        rates,
        detector,
        snr_target,
        frame_time_s=1.0,
        post_processing=ox.PostProcessing(
            nf / leak, 0.0, background_variance_factor=1.0
        ),
    )
    np.testing.assert_allclose(once.time_s, [215336.1], rtol=1e-6)


def test_trailing_batch_axes_broadcast_against_the_band_axis():
    """Fails if rate fields with a trailing batch axis break the calculation.

    Each batch member equals its own unbatched call. Pixel counts, frame times
    and targets align with the band axis of the ``(W, K)`` electron rates.

    Exact-algebra basis. Allow 32 operations for the two routes through
    detector moments and the S/N square root or inverse quadratic.
    """
    bands = (Band(500.0, 550.0), Band(550.0, 600.0))
    detector = _detector()
    pp = ox.PostProcessing(0.05, 0.1, background_variance_factor=2.0)
    scales = jnp.array([0.5, 1.0, 3.0])
    base = _rates(bands)

    def scaled(record, scale):
        """Scale the backgrounds; a batch axis is added where scale has one."""
        scale = jnp.asarray(scale)
        names = ("planet", "star_leakage", "local_zodi", "exozodi")
        fields = {}
        for name in names:
            value = getattr(record, name)
            factor = 1.0 if name == "planet" else scale
            fields[name] = (
                value[..., None] * jnp.ones_like(scale) * factor
                if scale.ndim
                else value * factor
            )
        return Rates(record.quadrature, "photon", n_pix=record.n_pix, **fields)

    def with_variance(scale):
        return eqx.tree_at(
            lambda r: r.variance,
            scaled(base, scale),
            scaled(base.variance, scale),
            is_leaf=lambda x: x is None,
        )

    frame, target = jnp.array([50.0, 200.0]), jnp.array([4.0, 6.0])
    batched = with_variance(scales)
    got = ox.exposure_time(
        batched, detector, target, frame_time_s=frame, post_processing=pp
    )
    got_snr = ox.snr(batched, detector, 5000.0, frame_time_s=frame, post_processing=pp)
    assert got.time_s.shape == got_snr.shape == (2, 3)
    for k, scale in enumerate(scales):
        one = with_variance(scale)
        single = ox.exposure_time(
            one, detector, target, frame_time_s=frame, post_processing=pp
        )
        np.testing.assert_allclose(
            got.time_s[:, k], single.time_s, rtol=float(ulps(32, 1.0)), atol=0
        )
        np.testing.assert_allclose(
            got_snr[:, k],
            ox.snr(one, detector, 5000.0, frame_time_s=frame, post_processing=pp),
            rtol=float(ulps(32, 1.0)),
            atol=0,
        )


def test_unsupported_reads_are_nan_and_invalid_and_none_changes_nothing():
    """Fails if a read the data do not cover returns a number, or None alters one.

    Basis: exact. Finite nonzero rates with ``supported`` False give NaN S/N,
    NaN time and ``valid`` False in that band only, also where
    ``static_supported`` is True (a read that lacks only the speckle field);
    the supported band and the ``supported=None`` and all-True records
    reproduce the present values bit for bit, through the photon and electron
    routes alike. Both flags also reach the integrated, electron, floored and
    nested variance records unchanged. Fails for a statistic that reads the
    weaker flag or a route that drops either flag.
    """
    bands = (Band(500.0, 550.0), Band(550.0, 600.0))
    detector, base = _detector(), _rates(bands)
    strict, static = jnp.array([True, False]), jnp.array([True, True])
    flagged = eqx.tree_at(
        lambda r: (
            r.supported,
            r.variance.supported,
            r.static_supported,
            r.variance.static_supported,
        ),
        base,
        (strict, strict, static, static),
        is_leaf=lambda x: x is None,
    )
    assert np.isfinite(np.asarray(base.planet)).all() and (base.planet > 0).all()
    kwargs = dict(frame_time_s=100.0, post_processing=reference)
    for rates in (base, detector.electrons(base)):
        want_snr = ox.snr(rates, detector, 3600.0, **kwargs)
        want_time = ox.exposure_time(rates, detector, 5.0, **kwargs)
        assert np.isfinite(want_snr).all() and want_time.valid.all()
        every = eqx.tree_at(
            lambda r: r.supported,
            rates,
            jnp.ones(2, bool),
            is_leaf=lambda x: x is None,
        )
        for same in (rates, every):
            np.testing.assert_array_equal(
                ox.snr(same, detector, 3600.0, **kwargs), want_snr
            )
            got = ox.exposure_time(same, detector, 5.0, **kwargs)
            np.testing.assert_array_equal(got.time_s, want_time.time_s)
            np.testing.assert_array_equal(got.valid, want_time.valid)
    electrons = detector.electrons(flagged)
    for rates in (flagged, electrons, flagged.integrate(), _floored(electrons)[0]):
        for record in (rates, rates.variance):
            assert record.supported.tolist() == [True, False]
            assert record.static_supported.tolist() == [True, True]
    electrons = detector.electrons(flagged)
    got_snr = ox.snr(electrons, detector, 3600.0, **kwargs)
    got = ox.exposure_time(electrons, detector, 5.0, **kwargs)
    want = ox.snr(detector.electrons(base), detector, 3600.0, **kwargs)
    assert got_snr[0] == want[0] and np.isnan(got_snr[1])
    assert got.valid.tolist() == [True, False]
    assert np.isfinite(got.time_s[0]) and np.isnan(got.time_s[1])
    # A nonpositive target needs no time on a supported read only.
    free = ox.exposure_time(electrons, detector, 0.0, **kwargs)
    assert free.valid.tolist() == [True, False] and free.time_s[0] == 0.0
    # The spectral photon route reaches the same flags.
    photon_snr = ox.snr(flagged, detector, 3600.0, **kwargs)
    assert np.isfinite(photon_snr[0]) and np.isnan(photon_snr[1])
