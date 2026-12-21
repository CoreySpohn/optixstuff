"""Code verification of the detector's pixel log density."""

import equinox as eqx
import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest
from hwoutils.leaves import canonical
from hwoutils.precision import PrecisionError
from hwoutils.testing import ulps
from scipy import stats
from test_detector_head_moments import compound_poisson_fourth_cumulant
from test_detector_head_support import bound, make_detector, rates, stack_observations
from test_error_budget_registry import register

import optixstuff as ox
from optixstuff.detector import _poisson_log_mass
from optixstuff.spectral import Band

BANDS = (Band(450, 500),)
PLAN = ox.FramePlan(3.0, 4.0)
FLOAT64 = pytest.mark.float64_only(reason="detector log density requires float64")


def _rates(values):
    return ox.Rates(BANDS, "electron", planet=jnp.asarray(values))


def _noisy():
    return ox.Detector(
        pixel_scale_arcsec=0.01,
        shape=(2, 3),
        dark_current_e_per_pixel_s=0.2,
        clock_induced_charge_e_per_pixel_frame=0.3,
        read_noise_e_rms=1.5,
        excess_noise_factor_sq=1.4,
    )


@pytest.mark.float64_only(reason="float64 likelihood reference")
@pytest.mark.parametrize("forward_dtype", [np.float32, np.float64])
def test_gaussian_form_matches_photomancy_gaussian_loglike(forward_dtype):
    """Fails if the noisy form drifts from the normalized per-pixel Gaussian.

    Reference: the photomancy ``gaussian_loglike`` expression
    ``sum(-0.5 z^2 - log sigma - 0.5 log 2 pi)``, ``sigma = sqrt(variance)``,
    rebuilt here with scipy, compared in float64 to 1e-12 relative.
    """
    det = ox.Detector(
        **_kw(
            dark_current_e_per_pixel_s=0.25,
            read_noise_e_rms=1.5,
            excess_noise_factor_sq=1.5,
        )
    )
    rates = _rates(np.arange(1.0, 7.0).reshape(1, 2, 3))
    det, rates, plan = canonical((det, rates, PLAN), precision=forward_dtype)
    mean, _ = det.mean_and_variance(rates, plan)
    assert mean.dtype == forward_dtype
    observed = np.asarray(mean, dtype=np.float64) + np.array(
        [[[1.0000001, -2.0, 0.5], [3.0, 0.0, -1.0]]]
    )
    # The score accumulates source rates and moments in float64 even when
    # the forward model's detector and rates have float32 values.
    score_rates = canonical(rates, precision=np.float64)
    score_mean, score_variance = det.mean_and_variance(score_rates, plan)
    expected = stats.norm.logpdf(
        observed, np.asarray(score_mean), np.sqrt(np.asarray(score_variance))
    ).sum()
    observation = bound(det, observed, plan)
    for score in (det.log_prob, eqx.filter_jit(det.log_prob)):
        result = score(observation, rates)
        assert result.dtype == np.float64
        np.testing.assert_allclose(result.sum(), expected, rtol=1e-12)


@pytest.mark.float64_only(reason="float64 likelihood reference")
def test_poisson_form_matches_scipy():
    """Fails if the photon-counting form is not the Poisson pmf, constants included."""
    det = ox.IdealDetector(pixel_scale_arcsec=0.01, shape=(2, 3))
    rates = _rates(np.linspace(0.05, 0.6, 6).reshape(1, 2, 3))
    mean, _ = det.mean_and_variance(rates, PLAN)
    observed = np.array([[[0, 1, 0], [2, 0, 1]]])
    expected = stats.poisson.logpmf(observed, np.asarray(mean)).sum()
    np.testing.assert_allclose(
        det.log_prob(bound(det, observed, PLAN), rates), expected, rtol=1e-12
    )


def test_poisson_mass_and_derivatives(precision):
    """Fails if cancellation loses the mass or its slope near a bright mode.

    Use the actual lane's representable inputs for a 50-digit reference.
    Include both sides of the Stirling cutoff, the zero-count boundary,
    tails and one representable step off the mode. Allow 32 rounding steps
    for the mass and 8 for the score and curvature.
    """
    modes = np.array(
        [1, 2, 7, 15, 16, 50, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8], dtype=precision
    )
    count = np.concatenate(([0, 0, 0, 1, 16, 80], np.tile(modes, 4)), dtype=precision)
    mean = np.concatenate(
        (
            [0, 0.25, 1e8, 0.01, 5, 200],
            modes,
            np.nextafter(modes, np.inf),
            modes + np.sqrt(modes),
            modes - 0.5 * np.sqrt(modes),
        ),
        dtype=precision,
    )
    with mp.workdps(50):
        expected = [
            float(int(k) * mp.log(float(mu)) - float(mu) - mp.loggamma(int(k) + 1))
            if k
            else -float(mu)
            for k, mu in zip(count, mean, strict=True)
        ]
    k, mu = count.astype(float), mean.astype(float)
    safe = np.where(mu == 0, 1.0, mu)
    score = (k - safe) / safe
    curvature = -k / safe**2

    def mass(rate, observed):
        return _poisson_log_mass(observed, rate, 0.0)[0]

    actual = jax.vmap(mass)(mean, count)
    assert actual.dtype == precision
    np.testing.assert_array_max_ulp(
        actual, np.array(expected, dtype=precision), maxulp=32
    )
    for diff in (jax.jacfwd, jax.grad):
        first = jax.vmap(diff(mass))(mean, count)
        second = jax.vmap(diff(diff(mass)))(mean, count)
        np.testing.assert_array_max_ulp(first, score.astype(precision), maxulp=8)
        np.testing.assert_array_max_ulp(second, curvature.astype(precision), maxulp=8)


@pytest.mark.float64_only(reason="float64 likelihood reference")
@pytest.mark.parametrize("dark", [0.0, 0.1])
def test_poisson_form_normalizes_at_low_counts(dark):
    """Fails if the pmf over observed counts of a 2-pixel frame does not sum to one."""
    det = ox.PoissonDetector(
        pixel_scale_arcsec=0.01,
        shape=(1, 2),
        dark_current_e_per_pixel_s=dark,
    )
    rates = _rates([[[0.1, 0.4]]])
    counts = np.arange(0, 40)
    grid = np.stack(np.meshgrid(counts, counts, indexing="ij"), -1).reshape(-1, 2)
    observed = grid.reshape(-1, 1, 1, 2)
    observation = stack_observations(bound(det, observed[0], PLAN), observed)
    total = jnp.exp(jax.vmap(lambda obs: det.log_prob(obs, rates))(observation)).sum()
    np.testing.assert_allclose(total, 1.0, rtol=1e-10)


@pytest.mark.float64_only(reason="float64 likelihood reference")
def test_gaussian_form_normalizes():
    """Fails if the noisy form does not integrate to one over a pixel."""
    det = ox.Detector(pixel_scale_arcsec=0.01, shape=(1, 1), read_noise_e_rms=1.5)
    rates = _rates(np.full((1, 1, 1), 3.0))
    mean, var = (float(x.squeeze()) for x in det.mean_and_variance(rates, PLAN))
    y = np.linspace(
        float(mean) - 12 * np.sqrt(var), float(mean) + 12 * np.sqrt(var), 20001
    )
    observations = stack_observations(
        bound(det, [[[mean]]], PLAN), y.reshape(-1, 1, 1, 1)
    )
    dens = np.exp(jax.vmap(lambda obs: det.log_prob(obs, rates))(observations))
    np.testing.assert_allclose(np.trapezoid(dens, y), 1.0, rtol=1e-6)


@pytest.mark.parametrize(
    "make", [_noisy, lambda: ox.IdealDetector(pixel_scale_arcsec=0.01, shape=(2, 3))]
)
@pytest.mark.float64_only(reason="detector log density requires float64")
def test_gradient_finite_including_zero_rate(make):
    """Fails if a gradient is NaN or infinite, also at zero rate with zero counts."""
    det = make()
    observation = bound(det, [[[0.0, 1.0, 2.0], [0.0, 0.0, 3.0]]], PLAN)

    def f(planet):
        return det.log_prob(observation, _rates(planet))

    grad = jax.grad(f)(jnp.array([[[0.0, 0.5, 1.0], [0.0, 0.2, 2.0]]]))
    assert np.all(np.isfinite(grad))


@pytest.mark.float64_only(reason="detector log density requires float64")
def test_elementwise_shape_vmap_and_jit():
    """The Gaussian score has the broadcast shape in eager, vmap and jit.

    Allow 32 binary64 operations for rate sums, count moments and the
    normalized log density along each evaluation path.
    """
    rtol = float(ulps(32, 1.0))
    det = _noisy()
    planet = jnp.stack([jnp.full((1, 2, 3), 2.0), jnp.full((1, 2, 3), 5.0)])
    observed = jnp.full((2, 1, 2, 3), 4.0)
    observation = bound(det, observed[0], PLAN)
    batch = stack_observations(observation, observed)
    mapped = jax.vmap(lambda o, p: det.pixel_log_prob(o, _rates(p)))(batch, planet)
    loop = jnp.stack(
        [
            det.pixel_log_prob(bound(det, observed[i], PLAN), _rates(planet[i]))
            for i in range(2)
        ]
    )
    assert mapped.shape == (2, 1, 2, 3)
    np.testing.assert_allclose(mapped, loop, rtol=rtol, atol=0)
    jitted = eqx.filter_jit(det.pixel_log_prob)(observation, _rates(planet[0]))
    np.testing.assert_allclose(jitted, loop[0], rtol=rtol, atol=0)


@pytest.mark.float64_only(reason="detector log density requires float64")
def test_zero_variance_gaussian_edges():
    """Zero model variance gives a wall even at the predicted mean."""
    det = ox.Detector(pixel_scale_arcsec=0.01, shape=(1, 2))
    rates = _rates([[[0.0, 0.0]]])
    observation = bound(det, [[[0.0, 5.0]]], PLAN)
    out = det.pixel_log_prob(observation, rates)
    np.testing.assert_array_equal(out, [[[-jnp.inf, -jnp.inf]]])


@FLOAT64
@pytest.mark.parametrize(
    "datum, rate, upstream, wall",
    [
        (1.7e154, 1.0, 0, False),
        (1e305, 1e302, 0, False),
        (-8e307, 1.1e308, 0, False),
        (1e154, 1e-300, 0, True),
        (1e180, 1e-300, ox.OUT_OF_LINEAR_RANGE, True),
    ],
)
def test_gaussian_extreme_residual_score_and_gradient(datum, rate, upstream, wall):
    """Allow 16 ulps for the scaled residual, half-square and analytic rate slope."""
    det = make_detector(ox.GaussianDetector)
    plan = ox.FramePlan(1.0, 1)
    observation = bound(det, [[[datum]]], plan)
    planet = jnp.asarray([[[rate]]])

    def score(p):
        return det.log_prob(observation, rates(p, status=upstream))

    status = det.status(observation, rates(planet, status=upstream))
    value_and_grad = jax.value_and_grad(score)
    _, directional = jax.jvp(score, (planet,), (jnp.ones_like(planet),))
    for evaluate in (value_and_grad, eqx.filter_jit(value_and_grad)):
        value, gradient = evaluate(planet)
        if wall:
            np.testing.assert_array_equal(gradient, 0.0)
            assert directional == 0.0
            assert value == -jnp.inf
            assert status & ox.INFEASIBLE_RATE
            assert status & upstream == upstream
        else:
            # The count mean and variance both equal the rate for this frame.
            # Apply the half before the product so the reference stays in range.
            z = datum / np.sqrt(rate) - rate / np.sqrt(rate)
            penalty = (0.5 * z) * z
            expected = -penalty - 0.5 * (np.log(2 * np.pi) + np.log(rate))
            slope = z / np.sqrt(rate) + (penalty - 0.5) / rate
            np.testing.assert_allclose(value, expected, rtol=float(ulps(16, 1.0)))
            np.testing.assert_allclose(gradient, slope, rtol=float(ulps(16, 1.0)))
            np.testing.assert_allclose(directional, slope, rtol=float(ulps(16, 1.0)))
            assert status == 0


@FLOAT64
def test_gaussian_extreme_delivered_variance_pixel_wall():
    """An overflowing neighbor zeros the joint gradient and preserves pixel slopes."""
    det = make_detector(ox.DeliveredVarianceDetector, shape=(1, 3))
    observation = bound(
        det,
        [[[1e-50, 1e180, 1e180]]],
        PLAN,
        variance=np.full((1, 1, 3), 1e-300),
        valid=np.array([[[True, True, False]]]),
    )
    planet = jnp.zeros((1, 1, 3))

    def scores(p, offset):
        trial = rates(p)
        return det.log_prob(observation, trial, offset=offset), det.pixel_log_prob(
            observation, trial, offset=offset
        )

    joint, pixels = scores(planet, 0.0)
    assert joint == pixels[0, 0, 1] == -jnp.inf
    assert pixels[0, 0, 2] == 0
    assert det.status(observation, rates(planet)) == ox.INFEASIBLE_RATE
    np.testing.assert_allclose(pixels[0, 0, 0], -5e199, rtol=float(ulps(16, 1.0)))
    rate_grad, offset_grad = jax.grad(lambda p, o: scores(p, o)[0], argnums=(0, 1))(
        planet, 0.0
    )
    np.testing.assert_array_equal(rate_grad, 0.0)
    assert offset_grad == 0.0
    slope = jax.grad(lambda o: scores(planet, o)[1][0, 0, 0])(0.0)
    np.testing.assert_allclose(slope, 1e250, rtol=float(ulps(16, 1.0)))


@FLOAT64
def test_gaussian_extreme_joint_sum_wall():
    """A joint sum outside float64 retains both finite per-pixel densities."""
    det = make_detector(ox.GaussianDetector, shape=(1, 2))
    observation = bound(det, [[[1.7e154, 1.7e154]]], ox.FramePlan(1.0, 1))
    planet = jnp.ones((1, 1, 2))
    trial = rates(planet)
    np.testing.assert_allclose(
        det.pixel_log_prob(observation, trial), -1.445e308, rtol=float(ulps(16, 1.0))
    )
    value, gradient = jax.value_and_grad(lambda p: det.log_prob(observation, rates(p)))(
        planet
    )
    assert value == -jnp.inf
    assert det.status(observation, trial) == ox.INFEASIBLE_RATE
    np.testing.assert_array_equal(gradient, 0.0)


@pytest.mark.float64_only(reason="detector log density requires float64")
def test_impossible_observation_is_minus_inf():
    """Fails if excess noise above one, zero rate and 5 electrons is finite."""
    det = ox.Detector(pixel_scale_arcsec=0.01, shape=(1, 1), excess_noise_factor_sq=1.5)
    out = det.log_prob(bound(det, [[[5.0]]], PLAN), _rates([[[0.0]]]))
    assert out == -jnp.inf


# The rate floor that draw and log_prob share: 1e-4 of the frame peak.
FLOOR_DETECTORS = {
    "poisson": lambda: ox.IdealDetector(pixel_scale_arcsec=0.01, shape=(1, 2)),
    "gaussian": lambda: ox.Detector(
        pixel_scale_arcsec=0.01,
        shape=(1, 2),
        dark_current_e_per_pixel_s=0.2,
        read_noise_e_rms=1.5,
        excess_noise_factor_sq=1.4,
    ),
}


def _frame(negative, peak=1.0):
    """A frame of two pixels: a positive peak and one negative component."""
    return ox.Rates(
        BANDS,
        "electron",
        planet=jnp.asarray([[[peak, 0.0]]]),
        star_leakage=jnp.asarray([[[0.0, negative]]]),
    )


@pytest.mark.parametrize("name", FLOOR_DETECTORS)
@pytest.mark.float64_only(reason="detector log density requires float64")
def test_log_prob_and_draw_share_the_rate_floor(name):
    """Fails if the likelihood and the draws treat a negative rate differently.

    Exact. A total rate below zero by half the tolerance (1e-4 of the frame
    peak) is a rate of zero for both: ``log_prob`` equals its value at a rate
    of zero and the draw succeeds. Twice the tolerance scores ``-inf``, with a
    finite gradient, and the draw raises. A Poisson mean below zero must
    never score a zero count above one (log above zero), which would reward a
    model that drives a pixel negative. At a rate of exactly zero the floor
    passes the full gradient, so a fit started at zero flux is not slowed
    by half. The positive-rate gradient differs by order 1e-12 physically;
    allow 16 binary64 operations for the moment and score arithmetic.
    """
    det = FLOOR_DETECTORS[name]()
    observation = bound(det, [[[3.0, 0.0]]], PLAN)
    zero = det.pixel_log_prob(observation, _frame(0.0))
    inside = det.pixel_log_prob(observation, _frame(-0.5e-4))
    np.testing.assert_array_equal(inside, zero)
    det.draw(jax.random.key(0), _frame(-0.5e-4), PLAN).block_until_ready()
    beyond = det.pixel_log_prob(observation, _frame(-2e-4))
    assert beyond[0, 0, 1] == -jnp.inf and beyond[0, 0, 0] == zero[0, 0, 0]
    with pytest.raises(eqx.EquinoxRuntimeError, match="frame peak"):
        det.draw(jax.random.key(0), _frame(-2e-4), PLAN).block_until_ready()

    def score(r):
        return det.pixel_log_prob(observation, _frame(r))[0, 0, 1]

    assert jnp.isfinite(jax.grad(score)(jnp.asarray(-2e-4)))
    at_zero, above = (jax.grad(score)(jnp.asarray(r)) for r in (0.0, 1e-12))
    np.testing.assert_allclose(at_zero, above, rtol=max(1e-11, float(ulps(16, 1.0))))


def _saturated_edge(hostile):
    """Electron rates of a band whose first node-effective value is negative.

    The node values and weights of a saturated absorption edge (the first
    node at -0.076 of the band mean), read through a smooth response in the
    first pixel and, when ``hostile``, a response on the negative node only
    in the second.
    """
    band = Band(500.0, 555.0)
    nodes = (
        band.low_nm + band.width_nm * (np.polynomial.legendre.leggauss(4)[0] + 1) / 2
    )
    rule = ox.Quadrature((band,), [nodes], [[9.6, 17.9, 17.9, 9.6]])
    values = jnp.asarray([-0.076, 0.663, 1.385, 1.227])
    smooth = jnp.asarray([1.0, 0.9, 0.8, 0.7])
    second = jnp.asarray([1.0, 0.0, 0.0, 0.0]) if hostile else smooth
    response = jnp.stack([smooth, second], -1)  # (Q, pixels)
    photons = ox.Rates(
        rule, "photon", star_leakage=(values[:, None] * response)[None, :, None]
    )
    return FLOOR_DETECTORS["poisson"]().electrons(photons)


def test_draw_floors_round_off_and_raises_beyond_it(precision):
    """Fails if a draw samples a negative rate or refuses integration error.

    Exact, in float32 and float64. A saturated edge read through a smooth
    response passes; a response that sees only the negative node raises,
    under ``filter_jit``, ``vmap`` and ``grad``. A total at half the
    tolerance is drawn as exactly zero by both detectors, and twice it
    raises. A pixel where a ringing planet is the only light, at -2e-7 of the
    frame peak (the reconstruction ringing measured on the synthetic YIP
    fixture of the consumer suite), passes. Mutation: a tolerance relative to
    the pixel's own light raises on that pixel.
    """
    key = jax.random.key(0)
    ideal = FLOOR_DETECTORS["poisson"]()
    assert _frame(0.0).planet.dtype == precision
    ideal.draw(key, _saturated_edge(False), PLAN).block_until_ready()
    hostile = _saturated_edge(True)
    for draw in (
        eqx.filter_jit(ideal.draw),
        lambda k, r, p: jax.vmap(lambda k: ideal.draw(k, r, p))(jax.random.split(k, 2)),
    ):
        with pytest.raises(eqx.EquinoxRuntimeError, match="frame peak"):
            draw(key, hostile, PLAN).block_until_ready()

    def draw_total(scale):
        rates = eqx.tree_at(
            lambda r: r.star_leakage, hostile, hostile.star_leakage * scale
        )
        return scale * jnp.sum(ideal.draw(key, rates, PLAN))

    with pytest.raises(eqx.EquinoxRuntimeError, match="frame peak"):
        jax.grad(draw_total)(jnp.asarray(1.0)).block_until_ready()
    ringing = ox.Rates(
        BANDS,
        "electron",
        planet=jnp.asarray([[[0.0, -2e-7]]]),
        star_leakage=jnp.asarray([[[1.0, 0.0]]]),
    )
    ideal.draw(key, ringing, PLAN).block_until_ready()
    for det in (ideal, ox.Detector(pixel_scale_arcsec=0.01, shape=(1, 2))):
        drawn = det.draw(key, _frame(-0.5e-4), PLAN)
        assert drawn[0, 0, 1] == 0
        with pytest.raises(eqx.EquinoxRuntimeError, match="frame peak"):
            det.draw(key, _frame(-2e-4), PLAN).block_until_ready()


def test_poisson_hardware_contract():
    """Fails if a counting detector may carry read noise or excess noise."""
    with pytest.raises(ValueError):
        ox.PoissonDetector(
            pixel_scale_arcsec=0.01,
            shape=(1, 1),
            read_noise_e_rms=1.0,
        )
    with pytest.raises(ValueError):
        ox.PoissonDetector(
            pixel_scale_arcsec=0.01,
            shape=(1, 1),
            excess_noise_factor_sq=1.2,
        )


@pytest.mark.float64_only(reason="detector log density requires float64")
def test_poisson_form_matches_draw_frequencies():
    """Fails if exp(log_prob) differs from the empirical frequencies of draw."""
    det = ox.IdealDetector(pixel_scale_arcsec=0.01, shape=(1, 1))
    rates = _rates([[[0.4]]])
    keys = jax.random.split(jax.random.key(0), 40000)
    draws = np.asarray(jax.vmap(lambda k: det.draw(k, rates, PLAN))(keys)).ravel()
    level = register("Poisson frequencies", tails=2 * 5, level=1e-4).tail_level
    for k in range(5):
        count = np.count_nonzero(draws == k)
        p = float(jnp.exp(det.log_prob(bound(det, [[[k]]], PLAN), rates)))
        law = stats.binom(draws.size, p)
        assert law.ppf(level) <= count <= law.isf(level), k


def test_gaussian_form_matches_draw_moments():
    """Fails if the density's first two moments differ from those of draw."""
    det = _noisy()
    rates = _rates([[[6.0]]])
    keys = jax.random.split(jax.random.key(1), 40000)
    draws = np.asarray(jax.vmap(lambda k: det.draw(k, rates, PLAN))(keys)).ravel()
    mean, var = (float(x.squeeze()) for x in det.mean_and_variance(rates, PLAN))
    n = draws.size
    mean_level = register("Analog draw mean", tails=2, level=2e-5).tail_level
    var_level = register("Analog draw variance", tails=2, level=2e-5).tail_level
    assert abs(draws.mean(dtype=np.float64) - mean) < stats.norm.isf(
        mean_level
    ) * np.sqrt(var / n)
    # The physical draw has compound-Poisson gain plus independent Gaussian read
    # noise. Only the gain contributes to the fourth cumulant.
    cumulant = compound_poisson_fourth_cumulant(mean, float(det.excess_noise_factor_sq))
    se = np.sqrt(cumulant / n + 2 * var**2 / (n - 1))
    assert (
        abs(draws.var(ddof=1, dtype=np.float64) - var) < stats.norm.isf(var_level) * se
    )


# Fisher root contract, over every concrete detector law.


class _ConstantVariance(ox.Detector):
    """Gaussian detector with a variance that ignores the rates."""

    def mean_and_variance(
        self, rates, plan, *, offset=None, variance=None, sum_bands=False
    ):
        mean, _ = super().mean_and_variance(
            rates, plan, offset=offset, variance=variance, sum_bands=sum_bands
        )
        return mean, jnp.full_like(mean, 2.5)


class _GaussianDraw(ox.Detector):
    """Overrides ``draw`` only; the assumed law is still the inherited one."""

    def draw(self, key, rates, plan):
        mean, variance = self.mean_and_variance(rates, plan)
        return mean + jnp.sqrt(variance) * jax.random.normal(key, mean.shape)


def _kw(**extra):
    return dict(pixel_scale_arcsec=0.01, shape=(2, 3), **extra)


DETECTORS = {
    "ideal": lambda: ox.IdealDetector(**_kw()),
    "poisson_dark_cic": lambda: ox.PoissonDetector(
        **_kw(
            dark_current_e_per_pixel_s=0.2,
            clock_induced_charge_e_per_pixel_frame=0.3,
        )
    ),
    "gaussian_noisy": _noisy,
    "gaussian_no_read": lambda: ox.Detector(**_kw(excess_noise_factor_sq=1.4)),
    "gaussian_constant_variance": lambda: _ConstantVariance(
        **_kw(read_noise_e_rms=1.0)
    ),
    "gaussian_draw_override": lambda: _GaussianDraw(**_kw(read_noise_e_rms=1.0)),
    # Low counts (mean 0.6 to 5.4 per pixel): the variance part of the Gaussian
    # root is 19 percent of the information here, 1 percent at the means above.
    "poisson_low_counts": lambda: ox.IdealDetector(**_kw()),
    "gaussian_low_counts": lambda: ox.Detector(
        **_kw(excess_noise_factor_sq=1.4, read_noise_e_rms=0.3)
    ),
}
LOW = {"poisson_low_counts", "gaussian_low_counts"}
TEMPLATE = np.linspace(1.0, 9.0, 6).reshape(1, 2, 3)


def test_every_concrete_detector_is_in_the_contract():
    """Fails if a detector class is added without a Fisher-root contract case."""
    covered = {type(make()) for make in DETECTORS.values()}
    # This suite exercises the original root laws; the head suite discovers
    # and checks the information contract of every detector.
    assert {ox.IdealDetector, ox.PoissonDetector, ox.Detector} <= covered


def _template(name):
    return TEMPLATE * (0.05 if name in LOW else 1.0)


def _root(det, theta, name):
    return det.fisher_root(_rates(theta * _template(name)), PLAN)


@pytest.mark.float64_only(reason="Fisher information reference")
@pytest.mark.parametrize("name", DETECTORS)
def test_fisher_root_matches_score_variance(name):
    """Fails if J^T J of the root is not the variance of the score.

    Truth from primitives: ``N = 400000`` observed frames are drawn from the law
    ``log_prob`` assumes (Poisson of the mean for a counting detector, a normal
    with the mean and variance of ``mean_and_variance`` otherwise; never from
    ``draw``). The score is ``d log_prob / d theta`` for ``rates = theta *
    template`` at ``theta = 1`` (the template is scaled by 0.05 in the
    low-count cases), summed over the six independent pixels. The registered
    normal interval uses the standard error of the sample variance estimated
    from the fourth moment, ``sqrt((m4 - s^4) / N)``.
    """
    n_draws = 400_000
    det = DETECTORS[name]()
    theta = jnp.asarray(1.0)
    rng = np.random.default_rng(7)
    mean, variance = (
        np.asarray(x) for x in det.mean_and_variance(_rates(_template(name)), PLAN)
    )
    if isinstance(det, (ox.IdealDetector, ox.PoissonDetector)):
        y = rng.poisson(mean, size=(n_draws, *mean.shape)).astype(float)
    else:
        y = rng.normal(mean, np.sqrt(variance), size=(n_draws, *mean.shape))

    template = bound(det, y[0], PLAN)
    observations = stack_observations(template, y)

    def logp(t):
        return jax.vmap(lambda obs: det.log_prob(obs, _rates(t * _template(name))))(
            observations
        )

    score = np.asarray(jax.jvp(logp, (theta,), (jnp.ones(()),))[1])
    centred = score - score.mean()
    var_hat = centred.var(ddof=1)
    se = np.sqrt((np.mean(centred**4) - var_hat**2) / n_draws)
    jac = jax.jacfwd(lambda t: _root(det, t, name))(theta)
    fisher = float(jnp.sum(jac**2))
    decision = register("Fisher score variance", tails=2 * len(DETECTORS), level=4e-5)
    assert abs(var_hat - fisher) < stats.norm.isf(decision.tail_level) * se, (
        var_hat,
        fisher,
        se,
    )
    assert se / fisher < 0.02


@pytest.mark.float64_only(reason="Fisher information requires float64")
@pytest.mark.parametrize("name", DETECTORS)
def test_fisher_root_zero_outside_the_law_and_finite(name):
    """Fails if the root is NaN or nonzero where the law has no support.

    The support is a positive mean for a counting detector and a positive
    variance for the Gaussian law (the walls of ``log_prob``); with read noise
    the Gaussian law is defined at a negative mean and its root stays finite.
    """
    det = DETECTORS[name]()
    planet = np.array([[[-4.0, -1.0, 0.0], [0.0, 2.0, 5.0]]])
    rates = _rates(planet)
    mean, variance = det.mean_and_variance(rates, PLAN)
    root = np.asarray(det.fisher_root(rates, PLAN))
    assert np.all(np.isfinite(root))
    poisson = isinstance(det, (ox.IdealDetector, ox.PoissonDetector))
    outside = np.asarray((mean <= 0) if poisson else (variance <= 0))
    # A constant variance has no wall: the Gaussian law is defined everywhere.
    assert outside.any() == (name != "gaussian_constant_variance")
    assert np.all(root[..., outside] == 0.0)
    assert np.any(root[..., ~outside] != 0.0)
    grad = jax.grad(lambda p: det.fisher_root(_rates(p), PLAN).sum())(
        jnp.asarray(planet)
    )
    assert np.all(np.isfinite(grad))


@pytest.mark.float64_only(reason="Fisher information requires float64")
@pytest.mark.parametrize("name", DETECTORS)
def test_fisher_root_jit_equals_eager(name):
    """JIT preserves the float64 Fisher root and its Jacobian.

    Allow 32 operations through rate sums, detector moments and square roots,
    and twice that for the differentiated products and quotients.
    """
    det = DETECTORS[name]()
    planet = jnp.asarray(TEMPLATE)

    def root(p):
        return det.fisher_root(_rates(p), PLAN)

    np.testing.assert_allclose(
        eqx.filter_jit(root)(planet), root(planet), rtol=float(ulps(32, 1.0)), atol=0
    )
    np.testing.assert_allclose(
        eqx.filter_jit(jax.jacfwd(root))(planet),
        jax.jacfwd(root)(planet),
        rtol=float(ulps(64, 1.0)),
        atol=0,
    )


def test_fisher_root_of_an_unknown_law_raises():
    """Fails if a subclass with its own log_prob silently inherits a root."""

    class Robust(ox.Detector):
        has_information = False
        has_factor = False

        def log_prob(self, observation, rates, *, offset=None):
            return -jnp.abs(
                observation.observed
                - self.mean_and_variance(rates, observation.plan, offset=offset)[0]
            ).sum()

    with pytest.raises(NotImplementedError, match="Robust"):
        Robust(**_kw()).fisher_root(_rates(TEMPLATE), PLAN)


@pytest.mark.float32_only(reason="checks inference refusal without x64")
def test_detector_inference_requires_float64():
    """Both score and curvature refuse before evaluation, including under jit."""
    det = ox.IdealDetector(pixel_scale_arcsec=0.01, shape=(2, 3))
    for root in (det.fisher_root, eqx.filter_jit(det.fisher_root)):
        with pytest.raises(PrecisionError, match=r"Fisher information.*Enable x64"):
            root(_rates(TEMPLATE), PLAN)
    for score in (det.log_prob, eqx.filter_jit(det.log_prob)):
        with pytest.raises(PrecisionError, match=r"log density.*Enable x64"):
            score(None, _rates(TEMPLATE))
