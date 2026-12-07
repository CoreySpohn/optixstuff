"""Regression cases from the independent review of the detector head."""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_detector_head_support import BANDS, bound, make_detector, rates

import optixstuff as ox
from optixstuff.status import HEAD_ACCURACY, INFEASIBLE_RATE

pytestmark = pytest.mark.float64_only(reason="detector likelihood uses float64")


def _emccd(**kwargs):
    return make_detector(ox.EMCCDDetector, **kwargs)


def test_emccd_moments_and_draws_are_nan_outside_the_accuracy_domain():
    """A flagged probability must not leave as an ordinary-looking image."""
    detector = _emccd(em_gain=1.0, threshold_e=100.0)
    plan = ox.FramePlan(1.0, 1000)
    flux = rates([[[100.0]]])
    obs = bound(detector, [[[0.0]]], plan)
    assert detector.status(obs, flux) & HEAD_ACCURACY
    mean, variance = detector.mean_and_variance(flux, plan)
    assert np.isnan(mean).all() and np.isnan(variance).all()
    assert np.isnan(detector.draw(jax.random.key(0), flux, plan)).all()


def test_emccd_inside_the_domain_is_finite():
    detector = _emccd(em_gain=10.0, threshold_e=5.0)
    plan = ox.FramePlan(1.0, 50)
    mean, variance = detector.mean_and_variance(rates([[[0.5]]]), plan)
    assert np.isfinite(mean).all() and np.isfinite(variance).all()


def test_emccd_integer_rates_keep_fractional_frame_time():
    detector = _emccd(em_gain=10.0, threshold_e=0.0)
    ones = jnp.ones((1, 1, 1), dtype=jnp.int32)
    integer = ox.Rates(
        (ox.Band(450, 500),),
        "electron",
        **{name: ones for name in ox.Rates.component_names()},
    )
    plan = ox.FramePlan(0.25, 8)
    expected = 8 * -math.expm1(-1.5)
    mean, _ = detector.mean_and_variance(integer, plan)
    np.testing.assert_allclose(mean, expected, rtol=1e-12)
    draws = detector.draw(jax.random.key(1), integer, plan)
    assert float(draws.max()) > 0


def test_binomial_mass_is_stable_at_long_exposures():
    detector = _emccd(em_gain=1.0, threshold_e=0.0)
    flux = rates([[[math.log(2)]]])
    frames = 2000
    counts = np.arange(frames + 1)
    wide = _emccd(shape=(1, frames + 1), em_gain=1.0, threshold_e=0.0)
    obs = bound(wide, counts[None, None, :], ox.FramePlan(1.0, frames))
    mass = np.exp(np.asarray(wide.pixel_log_prob(obs, flux)))
    assert abs(mass.sum() - 1) <= 1e-12
    huge = 1e18
    obs = bound(detector, [[[huge / 2]]], ox.FramePlan(1.0, huge))
    log_mass = float(detector.log_prob(obs, flux))
    assert log_mass == pytest.approx(-0.5 * math.log(2 * math.pi * huge / 4), abs=1e-3)
    assert detector.status(obs, flux) == 0


def _curvature(detector, k, value, frames=1):
    obs = bound(detector, [[[k]]], ox.FramePlan(1.0, frames))
    return jax.hessian(lambda x: detector.log_prob(obs, rates(x.reshape(1, 1, 1))))(
        jnp.asarray(value)
    )


@pytest.mark.parametrize("k", [0.0, 1.0])
def test_emccd_curvature_is_finite_or_flagged(k):
    detector = _emccd(em_gain=64.0, threshold_e=64.0 * 400)
    obs = bound(detector, [[[k]]], ox.FramePlan(1.0, 1))
    flux = rates([[[0.01]]])
    value = float(_curvature(detector, k, 0.01))
    assert np.isfinite(value) or detector.status(obs, flux) != 0


def test_emccd_curvature_at_zero_rate_matches_the_one_sided_derivative():
    detector = _emccd(em_gain=1.0, threshold_e=0.0, read_noise_e_rms=1.0)
    step = 1e-5
    for k in (0.0, 1.0):
        obs = bound(detector, [[[k]]], ox.FramePlan(1.0, 1))

        def score(x, obs=obs):
            return detector.log_prob(obs, rates(x.reshape(1, 1, 1)))

        slope = jax.grad(score)
        numeric = (slope(jnp.asarray(step)) - slope(jnp.asarray(0.0))) / step
        ad = _curvature(detector, k, 0.0)
        assert float(ad) == pytest.approx(float(numeric), rel=1e-3)


def test_emccd_faint_atom_probability_is_not_certified_zero():
    """A subnormal rate reads as zero on flushing hardware: refuse, do not certify."""
    detector = _emccd(em_gain=1.0, threshold_e=0.0)
    log_hit, _, failed = detector.count_log_probabilities(1e-310)
    assert bool(failed) or np.isfinite(float(log_hit))
    log_hit, _, failed = detector.count_log_probabilities(1e-300)
    assert not bool(failed)
    assert float(log_hit) == pytest.approx(math.log(1e-300), abs=1e-9)
    _, _, failed = detector.count_log_probabilities(0.0)
    assert not bool(failed)


def test_information_masks_nan_tangents_before_weights():
    detector = make_detector(ox.DeliveredVarianceDetector, (1, 2))
    obs = bound(
        detector,
        [[[1.0, 0.0]]],
        ox.FramePlan(1.0, 1),
        valid=[[[True, False]]],
        variance=[[[4.0, 1.0]]],
    )
    information = detector.information(obs, rates([[[1.0, 1.0]]]))
    tangent = jnp.array([[[1.0, jnp.nan]]])
    for out in information.product(tangent):
        np.testing.assert_array_equal(np.asarray(out)[0, 0], [0.25, 0.0])
    cot = information.factor(tangent)
    assert np.isfinite(np.asarray(cot)).all()


def test_masked_pixel_does_not_poison_gaussian_gradient():
    detector = make_detector(ox.Detector, (1, 2), read_noise_e_rms=1e-80)
    obs = bound(detector, [[[1.0, 1.0]]], ox.FramePlan(1.0, 1), valid=[[[True, False]]])
    flux = ox.Rates(
        (ox.Band(450, 500),), "electron", planet=jnp.array([[[1.0, jnp.nan]]])
    )

    def score(dark):
        moved = eqx.tree_at(lambda d: d.dark_current_e_per_pixel_s, detector, dark)
        return moved.log_prob(obs, flux)

    assert np.isfinite(float(score(jnp.asarray(0.0))))
    assert np.isfinite(float(jax.grad(score)(jnp.asarray(0.0))))


def test_gaussian_score_does_not_overflow_at_large_variance():
    detector = make_detector(ox.DeliveredVarianceDetector, (1, 1))
    obs = bound(detector, [[[1.0]]], ox.FramePlan(1.0, 1), variance=[[[1e308]]])
    score = float(detector.log_prob(obs, rates([[[1.0]]])))
    assert score == pytest.approx(-0.5 * math.log(2 * math.pi) - 0.5 * math.log(1e308))


def test_subclass_overriding_the_score_must_declare_information():
    with pytest.raises(TypeError, match="has_information"):

        class Robust(ox.Detector):
            def log_prob(self, observation, rates, *, offset=None):
                return jnp.zeros(())

    class Declared(ox.Detector):
        has_information = False
        has_factor = False

        def log_prob(self, observation, rates, *, offset=None):
            return jnp.zeros(())

    assert not Declared.has_information
    with pytest.raises(TypeError, match="has_information"):

        class Pixel(ox.Detector):
            def _pixel_score(self, observation, rates, observed, offset):
                return observed, jnp.zeros((), dtype=jnp.int32)


def test_rate_assembly_is_shared_by_score_moments_and_draw():
    detector = make_detector(ox.PoissonDetector, (1, 1))
    plan = ox.FramePlan(1.0, 1)
    obs = bound(detector, [[[1.0]]], plan)
    bands = (ox.Band(450, 500),)
    flux = ox.Rates(
        bands,
        "electron",
        planet=jnp.full((1, 1, 1), 2.0**24, dtype=jnp.float32),
        thermal=jnp.ones((1, 1, 1), dtype=jnp.float32),
        local_zodi=jnp.full((1, 1, 1), -(2.0**24), dtype=jnp.float32),
    )
    mean, _ = detector.mean_and_variance(flux, plan)
    assert float(mean[0, 0, 0]) == pytest.approx(1.0)
    assert float(detector.log_prob(obs, flux)) == pytest.approx(-1.0)
    draws = jax.vmap(lambda key: detector.draw(key, flux, plan))(
        jax.random.split(jax.random.key(0), 64)
    )
    assert float(draws.max()) > 0
    # A negative total inside the relative floor is zero for scoring and
    # sampling; moments report the rates as given.
    near = rates([[[2.0, -1e-5]]])
    wide = make_detector(ox.PoissonDetector, (1, 2))
    mean, _ = wide.mean_and_variance(near, plan)
    assert float(mean[0, 0, 1]) == pytest.approx(-1e-5)
    sample = wide.draw(jax.random.key(1), near, plan)
    assert float(sample[0, 0, 1]) == 0.0


def test_offset_may_not_broadcast_the_data():
    detector = make_detector(ox.IdealDetector, (1, 1))
    obs = bound(detector, [[[2.0]]], ox.FramePlan(1.0, 1))
    flux = rates([[[2.0]]])
    with pytest.raises(ValueError, match="offset"):
        detector.log_prob(obs, flux, offset=jnp.zeros((2, 1, 1, 1)))
    one = float(detector.log_prob(obs, flux, offset=jnp.zeros((1, 1, 1))))
    assert one == float(detector.log_prob(obs, flux))


def test_scoring_checks_the_binding():
    ideal = make_detector(ox.IdealDetector, (1, 1))
    delivered = make_detector(ox.DeliveredVarianceDetector, (1, 1))
    plan = ox.FramePlan(10.0, 1)
    obs = bound(delivered, [[[1.0]]], plan, variance=[[[0.1]]])
    with pytest.raises(ValueError, match=r"observation holds|variance_source"):
        ideal.log_prob(obs, rates([[[1.0]]]))
    poisson = bound(ideal, [[[1.0]]], plan)
    other = ox.Rates((ox.Band(600, 700),), "electron", planet=jnp.ones((1, 1, 1)))
    with pytest.raises(ValueError, match="band"):
        ideal.log_prob(poisson, other)


def test_wall_flags_extreme_negative_rates():
    detector = make_detector(ox.IdealDetector, (1, 1))
    obs = bound(detector, [[[0.0]]], ox.FramePlan(1.0, 1))
    values = jnp.array([-1.0, -1e39, -1e-40, 0.0])
    status = jax.jit(
        jax.vmap(lambda x: detector.status(obs, rates(x.reshape(1, 1, 1))))
    )(values)
    assert list(np.asarray(status)[:3] & INFEASIBLE_RATE) == [1, 1, 1]
    assert int(status[3]) == 0


def test_abstract_detector_entry_points_do_not_recurse():
    class Sub(ox.PoissonDetector):
        def mean_and_variance(self, *args, **kwargs):
            return ox.AbstractDetector.mean_and_variance(self, *args, **kwargs)

        def draw(self, *args, **kwargs):
            return ox.AbstractDetector.draw(self, *args, **kwargs)

    detector = make_detector(Sub, (1, 1))
    plan = ox.FramePlan(1.0, 1)
    with pytest.raises(NotImplementedError):
        detector.mean_and_variance(rates([[[1.0]]]), plan)
    with pytest.raises(NotImplementedError):
        detector.draw(jax.random.key(0), rates([[[1.0]]]), plan)


def test_emccd_excess_noise_is_not_a_constructor_argument():
    with pytest.raises(TypeError):
        _emccd(excess_noise_factor_sq=1.0)
    assert float(_emccd().excess_noise_factor_sq) == 2.0


def _spectral(status):
    quad = ox.Quadrature.build(BANDS, order=2)
    return ox.Rates(quad, "photon", planet=jnp.ones((1, 2, 1, 1)), status=status)


def test_every_rates_rebuild_passes_status_through():
    """A trial word set upstream must survive every record rebuilt from it."""
    detector = make_detector(ox.PoissonDetector, (1, 1))
    plan = ox.FramePlan(1.0, 1)
    electrons = detector.electrons(_spectral(5))
    assert int(electrons.status) == 5
    assert int(_spectral(5).integrate().status) == 5
    assert int(electrons.floor()[0].status) == 5
    assert int(detector._draw_rates(electrons, None).status) == 5
    obs = bound(detector, [[[1.0]]], plan)
    prepared = detector._scoring_inputs(obs, electrons, None)[0]
    assert int(prepared.status) == 5
    assert int(detector.status(obs, electrons) & 5) == 5


def test_plain_grad_over_rates_needs_the_filtered_transform():
    """The int32 status leaf has no tangent: only filter_grad differentiates Rates."""
    flux = rates([[[1.0]]])
    gradient = eqx.filter_grad(lambda r: r.planet.sum())(flux)
    assert float(gradient.planet.sum()) == 1.0
    with pytest.raises(TypeError):
        jax.grad(lambda r: r.planet.sum())(flux)
