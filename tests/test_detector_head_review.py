"""Regression cases from the independent review of the detector head."""

import inspect
import math
import re
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.leaves import canonical
from test_detector_head_support import (
    BANDS,
    bound,
    detector_cases,
    make_detector,
    measurement,
    rates,
)

import optixstuff as ox
from optixstuff.status import (
    HEAD_ACCURACY,
    INFEASIBLE_RATE,
    NO_LINEAR_BOUND,
    NONFINITE,
    OUT_OF_CALIBRATION_DOMAIN,
    OUT_OF_LINEAR_RANGE,
)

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
    assert int(detector._draw_rates(electrons).status) == 5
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


@pytest.mark.parametrize("cls", sorted(detector_cases(), key=lambda c: c.__name__))
def test_h25_round_trip_with_a_pedestal(cls):
    """A draw with a nonzero offset binds and scores finite, 20 draws per class."""
    offset = 5.0
    detector = make_detector(cls, **detector_cases()[cls])
    plan = ox.FramePlan(1.0, 3)
    flux = rates([[[1.8]]])
    variance = jnp.full((1, 1, 1), 2.0)
    delivered = detector.variance_sources[0] == "delivered"
    draw = eqx.filter_jit(
        lambda key: detector.draw(
            key, flux, plan, offset=offset, variance=variance if delivered else None
        )
    )
    for index in range(20):
        data = np.asarray(draw(jax.random.key(index)))
        if detector.count_law:
            obs = bound(detector, data, plan, pedestal=offset)
            score = detector.log_prob(obs, flux)
        else:
            obs = bound(detector, data, plan, variance=variance)
            score = detector.log_prob(obs, flux, offset=offset)
        assert np.isfinite(score)


def test_h26_count_law_refusals():
    """Each refusal names the field it refuses."""
    detector = make_detector(ox.PoissonDetector)
    plan = ox.FramePlan(1.0, 1)
    flux = rates([[[2.0]]])
    obs = bound(detector, [[[5.0]]], plan, pedestal=2.0)
    with pytest.raises(ValueError, match="traced"):
        jax.jit(lambda o: detector.log_prob(obs, flux, offset=o))(2.0)
    with pytest.raises(ValueError, match="pedestal"):
        detector.log_prob(obs, flux, offset=1.0)
    with pytest.raises(ValueError, match="pedestal"):
        bound(detector, [[[5.5]]], plan, pedestal=2.0)
    with pytest.raises(ValueError, match="pedestal"):
        bound(detector, [[[1.0]]], plan, pedestal=2.0)
    with pytest.raises(ValueError, match="d_offset"):
        detector.information(obs, flux).factor(jnp.ones((1, 1, 1)), jnp.ones((1, 1, 1)))
    counted = make_detector(ox.EMCCDDetector)
    with pytest.raises(ValueError, match="pedestal"):
        bound(counted, [[[9.0]]], ox.FramePlan(1.0, 3), pedestal=2.0)
    gaussian = make_detector(ox.Detector)
    with pytest.raises(ValueError, match="offset"):
        bound(gaussian, [[[5.0]]], plan, pedestal=2.0)


@pytest.mark.parametrize("cls", [ox.PoissonDetector, ox.EMCCDDetector])
def test_h27_pedestal_invariance(cls):
    """Data k + b bound with pedestal b score as data k bound with none."""
    detector = make_detector(cls, **detector_cases()[cls])
    plan = ox.FramePlan(1.0, 4)
    k, b = 2.0, 7.25
    plain = bound(detector, [[[k]]], plan)
    shifted = bound(detector, [[[k + b]]], plan, pedestal=b)

    def score(obs, x):
        return detector.log_prob(obs, rates(x))

    x = jnp.full((1, 1, 1), 0.9)
    assert float(score(plain, x)) == float(score(shifted, x))
    np.testing.assert_array_equal(
        jax.grad(lambda y: score(plain, y))(x),
        jax.grad(lambda y: score(shifted, y))(x),
    )


BITS = (
    INFEASIBLE_RATE,
    HEAD_ACCURACY,
    OUT_OF_CALIBRATION_DOMAIN,
    OUT_OF_LINEAR_RANGE,
    NONFINITE,
    NO_LINEAR_BOUND,
)


def _rates_returning_functions():
    """Collect every public package function that returns a Rates."""
    found = set()
    for name in ox.__all__:
        obj = getattr(ox, name)
        members = {name: obj} if inspect.isfunction(obj) else {}
        if inspect.isclass(obj):
            for member, value in vars(obj).items():
                value = getattr(value, "__func__", value)
                if not member.startswith("_") and inspect.isfunction(value):
                    members[f"{name}.{member}"] = value
        for label, function in members.items():
            if re.search(
                r"\bRates\b", str(inspect.signature(function).return_annotation)
            ):
                found.add(label)
    return found


def test_h32_status_propagates_through_every_rates_builder(simple_pupil):
    """A bit on any input Rates, or on its variance record, reaches the output."""
    quad = ox.Quadrature.build((ox.Band(500, 501),), order=2)
    detector = make_detector(ox.PoissonDetector, (1, 1))
    selected = ox.SelectedInstrument(
        ox.Telescope(simple_pupil), ox.Instrument("imager", detector=detector)
    )

    def spectral(status=0, variance=None):
        return ox.Rates(
            quad, "photon", planet=jnp.ones((1, 2)), status=status, variance=variance
        )

    builders = {
        "Rates.integrate": lambda r: r.integrate().status,
        "Rates.floor": lambda r: r.floor()[0].status,
        "AbstractDetector.electrons": lambda r: detector.electrons(r).status,
        "SelectedInstrument.detector_frame": lambda r: (
            selected.detector_frame(detector.electrons(r)).status
        ),
    }
    # These constructors take arrays or sampling metadata, with no input Rates.
    no_input = {"Rates.zeros"}
    assert _rates_returning_functions() - no_input == set(builders)
    for name, build in builders.items():
        for bit in BITS:
            outer = spectral(status=bit, variance=spectral())
            nested = spectral(variance=spectral(status=bit))
            for record in (outer, nested):
                if name == "Rates.floor":
                    record = record.integrate()
                    nested_only = spectral(variance=spectral(status=bit)).integrate()
                    # The nested word is already folded in by construction;
                    # rebuild the record without that fold to test floor alone.
                    record = eqx.tree_at(lambda r: r.status, nested_only, jnp.int32(0))
                    assert int(build(record)) & bit, (name, bit)
                    continue
                assert int(build(record)) & bit, (name, bit)
            assert int(build(spectral(variance=spectral()))) == 0, name
    assert int(spectral(status=4, variance=spectral(status=8)).status) == 12


@pytest.mark.parametrize("bit", (*BITS, 1 << 6))
def test_score_wall_holds_for_every_bit(bit):
    """Fails if any bit, fatal or unverified, named or not, scores a number.

    The scores take no policy: each bit alone gives -inf from ``log_prob``
    and every valid pixel of ``pixel_log_prob``, with a zero, finite gradient.
    ``BITS`` must name every bit of the status module.
    """
    assert set(BITS) == {
        value
        for name, value in vars(ox.status).items()
        if name.isupper()
        and isinstance(value, int)
        and value > 0
        and value & (value - 1) == 0
    }
    detector = make_detector(ox.PoissonDetector, (1, 1))
    plan = ox.FramePlan(1.0, 1)
    obs = bound(detector, [[[2.0]]], plan)
    base = rates([[[2.0]]])
    clean = float(detector.log_prob(obs, base))
    assert clean == pytest.approx(2.0 * math.log(2.0) - 2.0 - math.log(2.0), abs=1e-14)
    assert clean == float(
        detector.log_prob(
            obs, ox.Rates(BANDS, "electron", planet=base.planet, status=0)
        )
    )
    flagged = ox.Rates(BANDS, "electron", planet=base.planet, status=bit)
    assert float(detector.log_prob(obs, flagged)) == -np.inf
    assert np.all(np.asarray(detector.pixel_log_prob(obs, flagged)) == -np.inf)
    grad = eqx.filter_grad(lambda r: detector.log_prob(obs, r))(flagged)
    assert np.all(np.isfinite(np.asarray(grad.planet)))
    assert np.all(np.asarray(grad.planet) == 0)


def test_h31_standard_deviation_is_squared_where_the_data_are_built():
    """One squaring site, in float64, with its provenance carried to the binding."""
    detector = make_detector(ox.DeliveredVarianceDetector)
    plan = ox.FramePlan(1.0, 1)
    image = measurement(detector, [[[1.0]]], plan).image

    def plane(value, quantity):
        return replace(image, quantity=quantity, data=jnp.full((1, 1, 1), value))

    by_sigma = measurement(
        detector,
        [[[1.0]]],
        plan,
        standard_deviation=plane(3.0, "standard_deviation"),
    )
    by_variance = measurement(
        detector, [[[1.0]]], plan, variance=plane(9.0, "variance")
    )
    one = detector.bind(by_sigma, plan, variance_source="delivered")
    two = detector.bind(by_variance, plan, variance_source="delivered")
    np.testing.assert_array_equal(one.variance, two.variance)
    labels = lambda obs: [label for label, _ in obs.built_at]  # noqa: E731
    assert "variance_derived_from" in labels(one)
    assert "variance_derived_from" not in labels(two)
    with pytest.raises(ValueError, match="standard_deviation"):
        measurement(
            detector,
            [[[1.0]]],
            plan,
            standard_deviation=plane(-1.0, "standard_deviation"),
        )
    invalid = measurement(
        detector,
        [[[1.0]]],
        plan,
        standard_deviation=plane(-1.0, "standard_deviation"),
        valid=jnp.zeros((1, 1, 1), dtype=bool),
    )
    assert np.isnan(np.asarray(invalid.variance)).all()


def test_binomial_gradient_is_finite_far_inside_the_miss_tail():
    """Four frames at a rate of 400 electrons: the score slope is -2, not -inf."""
    detector = _emccd(em_gain=1.0, threshold_e=0.0, read_noise_e_rms=0.0)
    plan = ox.FramePlan(1.0, 4)
    obs = bound(detector, [[[2.0]]], plan)
    score = lambda x: detector.log_prob(obs, rates(x.reshape(1, 1, 1)))  # noqa: E731
    assert float(jax.jit(jax.grad(score))(jnp.asarray(400.0))) == pytest.approx(-2.0)


def test_pedestal_tolerance_is_in_the_precision_of_the_datum():
    """A float32 draw with a fractional pedestal binds, a near miss does not."""
    detector = make_detector(ox.IdealDetector)
    plan = ox.FramePlan(1.0, 2)
    flux = rates([[[10.0]]])
    pedestal = np.float32(0.1)
    draw = detector.draw(
        jax.random.key(0),
        ox.Rates(BANDS, "electron", planet=flux.planet.astype(jnp.float32)),
        plan,
        offset=pedestal,
    )
    obs = bound(detector, np.asarray(draw), plan, pedestal=pedestal)
    assert np.isfinite(detector.log_prob(obs, flux))
    with pytest.raises(ValueError, match="pedestal"):
        bound(detector, [[[0.1]]], plan, pedestal=-0.9000000000000005)


def test_matching_offset_survives_a_jitted_observation():
    detector = make_detector(ox.PoissonDetector)
    plan = ox.FramePlan(1.0, 1)
    flux = rates([[[2.0]]])
    obs = bound(detector, [[[2.5]]], plan, pedestal=0.5)
    eager = detector.log_prob(obs, flux, offset=0.5)
    jitted = eqx.filter_jit(lambda o: detector.log_prob(o, flux, offset=0.5))(obs)
    assert float(eager) == float(jitted)


def test_count_binding_is_not_scored_as_a_continuous_measurement():
    count = make_detector(ox.IdealDetector)
    plan = ox.FramePlan(1.0, 1)
    obs = bound(count, [[[12.0]]], plan, pedestal=10.0)
    gaussian = make_detector(ox.GaussianDetector, read_noise_e_rms=1.0)
    with pytest.raises(ValueError, match="pedestal"):
        gaussian.log_prob(obs, rates([[[2.0]]]), offset=10.0)


def test_trial_wall_covers_pixel_scores_and_masked_exposures():
    detector = make_detector(ox.IdealDetector, (1, 2))
    plan = ox.FramePlan(1.0, 1)
    obs = bound(detector, [[[1.0, 1.0]]], plan)
    # The head's own word marks its own pixel; an upstream word marks all.
    pixels = detector.pixel_log_prob(obs, rates([[[-1.0, 2.0]]]))
    assert np.isneginf(np.asarray(pixels)[0, 0, 0])
    assert np.isfinite(np.asarray(pixels)[0, 0, 1])
    flagged_pixels = detector.pixel_log_prob(
        obs, ox.Rates(BANDS, "electron", planet=jnp.ones((1, 1, 2)), status=2)
    )
    assert np.all(np.isneginf(np.asarray(flagged_pixels)))
    masked = replace(obs, valid=jnp.zeros_like(obs.valid))
    flagged = ox.Rates(BANDS, "electron", planet=jnp.ones((1, 1, 2)), status=8)
    assert float(detector.log_prob(masked, flagged)) == -np.inf


def test_integer_rate_components_do_not_widen_a_float32_forward():
    one = jnp.ones((1, 1, 1), dtype=jnp.int32)
    flux = ox.Rates(
        BANDS,
        "electron",
        **{name: one for name in ox.Rates.component_names()},
    )
    detector, plan = canonical(
        (make_detector(ox.IdealDetector), ox.FramePlan(1.0, 1)), precision="float32"
    )
    mean, _ = detector.mean_and_variance(flux, plan)
    assert mean.dtype == jnp.float32


def test_fractional_pedestal_round_trip_and_masked_wall():
    detector = make_detector(ox.PoissonDetector, **detector_cases()[ox.PoissonDetector])
    plan = ox.FramePlan(1.0, 3)
    flux = rates([[[1.8]]])
    draw = detector.draw(jax.random.key(1), flux, plan, offset=0.5)
    obs = bound(detector, np.asarray(draw), plan, pedestal=0.5)
    assert np.isfinite(detector.log_prob(obs, flux))
    masked = replace(obs, valid=jnp.zeros_like(obs.valid))
    word = ox.Rates(BANDS, "electron", planet=flux.planet, status=4)
    assert float(detector.log_prob(masked, word)) == -np.inf
    assert int(detector.status(masked, word)) == 4


def test_nested_variance_needs_an_aperture_on_every_route():
    detector = make_detector(ox.GaussianDetector, read_noise_e_rms=1.0)
    plan = ox.FramePlan(1.0, 1)
    nested = ox.Rates(
        BANDS, "electron", planet=jnp.ones((1, 1, 1)), variance=rates([[[1.0]]])
    )
    obs = bound(detector, [[[1.0]]], plan)
    for call in (
        lambda: detector.mean_and_variance(nested, plan),
        lambda: detector.draw(jax.random.key(0), nested, plan),
        lambda: detector.log_prob(obs, nested),
    ):
        with pytest.raises(ValueError, match=r"variance|per-pixel"):
            call()
