"""Code verification of detector rate units and sampling metadata."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.precision import PrecisionError

from optixstuff import (
    HEAD_ACCURACY,
    INFEASIBLE_RATE,
    Band,
    Detector,
    FramePlan,
    IdealDetector,
    Observation,
    Quadrature,
    Rates,
    align_offset,
    diagonal_slopes,
    finish_status,
    prepare_rates,
)


@vv.case("detector-readout", "code-verification")
def test_statistics_require_band_integration(precision):
    """Truth is the band-integrated electron input contract and zero-count law.

    Unit rejection, finite score after integration, and the zero-variance
    score at zero counts are exact predicates.
    """
    quad = Quadrature.build((Band(500, 501),), order=2)
    rates = Rates(quad, "electron", planet=jnp.ones((1, 2)))
    detector = Detector(pixel_scale_arcsec=0.01, shape=(1, 1))
    plan = FramePlan(1.0, 1.0)
    observed = jnp.ones((1, 1, 1))
    observation = Observation(
        observed,
        jnp.ones_like(observed, dtype=bool),
        None,
        plan,
        "electron",
        "model",
        (),
        quad.bands,
    )
    for evaluate in (
        lambda r: detector.log_prob(observation, r),
        lambda r: detector.draw(jax.random.key(0), r, plan),
        lambda r: detector.mean_and_variance(r, plan),
        lambda r: detector.fisher_root(r, plan),
    ):
        with pytest.raises(ValueError, match="band-integrat"):
            evaluate(rates)
    # Unit errors take precedence even when a replaced leaf would fail flooring.
    malformed = eqx.tree_at(lambda r: r.thermal, rates, jnp.ones(3))
    with pytest.raises(ValueError, match="band-integrat"):
        detector.log_prob(observation, malformed)
    if precision == np.float32:
        with pytest.raises(PrecisionError, match="log density"):
            detector.log_prob(observation, rates.integrate())
        return
    score = detector.log_prob(observation, rates.integrate())
    assert score.shape == () and np.isfinite(score)
    ideal = IdealDetector(pixel_scale_arcsec=0.01, shape=(1, 1))
    zero = Rates(quad.bands, "electron")
    empty_counts = eqx.tree_at(
        lambda obs: obs.observed, observation, jnp.zeros_like(observed)
    )
    np.testing.assert_array_equal(ideal.log_prob(empty_counts, zero), 0.0)


@vv.case("detector-readout", "code-verification")
@pytest.mark.parametrize("carrier", ["electron", "photon"])
def test_floor_preserves_sampling(carrier):
    """Truth is the input carrier and quadrature of both aperture moments.

    Metadata, quadrature identity, and PyTree structure must agree exactly.
    """
    quad = Quadrature.build((Band(500, 550), Band(550, 600)), order=2)
    rates = Rates(quad, carrier, variance=Rates(quad, carrier))
    floored, _ = rates.floor()
    assert jax.tree.structure(floored) == jax.tree.structure(rates)
    for moment in (floored, floored.variance):
        assert moment.carrier == carrier and moment.spectral
        assert moment.quadrature is quad


@vv.case("detector-readout", "code-verification")
def test_floor_clips_small_negatives_and_flags_large_ones():
    """Truth is the floor law: clip at zero, flag below -1e-4 of the frame peak.

    A total within the tolerance is zero and unflagged; one beyond it is zero
    and flagged; the variance record flags too.
    """
    bands = (Band(500, 550),)
    planet = jnp.asarray([[100.0, -0.001, -0.5]])
    rates = Rates(bands, "electron", planet=planet)
    floored, bad = rates.floor()
    np.testing.assert_array_equal(floored.planet, [[100.0, 0.0, 0.0]])
    np.testing.assert_array_equal(bad, [[False, False, True]])
    other = Rates(bands, "electron", planet=planet, variance=rates)
    np.testing.assert_array_equal(other.floor()[1], bad)


@vv.case("detector-readout", "code-verification")
def test_rate_floor():
    """Exact algebra for cancellation, a strict floor and the slope at zero."""
    band = Band(500, 510)
    image = jnp.array([[[5000.0, -1.0, -2.0, 0.0]], [[1.0, 2.0, 3.0, 4.0]]])
    other = jnp.zeros_like(image).at[0, 0, 0].set(-5000.0)
    scored = jnp.ones_like(image, dtype=bool).at[1].set(False)

    def prepare(x):
        return prepare_rates(
            Rates((band, band), "electron", planet=x, thermal=other), scored=scored
        )

    result = prepare(image)
    np.testing.assert_array_equal(result.scale, [[[10000.0]], [[0.0]]])
    np.testing.assert_array_equal(result.raw_total[0], [[0.0, -1.0, -2.0, 0.0]])
    np.testing.assert_array_equal(result.total, 0.0)
    np.testing.assert_array_equal(result.active[0], [[True, False, False, True]])
    np.testing.assert_array_equal(result.status[0], [[0, 0, INFEASIBLE_RATE, 0]])
    _, slopes = diagonal_slopes(lambda x: prepare(x).total, image)
    np.testing.assert_array_equal(slopes, result.active)
    use, word = finish_status(result, jnp.where(scored, 0, 16), scored, HEAD_ACCURACY)
    assert not use.any() and word == INFEASIBLE_RATE | HEAD_ACCURACY
    with pytest.raises(ValueError, match="input_support"):
        prepare_rates(
            Rates((band,), "electron", planet=image[:1]), input_support=scored
        )


@vv.case("detector-readout", "code-verification")
def test_align_offset():
    """Band indexes the leading axis even for equal band and column counts."""
    shape = (2, 3, 2)
    values = jnp.asarray([1.0, 4.0])
    np.testing.assert_array_equal(
        align_offset(values, shape),
        np.broadcast_to(np.array([1.0, 4.0])[:, None, None], shape),
    )
    plane = jnp.arange(6.0).reshape(3, 2)
    np.testing.assert_array_equal(align_offset(plane, shape), jnp.stack((plane, plane)))
    with pytest.raises(ValueError, match="offset"):
        align_offset(values, (1, 3, 2))


@vv.case("detector-readout", "code-verification")
def test_uniform_draw_uses_the_detector_grid():
    """The same key gives identical pixels for a band rate and its full image."""
    bands = (Band(400.0, 500.0), Band(500.0, 600.0))
    detector = IdealDetector(pixel_scale_arcsec=0.1, shape=(3, 2))
    uniform = Rates(bands, "electron", planet=jnp.asarray([5.0, 11.0]))
    full = Rates(
        bands, "electron", planet=jnp.stack([jnp.full((3, 2), r) for r in (5.0, 11.0)])
    )
    key, plan = jax.random.key(31), FramePlan(1.0, 4)
    expected = detector.draw(key, full, plan)
    np.testing.assert_array_equal(detector.draw(key, uniform, plan), expected)
    pedestal = jnp.arange(6.0).reshape(3, 2)
    np.testing.assert_array_equal(
        detector.draw(key, uniform, plan, offset=pedestal), expected + pedestal
    )
    with pytest.raises(ValueError, match="offset"):
        detector.draw(key, uniform, plan, offset=jnp.zeros((4, 2)))


@vv.regression
def test_independent_preparation_parity():
    """Test-only copy of the old pointwise sum, peak, floor and trial reduction."""
    bands = (Band(400.0, 500.0), Band(500.0, 600.0))
    source = jnp.array([[[1.0, -0.125, 1e7]], [[3.0, -0.5, jnp.nan]]])
    sky = jnp.array([[[2048.0, 0.0, 0.0]], [[2.0, 0.0, 0.0]]])
    mask = jnp.array([[[True, True, False]], [[True, True, False]]])
    trial = Rates(bands, "electron", planet=source, local_zodi=sky)
    values = [jnp.where(mask, v, 0.0) for v in (source, sky)]
    old_sum = sum(values)
    old_scale = jnp.max(sum(jnp.abs(v) for v in values), axis=(1, 2), keepdims=True)
    bits = jnp.where(old_sum < -1e-4 * old_scale, jnp.int32(INFEASIBLE_RATE), 0)
    prepared = prepare_rates(trial, scored=mask)
    for actual, old in (
        (prepared.raw_total, old_sum),
        (prepared.scale, old_scale),
        (prepared.total, jnp.where(old_sum < 0, 0.0, old_sum)),
        (prepared.status, bits),
        (prepared.active, mask & (old_sum >= 0)),
    ):
        assert np.asarray(actual).tobytes() == np.asarray(old).tobytes()
    _, word = finish_status(prepared, 0, mask, HEAD_ACCURACY)
    assert word == (HEAD_ACCURACY | jnp.bitwise_or.reduce(bits, axis=None))
