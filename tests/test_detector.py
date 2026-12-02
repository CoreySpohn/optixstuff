"""Code verification of detector rate units and sampling metadata."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.precision import PrecisionError

from optixstuff import Band, Detector, FramePlan, Quadrature, Rates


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
    for evaluate in (
        lambda r: detector.log_prob(0, r, plan),
        lambda r: detector.draw(jax.random.key(0), r, plan),
        lambda r: detector.mean_and_variance(r, plan),
        lambda r: detector.fisher_root(r, plan),
    ):
        with pytest.raises(ValueError, match="band-integrat"):
            evaluate(rates)
    # Unit errors take precedence even when a replaced leaf would fail flooring.
    malformed = eqx.tree_at(lambda r: r.thermal, rates, jnp.ones(3))
    with pytest.raises(ValueError, match="band-integrat"):
        detector.log_prob(0, malformed, plan)
    if precision == np.float32:
        with pytest.raises(PrecisionError, match="log density"):
            detector.log_prob(1, rates.integrate(), plan)
        return
    score = detector.log_prob(1, rates.integrate(), plan)
    assert score.shape == (1,) and np.isfinite(score).all()
    zero = Rates(quad.bands, "electron")
    np.testing.assert_array_equal(detector.log_prob(0, zero, plan), [0.0])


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
