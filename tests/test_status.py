"""Trial status through the detector frame, integration and policy checks."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import make_telescope
from test_detector_head_support import BANDS

import optixstuff as ox
from optixstuff import status as status_module
from optixstuff.linear_remainder import OUT_OF_LINEAR_RANGE


def _selected():
    detector = ox.GaussianDetector(pixel_scale_arcsec=0.1, shape=(1, 3))
    instrument = ox.Instrument("imager", detector=detector)
    return ox.Observatory(make_telescope(), (instrument,)).select("imager")


def _array(value, precision):
    return jnp.asarray(value, dtype=precision)


def _rates(precision, *, stellar_factor=1, **kwargs):
    return ox.Rates(
        BANDS,
        "electron",
        planet=_array([[[1, 2, 4]]], precision),
        star_leakage=stellar_factor * _array([[[10, 20, 40]]], precision),
        local_zodi=_array([[[8, 4, 2]]], precision),
        exozodi=_array([[[4, 8, 16]]], precision),
        thermal=_array([[[2, 4, 8]]], precision),
        field_sources=_array([[[16, 8, 4]]], precision),
        **kwargs,
    )


@vv.case("detector-readout", "code-verification")
def test_status_word_plumbing(precision):
    """Fails if trial bits are renumbered, overlap or disappear across rate routes.

    Args:
        precision: Active floating-point dtype.
    """
    bits = (
        ox.INFEASIBLE_RATE,
        ox.HEAD_ACCURACY,
        ox.OUT_OF_CALIBRATION_DOMAIN,
        ox.OUT_OF_LINEAR_RANGE,
        ox.NONFINITE,
        ox.NO_LINEAR_BOUND,
    )
    assert bits == (1, 2, 4, 8, 16, 32)
    assert OUT_OF_LINEAR_RANGE == ox.OUT_OF_LINEAR_RANGE
    assert all(a & b == 0 for index, a in enumerate(bits) for b in bits[index + 1 :])
    nodes = _array([[450, 500]], precision)
    quad = ox.Quadrature(BANDS, nodes, jnp.ones_like(nodes))
    rates = ox.Rates(
        quad, "photon", planet=jnp.ones_like(nodes), status=bits[1] | bits[3]
    )
    integrated = rates.integrate()
    assert integrated.status == 10
    assert integrated.floor()[0].status == 10
    assert _selected().detector.electrons(rates).status == 10
    existing = _rates(precision, status=10)
    assert _selected().detector_frame(existing).status == 10


@vv.case("detector-readout", "code-verification")
def test_merge_status_broadcasts():
    """Fails if repeated bits add, None contributes, or array words do not broadcast."""
    merged = ox.merge_status(jnp.asarray([[1], [2]]), None, jnp.asarray([1, 4, 8]))
    assert merged.dtype == jnp.int32
    np.testing.assert_array_equal(merged, [[1, 5, 9], [3, 6, 10]])
    np.testing.assert_array_equal(ox.merge_status(), np.int32(0))


def _named_bits():
    """Every single-bit constant the status module names."""
    return {
        name: value
        for name, value in vars(status_module).items()
        if name.isupper()
        and isinstance(value, int)
        and value > 0
        and value & (value - 1) == 0
    }


def test_status_bits_are_classified():
    """Fails if a bit changes class, the classes overlap, or a new bit is not fatal.

    The unverified class is exactly the calibration-domain and the two linear
    bits; every other named bit, and a bit no one has named yet, is fatal, so
    ``status_ok`` refuses it under either policy. ``status_names`` names each
    set bit in order. Exact.
    """
    named = _named_bits()
    assert set(named) == {
        "INFEASIBLE_RATE",
        "HEAD_ACCURACY",
        "OUT_OF_CALIBRATION_DOMAIN",
        "OUT_OF_LINEAR_RANGE",
        "NONFINITE",
        "NO_LINEAR_BOUND",
    }
    unverified = {"OUT_OF_CALIBRATION_DOMAIN", "OUT_OF_LINEAR_RANGE", "NO_LINEAR_BOUND"}
    assert ox.LINEAR_BITS == ox.OUT_OF_LINEAR_RANGE | ox.NO_LINEAR_BOUND
    assert ox.LINEAR_BITS & ~ox.UNVERIFIED_BITS == 0
    for name, bit in named.items():
        assert bool(bit & ox.UNVERIFIED_BITS) == (name in unverified), name
        assert bool(ox.status_ok(bit, unverified="allow")) == (name in unverified)
        assert not ox.status_ok(bit)
        assert ox.status_names(bit) == (name,)
    unnamed = 1 << 30
    assert unnamed & ox.UNVERIFIED_BITS == 0
    assert not ox.status_ok(unnamed, unverified="allow")
    assert ox.status_names(unnamed | ox.NO_LINEAR_BOUND | ox.HEAD_ACCURACY) == (
        "HEAD_ACCURACY",
        "NO_LINEAR_BOUND",
        "bit 30",
    )
    assert ox.status_names(0) == ()
    with pytest.raises(ValueError, match="scalar"):
        ox.status_names(jnp.zeros(2, dtype=jnp.int32))


def test_status_ok_truth_table():
    """Fails if a policy admits a fatal bit or refuses an unverified-only word.

    Evaluated under ``jit(vmap)`` so each lane carries its own word; a
    misspelled policy raises. Exact.
    """
    words = jnp.asarray(
        [
            0,
            ox.NO_LINEAR_BOUND,
            ox.OUT_OF_LINEAR_RANGE | ox.OUT_OF_CALIBRATION_DOMAIN,
            ox.NONFINITE,
            ox.NO_LINEAR_BOUND | ox.NONFINITE,
            ox.INFEASIBLE_RATE,
            ox.HEAD_ACCURACY,
        ],
        dtype=jnp.int32,
    )
    expected = {
        "reject": [True, False, False, False, False, False, False],
        "allow": [True, True, True, False, False, False, False],
    }
    for policy, table in expected.items():
        check = jax.jit(jax.vmap(lambda w, p=policy: ox.status_ok(w, unverified=p)))
        np.testing.assert_array_equal(check(words), table)
    with pytest.raises(ValueError, match="unverified"):
        ox.status_ok(words, unverified="ignore")


@vv.case("detector-readout", "code-verification")
def test_variance_status_merges_distinct_upstream_words(precision):
    """Fails if a rebuild keeps only one of two different upstream words.

    The top-level and the variance words are set after construction, so the
    expected OR is not already present in the input.

    Args:
        precision: Active floating-point dtype.
    """
    rates = _rates(precision, variance=_rates(precision))
    rates = eqx.tree_at(
        lambda item: (item.status, item.variance.status),
        rates,
        (jnp.int32(ox.OUT_OF_LINEAR_RANGE), jnp.int32(ox.HEAD_ACCURACY)),
        is_leaf=lambda x: x is None or isinstance(x, int),
    )
    assert rates.status == ox.OUT_OF_LINEAR_RANGE
    view = _selected()
    out = view.detector_frame(rates)
    assert out.status == ox.OUT_OF_LINEAR_RANGE | ox.HEAD_ACCURACY
