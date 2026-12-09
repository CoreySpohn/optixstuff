"""Held-out field residuals and their effect on the suggested radius."""

import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_linear_remainder import _record

import optixstuff as ox


def _measure(precision, *, nan_holdout):
    """Measure a one-mode quadratic residual in opposite directions.

    Args:
        precision: Active floating-point dtype.
        nan_holdout: Whether the positive displacement gives a NaN field.

    Returns:
        Measured remainder record.
    """
    scale = jnp.ones(1, dtype=precision)

    def exact(eps):
        error = 0.25 * eps**2
        return jnp.where(eps > 0, jnp.nan, error) if nan_holdout else error

    return _record(scale, scale[None], scale).probe(
        exact,
        jnp.zeros_like,
        field_norm=1.0,
        tolerance=0.5,
        radii=jnp.array([0.5, 1.0], dtype=precision),
        n_probes=1,
        seed=42,  # Negative selection and positive holdout in both lanes.
    )


@vv.case("speckle-contract", "code-verification")
def test_nan_held_out_residual_rejects_suggested_radius(precision):
    """A NaN confined to the holdout must invalidate a passing candidate.

    Args:
        precision: Active floating-point dtype.
    """
    measured = _measure(precision, nan_holdout=True)
    np.testing.assert_array_equal(measured.probe_errors, [[0.0625, 0.25]])
    assert measured.suggested_radius == 0
    assert measured.exceedance_upper == 1
    assert measured.probe_status == ox.NONFINITE


def test_clean_probe_bytes(precision):
    """Preserve the dyadic probe results and the one-draw confidence limit.

    Args:
        precision: Active floating-point dtype.
    """
    measured = _measure(precision, nan_holdout=False)
    for value, expected in (
        (measured.probe_radii, [[0.5, 1.0]]),
        (measured.probe_errors, [[0.0625, 0.25]]),
        (measured.suggested_radius, 1.0),
        (measured.exceedance_upper, 0.95),
    ):
        assert value.tobytes() == np.asarray(expected, dtype=precision).tobytes()
    assert measured.probe_status == 0


def _measure_two_modes(exact, *, seed, n_probes, radii):
    scale = jnp.ones(2)
    return _record(scale, jnp.ones((2, 1)), scale).probe(
        exact,
        jnp.zeros_like,
        field_norm=1.0,
        tolerance=0.5,
        radii=jnp.asarray(radii),
        n_probes=n_probes,
        seed=seed,
    )


def test_probe_rejects_zero_radius():
    """Fails if a zero radius reaches residual checks instead of radius validation."""
    with pytest.raises(ValueError, match="radii"):
        _measure_two_modes(lambda eps: eps**2, seed=0, n_probes=2, radii=[0.0, 1.0])


def _directions(seed, n_probes):
    normal = jax.random.normal(jax.random.key(seed), (n_probes, 2))
    return normal / jnp.linalg.norm(normal, axis=-1, keepdims=True)


def _kinds(directions, region):
    return [int(region(d)) for d in directions]


def test_nonfinite_holdout_keeps_the_precision_floor_error():
    """A zero residual beside a NaN one still raises on the host.

    One held-out direction gives a NaN field and another a residual of exactly
    zero. The zero residual is below the precision floor at a passing radius,
    so the check must not be skipped because the other direction is nonfinite.
    """

    def region(eps):
        return jnp.where(eps[0] > 0.8 * jnp.linalg.norm(eps), 1, 0) + jnp.where(
            (eps[1] > 0.8 * jnp.linalg.norm(eps))
            & (eps[0] <= 0.8 * jnp.linalg.norm(eps)),
            2,
            0,
        )

    def exact(eps):
        kind = region(eps)
        quad = 0.25 * jnp.sum(eps**2) * jnp.ones(1)
        return jnp.where(kind == 1, jnp.nan, jnp.where(kind == 2, 0.0, quad))

    for seed in range(5000):
        first = _kinds(_directions(seed, 2), region)
        second = _kinds(_directions(seed + 1, 2), region)
        if first == [0, 0] and sorted(second) == [1, 2]:
            break
    else:
        raise AssertionError("no seed isolates the two holdout regions")
    with pytest.raises(ValueError, match="holdout residual"):
        _measure_two_modes(exact, seed=seed, n_probes=2, radii=[0.5, 1.0])


def test_nonfinite_selection_probes_set_the_status():
    """Fails if a NaN residual, an infinite probe radius or a NaN tolerance passes.

    Every measured radius giving NaN, or a physical probe radius that overflows,
    leaves a flagged record; a NaN tolerance is refused before probing.
    """

    def exact(eps):
        return jnp.where(jnp.all(eps == 0), 0.0, jnp.nan) * jnp.ones(1)

    measured = _measure_two_modes(exact, seed=3, n_probes=8, radii=[1.0])
    assert measured.suggested_radius == 0
    assert measured.exceedance_upper == 1
    assert measured.probe_status == ox.NONFINITE

    scale = jnp.full(2, jnp.finfo(jnp.ones(()).dtype).max / 2)
    record = _record(scale, jnp.ones((2, 1)), scale)
    options = dict(field_norm=1.0, radii=jnp.array([4.0]), n_probes=2, seed=0)
    overflowed = record.probe(
        lambda eps: jnp.full(1, 0.25), jnp.zeros_like, tolerance=0.5, **options
    )
    assert not np.isfinite(overflowed.probe_radii).all()
    assert overflowed.probe_status == ox.NONFINITE
    with pytest.raises(ValueError, match="tolerance"):
        record.probe(jnp.ones_like, jnp.zeros_like, tolerance=jnp.nan, **options)
