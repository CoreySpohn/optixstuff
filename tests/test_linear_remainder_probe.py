"""Held-out field residuals and their effect on the suggested radius."""

import ineedvalidation as vv
import jax.numpy as jnp
import numpy as np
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

    return ox.measure_remainder(
        exact,
        jnp.zeros_like,
        scale=scale,
        field_norm=1.0,
        tolerance=0.5,
        radii=jnp.array([0.5, 1.0], dtype=precision),
        n_probes=1,
        seed=42,  # Negative selection and positive holdout in both lanes.
        record=_record(scale, scale[None], scale),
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
    assert measured.probe_status == ox.OUT_OF_LINEAR_RANGE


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
