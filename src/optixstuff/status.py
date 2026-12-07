"""Bits of the signed int32 status word associated with one trial."""

import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array

INFEASIBLE_RATE = 1 << 0
HEAD_ACCURACY = 1 << 1
OUT_OF_CALIBRATION_DOMAIN = 1 << 2
OUT_OF_LINEAR_RANGE = 1 << 3
NONFINITE = 1 << 4
"""A NaN or infinite value reached the trial.

It is set instead of ``OUT_OF_LINEAR_RANGE`` when the input or the result of a
linear-range check is not finite: such a trial is broken, not merely far from
the expansion point, so relinearizing cannot recover it.
"""


def merge_status(*words: ArrayLike | None) -> Array:
    """Combine broadcast-compatible trial words by bitwise OR.

    Args:
        *words: Status scalars or arrays. None contributes no bits.

    Returns:
        The merged int32 array, or scalar zero when there are no words.
    """
    merged = jnp.zeros((), dtype=jnp.int32)
    for word in words:
        if word is not None:
            merged = merged | jnp.asarray(word, dtype=jnp.int32)
    return merged


def apply_status(value: ArrayLike, status: ArrayLike) -> Array:
    """Apply the trial wall to a value or array of values.

    Args:
        value: Score before applying status.
        status: Broadcast-compatible status word or words.

    Returns:
        The score where status is zero and negative infinity elsewhere.
    """
    usable = jnp.asarray(status) == 0
    safe = jnp.where(usable, value, 0)
    return jnp.where(usable, safe, -jnp.inf)
