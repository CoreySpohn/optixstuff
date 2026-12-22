"""Bits of the signed int32 status word associated with one trial.

The bits fall into two classes. An unverified bit (``UNVERIFIED_BITS``) marks
a finite number of the stated model whose accuracy is not certified: the
read lies outside a calibration domain, a linear model is used beyond its
bound, or a linear model has no bound at all. Every other bit is fatal: the
result is not a number of the model. A bit added later is fatal until it is
named in ``UNVERIFIED_BITS``.

The detector scores wall on any bit: ``log_prob`` and ``pixel_log_prob``
give negative infinity on the valid pixels, and ``information`` carries the
word for its consumer. The calculators that reduce rates to a number without
the word (``snr`` and ``exposure_time`` here) take a keyword-only
``unverified`` policy, ``"reject"`` by default, and read it through
:func:`status_ok`.

The bits are those of ``hwoutils.status``, the register of all libraries. Two of them
need more words. ``NONFINITE`` is set instead of ``OUT_OF_LINEAR_RANGE`` when the
input or the result of a linear-range check is not finite: such a trial is broken,
not merely far from the expansion point, so relinearizing cannot recover it.
``NO_LINEAR_BOUND`` is set by a response with no remainder record, a record that is
neither exact nor bounded, or a linearization without a record. A smaller step or a
rebuild can cure ``OUT_OF_LINEAR_RANGE``, where a bound exists and the displacement
exceeds it. Nothing cures ``NO_LINEAR_BOUND``.
"""

from typing import Literal

import jax.numpy as jnp
from hwoutils.status import (
    HEAD_ACCURACY,
    INFEASIBLE_RATE,
    NO_LINEAR_BOUND,
    NONFINITE,
    OUT_OF_CALIBRATION_DOMAIN,
    OUT_OF_LINEAR_RANGE,
    status_names,
)
from jax.typing import ArrayLike
from jaxtyping import Array

__all__ = [
    "HEAD_ACCURACY",
    "INFEASIBLE_RATE",
    "LINEAR_BITS",
    "NONFINITE",
    "NO_LINEAR_BOUND",
    "OUT_OF_CALIBRATION_DOMAIN",
    "OUT_OF_LINEAR_RANGE",
    "UNVERIFIED_BITS",
    "apply_status",
    "merge_status",
    "status_names",
    "status_ok",
]

UNVERIFIED_BITS = OUT_OF_CALIBRATION_DOMAIN | OUT_OF_LINEAR_RANGE | NO_LINEAR_BOUND
"""Bits of a finite model number whose accuracy is not certified."""

LINEAR_BITS = OUT_OF_LINEAR_RANGE | NO_LINEAR_BOUND
"""Bits that an exact check of the forward model can replace."""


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


def status_ok(
    status: ArrayLike, *, unverified: Literal["reject", "allow"] = "reject"
) -> Array:
    """Return where a trial word admits a result under the unverified policy.

    Under ``"reject"`` only a zero word is admitted. Under ``"allow"`` the
    unverified bits (``UNVERIFIED_BITS``) are admitted too, and any other bit
    still is not. The policy is a Python string, static under ``jit``.

    Args:
        status: Int32 word or words.
        unverified: ``"reject"`` or ``"allow"``, keyword-only.

    Returns:
        Boolean array of the shape of ``status``.

    Raises:
        ValueError: If ``unverified`` is neither ``"reject"`` nor ``"allow"``.
    """
    word = jnp.asarray(status, dtype=jnp.int32)
    if isinstance(unverified, str) and unverified == "reject":
        return word == 0
    if isinstance(unverified, str) and unverified == "allow":
        return (word & ~UNVERIFIED_BITS) == 0
    raise ValueError(f'unverified must be "reject" or "allow", got {unverified!r}')
