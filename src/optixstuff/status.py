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
"""

from typing import Literal

import jax.numpy as jnp
import numpy as np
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
NO_LINEAR_BOUND = 1 << 5
"""A linear model with no remainder bound was used.

Set by a response with no remainder record, a record that is neither exact
nor bounded, or a linearization without a record. ``OUT_OF_LINEAR_RANGE``
means a bound exists and the displacement exceeds it, which a smaller step or
a rebuild can cure; no step and no rebuild cures this bit.
"""

UNVERIFIED_BITS = OUT_OF_CALIBRATION_DOMAIN | OUT_OF_LINEAR_RANGE | NO_LINEAR_BOUND
"""Bits of a finite model number whose accuracy is not certified."""

LINEAR_BITS = OUT_OF_LINEAR_RANGE | NO_LINEAR_BOUND
"""Bits that an exact check of the forward model can replace."""

_NAMES = (
    ("INFEASIBLE_RATE", INFEASIBLE_RATE),
    ("HEAD_ACCURACY", HEAD_ACCURACY),
    ("OUT_OF_CALIBRATION_DOMAIN", OUT_OF_CALIBRATION_DOMAIN),
    ("OUT_OF_LINEAR_RANGE", OUT_OF_LINEAR_RANGE),
    ("NONFINITE", NONFINITE),
    ("NO_LINEAR_BOUND", NO_LINEAR_BOUND),
)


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


def status_names(status: int) -> tuple[str, ...]:
    """Name the bits set in one concrete word, on the host.

    Args:
        status: One int32 word, a Python integer or a concrete scalar array.

    Returns:
        The names of the set bits in bit order, with ``"bit <n>"`` for a bit
        this module does not name.

    Raises:
        ValueError: If ``status`` is not a scalar.
    """
    if np.ndim(status):
        raise ValueError("status_names reads one scalar word")
    word = int(np.asarray(status))
    names = dict((value, name) for name, value in _NAMES)
    return tuple(
        names.get(1 << bit, f"bit {bit}") for bit in range(32) if word & (1 << bit)
    )
