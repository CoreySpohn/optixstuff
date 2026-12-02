"""Stored outputs of the two zero-extended table reads, in both lanes.

The reads are ``Detector.quantum_efficiency`` and ``Transmission.__call__``.
Each is evaluated on tables whose knots are exact in float32 and on tables
whose float64 knots are not, with queries on a dense grid, on every knot, one
representable step either side of every knot, outside the support, as a tuple,
as a scalar, in two dimensions and under ``jit``. The values were stored from
the private zero-extending interpolator that the reads used before they moved
to the shared interpolation module.

Bound. The Mac and the Linux runner both reproduce every key bit for bit (largest
Linux difference 0 in both lanes, from the first CI run of this file). Four times
zero is zero, which breaks on any library update that moves a last bit, so the
bound is the larger of that and four rounding operations at the stored peak:
``PeakUlps(4)``.

Regenerate one lane's values by running this file under that lane with
``OPTIXSTUFF_INTERP_REGEN=1``; the other lane's keys stay as they are.
"""

from pathlib import Path

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.testing import PeakUlps, stored_reference

import optixstuff as ox
from optixstuff.spectral import Transmission

STORED = Path(__file__).parent / "data" / "interp_zero_stored.npz"
REGEN = "OPTIXSTUFF_INTERP_REGEN"
# tol: algorithm, max(4 x the Linux maximum of 0, 4 ulps); see the docstring
BOUND = PeakUlps(4)
EXACT = np.array([400.0, 600.0, 800.0])
INEXACT = np.array([400.1, 450.7, 520.3, 700.123, 700.5])
VALUES = {3: [0.2, 0.8, 0.4], 5: [0.2, 0.8, 0.4, 0.9, 0.1]}


def _queries(knots, dtype):
    """Dense, on-knot and neighbouring-float queries in the working dtype."""
    lo, hi = knots[0] - 20.0, knots[-1] + 20.0
    on = np.asarray(knots, dtype)
    near = np.concatenate(
        [
            np.nextafter(on, dtype.type(-np.inf)),
            on,
            np.nextafter(on, dtype.type(np.inf)),
        ]
    )
    return np.sort(np.concatenate([np.linspace(lo, hi, 41).astype(dtype), near]))


def _reads(read, knots, dtype):
    """Evaluate one read on the query set in every input form."""
    queries = _queries(knots, dtype)
    jitted = eqx.filter_jit(lambda f, w: f(w))
    block = jnp.asarray(queries[: queries.size // 2 * 2].reshape(2, -1))
    return {
        "array": read(jnp.asarray(queries)),
        "jit": jitted(read, jnp.asarray(queries)),
        "block": read(block),
        "tuple": read(tuple(float(q) for q in queries[:7])),
        "scalar": read(float(queries[10])),
        "np": read(queries),
    }


def _detector_read(knots, dtype):
    detector = ox.Detector(
        pixel_scale_arcsec=0.01,
        shape=(1, 1),
        qe_curve=(knots, VALUES[len(knots)]),
    )
    return detector.quantum_efficiency


def _transmission_read(knots, dtype):
    return Transmission(knots, VALUES[len(knots)])


def test_zero_extended_reads_match_stored_values(precision):
    """Fails if either table read leaves the stored array by more than ``BOUND``."""
    values = {}
    for site, make in (("qe", _detector_read), ("trans", _transmission_read)):
        for label, knots in (("exact", EXACT), ("inexact", INEXACT)):
            read = make(knots, precision)
            for form, out in _reads(read, knots, precision).items():
                values[f"{site}/{label}/{form}"] = np.asarray(out)
    stored_reference(STORED, precision, values, BOUND, REGEN)
