"""What the wavefront of a telescope has done, as somebody worked it out.

A thermal run, a loop that held a dark hole or a drawn random walk gives the modes of
the wavefront at some times. ``WavefrontHistory`` holds such a table and gives what an
optic takes, the mean and the scatter over a window of time::

    history = WavefrontHistory(modes, start_s + times_s, coefficients_nm, held="linear")
    history.over(start_s, stop_s)          # a Wavefront

``Telescope.history`` of ``coronagraphoto`` is where a camera reads it. What is not
known about the wavefront is another fact, a ``priorities.Process``.
"""

from collections.abc import Iterable
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, is_concrete, require_range
from hwoutils.numerics import roundoff, safe_sqrt
from hwoutils.precision import require_float64
from jaxtyping import Array, ArrayLike
from priorities import Gaussian

from optixstuff.light import Wavefront

__all__ = ["WavefrontHistory"]


class WavefrontHistory(eqx.Module):
    """Named modes of a wavefront against time, known and not drawn.

    **Between two samples the light lies on a line, and not the modes.** An exposure
    shows the mean of light, which is quadratic in the modes. A line between two sets of
    modes passes too close to their mean and loses light at every step. A mode loses 6
    percent of its light with 10 samples in a turn, 33 percent with 4, and 21 percent if
    it wanders and forgets within a step. A line between the two amounts of light is
    right on average in all of these cases. It gives a window the weighted mean of its
    samples, in the modes and in their products, so two halves of a window add up to the
    whole.

    **Is it fine enough?** Play every second sample. The change is about what the gaps
    may hide. An exposure that is short against the gaps sees one instant, and may
    differ from the truth by as much as two neighboring samples do.

    **For a fit** three numbers change the table as a whole: ``scale``, ``offset_nm``
    and ``shift_s``. A table that means what it says has 1, 0 and 0. At any time the
    modes are ``offset_nm + scale * table(time - shift_s)``.

    Attributes:
        names: Names of the modes, as the optics have them.
        times_s: Times in seconds from the epoch of the scene, like the start of an
            exposure. They grow. With ``held="linear"`` one for each row, and with
            ``held="bins"`` the edges of the bins, one more than rows.
        nm: The modes in nm, shape ``(rows, M)``. They add to the optics' own.
        held: What a row is, which has to be said. ``"linear"``: the wavefront at an
            instant. ``"bins"``: it holds from one edge to the next, as the steps of a
            mirror do, and as the frames of a video that are means.
        scale: Factor on the table, one number.
        offset_nm: What is added to each mode, shape ``(M,)``.
        shift_s: How much later all of it happened, one number.
    """

    names: tuple[str, ...] = eqx.field(static=True)
    times_s: Array
    nm: Array
    held: Literal["linear", "bins"] = eqx.field(static=True)
    scale: Array
    offset_nm: Array
    shift_s: Array

    def __init__(
        self,
        names: Iterable[str],
        times_s: ArrayLike,
        nm: ArrayLike,
        held: Literal["linear", "bins"] | None = None,
        *,
        scale: ArrayLike = 1.0,
        offset_nm: ArrayLike = 0.0,
        shift_s: ArrayLike = 0.0,
    ):
        """Store a table.

        Args:
            names: Names of the modes.
            times_s: Times in seconds from the epoch of the scene.
            nm: One row per time or bin, one column per mode.
            held: ``"linear"`` or ``"bins"``.
            scale: Factor on the table.
            offset_nm: What is added to each mode, broadcast to them.
            shift_s: How much later it happened.
        """
        self.names, self.held = tuple(names), held
        self.times_s, self.nm = as_float_leaf(times_s), as_float_leaf(nm)
        self.scale, self.shift_s = as_float_leaf(scale), as_float_leaf(shift_s)
        self.offset_nm = jnp.broadcast_to(as_float_leaf(offset_nm), (len(self.names),))

    def __check_init__(self):
        """Refuse a table whose rows, times and names do not belong together."""
        if self.held not in ("linear", "bins"):
            raise ValueError(
                f"held is {self.held!r}: say what a row of the history is, "
                'held="linear" for the wavefront at an instant, or held="bins" for one '
                "that holds from one time to the next, with one more time than rows"
            )
        if len(set(self.names)) < len(self.names):
            raise ValueError(f"the mode names {self.names} repeat")
        rows = self.times_s.size - (self.held == "bins")
        if self.times_s.ndim != 1 or rows < 1 or self.times_s.size < 2:
            raise ValueError("a history needs at least two times, in one row")
        if self.nm.shape != (rows, len(self.names)):
            raise ValueError(
                f'a history with held="{self.held}" and {self.times_s.size} times has '
                f"the shape {(rows, len(self.names))}, one row per "
                f"{'time' if self.held == 'linear' else 'bin'} and one column per "
                f"mode, got {self.nm.shape}"
            )
        if self.scale.shape != () or self.shift_s.shape != ():
            raise ValueError("scale and shift_s are one number each")
        require_float64("a history", self)
        for name in ("times_s", "nm", "scale", "offset_nm", "shift_s"):
            require_range(f"{name} of a history", getattr(self, name))
        if is_concrete(self.times_s) and np.any(np.diff(self.times_s) <= 0):
            raise ValueError("the times of a history have to grow")

    def covers(self, start_s: ArrayLike, stop_s: ArrayLike) -> Array:
        """Say whether the table holds all of a window, up to rounding.

        It holds none that ends before it starts.
        """
        first, last = self.times_s[0] + self.shift_s, self.times_s[-1] + self.shift_s
        room = roundoff(jnp.maximum(jnp.abs(first), jnp.abs(last)), n_ops=4)
        inside = (start_s >= first - room) & (stop_s <= last + room)
        return inside & (start_s <= stop_s)

    def require_covers(self, start_s: ArrayLike, stop_s: ArrayLike, what: str) -> None:
        """Refuse a window that the table does not hold, where the times are known.

        Args:
            start_s: Start of the window.
            stop_s: Its end.
            what: What the window is, for the message.
        """
        if not is_concrete((self, start_s, stop_s)) or self.covers(start_s, stop_s):
            return
        first, last = (
            float(t + self.shift_s) for t in self.times_s[jnp.array([0, -1])]
        )
        raise ValueError(
            f"{what} lasts from {float(start_s):.6g} to {float(stop_s):.6g} s, and the "
            f"history of the wavefront from {first:.6g} to {last:.6g} s"
        )

    def _shares(self, start_s, stop_s) -> Array:
        """Return the weight of each row in the mean over a window, or at an instant."""
        times, gaps = self.times_s, jnp.diff(self.times_s)
        rows = jnp.zeros(len(self.nm))

        time_s = jnp.clip(start_s - self.shift_s, times[0], times[-1])
        k = jnp.clip(
            jnp.searchsorted(times, time_s, side="right") - 1, 0, gaps.size - 1
        )
        way = 0.0 if self.held == "bins" else (time_s - times[k]) / gaps[k]
        now = rows.at[k].set(1.0 - way)
        if self.held == "linear":
            now = now.at[k + 1].set(way)
        # Integrate each linear weight at the midpoint of the overlap. Subtracting
        # two large cumulative integrals loses short exposures late in a gap.
        left = jnp.clip(start_s - self.shift_s, times[:-1], times[1:])
        right = jnp.clip(stop_s - self.shift_s, times[:-1], times[1:])
        length = right - left
        length_s = jnp.sum(length)
        some = length_s > 0
        part = length / jnp.where(some, length_s, 1.0)
        if self.held == "linear":
            way = ((left - times[:-1]) + (right - times[:-1])) / (2 * gaps)
            falls = rows.at[:-1].set(part * (1 - way))
            part = falls.at[1:].add(part * way)
        return jnp.where(some, part, now)

    def over(self, start_s: ArrayLike, stop_s: ArrayLike) -> Wavefront:
        """Return the wavefront of a window of time, as an optic takes it.

        For a field that is linear in the modes the light of the window follows from the
        mean and the scatter alone, whatever the path was. An optic that is not linear
        takes the scatter for a normal one.

        Args:
            start_s: Start of the window, in the seconds of ``times_s``.
            stop_s: Its end. The start again gives one instant.

        Returns:
            The mean of each mode, and a root of the scatter inside the window. All of
            it is NaN for a window that the table does not hold.
        """
        return _over(self, as_float_leaf(start_s), as_float_leaf(stop_s))

    def _over(self, start_s, stop_s) -> Wavefront:
        share, table = self._shares(start_s, stop_s), self.nm
        mean = share @ table
        root = safe_sqrt(jnp.maximum(share, 0))
        around = Gaussian(self.names, mean, (root[:, None] * (table - mean)).T)
        # Compress before scaling. At zero scale a factorization of the
        # scaled table loses the curvature of the light in that scale.
        spread = self.scale * around.select(self.names).root
        mean = self.offset_nm + self.scale * mean
        known = self.covers(start_s, stop_s)
        mean, spread = (jnp.where(known, x, jnp.nan) for x in (mean, spread))
        return Wavefront(self.names, mean, spread)


# By hand each operation is a program of its own, ninety for one window. Inside of
# another program nothing changes.
_over = eqx.filter_jit(WavefrontHistory._over, inline=jax.Inline.JAX_EARLY)
