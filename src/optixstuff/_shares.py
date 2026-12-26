"""The share of each sample inside closed loops of short lines and arcs.

By Green's theorem the area of a sample inside an outline is a sum over its edges: the
integral of ``clip(x, -1/2, 1/2) dy`` over the part of each edge with ``|y| < 1/2``,
with ``x`` and ``y`` counted from the middle of the sample. For a line and for an arc
of an ellipse it is closed. A piece of an edge no longer than two samples lies within
three by three of them. Everything to the right of it in a row changes by one number,
which a running sum along the row carries, so the cost is that of the pieces.

**Slopes.** A share changes by the velocity of the edge across itself, integrated along
the part of the edge inside the sample. This is the derivative that the rule below
gives. It has no part from the ends of a piece, because the next piece starts there, and
it stays finite where an arc touches the side of a sample. An edge that lies on a side
has another slope to its left than to its right. It then counts half in each of the two
samples, which is the mean of the two slopes and the limit of a central difference. The
contour of a raster of zeros and ones lies on the sides everywhere, so this is where a
fit of such a stop starts.
"""

import math
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

_CELLS = np.arange(3)
LONGEST_PX = 2.0  # of a piece along an axis, so that it stays within three samples

# (t - sin(t)) / t**3 in powers of t**2, for |t| up to pi / 2 and to 1e-19.
_CAP = tuple((-1) ** k / math.factorial(2 * k + 3) for k in range(10))


class Lines(NamedTuple):
    """Straight pieces, as (column, row) in samples.

    Attributes:
        start: Start of each piece, shape (M, 2).
        end: Its end, which is the start of the next piece of the loop.
    """

    start: Array
    end: Array


class Arcs(NamedTuple):
    """Pieces of circles that were moved, turned, stretched and sheared.

    Attributes:
        start: Start of each piece as (column, row) in samples, shape (M, 2).
        end: Its end.
        lean: The map of the radius to the middle of the piece, shape (M, 2).
        half: Half of the angle that the piece turned on its circle, in radians.
    """

    start: Array
    end: Array
    lean: Array
    half: Array


def _over(a, b, otherwise=0.0):
    """Return a / b, and another value where b is zero, with finite slopes."""
    return jnp.where(b == 0, otherwise, a / jnp.where(b == 0, 1.0, b))


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _line(start, end):
    """Integral of clip(x) dy along a line within ``|y| < 1/2``, and that of dy."""
    rise = end[1] - start[1]
    low, high = jnp.clip(start[1], -0.5, 0.5), jnp.clip(end[1], -0.5, 0.5)
    run = end[0] - start[0]
    ends = [start[0] + run * _over(y - start[1], rise) for y in (low, high)]
    left, right = jnp.minimum(*ends), jnp.maximum(*ends)
    width = right - left
    # The parts of the way that lie beyond the two sides of the sample.
    before = jnp.clip(_over(-0.5 - left, width), 0.0, 1.0)
    behind = jnp.clip(_over(right - 0.5, width), 0.0, 1.0)
    middle = (jnp.clip(left, -0.5, 0.5) + jnp.clip(right, -0.5, 0.5)) / 2
    mean = middle * (1 - before - behind) + (behind - before) / 2
    return (high - low) * mean, high - low


class _Conic(NamedTuple):
    """An arc as ``middle + across sin(t) - lean (1 - cos(t))`` for ``|t| < half``."""

    middle: Array
    across: Array
    lean: Array
    half: Array

    @classmethod
    def of(cls, start, end, lean, half):
        middle = (start + end) / 2 + lean * 2 * jnp.sin(half / 2) ** 2
        return cls(middle, _over(end - start, 2 * jnp.sin(half)), lean, half)

    def at(self, s):
        """The points at ``s = tan(t / 2)``, x and y in front."""
        scale = 2 * s / (1 + s * s)
        return tuple(
            m + scale * (b - s * a)
            for m, b, a in zip(self.middle, self.across, self.lean, strict=True)
        )

    def cuts(self):
        """Values of s, in order, at its ends and where it crosses the four sides."""
        limit = jnp.tan(self.half / 2)
        found = [-limit, limit]
        for axis in (0, 1):
            for side in (-0.5, 0.5):
                # c + 2 b s + (c - 2 lean) s**2 = 0, by the roots that lose no digits.
                c, b = self.middle[axis] - side, self.across[axis]
                a = c - 2 * self.lean[axis]
                square = b * b - a * c
                root = jnp.sqrt(jnp.where(square > 0, square, 1.0))
                q = -(b + jnp.where(b < 0, -root, root))
                for s in (_over(q, a, limit), _over(c, q, limit)):
                    s = jnp.where(square > 0, s, limit)
                    found.append(jnp.clip(s, -limit, limit))
        return jnp.sort(jnp.stack(found))


def _arc_parts(conic):
    """The parts of an arc between its cuts: their ends, and the point within each."""
    s = conic.cuts()
    low, high = s[:-1], s[1:]
    middle = conic.at((low + high) / 2)
    # A tangency is not a crossing. If it falls at the midpoint, classify
    # the interval at another interior point, for both area and velocity.
    beside = conic.at((3 * low + high) / 4)
    inside = tuple(
        jnp.where(jnp.abs(m) == 0.5, b, m) for m, b in zip(middle, beside, strict=True)
    )
    return low, high, inside


def _bulge(start, end, lean, half):
    """Integral of clip(x) dy along an arc, less that along its chord."""
    conic = _Conic.of(start, end, lean, half)
    low, high, (x, y) = _arc_parts(conic)
    (x0, y0), (x1, y1) = conic.at(low), conic.at(high)
    angle = 2 * (jnp.arctan(high) - jnp.arctan(low))
    cap = angle**3 * jnp.polyval(jnp.asarray(_CAP[::-1], angle.dtype), angle**2)
    inside = (x0 + x1) / 2 * (y1 - y0) + _cross(lean, conic.across) * cap / 2
    beside = jnp.where(x > 0, 0.5, -0.5) * (y1 - y0)
    whole = jnp.where(jnp.abs(x) < 0.5, inside, beside)
    return jnp.sum(jnp.where(jnp.abs(y) < 0.5, whole, 0.0)) - _line(start, end)[0]


def _line_slope(start, end, v0, v1):
    """Velocity of a line across itself, integrated within the sample."""
    enter, leave, weight = 0.0, 1.0, 1.0
    near = jnp.finfo(start.dtype).eps ** 0.5  # tol: algorithm, samples from a side
    for p, d in zip(start, end - start, strict=True):
        along = jnp.abs(d) <= near
        way = jnp.where(along, 1.0, d)
        a, b = (-0.5 - p) / way, (0.5 - p) / way
        enter = jnp.maximum(enter, jnp.where(along, 0.0, jnp.minimum(a, b)))
        leave = jnp.minimum(leave, jnp.where(along, 1.0, jnp.maximum(a, b)))
        # Within on both sides of the edge, or on one of them if it lies on a side.
        inside = (jnp.abs(p) < 0.5 + near) + (jnp.abs(p) < 0.5 - near).astype(int)
        weight = weight * jnp.where(along, inside / 2, 1.0)
    share = weight * jnp.maximum(leave - enter, 0.0)
    velocity = v0 + (v1 - v0) * (enter + leave) / 2
    return share * _cross(velocity, end - start)


def _arc_slope(piece, moves):
    """Velocity of an arc across itself, integrated within the sample."""
    conic, moved = jax.jvp(_Conic.of, piece, moves)
    low, high, (x, y) = _arc_parts(conic)
    inside = (jnp.abs(x) < 0.5) & (jnp.abs(y) < 0.5)
    middle, turn = jnp.arctan(low) + jnp.arctan(high), jnp.arctan(high)
    turn = 2 * (turn - jnp.arctan(low))
    a, b = conic.lean, conic.across
    # The velocity at a fixed angle: drift + da cos + db sin, and dx = (b cos - a sin).
    drift, da, db = moved.middle - moved.lean, moved.lean, moved.across
    chord = 2 * jnp.sin(turn / 2)
    cos, sin = jnp.cos(middle) * chord, jnp.sin(middle) * chord
    even, odd = jnp.cos(2 * middle) * jnp.sin(turn), jnp.sin(2 * middle) * jnp.sin(turn)
    flow = (
        _cross(drift, b) * cos
        - _cross(drift, a) * sin
        + _cross(da, b) * (turn + even) / 2
        - _cross(db, a) * (turn - even) / 2
        + (_cross(db, b) - _cross(da, a)) * odd / 2
    )
    return jnp.sum(jnp.where(inside, flow, 0.0))


def _around(start, end):
    """The first of the three by three samples around each piece, (column, row)."""
    middle = jax.lax.stop_gradient((start + end) / 2)
    return jnp.round(middle).astype(jnp.int32) - 1


def _each_cell(function, points, others=()):
    """Evaluate a function of points and others for the nine samples of each piece."""
    first = _around(points[0], points[1])

    def cell(first, points, others, row, column):
        middle = (first + jnp.stack((column, row))).astype(points[0].dtype)
        return function(*(p - middle for p in points), *others)

    over = jax.vmap(cell, (None, None, None, None, 0))
    over = jax.vmap(jax.vmap(over, (None, None, None, 0, None)), (0, 0, 0, None, None))
    return first, over(first, points, others, jnp.asarray(_CELLS), jnp.asarray(_CELLS))


def _add(total, first, values):
    """Add values (M, 3, K) from the given first (column, row) on, dropping the rest."""
    ny, nx = total.shape
    row = first[:, 1, None, None] + _CELLS[:, None]
    column = first[:, 0, None, None] + np.arange(values.shape[2])
    # A negative index would count from the end.
    row, column = jnp.where(row < 0, ny, row), jnp.where(column < 0, nx, column)
    return total.at[row, column].add(values, mode="drop")


@partial(jax.custom_jvp, nondiff_argnums=(2,))
def shares(lines: Lines, arcs: Arcs, shape: tuple[int, int]) -> Array:
    """Return the area of each sample inside loops that run counterclockwise.

    Args:
        lines: The straight pieces of all loops.
        arcs: Their curved pieces.
        shape: Shape (ny, nx) of the grid. What lies beyond it is left out.

    Returns:
        Areas in samples: one inside a loop, minus one inside a clockwise one, and sums
        of them where loops overlap. All are NaN if a piece is longer than
        ``LONGEST_PX`` along an axis.
    """
    start = jnp.concatenate((lines.start, arcs.start))
    end = jnp.concatenate((lines.end, arcs.end))
    first, (along, rise) = _each_cell(_line, (start, end))
    total = jnp.zeros(shape, start.dtype)
    # What lies left of a piece has lost nothing, and what lies right of it its rise.
    beyond = jnp.stack((jnp.maximum(first[:, 0] + 3, 0), first[:, 1]), axis=1)
    total = jnp.cumsum(_add(total, beyond, -rise[..., :1]), axis=1)
    total = _add(total, first, along - rise / 2)
    if arcs.half.size:
        total = _add(total, *_each_cell(_bulge, (arcs.start, arcs.end), arcs[2:]))
    fits = jnp.max(jnp.abs(end - start)) <= LONGEST_PX
    return jnp.where(fits, total, jnp.nan)


@shares.defjvp
def _shares_jvp(shape, primals, tangents):
    (lines, arcs), (moved_lines, moved_arcs) = primals, tangents
    slope = jnp.zeros(shape, lines.start.dtype)
    if lines.start.size:
        slope = _add(slope, *_each_cell(_line_slope, lines, moved_lines))
    if arcs.half.size:

        def one(start, end, lean, half, *moves):
            return _arc_slope((start, end, lean, half), moves)

        found = _each_cell(one, arcs[:2], (*arcs[2:], *moved_arcs))
        slope = _add(slope, *found)
    return shares(lines, arcs, shape), slope
