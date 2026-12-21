"""Affine placement charts and closed outlines in physical units.

A ``Placement`` is a small affine chart about a declared physical pivot. An
``Outline`` is a closed boundary in a named frame and unit. Neither knows a
sample grid: a renderer reads the boundary through ``Outline.boundary``.
"""

from __future__ import annotations

import math
from types import MappingProxyType
from typing import NamedTuple

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import HostTable, as_float_leaf
from hwoutils.provenance import stamp_tree
from jax.typing import ArrayLike
from jaxtyping import Array

_SERIES_R2 = 1e-2
_TANGENT_TOL = 1e-9  # tol: algorithm, sine of the tangent junction angle
_CLOSE_TOL = 1e-9  # tol: algorithm, float64 slack of authored loop coordinates


def _hyperbolic_pair(r2: Array) -> tuple[Array, Array]:
    """Return cosh(r) and sinh(r) / r as smooth functions of r squared."""
    small = r2 < _SERIES_R2
    series = jnp.where(small, r2, 0.0)
    cosh_series = 1 + series * (
        1 / 2 + series * (1 / 24 + series * (1 / 720 + series / 40320))
    )
    sinhc_series = 1 + series * (
        1 / 6 + series * (1 / 120 + series * (1 / 5040 + series / 362880))
    )
    radius = jnp.sqrt(jnp.where(small, 1.0, r2))
    return (
        jnp.where(small, cosh_series, jnp.cosh(radius)),
        jnp.where(small, sinhc_series, jnp.sinh(radius) / radius),
    )


def _same(a, b) -> bool:
    return bool(np.allclose(a, b, rtol=0, atol=_CLOSE_TOL))


def _slack(radius: float) -> float:
    return _CLOSE_TOL * max(radius, 1.0)


def _host_pair(value: ArrayLike, name: str) -> HostTable:
    table = HostTable(value)
    if table.shape != (2,):
        raise ValueError(f"{name} must have shape (2,), got {table.shape}")
    return table


COORDINATES = (
    "shift_x",
    "shift_y",
    "clock",
    "log_magnification",
    "shear_xx",
    "shear_xy",
)

# The ``Placement`` leaf that holds each coordinate, so a list of qualified
# coordinate names (``AbstractObservationOptics.placement_qualified``) maps to
# the leaf paths a fit may free.
COORDINATE_LEAVES = MappingProxyType(
    {
        "shift_x": "shift_m",
        "shift_y": "shift_m",
        "clock": "clock_rad",
        "log_magnification": "log_magnification",
        "shear_xx": "shear",
        "shear_xy": "shear",
    }
)


class Placement(eqx.Module):
    """Affine map of a pupil-plane frame, in meters, about a static pivot.

    A point ``u`` maps to ``x = c + t + R(clock) exp(S) (u - c)`` with pivot
    ``c``, shift ``t``, and ``S = log_magnification * I + G`` where ``G`` is
    the trace-free symmetric matrix of the two shears. The order is fixed:
    shear and magnification act first, then the clock rotation, then the shift.
    The clock is positive from +x toward +y in the named frame. As with
    image registration, a positive x shift moves the part toward larger
    columns on a regular grid. Inverse sampling subtracts that shift.

    Attributes:
        shift_m: Active (x, y) displacement in meters, shape (2,).
        clock_rad: Rotation about the pivot in radians.
        log_magnification: Natural log of the isotropic magnification.
        shear: The two entries (xx, xy) of the trace-free symmetric part of S.
        pivot_m: Static pivot in meters, shape (2,).
        frame: Name of the plane frame the coordinates live in.
    """

    shift_m: Array = eqx.field(
        default=(0.0, 0.0), converter=as_float_leaf, kw_only=True
    )
    clock_rad: Array = eqx.field(default=0.0, converter=as_float_leaf, kw_only=True)
    log_magnification: Array = eqx.field(
        default=0.0, converter=as_float_leaf, kw_only=True
    )
    shear: Array = eqx.field(default=(0.0, 0.0), converter=as_float_leaf, kw_only=True)
    pivot_m: HostTable = eqx.field(
        default=(0.0, 0.0),
        static=True,
        converter=lambda v: _host_pair(v, "pivot_m"),
        kw_only=True,
    )
    frame: str = eqx.field(default="", static=True, kw_only=True)

    def __check_init__(self):
        """Check scalar and pair shapes."""
        if self.shift_m.shape != (2,) or self.shear.shape != (2,):
            raise ValueError("shift and shear must have shape (2,)")
        if self.clock_rad.ndim != 0 or self.log_magnification.ndim != 0:
            raise ValueError("clock_rad and log_magnification must be scalars")

    def vector(self) -> Array:
        """The six fitted coordinates.

        Returns:
            Array of shift (2), clock, log magnification and shear (2).
        """
        return jnp.concatenate(
            [
                self.shift_m,
                self.clock_rad[None],
                self.log_magnification[None],
                self.shear,
            ]
        )

    def _linear(self, sign: int) -> Array:
        """The 2 by 2 matrix of the map (sign 1) or of its inverse (sign -1)."""
        a, b = self.shear
        ch, shc = _hyperbolic_pair(a * a + b * b)
        shear_part = jnp.array(
            [
                [ch + sign * shc * a, sign * shc * b],
                [sign * shc * b, ch - sign * shc * a],
            ]
        )
        cos, sin = jnp.cos(self.clock_rad), jnp.sin(self.clock_rad)
        rotation = jnp.array([[cos, -sin], [sin, cos]])
        scale = jnp.exp(sign * self.log_magnification)
        if sign == 1:
            return scale * rotation @ shear_part
        return scale * shear_part @ rotation.T

    def matrix(self) -> Array:
        """The 2 by 2 linear part ``R(clock) exp(S)`` of the map.

        Returns:
            The matrix acting on coordinates relative to the pivot.
        """
        return self._linear(1)

    def apply(self, points: ArrayLike) -> Array:
        """Place points given in the part frame.

        Args:
            points: Coordinates in meters, shape (..., 2).

        Returns:
            Placed coordinates, same shape.
        """
        points = jnp.asarray(points)
        pivot = jnp.asarray(self.pivot_m.values, dtype=self.shift_m.dtype)
        return pivot + self.shift_m + (points - pivot) @ self.matrix().T

    def inverse(self, points: ArrayLike) -> Array:
        """Map placed coordinates back to the part frame.

        Args:
            points: Placed coordinates in meters, shape (..., 2).

        Returns:
            Part-frame coordinates, same shape.
        """
        points = jnp.asarray(points)
        pivot = jnp.asarray(self.pivot_m.values, dtype=self.shift_m.dtype)
        return pivot + (points - pivot - self.shift_m) @ self._linear(-1).T


class Segment(NamedTuple):
    """Straight boundary edge.

    Attributes:
        start: First end point (x, y).
        end: Second end point (x, y).
    """

    start: tuple[float, float]
    end: tuple[float, float]


class Arc(NamedTuple):
    """Circular boundary edge about a center.

    Attributes:
        start: First end point (x, y).
        end: Second end point (x, y); equal to ``start`` for a full circle.
        center: Center of the circle (x, y).
        ccw: True for a counterclockwise arc, False for a clockwise one.
    """

    start: tuple[float, float]
    end: tuple[float, float]
    center: tuple[float, float]
    ccw: bool = True


def _right_normal(tangent):
    return np.array([tangent[1], -tangent[0]])


def _left_perp(vector):
    return np.array([-vector[1], vector[0]])


class Outline(eqx.Module):
    """Closed boundary loops of segments and arcs in a named frame and unit.

    Loops are static host data. The transmitting side of every edge is on the
    left of its direction of travel, so an outer loop runs counterclockwise
    and a loop around an obstruction runs clockwise. Build one with
    ``Outline.from_loops``.

    Attributes:
        vertices: Start point of every edge, shape (E, 2); the end point of an
            edge is the start of the next edge of its loop.
        centers: Arc centers, shape (E, 2); zero for segments.
        kinds: Per edge 0 for a segment, +1 for a counterclockwise arc, -1 for
            a clockwise arc.
        loop_sizes: Number of edges of each loop, in order.
        support: Declared coordinate range ((x_min, x_max), (y_min, y_max)).
        unit: Length unit of the coordinates, ``"m"`` or ``"mas"``.
        frame: Name of the frame the coordinates live in.
    """

    vertices: HostTable = eqx.field(static=True)
    centers: HostTable = eqx.field(static=True)
    kinds: tuple[int, ...] = eqx.field(static=True)
    loop_sizes: tuple[int, ...] = eqx.field(static=True)
    support: HostTable = eqx.field(static=True)
    unit: str = eqx.field(static=True)
    frame: str = eqx.field(static=True)

    @classmethod
    def from_loops(
        cls,
        loops,
        *,
        unit: str,
        frame: str,
        support: ArrayLike | None = None,
    ) -> Outline:
        """Build an outline from closed loops of ``Segment`` and ``Arc`` edges.

        Args:
            loops: Sequence of loops, each a sequence of edges whose end points
                join the next start point and close on the first.
            unit: ``"m"`` for pupil-plane outlines, ``"mas"`` for focal ones.
            frame: Name of the frame.
            support: Declared ((x_min, x_max), (y_min, y_max)); defaults to the
                bounding box of the nominal boundary.

        Returns:
            The outline.

        Raises:
            ValueError: If a loop does not close, an arc is inconsistent, a
                junction is a cusp, or the boundary leaves the support.
        """
        if unit not in ("m", "mas"):
            raise ValueError("unit must be 'm' or 'mas'")
        starts, centers, kinds, sizes = [], [], [], []
        for loop in loops:
            loop = list(loop)
            if not loop:
                raise ValueError("a loop needs at least one edge")
            for i, edge in enumerate(loop):
                follower = loop[(i + 1) % len(loop)]
                if not np.allclose(edge.end, follower.start, rtol=0, atol=_CLOSE_TOL):
                    raise ValueError("loop edges must join end to start and close")
                start = np.asarray(edge.start, dtype=np.float64)
                if isinstance(edge, Arc):
                    center = np.asarray(edge.center, dtype=np.float64)
                    r0 = np.hypot(*(start - center))
                    r1 = np.hypot(*(np.asarray(edge.end) - center))
                    if r0 <= 0 or abs(r1 - r0) > _CLOSE_TOL * max(r0, 1.0):
                        raise ValueError("arc end points must lie on one circle")
                    kinds.append(1 if edge.ccw else -1)
                    centers.append(center)
                elif isinstance(edge, Segment):
                    if np.allclose(edge.start, edge.end, rtol=0, atol=_CLOSE_TOL):
                        raise ValueError("a segment needs distinct end points")
                    kinds.append(0)
                    centers.append(np.zeros(2))
                else:
                    raise TypeError("edges must be Segment or Arc")
                starts.append(start)
            sizes.append(len(loop))
            if len(loop) == 1 and not isinstance(loop[0], Arc):
                raise ValueError("a single-edge loop must be a full-circle Arc")
        outline = cls(
            vertices=HostTable(np.array(starts)),
            centers=HostTable(np.array(centers)),
            kinds=tuple(kinds),
            loop_sizes=tuple(sizes),
            support=HostTable(np.zeros((2, 2))),
            unit=unit,
            frame=frame,
        )
        outline._junctions(outline._edges())  # refuses cusps
        box = outline._bounding_box()
        declared = HostTable(box if support is None else support)
        if declared.shape != (2, 2) or not (
            np.all(declared.values[:, 0] <= box[:, 0])
            and np.all(declared.values[:, 1] >= box[:, 1])
        ):
            raise ValueError("support must be (2, 2) and contain the boundary")
        return cls(
            vertices=outline.vertices,
            centers=outline.centers,
            kinds=outline.kinds,
            loop_sizes=outline.loop_sizes,
            support=declared,
            unit=unit,
            frame=frame,
        )

    @property
    def digest(self) -> str:
        """Typed digest of the geometry, frame and unit."""
        return stamp_tree(self, label="outline")

    # ---- host geometry -------------------------------------------------

    def _edges(self):
        """Previous and next edge indices, wrapping within each loop."""
        out, first = [], 0
        for size in self.loop_sizes:
            for i in range(size):
                out.append((first + (i - 1) % size, first + (i + 1) % size))
            first += size
        return out

    def _radius(self, e: int) -> float:
        return float(np.hypot(*(self.vertices.values[e] - self.centers.values[e])))

    def _tangent(self, e: int, point, edges) -> np.ndarray:
        """Unit direction of travel of edge e at a point on it."""
        v = self.vertices.values
        if self.kinds[e] == 0:
            _, nxt = edges[e]
            t = v[nxt] - v[e]
            return t / np.hypot(*t)
        radial = (np.asarray(point) - self.centers.values[e]) / self._radius(e)
        return self.kinds[e] * _left_perp(radial)

    def _bounding_box(self) -> np.ndarray:
        """Exact nominal bounding box, rows x and y, columns low and high."""
        v, c = self.vertices.values, self.centers.values
        points = [v]
        first = 0
        for size in self.loop_sizes:
            for e in range(first, first + size):
                if self.kinds[e] == 0:
                    continue
                k, r = self.kinds[e], self._radius(e)
                nxt = first + (e - first + 1) % size
                a0 = np.arctan2(*(v[e] - c[e])[::-1])
                a1 = np.arctan2(*(v[nxt] - c[e])[::-1])
                sweep = 2 * np.pi if size == 1 else (k * (a1 - a0)) % (2 * np.pi)
                for phi in (0.0, np.pi / 2, np.pi, 3 * np.pi / 2):
                    if (k * (phi - a0)) % (2 * np.pi) <= sweep:
                        points.append(c[e] + r * np.array([[np.cos(phi), np.sin(phi)]]))
            first += size
        points = np.concatenate(points, axis=0)
        return np.stack([points.min(axis=0), points.max(axis=0)], axis=1)

    def _junctions(self, edges):
        """Static description of how the offset vertices of each edge start."""
        v = self.vertices.values
        out = []
        for e, (prev, _) in enumerate(edges):
            p = v[e]
            t_in = self._tangent(prev, p, edges)
            t_out = self._tangent(e, p, edges)
            cross = t_in[0] * t_out[1] - t_in[1] * t_out[0]
            if abs(cross) < _TANGENT_TOL:
                if float(t_in @ t_out) < 0:
                    raise ValueError("loop junction is a cusp")
                out.append(("tangent", None))
                continue
            kinds = (self.kinds[prev], self.kinds[e])
            if kinds == (0, 0):
                out.append(("miter", None))
                continue
            roots = self._roots(np, prev, e, 0.0, np.float64, edges)
            distance = [np.hypot(*(r - p)) for r in roots]
            out.append(("root", int(np.argmin(distance))))
        return out

    def _curve(self, e: int, d, edges):
        """Offset curve of edge e: ('line', n, k) or ('circle', c, r)."""
        v = self.vertices.values
        if self.kinds[e] == 0:
            n = _right_normal(self._tangent(e, v[e], edges))
            return "line", n, float(n @ v[e]) + d
        return "circle", self.centers.values[e], self._radius(e) + self.kinds[e] * d

    def _roots(self, xp, a: int, b: int, d, dtype, edges):
        ca, cb = self._curve(a, d, edges), self._curve(b, d, edges)
        if ca[0] == "line" and cb[0] == "line":
            # Miter point from the nominal vertex: p + d (n1 + n2) / (1 + n1 . n2).
            n1, n2 = ca[1], cb[1]
            miter = (n1 + n2) / (1 + float(n1 @ n2))
            point = _c(xp, self.vertices.values[b], dtype) + d * _c(xp, miter, dtype)
            return point, point
        if ca[0] == "circle" and cb[0] == "circle":
            return _circle_circle(xp, ca, cb, dtype)
        line, circle = (ca, cb) if ca[0] == "line" else (cb, ca)
        return _line_circle(xp, line, circle, dtype)

    def _offset_geometry(self, xp, d, dtype):
        """Offset start vertices (E, 2) and arc radii (E,) for offset d."""
        v = self.vertices.values
        points, radii = [], []
        edges = self._edges()
        for e, (kind, choice) in enumerate(self._junctions(edges)):
            prev, _ = edges[e]
            p = v[e]
            if kind == "tangent":
                point = _c(xp, p, dtype) + d * _c(
                    xp, _right_normal(self._tangent(e, p, edges)), dtype
                )
            else:
                roots = self._roots(xp, prev, e, d, dtype, edges)
                point = roots[0 if kind == "miter" else choice]
            points.append(point)
            radii.append(
                self._radius(e) + self.kinds[e] * d if self.kinds[e] else d * 0
            )
        return xp.stack(points), xp.stack([xp.asarray(r, dtype=dtype) for r in radii])

    def _sample(self, xp, vertices, radii, n_arc: int, dtype):
        centers = self.centers.values
        loops, first = [], 0
        for size in self.loop_sizes:
            pieces = []
            for e in range(first, first + size):
                pieces.append(vertices[e][None])
                if self.kinds[e] == 0:
                    continue
                k = self.kinds[e]
                c = _c(xp, centers[e], dtype)
                a0 = xp.arctan2(vertices[e][1] - c[1], vertices[e][0] - c[0])
                if size == 1:
                    sweep = 2 * math.pi
                else:
                    nxt = first + (e - first + 1) % size
                    a1 = xp.arctan2(vertices[nxt][1] - c[1], vertices[nxt][0] - c[0])
                    sweep = (k * (a1 - a0)) % (2 * math.pi)
                frac = _c(xp, np.arange(1, n_arc) / n_arc, dtype)
                angle = a0 + k * sweep * frac
                ring = radii[e] * xp.stack([xp.cos(angle), xp.sin(angle)], axis=-1)
                pieces.append(c + ring)
            loops.append(xp.concatenate(pieces, axis=0))
            first += size
        return tuple(loops)

    # ---- public geometry -----------------------------------------------

    def boundary(
        self,
        placement: Placement | None = None,
        edge_offset: ArrayLike = 0.0,
        n_arc: int = 64,
    ) -> tuple[Array, ...]:
        """Sample the offset, placed boundary, one array per loop.

        The edge offset is a property of the part: every loop moves along its
        normal by ``edge_offset`` (positive away from the transmitting side) in
        this outline's frame and unit, and only then does the placement act. A
        magnification therefore scales the offset.

        Args:
            placement: Affine chart; None for the part frame.
            edge_offset: Signed normal displacement in the outline unit.
            n_arc: Samples per arc edge including its start vertex.

        Returns:
            Tuple of (M, 2) arrays, each the closed loop's points in travel
            order, vertices exact and arcs sampled uniformly in angle.

        Raises:
            ValueError: If the outline is not in meters or its frame differs from
                the placement's.
        """
        if placement is not None and (
            self.unit != "m" or placement.frame != self.frame
        ):
            raise ValueError(
                f"placement in frame {placement.frame!r} (m) does "
                f"not match outline frame {self.frame!r} ({self.unit})"
            )
        d = as_float_leaf(edge_offset)
        if d.ndim != 0:
            raise ValueError("edge_offset must be a scalar")
        vertices, radii = self._offset_geometry(jnp, d, d.dtype)
        loops = self._sample(jnp, vertices, radii, n_arc, d.dtype)
        if placement is None:
            return loops
        return tuple(placement.apply(points) for points in loops)


def _c(xp, value, dtype):
    return xp.asarray(value, dtype=dtype)


def _line_circle(xp, line, circle, dtype):
    n, k = _c(xp, line[1], dtype), line[2]
    center, radius = _c(xp, circle[1], dtype), circle[2]
    s = n @ center - k
    foot = center - s * n
    half = xp.sqrt(radius * radius - s * s)
    t = xp.stack([-n[1], n[0]])
    return foot + half * t, foot - half * t


def _circle_circle(xp, first, second, dtype):
    c1, r1 = _c(xp, first[1], dtype), first[2]
    c2, r2 = _c(xp, second[1], dtype), second[2]
    sep = c2 - c1
    dist = xp.sqrt(sep @ sep)
    e = sep / dist
    a = (r1 * r1 - r2 * r2 + dist * dist) / (2 * dist)
    h = xp.sqrt(r1 * r1 - a * a)
    base = c1 + a * e
    t = xp.stack([-e[1], e[0]])
    return base + h * t, base - h * t
