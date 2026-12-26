"""Affine placement charts and closed outlines in physical units.

A ``Placement`` is a small affine chart about a declared physical pivot. An
``Outline`` is a closed boundary in a named frame and unit. Neither knows a
sample grid: a renderer reads the boundary through ``Outline.boundary``.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from typing import NamedTuple

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import arcsec2mas
from hwoutils.leaves import HostTable, as_float_leaf
from hwoutils.numerics import safe_sqrt
from hwoutils.precision import float_dtype
from hwoutils.provenance import stamp_tree
from jax.typing import ArrayLike
from jaxtyping import Array

from optixstuff._contour import contours, straightened
from optixstuff._shares import Arcs, Lines, shares
from optixstuff.grids import PixelGrid

_SERIES_R2 = 1e-2
_TANGENT_TOL = 1e-9  # tol: algorithm, sine of the tangent junction angle
_CLOSE_TOL = 1e-9  # tol: algorithm, float64 slack of authored loop coordinates
# Below this sine a joint of a curve is taken as smooth. The point where the curves
# cross hangs there on the root of a square that rounding makes negative.
_SMOOTH_TURN = 1e-6  # tol: algorithm, far above the root of 64-bit rounding
_LEAST_TURN = 0.1  # tol: algorithm, sine of the turn between edges with two offsets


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


class Placement(eqx.Module):
    """Affine map of a pupil-plane frame, in meters, about a static pivot.

    A point ``u`` maps to ``x = c + t + R(clock) exp(S) (u - c)`` with pivot
    ``c``, shift ``t``, and ``S = log_magnification * I + G`` where ``G`` is
    the trace-free symmetric matrix of the two shears. The order is fixed:
    shear and magnification act first, then the clock rotation, then the shift.
    The clock is positive from +x toward +y in the named frame.

    Attributes:
        shift_m: Shift in meters, shape (2,).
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


def _right_normal(tangents):
    """The normals on the right of directions of travel, away from the light."""
    return np.stack((tangents[..., 1], -tangents[..., 0]), axis=-1)


class Outline(eqx.Module):
    """Closed boundary loops of segments and arcs in a named frame and unit.

    Loops are static host data. The transmitting side of every edge is on the
    left of its direction of travel, so an outer loop runs counterclockwise
    and a loop around an obstruction runs clockwise. Build one with
    ``Outline.from_loops``, or from a drawing with ``Outline.from_sampled``.
    :meth:`shares` draws it on a grid.

    **An offset moves the edges and keeps the corners.** Every edge moves along its
    normal, positive away from the transmitting side, and two neighbors go on, or end
    sooner, to where they meet again. That is how a machined part, or the edge of a
    mirror segment, is larger or smaller than drawn. Corners rounded with the offset as
    radius would open less: by ``tan(b / 2) - b / 2`` times the squared offset where
    the edge turns by ``b``, or 0.21 squared offsets at a right angle. An edge that is
    shorter than the offset can turn around, and then takes its small area away.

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
        names: Name of every edge, or empty. The edges of one name, such as those along
            the gaps of a segmented mirror, can have an offset of their own.
    """

    vertices: HostTable = eqx.field(static=True)
    centers: HostTable = eqx.field(static=True)
    kinds: tuple[int, ...] = eqx.field(static=True)
    loop_sizes: tuple[int, ...] = eqx.field(static=True)
    support: HostTable = eqx.field(static=True)
    unit: str = eqx.field(static=True)
    frame: str = eqx.field(static=True)
    names: tuple[str, ...] = eqx.field(static=True, default=(), converter=tuple)

    def __check_init__(self):
        """Refuse a cusp, a missing name, and two names on one smooth edge."""
        turn, along = self._turns()
        if np.any((np.abs(turn) < _TANGENT_TOL) & (along < 0)):
            raise ValueError("loop junction is a cusp")
        if not self.names:
            return
        if len(self.names) != len(self.kinds):
            raise ValueError(
                f"{len(self.names)} names for the {len(self.kinds)} edges of an outline"
            )
        before, _ = self._neighbors()
        for e in np.flatnonzero(np.abs(turn) < _LEAST_TURN):
            if self.names[e] != self.names[before[e]]:
                raise ValueError(
                    f"{self.names[before[e]]!r} goes over into {self.names[e]!r} at "
                    f"{self.vertices.values[e]} without a corner, so two offsets would "
                    "tear the edge; let one name end at a corner"
                )

    @classmethod
    def from_loops(
        cls,
        loops,
        *,
        unit: str,
        frame: str,
        support: ArrayLike | None = None,
        names=(),
    ) -> Outline:
        """Build an outline from closed loops of ``Segment`` and ``Arc`` edges.

        Args:
            loops: Sequence of loops, each a sequence of edges whose end points
                join the next start point and close on the first.
            unit: ``"m"`` for pupil-plane outlines, ``"mas"`` for focal ones.
            frame: Name of the frame.
            support: Declared ((x_min, x_max), (y_min, y_max)); defaults to the
                bounding box of the nominal boundary.
            names: Name of every edge, in the order of the loops, or empty.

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
            names=names,
        )
        box = outline._bounding_box()
        declared = HostTable(box if support is None else support)
        if declared.shape != (2, 2) or not (
            np.all(declared.values[:, 0] <= box[:, 0])
            and np.all(declared.values[:, 1] >= box[:, 1])
        ):
            raise ValueError("support must be (2, 2) and contain the boundary")
        return dataclasses.replace(outline, support=declared)

    @classmethod
    def from_sampled(
        cls,
        transmission: ArrayLike,
        grid: PixelGrid,
        *,
        frame: str,
        pupil_diameter_m: float | None = None,
        straight_px: float = 0.0,
    ) -> Outline:
        """Build the outline of a sampled stop or mirror: its contour at one half.

        A raster of open shares holds the place of an edge: a straight one is found to
        rounding, and a corner or a gap to a part of a sample, so take the finest raster
        that there is. In a raster of zeros and ones the edge lies half way between a
        dark and a bright sample: an oblique edge becomes a staircase, up to 8 percent
        longer than the edge, and an offset would move that much more area. With
        ``straight_px`` such edges are straight again.

        Args:
            transmission: Concrete array (ny, nx) of values from 0 to 1. Beyond it
                nothing is open.
            grid: The pupil grid that it is sampled on.
            frame: Name of the frame.
            pupil_diameter_m: Pupil diameter in meters for a pupil-diameter grid.
            straight_px: Join points of the contour into one straight edge while they
                lie within this many samples of it: about 1 for a raster of zeros and
                ones. 0 keeps every point.

        Returns:
            The outline in meters.

        Raises:
            ValueError: The raster does not fit the grid, or nothing in it crosses one
                half.
        """
        values = np.asarray(transmission, dtype=np.float64)
        if values.shape != grid.shape:
            raise ValueError(
                f"the raster has shape {values.shape}, and its grid {grid.shape}"
            )
        loops = [straightened(loop, straight_px) for loop in contours(values)]
        if not loops:
            raise ValueError("no edge: nothing in the raster crosses one half")
        scale = units_per_grid_unit("m", grid, pupil_diameter_m)
        to_m = scale * np.asarray(grid.basis)
        turned = -1 if np.linalg.det(to_m) < 0 else 1
        edges = []
        for loop in loops:
            xy = (loop[::turned] - (grid.center_x, grid.center_y)) @ to_m.T
            points = [tuple(p) for p in xy]
            edges.append(list(map(Segment, points, points[1:] + points[:1])))
        return cls.from_loops(edges, unit="m", frame=frame)

    @property
    def digest(self) -> str:
        """Typed digest of the geometry, frame, unit and names."""
        return stamp_tree(self, label="outline")

    # ---- host geometry -------------------------------------------------

    def _neighbors(self):
        """Indices of the edge before and of the edge after each edge in its loop."""
        sizes = np.asarray(self.loop_sizes)
        first = np.repeat(np.cumsum(sizes) - sizes, sizes)
        size, at = np.repeat(sizes, sizes), np.arange(sizes.sum())
        return first + (at - first - 1) % size, first + (at - first + 1) % size

    def _radii(self) -> np.ndarray:
        """Radius of every arc, and zero for a segment."""
        radii = np.hypot(*(self.vertices.values - self.centers.values).T)
        return np.where(np.asarray(self.kinds) == 0, 0.0, radii)

    def _tangents(self):
        """Unit directions of travel at the start and at the end of every edge."""
        v, kinds = self.vertices.values, np.asarray(self.kinds)[:, None]
        _, after = self._neighbors()
        chord = v[after] - v

        def at(points):
            arm = points - self.centers.values
            way = np.where(
                kinds == 0, chord, kinds * np.stack((-arm[:, 1], arm[:, 0]), 1)
            )
            return way / np.hypot(*way.T)[:, None]

        return at(v), at(v[after])

    def _turns(self):
        """Sine and cosine of the angle by which the way turns at every vertex."""
        starts, ends = self._tangents()
        a, b = ends[self._neighbors()[0]], starts
        return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], np.sum(a * b, axis=1)

    def _bounding_box(self) -> np.ndarray:
        """Exact nominal bounding box, rows x and y, columns low and high."""
        v = self.vertices.values
        first, sweep = self._angles(np, v)
        arcs = np.flatnonzero(self.kinds)
        quarters = np.arange(4) * (np.pi / 2)
        way = (np.sign(sweep)[:, None] * (quarters - first[:, None])) % (2 * np.pi)
        arc, quarter = np.nonzero(way <= np.abs(sweep)[:, None])
        ring = np.stack((np.cos(quarters[quarter]), np.sin(quarters[quarter])), axis=1)
        far = self.centers.values[arcs[arc]] + self._radii()[arcs[arc], None] * ring
        points = np.concatenate((v, far))
        return np.stack([points.min(axis=0), points.max(axis=0)], axis=1)

    def _angles(self, xp, vertices, radii=None):
        """Angle at which every arc starts, and the signed angle that it turns.

        With the ``radii`` of moved edges the angles go on from the drawn ones. So an
        arc that an offset has shrunk through zero, in its angle or in its radius, turns
        back a little and does not go all the way round.
        """
        arcs = np.flatnonzero(self.kinds)
        _, after = self._neighbors()
        kinds = np.asarray(self.kinds)[arcs]
        c = xp.asarray(self.centers.values[arcs], dtype=vertices.dtype)
        arms = [vertices[at] - c for at in (arcs, after[arcs])]
        if radii is not None:
            # An arc that is closed to a point keeps the angles that were drawn, since
            # those of a point have no slope.
            closed = (radii[arcs] == 0)[:, None]
            side = xp.where(radii[arcs] < 0, -1.0, 1.0)[:, None]
            drawn = [self.vertices.values[at] for at in (arcs, after[arcs])]
            arms = [
                xp.where(closed, point - c, arm * side)
                for point, arm in zip(drawn, arms, strict=True)
            ]
        a, b = arms
        first, last = (xp.arctan2(arm[:, 1], arm[:, 0]) for arm in (a, b))
        turn = (kinds * (last - first)) % (2 * math.pi)
        if radii is not None:
            drawn = np.abs(self._angles(np, self.vertices.values)[1]) - math.pi
            turn = drawn + (turn - drawn) % (2 * math.pi)
        return first, kinds * xp.where(after[arcs] == arcs, 2 * math.pi, turn)

    def _offset_geometry(self, d: Array):
        """Start vertices (E, 2) and arc radii (E,) with offsets d (E,) of the edges."""
        v, kinds = self.vertices.values, np.asarray(self.kinds)
        before, _ = self._neighbors()
        starts, ends = self._tangents()
        turn, _ = self._turns()
        both = _right_normal(ends[before]) + _right_normal(starts)
        # Where two lines meet: out along the sum of their normals with the mean of
        # their offsets, and along the way with half of the difference.
        out = 2 * both / np.sum(both**2, axis=1, keepdims=True)
        corner = np.abs(turn) >= _LEAST_TURN
        slide = np.where(corner, 1 / np.where(corner, turn, 1.0), 0.0)[:, None]
        slide = slide * np.stack((-both[:, 1], both[:, 0]), axis=1)
        mean, half = (d[before] + d) / 2, (d - d[before]) / 2
        out, slide = (jnp.asarray(way, d.dtype) for way in (out, slide))
        points = jnp.asarray(v, d.dtype) + mean[:, None] * out + half[:, None] * slide
        curved = (kinds != 0) | (kinds[before] != 0)
        for e in np.flatnonzero(curved & (np.abs(turn) >= _SMOOTH_TURN)):
            pair = before[e], e
            still = self._roots(np, *pair, 0.0, 0.0, np.float64)
            nearest = int(np.argmin([np.hypot(*(root - v[e])) for root in still]))
            moved = self._roots(jnp, *pair, d[pair[0]], d[e], d.dtype)[nearest]
            points = points.at[e].set(moved)
        radii = jnp.asarray(self._radii(), d.dtype) + kinds * d
        # A whole circle that its offset closes is gone, and does not open again.
        # An author can split a circle into several concentric arcs.
        same = (kinds != 0) & (kinds == kinds[before])
        same &= np.all(self.centers.values == self.centers.values[before], axis=1)
        circles = np.logical_and.reduceat(same, self._loop_starts())
        whole = np.repeat(circles, self.loop_sizes)
        gone = whole & (radii <= 0)
        centers = jnp.asarray(self.centers.values, d.dtype)
        points = jnp.where(gone[:, None], centers, points)
        return points, jnp.where(gone, 0.0, radii)

    def _roots(self, xp, a: int, b: int, d_a, d_b, dtype):
        """The two points where the curves of two edges cross, moved by offsets."""
        curves = []
        for e, d in ((a, d_a), (b, d_b)):
            if self.kinds[e] == 0:
                n = _right_normal(self._tangents()[0][e])
                curves.append(("line", n, float(n @ self.vertices.values[e]) + d))
            else:
                radius = float(self._radii()[e]) + self.kinds[e] * d
                curves.append(("circle", self.centers.values[e], radius))
        if curves[0][0] == curves[1][0]:
            return _circle_circle(xp, *curves, dtype)
        return _line_circle(xp, *sorted(curves, key=lambda c: c[0] != "line"), dtype)

    def _nodes(self, vertices, radii, counts):
        """Points on the boundary in travel order, from ``counts`` on each edge.

        Those of one edge start at its vertex and are evenly spaced.

        Returns:
            The points (N, 2), and for each the edge and the fraction of it.
        """
        edge = np.repeat(np.arange(len(counts)), counts)
        at = np.arange(len(edge)) - np.repeat(np.cumsum(counts) - counts, counts)
        fraction = at / counts[edge]
        t = jnp.asarray(fraction, vertices.dtype)[:, None]
        _, after = self._neighbors()
        points = (1 - t) * vertices[edge] + t * vertices[after[edge]]
        inner = np.flatnonzero((np.asarray(self.kinds)[edge] != 0) & (at > 0))
        if inner.size:
            ring = self._on_arcs(vertices, radii, edge[inner], fraction[inner])
            centers = jnp.asarray(self.centers.values[edge[inner]], vertices.dtype)
            points = points.at[inner].set(centers + ring)
        return points, edge, fraction

    def _on_arcs(self, vertices, radii, edge, fraction):
        """The radius from the center to a point at a fraction of each given arc."""
        first, sweep = self._angles(jnp, vertices, radii)
        which = np.searchsorted(np.flatnonzero(self.kinds), edge)
        angle = first[which] + sweep[which] * jnp.asarray(fraction, vertices.dtype)
        return radii[edge, None] * jnp.stack((jnp.cos(angle), jnp.sin(angle)), axis=1)

    def _check_place(self, placement: Placement | None):
        if placement is not None and (
            self.unit != "m" or placement.frame != self.frame
        ):
            raise ValueError(
                f"placement in frame {placement.frame!r} (m) does "
                f"not match outline frame {self.frame!r} ({self.unit})"
            )

    # ---- public geometry -----------------------------------------------

    def edge_offsets(self, edge_offset: ArrayLike | Mapping[str, ArrayLike]) -> Array:
        """Write an offset out for every edge.

        Args:
            edge_offset: One number for all edges, or numbers by the names of the
                edges. An edge whose name is not given stays.

        Returns:
            The offset of every edge, shape (E,).

        Raises:
            ValueError: If no edge has a name that is given.
        """
        count = len(self.kinds)
        if not isinstance(edge_offset, Mapping):
            d = as_float_leaf(edge_offset)
            if d.ndim != 0:
                raise ValueError("edge_offset must be a scalar, or scalars by name")
            return jnp.broadcast_to(d, (count,))
        unknown = sorted(set(edge_offset) - set(self.names))
        if unknown:
            raise ValueError(
                f"no edge has the name {unknown[0]!r}; the outline has "
                f"{sorted(set(self.names)) or 'none'}"
            )
        values = [as_float_leaf(value) for value in edge_offset.values()]
        d = jnp.zeros(count, jnp.result_type(float_dtype(), *values))
        for name, value in zip(edge_offset, values, strict=True):
            d = jnp.where(np.asarray(self.names) == name, value, d)
        return d

    def boundary(
        self,
        placement: Placement | None = None,
        edge_offset: ArrayLike | Mapping[str, ArrayLike] = 0.0,
        n_arc: int = 64,
    ) -> tuple[Array, ...]:
        """Sample the offset, placed boundary, one array per loop.

        The edge offset is a property of the part: every loop moves along its
        normal by ``edge_offset`` (positive away from the transmitting side) in
        this outline's frame and unit, and only then does the placement act. A
        magnification therefore scales the offset.

        Args:
            placement: Affine chart; None for the part frame.
            edge_offset: Signed normal displacement in the outline unit, one number or
                numbers by the names of the edges.
            n_arc: Samples per arc edge including its start vertex.

        Returns:
            Tuple of (M, 2) arrays, each the closed loop's points in travel
            order, vertices exact and arcs sampled uniformly in angle.

        Raises:
            ValueError: If the outline is not in meters or its frame differs from
                the placement's, or no edge has a name that is given.
        """
        self._check_place(placement)
        counts = np.where(np.asarray(self.kinds) == 0, 1, n_arc)
        points, _, _ = self._nodes(
            *self._offset_geometry(self.edge_offsets(edge_offset)), counts
        )
        if placement is not None:
            points = placement.apply(points)
        ends = np.cumsum(np.add.reduceat(counts, self._loop_starts()))
        return tuple(jnp.split(points, ends[:-1]))

    def _loop_starts(self):
        return np.cumsum(self.loop_sizes) - np.asarray(self.loop_sizes)

    def shares(
        self,
        grid: PixelGrid,
        placement: Placement | None = None,
        edge_offset: ArrayLike | Mapping[str, ArrayLike] = 0.0,
        *,
        pupil_diameter_m: float | None = None,
    ) -> Array:
        """Return the share of each sample of a grid that lies inside the outline.

        It is exact for lines and arcs, also when they are turned, stretched and
        sheared, and has slopes in the placement and in the offset. An offset acts on
        the part, before the placement, as in :meth:`boundary`. The slope of a sample
        jumps where an edge that runs along a side of the samples crosses it. The
        second derivative jumps where a corner does.

        Every edge is cut into pieces of at most one sample, so the time grows with the
        length of the edges in samples, and hardly with the number of samples.

        **Loops that overlap add up.** Two holes that an offset lets run into each other
        have shares above one where both are open. An offset inward by more than the
        radius of a rounded corner lets the edges cross there, and the small loop beyond
        their crossing has shares down to -1, so that the area stays a smooth function
        of the offset. Leave such corners sharp, or cut the shares off at zero.

        Args:
            grid: A concrete grid: in meters or pupil diameters for an outline in
                meters, in arcsec or lambda/D for one in mas. What lies outside the
                grid is left out.
            placement: Where the part stands; None for where it was drawn.
            edge_offset: Signed normal displacement in the outline unit, positive away
                from the transmitting side: one number, or numbers by the names of
                the edges. Edges that are not named stay.
            pupil_diameter_m: Pupil diameter in meters for a pupil-diameter grid.

        Returns:
            Array of shape ``grid.shape``, from 0 to 1 to rounding, but for loops that
            overlap and corners that an offset turns inside out. It is NaN if the
            placement and the offset make a piece longer than two samples, as a
            magnification of two does.

        Raises:
            ValueError: If the grid has another unit or no diameter, if the placement
                is in another frame, or no edge has a name that is given.
        """
        self._check_place(placement)
        scale = units_per_grid_unit(self.unit, grid, pupil_diameter_m)
        return _drawn(self, grid, scale, placement, self.edge_offsets(edge_offset))

    def _counts(self, to_px) -> np.ndarray:
        """Pieces of every edge: at most a sample long, and a quarter of a turn."""
        v, turns = self.vertices.values, np.zeros(len(self.kinds))
        turns[np.flatnonzero(self.kinds)] = np.abs(self._angles(np, v)[1])
        chords = np.hypot(*(v[self._neighbors()[1]] - v).T)
        lengths = np.where(turns > 0, turns * self._radii(), chords)
        finest = np.linalg.norm(to_px, 2)
        counts = np.ceil(np.maximum(lengths * finest, turns / (math.pi / 2)))
        return np.maximum(counts, 1).astype(int)


@eqx.filter_jit
def _drawn(outline: Outline, grid: PixelGrid, scale: float, placement, d) -> Array:
    """Cut an outline into pieces, put them on a grid and sum their shares."""
    to_px = np.linalg.inv(scale * np.asarray(grid.basis))
    counts = outline._counts(to_px)
    dtype = d.dtype if placement is None else jnp.result_type(d, placement.shift_m)
    vertices, radii = outline._offset_geometry(d.astype(dtype))
    points, edge, fraction = outline._nodes(vertices, radii, counts)
    linear = jnp.asarray(to_px, dtype)
    center = jnp.asarray((grid.center_x, grid.center_y), dtype)
    if placement is not None:
        points = placement.apply(points)
    start = points @ linear.T + center
    # The end of a piece is the very number that starts the next one.
    sizes = np.add.reduceat(counts, outline._loop_starts())
    after = np.arange(len(edge)) + 1
    after[np.cumsum(sizes) - 1] -= sizes
    end = start[after]

    curved = np.asarray(outline.kinds)[edge] != 0
    lines, arcs = np.flatnonzero(~curved), np.flatnonzero(curved)
    lean, half = jnp.zeros((0, 2), dtype), jnp.zeros(0, dtype)
    if arcs.size:
        on, step = edge[arcs], 1 / counts[edge[arcs]]
        lean = outline._on_arcs(vertices, radii, on, fraction[arcs] + step / 2)
        if placement is not None:
            linear = linear @ placement.matrix()
        lean = lean @ linear.T
        turn = outline._angles(jnp, vertices, radii)[1]
        which = np.searchsorted(np.flatnonzero(outline.kinds), on)
        half = jnp.abs(turn)[which] * jnp.asarray(step / 2, dtype)
    found = shares(
        Lines(start[lines], end[lines]),
        Arcs(start[arcs], end[arcs], lean, half),
        grid.shape,
    )
    # On a mirrored grid the loops run the other way round.
    return found if np.linalg.det(to_px) > 0 else -found


def units_per_grid_unit(
    unit: str, grid: PixelGrid, pupil_diameter_m: float | None = None
) -> float:
    """Convert the unit of a grid to that of an outline.

    Args:
        unit: ``"m"`` or ``"mas"``.
        grid: The grid.
        pupil_diameter_m: Pupil diameter in meters for a pupil-diameter grid.

    Returns:
        The length of one unit of the grid in the unit of the outline.

    Raises:
        ValueError: If the grid has no such length, or needs a diameter.
    """
    if unit == "m" and grid.unit == "meter":
        return 1.0
    if unit == "m" and grid.unit == "pupil_diameter":
        if pupil_diameter_m is None:
            raise ValueError(
                "a pupil-diameter grid needs pupil_diameter_m for an outline in meters"
            )
        return float(pupil_diameter_m)
    if unit == "mas" and grid.unit == "arcsec":
        return arcsec2mas
    if unit == "mas" and grid.unit == "lod":
        nm = grid.frame.reference_wavelength_nm
        return arcsec2mas * float(grid.frame.lod_to_arcsec(nm))
    raise ValueError(f"an outline in {unit} has no place on a grid in {grid.unit}")


def _c(xp, value, dtype):
    return xp.asarray(value, dtype=dtype)


def _half_chord(xp, radius, distance):
    """Half the chord at a given distance from the center, flat at closure."""
    square = radius * radius - distance * distance
    return np.sqrt(square) if xp is np else safe_sqrt(square)


def _line_circle(xp, line, circle, dtype):
    n, k = _c(xp, line[1], dtype), line[2]
    center, radius = _c(xp, circle[1], dtype), circle[2]
    s = n @ center - k
    foot = center - s * n
    half = _half_chord(xp, radius, s)
    t = xp.stack([-n[1], n[0]])
    return foot + half * t, foot - half * t


def _circle_circle(xp, first, second, dtype):
    c1, r1 = _c(xp, first[1], dtype), first[2]
    c2, r2 = _c(xp, second[1], dtype), second[2]
    sep = c2 - c1
    dist = xp.sqrt(sep @ sep)
    e = sep / dist
    a = (r1 * r1 - r2 * r2 + dist * dist) / (2 * dist)
    h = _half_chord(xp, r1, a)
    base = c1 + a * e
    t = xp.stack([-e[1], e[0]])
    return base + h * t, base - h * t
