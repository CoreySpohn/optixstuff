"""Pupil geometry with explicit diameter conventions and collecting areas."""

import abc
import math
from math import sqrt
from operator import index

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from equinox import AbstractVar
from hwoutils.leaves import as_float_leaf, is_traced
from jaxtyping import Array

from optixstuff.grids import Frame, PixelGrid
from optixstuff.placement import Outline, Segment


class AbstractPupil(eqx.Module):
    """Aperture geometry in meters, independent of its optical consumers.

    The diameters are structural: host floats in float64 that set the static
    lambda/D ``Frame`` and the sampled aperture, fixed at construction. The
    collecting area is the pupil's leaf, the quantity a batch, a gradient or a
    fit moves. To change a diameter, rebuild the pupil.

    The pupil also names the calibrated prescription it stands for, when it
    declares one: ``pupil_id`` is a short identifier or ``None`` for unknown.
    Two known and different identifiers refuse to pair a coronagraph product
    with this pupil.

    Attributes:
        collecting_area_m2: Collecting area in square meters, a leaf.
        pupil_id: Identifier of the declared prescription, or None.
    """

    collecting_area_m2: AbstractVar[Array]
    pupil_id: str | None = eqx.field(default=None, static=True, kw_only=True)

    @abc.abstractmethod
    def diameter(self, convention: str) -> float:
        """Return the diameter under 'circumscribed' or 'inscribed'; else raise.

        Args:
            convention: ``"circumscribed"`` or ``"inscribed"``.

        Returns:
            Diameter in meters under that convention, a host float.
        """

    def frame(self, reference_wavelength_nm, convention="circumscribed") -> Frame:
        """Build static lambda/D geometry from this pupil's declared diameter.

        Args:
            reference_wavelength_nm: Reference wavelength in nm of the lambda/D scale.
            convention: Diameter convention, ``"circumscribed"`` or ``"inscribed"``.

        Returns:
            The Frame carrying the diameter under that convention.
        """
        return Frame(reference_wavelength_nm, self.diameter(convention), convention)

    def amplitude(self, grid):
        """Sampled transmission amplitude of the aperture on a pupil grid.

        A pupil that has no sampled form refuses, so callers that need one
        (a relay coronagraph building its entrance field) fail by name.

        Args:
            grid: Pupil-plane ``PixelGrid`` in units of the pupil diameter.

        Raises:
            NotImplementedError: This pupil class has no sampled amplitude.
        """
        raise NotImplementedError(f"{type(self).__name__} has no sampled amplitude")


class SimplePupil(AbstractPupil):
    """An aperture with independently supplied diameters and collecting area.

    All dimensions are meters. For a filled circular aperture only, the
    inscribed diameter may be omitted and defaults to the circumscribed one.
    Area is supplied independently; it never determines either diameter.

    The diameters are static host floats in float64, so the frame and the
    sampled disk are the same at either leaf precision, and two pupils of one
    diameter share a compiled program. A traced or array diameter is refused;
    the collecting area is the only leaf and may be batched or freed.

    Attributes:
        circumscribed_diameter_m: Circumscribed diameter in meters, a host float.
        inscribed_diameter_m: Inscribed diameter in meters, a host float.
        collecting_area_m2: Collecting area in square meters, a leaf.
    """

    circumscribed_diameter_m: float = eqx.field(static=True)
    inscribed_diameter_m: float = eqx.field(static=True)
    collecting_area_m2: Array = eqx.field(converter=as_float_leaf)

    def __init__(
        self,
        *,
        circumscribed_diameter_m,
        collecting_area_m2,
        inscribed_diameter_m=None,
        pupil_id=None,
    ):
        """Store both diameter conventions and the independently measured area.

        Args:
            circumscribed_diameter_m: Circumscribed diameter in meters, a
                concrete positive scalar.
            collecting_area_m2: Collecting area in square meters.
            inscribed_diameter_m: Inscribed diameter in meters, a concrete
                positive scalar; defaults to the circumscribed diameter.
            pupil_id: Identifier of the declared prescription, a non-empty
                string, or None for unknown.

        Raises:
            TypeError: If a diameter is traced.
            ValueError: If a diameter is not a finite positive scalar.
        """
        self.pupil_id = _check_pupil_id(pupil_id)
        circumscribed = _structural_length(
            "circumscribed_diameter_m", circumscribed_diameter_m
        )
        inscribed = (
            circumscribed
            if inscribed_diameter_m is None
            else _structural_length("inscribed_diameter_m", inscribed_diameter_m)
        )
        if circumscribed <= 0 or inscribed <= 0:
            raise ValueError(
                f"pupil diameters must be positive, got {circumscribed} m "
                f"circumscribed and {inscribed} m inscribed"
            )
        self.circumscribed_diameter_m = circumscribed
        self.inscribed_diameter_m = inscribed
        self.collecting_area_m2 = collecting_area_m2

    def diameter(self, convention):
        """Return the explicitly selected diameter in meters.

        Args:
            convention: ``"circumscribed"`` or ``"inscribed"``.

        Returns:
            Diameter in meters under that convention, a host float.
        """
        if convention == "circumscribed":
            return self.circumscribed_diameter_m
        if convention == "inscribed":
            return self.inscribed_diameter_m
        raise ValueError(f"Unknown diameter convention: {convention!r}")

    def amplitude(self, grid):
        """Filled circular aperture sampled on a pupil grid.

        Args:
            grid: Centered pupil-plane ``PixelGrid`` in units of the pupil
                diameter; the disk has radius 0.5 in those units.

        Returns:
            Array of shape ``grid.shape`` at the precision of the collecting
            area, 1 on and inside the disk, 0 outside. It is sampled on the
            host, so ``grid`` must be concrete.
        """
        x, y = grid.regular_axes()
        inside = x[None, :] ** 2 + y[:, None] ** 2 <= 0.25
        return jnp.asarray(inside, dtype=self.collecting_area_m2.dtype)

    def __repr__(self):
        """Summarize the two diameter conventions and collecting area.

        Returns:
            One-line summary string.
        """
        return (
            f"SimplePupil(D_circ={self.circumscribed_diameter_m:.3g} m, "
            f"D_insc={self.inscribed_diameter_m:.3g} m, "
            f"area={self.collecting_area_m2:.3g} m^2)"
        )


def _structural_length(name, value):
    """A structural pupil length as a host float64, refusing a traced or array value.

    Args:
        name: Field name, for the message.
        value: The supplied length in meters.

    Returns:
        The length as a Python float.

    Raises:
        TypeError: If ``value`` is traced.
        ValueError: If ``value`` is not a finite scalar.
    """
    remedy = (
        f"{name} is structural: it sets the static lambda/D frame and the "
        "sampled aperture, so it is a concrete scalar fixed at construction. "
        "Rebuild the pupil to change it, and batch, differentiate or fit the "
        "collecting area (collecting_area_m2), the pupil's leaf"
    )
    if is_traced(value):
        raise TypeError(f"{name} must be concrete, not traced. {remedy}")
    if np.ndim(value) != 0:
        raise ValueError(
            f"{name} must be a scalar, got shape {np.shape(value)}. {remedy}"
        )
    length = float(value)
    if not math.isfinite(length):
        raise ValueError(f"{name} must be finite, got {length}")
    return length


def _check_pupil_id(pupil_id):
    """Return ``pupil_id`` when it is None or a non-empty string."""
    if pupil_id is not None and (not isinstance(pupil_id, str) or not pupil_id):
        raise ValueError("pupil_id must be None or a non-empty string")
    return pupil_id


def _segmented_diameters(n_rings, segment_point_to_point_m, segment_gap_m):
    """Circumscribed and inscribed diameters of complete hexagon rings, host floats."""
    a, n = segment_point_to_point_m / 2, n_rings
    p = sqrt(3) * a + segment_gap_m
    circumscribed = 2 * ((sqrt(3) * n * p / 2 + a) ** 2 + (n * p / 2) ** 2) ** 0.5
    inscribed = (
        sqrt(3) * a
        if n == 0
        else 2
        * (
            (sqrt(3) * n * p / 2 + a / 2) ** 2
            + (sqrt(3) * a / 2 if n % 2 == 0 else 0) ** 2
        )
        ** 0.5
    )
    return circumscribed, inscribed


def _hex_axial_coords(n_rings):
    """Axial centers of a complete hexagonal layout, center first."""
    return [(0, 0)] + [
        (q, r)
        for q in range(-n_rings, n_rings + 1)
        for r in range(-n_rings, n_rings + 1)
        if max(abs(q), abs(r), abs(q + r)) <= n_rings and (q, r) != (0, 0)
    ]


class SegmentedPupil(AbstractPupil):
    """Complete rings of flat-top hexagons, including the center segment.

    Write a=segment_point_to_point_m/2, p=sqrt(3)*a+gap and n=n_rings.
    The outer-ring center at (sqrt(3)*n*p/2, n*p/2) plus vertex (a,0)
    has the maximum radius: D_circ=2*hypot(sqrt(3)*n*p/2+a,n*p/2).
    D_insc is the largest centered circle inside the scalloped outer outline,
    bridging gaps at the perimeter and ignoring internal segment gaps. For
    n>0 its nearest reentrant vertices have x=sqrt(3)*n*p/2+a/2;
    odd rings have a gap bridge at y=0, even rings have a vertex at
    y=sqrt(3)*a/2. Thus D_insc=2*hypot(x,0 or sqrt(3)*a/2).
    For n=0 a single hexagon has D_circ=2*a and D_insc=sqrt(3)*a.
    Area=(1+3*n*(n+1))*6*(sqrt(3)/4)*a**2, the sum of six equilateral
    triangles per segment. Gaps alter pitch and extent, not segment area.

    The segment size, the gap and the two diameters are static host floats in
    float64, derived once at construction, so the frame and the segment mask
    are the same at either leaf precision. The collecting area, derived in
    float64 and cast, is the only leaf. Build a new pupil to change the
    geometry: the diameters are derived, so neither ``eqx.tree_at`` nor
    ``dataclasses.replace`` sets one. Every length scales with the segment size
    and gap together, so a pupil of the same layout and another circumscribed
    diameter is::

        scale = 8.0 / pupil.circumscribed_diameter_m
        resized = SegmentedPupil(
            n_rings=pupil.n_rings,
            segment_point_to_point_m=pupil.segment_point_to_point_m * scale,
            segment_gap_m=pupil.segment_gap_m * scale,
        )

    The resized pupil is another prescription, so it does not inherit the
    old ``pupil_id``.

    Attributes:
        segment_point_to_point_m: Vertex-to-vertex size of one segment in
            meters, a host float.
        segment_gap_m: Gap between neighboring segments in meters, a host float.
        collecting_area_m2: Total segment area in square meters, a leaf.
        circumscribed_diameter_m: Circumscribed diameter in meters, a host float.
        inscribed_diameter_m: Inscribed diameter in meters, a host float.
        n_rings: Number of complete rings around the center segment.
        n_segments: Total number of segments.
        segment_shape: Segment shape, ``"hexagon"``.
    """

    segment_point_to_point_m: float = eqx.field(static=True)
    segment_gap_m: float = eqx.field(static=True)
    collecting_area_m2: Array = eqx.field(converter=as_float_leaf)
    circumscribed_diameter_m: float = eqx.field(static=True)
    inscribed_diameter_m: float = eqx.field(static=True)
    n_rings: int = eqx.field(static=True)
    n_segments: int = eqx.field(static=True)
    segment_shape: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        n_rings,
        segment_point_to_point_m,
        segment_gap_m=0.0,
        segment_shape="hexagon",
        pupil_id=None,
    ):
        """Derive diameters and area from the full hexagonal segment geometry.

        Args:
            n_rings: Number of complete rings around the center segment, nonnegative.
            segment_point_to_point_m: Vertex-to-vertex size of one segment in
                meters, a concrete positive scalar.
            segment_gap_m: Gap between neighboring segments in meters, a
                concrete nonnegative scalar.
            segment_shape: Segment shape; only ``"hexagon"`` is supported.
            pupil_id: Identifier of the declared prescription, a non-empty
                string, or None for unknown.

        Raises:
            TypeError: If the segment size or gap is traced.
            ValueError: If the shape, ring count, size or gap is invalid.
        """
        self.pupil_id = _check_pupil_id(pupil_id)
        if segment_shape != "hexagon":
            raise ValueError("segment_shape must be hexagon")
        if int(n_rings) != n_rings or n_rings < 0:
            raise ValueError("n_rings must be a nonnegative integer")
        size = _structural_length("segment_point_to_point_m", segment_point_to_point_m)
        gap = _structural_length("segment_gap_m", segment_gap_m)
        if size <= 0 or gap < 0:
            raise ValueError("segment size must be positive and gap nonnegative")
        self.n_rings = int(n_rings)
        self.n_segments = 1 + 3 * self.n_rings * (self.n_rings + 1)
        self.segment_shape = segment_shape
        self.segment_point_to_point_m = size
        self.segment_gap_m = gap
        circumscribed, inscribed = _segmented_diameters(self.n_rings, size, gap)
        self.circumscribed_diameter_m = circumscribed
        self.inscribed_diameter_m = inscribed
        self.collecting_area_m2 = self.n_segments * 3 * sqrt(3) / 2 * (size / 2) ** 2

    def diameter(self, convention):
        """Return meters under one of the two explicit diameter conventions.

        Args:
            convention: ``"circumscribed"`` or ``"inscribed"``.

        Returns:
            Diameter in meters under that convention, a host float.
        """
        if convention == "circumscribed":
            return self.circumscribed_diameter_m
        if convention == "inscribed":
            return self.inscribed_diameter_m
        raise ValueError(f"Unknown diameter convention: {convention!r}")

    @property
    def segment_flat_to_flat_m(self) -> float:
        """Twice the hexagon apothem, sqrt(3)/2 times vertex-to-vertex size."""
        return self.segment_point_to_point_m * sqrt(3) / 2

    @property
    def segment_pitch_m(self) -> float:
        """Neighboring segment center distance in meters."""
        return self.segment_flat_to_flat_m + self.segment_gap_m

    @property
    def segment_centers_m(self) -> np.ndarray:
        """Flat-top lattice coordinates, ordered (x, y), center segment first.

        Returns:
            NumPy float64 array of shape ``(n_segments, 2)`` in meters.
        """
        axial = np.asarray(_hex_axial_coords(self.n_rings), dtype=np.float64)
        q, r = axial[:, 0], axial[:, 1]
        return self.segment_pitch_m * np.stack(
            (sqrt(3) / 2 * (q + r), (r - q) / 2), axis=-1
        )

    @property
    def outline(self) -> Outline:
        """The exact edge of the open area in meters, one loop for each segment.

        Draw the entrance of an optic from it. The modes of the segments have the same
        edges, and another drawing of the pupil under them, such as ``sample``, leaves
        a wrong path in the cells on an edge.
        """
        return Outline.from_loops(self._loops(), unit="m", frame="pupil")

    @property
    def segment_outlines(self) -> tuple[Outline, ...]:
        """The loops of ``outline`` one by one, in the order of the centers."""
        return tuple(
            Outline.from_loops([loop], unit="m", frame="pupil")
            for loop in self._loops()
        )

    def _loops(self):
        """The six edges of each segment, counterclockwise."""
        a, h = self.segment_point_to_point_m / 2, self.segment_flat_to_flat_m / 2
        corners = np.array(
            [(a, 0), (a / 2, h), (-a / 2, h), (-a, 0), (-a / 2, -h), (a / 2, -h)]
        )
        for center in self.segment_centers_m:
            points = [tuple(point) for point in center + corners]
            yield [
                Segment(*ends)
                for ends in zip(points, points[1:] + points[:1], strict=True)
            ]

    def amplitude(self, grid):
        """Return the binary entrance mask from sample(grid).

        Args:
            grid: Pupil grid in meters or circumscribed diameters.

        Returns:
            Union of the segments at the pixel centers. The modes of the segments
            need the exact shares of ``outline`` instead.
        """
        return self.sample(grid)

    def sample(
        self, grid: PixelGrid, *, subpixels: int = 1, per_segment: bool = False
    ) -> Array:
        """Sample the open area of closed flat-top hexagons at subcell midpoints.

        Geometry is static host float64 so a change in field precision cannot
        move a segment edge. Shared points belong to the first axial segment.

        Args:
            grid: Pupil pixels in meters or circumscribed diameters.
            subpixels: Positive number of midpoint samples along each axis.
            per_segment: Return the disjoint contributions in segment order.

        Returns:
            Open fractions (Y, X) or (segment, Y, X) at the collecting area
            precision. Points place an edge to a share of a cell only. The exact
            edges, which the modes of the segments follow, are in ``outline``.

        Raises:
            ValueError: For non-pupil units or invalid sampling.
        """
        if grid.unit not in ("pupil_diameter", "meter"):
            raise ValueError("sample requires a pupil_diameter or meter grid")
        if isinstance(subpixels, bool) or index(subpixels) < 1:
            raise ValueError("subpixels must be a positive integer")
        scale = self.circumscribed_diameter_m if grid.unit == "pupil_diameter" else 1.0
        radius = self.segment_point_to_point_m / 2
        height = self.segment_flat_to_flat_m / 2
        ny, nx = grid.shape
        (a, b), (c, d) = grid.basis
        # Bound each segment in pixel coordinates, including partially lit cells.
        corners = (
            np.array(
                [
                    [-radius, -height],
                    [-radius, height],
                    [radius, -height],
                    [radius, height],
                ]
            )
            / scale
        )
        x, y = grid.centered_axes()
        windows = []
        for cx, cy in self.segment_centers_m:
            dx, dy = grid._basis_inverse(
                cx / scale + corners[:, 0], cy / scale + corners[:, 1]
            )
            ix = np.flatnonzero((x >= dx.min() - 1) & (x <= dx.max() + 1))
            iy = np.flatnonzero((y >= dy.min() - 1) & (y <= dy.max() + 1))
            windows.append((cx, cy, iy, ix))

        counts = np.zeros((self.n_segments if per_segment else 1, ny, nx))
        offsets = (np.arange(subpixels) + 0.5) / subpixels - 0.5
        # Keep one subpixel phase at a time, independent of the refinement.
        for oy in offsets:
            for ox in offsets:
                occupied = np.zeros(grid.shape, dtype=bool)
                for k, (cx, cy, iy, ix) in enumerate(windows):
                    cols = x[None, ix] + ox
                    rows = y[iy, None] + oy
                    u = np.abs((a * cols + b * rows) * scale - cx)
                    v = np.abs((c * cols + d * rows) * scale - cy)
                    inside = (v <= height) & (sqrt(3) * u + v <= 2 * height)
                    window = np.ix_(iy, ix)
                    if per_segment:
                        counts[k][window] += inside & ~occupied[window]
                    occupied[window] |= inside
                if not per_segment:
                    counts[0] += occupied
        coverage = counts if per_segment else counts[0]
        return jnp.asarray(coverage / subpixels**2, dtype=self.collecting_area_m2.dtype)

    def __repr__(self):
        """Summarize aperture extents, segment count and collecting area.

        Returns:
            One-line summary string.
        """
        return (
            f"SegmentedPupil(D_circ={self.circumscribed_diameter_m:.3g} m, "
            f"D_insc={self.inscribed_diameter_m:.3g} m, "
            f"{self.n_segments} hexagon segs, {self.n_rings} rings, "
            f"area={self.collecting_area_m2:.3g} m^2)"
        )


_FRAME_DIAMETER_RTOL = 1e-6  # tol: algorithm, 1 ppm relative diameter mismatch


def check_pupil_matches_frame(pupil, frame, *, source="coronagraph"):
    """Raise when a lambda/D frame was measured for another pupil diameter.

    The frame carries the diameter its angular scale was computed for, in the
    convention it names; a pupil of another diameter would take the angular
    scale from one telescope and the collecting area from another.

    Args:
        pupil: The pupil whose diameter is checked.
        frame: The ``Frame`` of the coronagraph tables or curves.
        source: What carries the frame, for the error message.

    Raises:
        ValueError: If the pupil diameter differs from ``frame.diameter_m``.
    """
    supplied = float(pupil.diameter(frame.diameter_convention))
    if not math.isclose(
        supplied, frame.diameter_m, rel_tol=_FRAME_DIAMETER_RTOL, abs_tol=0.0
    ):
        raise ValueError(
            f"pupil {frame.diameter_convention} diameter {supplied} m "
            f"differs from the {source}'s lambda/D frame ({frame.diameter_m} m); "
            f"build the pupil with the {source}'s diameters"
        )
