"""Pupil geometry with explicit diameter conventions and collecting areas."""

import abc
import math
from math import sqrt

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from equinox import AbstractVar
from hwoutils.leaves import as_float_leaf, is_traced
from jaxtyping import Array

from optixstuff.grids import Frame


class AbstractPupil(eqx.Module):
    """Aperture geometry in metres, independent of its optical consumers.

    The pupil also names the calibrated prescription it stands for, when it
    declares one: ``pupil_id`` is a short identifier or ``None`` for unknown.
    Two known and different identifiers refuse to pair a coronagraph product
    with this pupil.

    Attributes:
        collecting_area_m2: Collecting area in square meters.
        pupil_id: Identifier of the declared prescription, or None.
    """

    collecting_area_m2: AbstractVar[float]
    pupil_id: str | None = eqx.field(default=None, static=True, kw_only=True)

    @abc.abstractmethod
    def diameter(self, convention: str) -> float:
        """Return metres for static 'circumscribed' or 'inscribed'; else raise.

        Args:
            convention: ``"circumscribed"`` or ``"inscribed"``.

        Returns:
            Diameter in meters under that convention.
        """

    def _host_diameter(self, convention: str) -> float:
        """Diameter in metres as a host float64, for static geometry.

        Pupils that keep their float64 construction values override this, so a
        static value built from it does not depend on the leaf precision.

        Args:
            convention: ``"circumscribed"`` or ``"inscribed"``.

        Returns:
            Diameter in meters under that convention.
        """
        return float(self.diameter(convention))

    def frame(self, reference_wavelength_nm, convention="circumscribed") -> Frame:
        """Build static lambda/D geometry from this pupil's declared diameter.

        The frame takes the float64 diameter the pupil was built from, so it is
        the same Frame whether the diameter leaves are float32 or float64.

        Args:
            reference_wavelength_nm: Reference wavelength in nm of the lambda/D scale.
            convention: Diameter convention, ``"circumscribed"`` or ``"inscribed"``.

        Returns:
            The Frame carrying the diameter under that convention.
        """
        return Frame(
            reference_wavelength_nm, self._host_diameter(convention), convention
        )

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

    All dimensions are metres. For a filled circular aperture only, the
    inscribed diameter may be omitted and defaults to the circumscribed one.
    Area is supplied independently; it never determines either diameter.

    Attributes:
        circumscribed_diameter_m: Circumscribed diameter in meters.
        inscribed_diameter_m: Inscribed diameter in meters.
        collecting_area_m2: Collecting area in square meters.
    """

    circumscribed_diameter_m: Array = eqx.field(converter=as_float_leaf)
    inscribed_diameter_m: Array = eqx.field(converter=as_float_leaf)
    collecting_area_m2: Array = eqx.field(converter=as_float_leaf)
    _host_diameters_m: tuple | None = eqx.field(static=True, repr=False)

    def __init__(
        self,
        *,
        circumscribed_diameter_m,
        collecting_area_m2,
        inscribed_diameter_m=None,
        pupil_id=None,
        _host_diameters_m=None,
    ):
        """Store both diameter conventions and the independently measured area.

        Args:
            circumscribed_diameter_m: Circumscribed diameter in meters.
            collecting_area_m2: Collecting area in square meters.
            inscribed_diameter_m: Inscribed diameter in meters; defaults to the
                circumscribed diameter.
            pupil_id: Identifier of the declared prescription, a non-empty
                string, or None for unknown.
            _host_diameters_m: Float64 diameters carried through
                ``dataclasses.replace``; leave None.
        """
        self.pupil_id = _check_pupil_id(pupil_id)
        self.circumscribed_diameter_m = circumscribed_diameter_m
        self.inscribed_diameter_m = (
            circumscribed_diameter_m
            if inscribed_diameter_m is None
            else inscribed_diameter_m
        )
        self.collecting_area_m2 = collecting_area_m2
        self._host_diameters_m = _host_values(
            circumscribed_diameter_m,
            circumscribed_diameter_m
            if inscribed_diameter_m is None
            else inscribed_diameter_m,
            carried=_host_diameters_m,
        )

    def _host_diameter(self, convention):
        """The float64 construction diameter while its leaf still holds it.

        Args:
            convention: ``"circumscribed"`` or ``"inscribed"``.

        Returns:
            Diameter in meters under that convention.
        """
        leaf = self.diameter(convention)
        host = self._host_diameters_m
        index = 0 if convention == "circumscribed" else 1
        return _construction_value(leaf, None if host is None else host[index])

    def diameter(self, convention):
        """Return the explicitly selected diameter in metres.

        Args:
            convention: ``"circumscribed"`` or ``"inscribed"``.

        Returns:
            Diameter in meters under that convention.
        """
        if convention == "circumscribed":
            return self.circumscribed_diameter_m
        if convention == "inscribed":
            return self.inscribed_diameter_m
        raise ValueError(f"Unknown diameter convention: {convention!r}")

    def amplitude(self, grid):
        """Filled circular aperture sampled on a pupil grid.

        Args:
            grid: Centred pupil-plane ``PixelGrid`` in units of the pupil diameter;
                the disk has radius 0.5 in those units.

        Returns:
            Array of shape ``grid.shape`` at the precision of the pupil's
            leaves, 1 on and inside the disk, 0 outside. It is sampled on the
            host, so ``grid`` must be concrete.
        """
        x = (np.arange(grid.shape[1]) - grid.center_x) * grid.step
        y = (np.arange(grid.shape[0]) - grid.center_y) * grid.step
        inside = x[None, :] ** 2 + y[:, None] ** 2 <= 0.25
        return jnp.asarray(inside, dtype=self.circumscribed_diameter_m.dtype)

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


def _host_values(*values, carried=None):
    """Concrete scalars as host float64 values, or None for traced or batched ones.

    ``carried`` holds float64 values a rebuilt pupil (``dataclasses.replace``)
    passes back; each is kept where its value still rounds to the input.
    """
    if any(is_traced(v) or np.ndim(v) != 0 for v in values):
        return None
    carried = (None,) * len(values) if carried is None else carried
    return tuple(
        _construction_value(v, c) for v, c in zip(values, carried, strict=True)
    )


def _construction_value(leaf, host):
    """A host float64 value of ``leaf``: its construction value when unchanged.

    A float32 leaf holds its float64 input rounded, so static geometry built
    from the leaf would depend on the precision. While the leaf still equals
    the construction value cast to its dtype, that value is returned; a leaf
    replaced since (``eqx.tree_at``) is returned as its own value, and a traced
    leaf raises when it is converted.
    """
    if host is None or is_traced(leaf):
        return float(leaf)
    value = np.asarray(leaf)
    if np.asarray(host, dtype=value.dtype) == value:
        return host
    return float(value)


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
    """Axial centres of a complete hexagonal layout, centre first."""
    return [(0, 0)] + [
        (q, r)
        for q in range(-n_rings, n_rings + 1)
        for r in range(-n_rings, n_rings + 1)
        if max(abs(q), abs(r), abs(q + r)) <= n_rings and (q, r) != (0, 0)
    ]


class SegmentedPupil(AbstractPupil):
    """Complete rings of flat-top hexagons, including the centre segment.

    Write a=segment_point_to_point_m/2, p=sqrt(3)*a+gap and n=n_rings.
    The outer-ring centre at (sqrt(3)*n*p/2, n*p/2) plus vertex (a,0)
    has the maximum radius: D_circ=2*hypot(sqrt(3)*n*p/2+a,n*p/2).
    D_insc is the largest centred circle inside the scalloped outer outline,
    bridging gaps at the perimeter and ignoring internal segment gaps. For
    n>0 its nearest reentrant vertices have x=sqrt(3)*n*p/2+a/2;
    odd rings have a gap bridge at y=0, even rings have a vertex at
    y=sqrt(3)*a/2. Thus D_insc=2*hypot(x,0 or sqrt(3)*a/2).
    For n=0 a single hexagon has D_circ=2*a and D_insc=sqrt(3)*a.
    Area=(1+3*n*(n+1))*6*(sqrt(3)/4)*a**2, the sum of six equilateral
    triangles per segment. Gaps alter pitch and extent, not segment area.

    Attributes:
        segment_point_to_point_m: Vertex-to-vertex size of one segment in meters.
        segment_gap_m: Gap between neighboring segments in meters.
        collecting_area_m2: Total segment area in square meters.
        circumscribed_diameter_m: Circumscribed diameter in meters.
        inscribed_diameter_m: Inscribed diameter in meters.
        n_rings: Number of complete rings around the center segment.
        n_segments: Total number of segments.
        segment_shape: Segment shape, ``"hexagon"``.
    """

    segment_point_to_point_m: Array = eqx.field(converter=as_float_leaf)
    segment_gap_m: Array = eqx.field(converter=as_float_leaf)
    collecting_area_m2: Array = eqx.field(converter=as_float_leaf)
    circumscribed_diameter_m: Array = eqx.field(converter=as_float_leaf)
    inscribed_diameter_m: Array = eqx.field(converter=as_float_leaf)
    n_rings: int = eqx.field(static=True)
    n_segments: int = eqx.field(static=True)
    segment_shape: str = eqx.field(static=True)
    _host_segment_m: tuple = eqx.field(static=True, repr=False)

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
            segment_point_to_point_m: Vertex-to-vertex size of one segment in meters.
            segment_gap_m: Gap between neighboring segments in meters.
            segment_shape: Segment shape; only ``"hexagon"`` is supported.
            pupil_id: Identifier of the declared prescription, a non-empty
                string, or None for unknown.
        """
        self.pupil_id = _check_pupil_id(pupil_id)
        if segment_shape != "hexagon":
            raise ValueError("segment_shape must be hexagon")
        if int(n_rings) != n_rings or n_rings < 0:
            raise ValueError("n_rings must be a nonnegative integer")
        if segment_point_to_point_m <= 0 or segment_gap_m < 0:
            raise ValueError("segment size must be positive and gap nonnegative")
        self.n_rings = int(n_rings)
        self.n_segments = 1 + 3 * self.n_rings * (self.n_rings + 1)
        self.segment_shape = segment_shape
        self.segment_point_to_point_m = segment_point_to_point_m
        self.segment_gap_m = segment_gap_m
        # The geometry is derived on the host in float64 and kept there, so
        # static values built from it do not depend on the leaf precision.
        self._host_segment_m = _host_values(segment_point_to_point_m, segment_gap_m)
        circumscribed, inscribed = _segmented_diameters(
            self.n_rings, *self._host_segment_m
        )
        self.circumscribed_diameter_m = circumscribed
        self.inscribed_diameter_m = inscribed
        a = self._host_segment_m[0] / 2
        self.collecting_area_m2 = self.n_segments * 3 * sqrt(3) / 2 * a**2

    def _host_geometry(self):
        """Host float64 segment size, gap and diameters while the leaves hold them.

        Returns:
            ``(point_to_point_m, gap_m, circumscribed_m)``; each is the float64
            construction value unless its leaf has been replaced since.
        """
        size, gap = self._host_segment_m
        circumscribed, _ = _segmented_diameters(self.n_rings, size, gap)
        return (
            _construction_value(self.segment_point_to_point_m, size),
            _construction_value(self.segment_gap_m, gap),
            _construction_value(self.circumscribed_diameter_m, circumscribed),
        )

    def _host_diameter(self, convention):
        """The float64 diameter derived from the construction geometry.

        Args:
            convention: ``"circumscribed"`` or ``"inscribed"``.

        Returns:
            Diameter in meters under that convention.
        """
        leaf = self.diameter(convention)
        diameters = _segmented_diameters(self.n_rings, *self._host_segment_m)
        index = 0 if convention == "circumscribed" else 1
        return _construction_value(leaf, diameters[index])

    def diameter(self, convention):
        """Return metres under one of the two explicit diameter conventions.

        Args:
            convention: ``"circumscribed"`` or ``"inscribed"``.

        Returns:
            Diameter in meters under that convention.
        """
        if convention == "circumscribed":
            return self.circumscribed_diameter_m
        if convention == "inscribed":
            return self.inscribed_diameter_m
        raise ValueError(f"Unknown diameter convention: {convention!r}")

    @property
    def segment_flat_to_flat_m(self):
        """Twice the hexagon apothem, sqrt(3)/2 times vertex-to-vertex size."""
        return self.segment_point_to_point_m * sqrt(3) / 2

    @property
    def segment_pitch_m(self):
        """Neighbouring segment centre distance in metres."""
        return self.segment_flat_to_flat_m + self.segment_gap_m

    @property
    def segment_centers_m(self):
        """Flat-top lattice (n_segments, 2) coordinates, ordered (x,y)."""
        axial = jnp.asarray(_hex_axial_coords(self.n_rings))
        q, r = axial[:, 0], axial[:, 1]
        return self.segment_pitch_m * jnp.stack(
            (sqrt(3) / 2 * (q + r), (r - q) / 2), axis=-1
        )

    def amplitude(self, grid):
        """Hexagonal segments sampled on a pupil grid, gaps dark.

        Args:
            grid: Centred pupil-plane ``PixelGrid`` in units of the
                circumscribed diameter; the lattice is placed at its metre
                size over that scale.

        Returns:
            Array of shape ``grid.shape`` at the precision of the pupil's
            leaves, 1 inside a segment and 0 in the gaps and outside, the
            union of the flat-top hexagons of ``segment_centers_m``. It is
            sampled on the host in double precision from the concrete segment
            geometry, so the pupil's leaves must be concrete: a traced segment
            size or gap raises.
        """
        # Decide coverage on the host in double precision from the float64
        # construction geometry, so the mask is the same at either leaf
        # precision.
        size, gap, scale = self._host_geometry()
        x = (np.arange(grid.shape[1]) - grid.center_x) * grid.step * scale
        y = (np.arange(grid.shape[0]) - grid.center_y) * grid.step * scale
        a = size / 2
        pitch = size * sqrt(3) / 2 + gap
        axial = np.asarray(_hex_axial_coords(self.n_rings), dtype=np.float64)
        q, r = axial[:, 0], axial[:, 1]
        centers = pitch * np.stack((sqrt(3) / 2 * (q + r), (r - q) / 2), axis=-1)
        inside = np.zeros(grid.shape, dtype=bool)
        for cx, cy in centers:
            dx = np.abs(x - cx)[None, :]
            dy = np.abs(y - cy)[:, None]
            inside |= (dy <= sqrt(3) / 2 * a) & (sqrt(3) * dx + dy <= sqrt(3) * a)
        return jnp.asarray(inside, dtype=self.segment_point_to_point_m.dtype)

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
    scale from one telescope and the collecting area from another. Traced
    diameters are skipped.

    Args:
        pupil: The pupil whose diameter is checked.
        frame: The ``Frame`` of the coronagraph tables or curves.
        source: What carries the frame, for the error message.

    Returns:
        None.

    Raises:
        ValueError: If the pupil diameter differs from ``frame.diameter_m``.
    """
    supplied = pupil.diameter(frame.diameter_convention)
    if isinstance(supplied, jax.core.Tracer):
        return
    if not math.isclose(
        float(supplied), frame.diameter_m, rel_tol=_FRAME_DIAMETER_RTOL, abs_tol=0.0
    ):
        raise ValueError(
            f"pupil {frame.diameter_convention} diameter {float(supplied)} m "
            f"differs from the {source}'s lambda/D frame ({frame.diameter_m} m); "
            f"build the pupil with the {source}'s diameters"
        )
