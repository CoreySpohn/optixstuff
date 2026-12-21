"""Image geometry and arrays with explicit sampling metadata.

Arrays are (..., y, x); named coordinates are (x, y). Pixel (row j, column i)
is centered at (i, j), so the array corner is (-0.5, -0.5). Coordinates obey
u = B (p - c). A positive (x, y) registration adds to c and moves
content toward larger columns and rows. Reading a displaced image therefore
subtracts that displacement from the sampling coordinates.
"""

import functools
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, fields, replace
from operator import index, mul, truediv
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils import kernels
from hwoutils.angles import same_angle_deg
from hwoutils.constants import arcsec2rad, two_pi
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.leaves import (
    as_float_leaf,
    as_leaf,
    canonical,
    holds_tracer,
    is_traced,
    optional,
)
from hwoutils.map_coordinates import map_coordinates
from hwoutils.numerics import COARSEST, eps
from hwoutils.precision import float_dtype, like, precision_of
from hwoutils.radial import get_center
from hwoutils.transforms import ccw_rotation_matrix

_GRID_RTOL = 1e-9  # tol: algorithm, relative basis and pixel registration


class GridRelation(NamedTuple):
    """Coarse pixel centers expressed as fine indices, in (x, y) order.

    Attributes:
        factor_xy: Positive integer steps between successive centers.
        start_xy: Integer parts of the first center's fine indices.
        phase_xy: Fractional parts in [0, 1), added to the start.
    """

    factor_xy: tuple[int, int]
    start_xy: tuple[int, int]
    phase_xy: tuple[float, float]


def _same_basis(first, second):
    """Compare each physical axis relative to the larger column length."""
    a, b = np.asarray(first), np.asarray(second)
    scale = np.maximum(np.hypot(*a), np.hypot(*b))
    return bool(np.all(np.hypot(*(a - b)) <= _GRID_RTOL * scale))


class _XY(NamedTuple):
    x: object
    y: object


def _cos_sin(angle_deg):
    """Cosine and sine of a degree angle; host floats unless the angle is traced."""
    if is_traced(angle_deg):
        angle = jnp.radians(angle_deg)
        return jnp.cos(angle), jnp.sin(angle)
    angle = math.radians(angle_deg)
    return math.cos(angle), math.sin(angle)


@dataclass(frozen=True)
class Frame:
    """Definition of one lambda/D, including the declared diameter convention.

    The convention labels which physical diameter is supplied; no conversion
    between inscribed and circumscribed diameters is inferred.
    coordinate_model='paraxial_entrance_tilt' (the only supported model)
    identifies small entrance-pupil angular tilts, theta = s * lambda / D
    in radians for a coordinate s in lambda/D. No tangent or sine projection
    is applied. The default retains this linear angular conversion.

    Attributes:
        reference_wavelength_nm: Wavelength in nm at which the frame is defined.
        diameter_m: Telescope diameter in meters, in the stated convention.
        diameter_convention: ``"circumscribed"`` or ``"inscribed"``; labels which
            diameter ``diameter_m`` is.
        coordinate_model: Angular coordinate model; only
            ``"paraxial_entrance_tilt"`` is supported.
    """

    reference_wavelength_nm: float
    diameter_m: float
    diameter_convention: str
    coordinate_model: str = "paraxial_entrance_tilt"

    def __post_init__(self):
        """Store finite positive host floats and validate the diameter label."""
        for name in ("reference_wavelength_nm", "diameter_m"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
            object.__setattr__(self, name, value)
        if self.diameter_convention not in ("circumscribed", "inscribed"):
            raise ValueError("diameter_convention must be circumscribed or inscribed")
        if self.coordinate_model not in ("paraxial_entrance_tilt",):
            raise ValueError("coordinate_model must be 'paraxial_entrance_tilt'")

    def lod_to_arcsec(self, wavelength_nm):
        """Size of one lambda/D in arcsec; wavelength_nm may be traced.

        Args:
            wavelength_nm: Wavelength in nm, scalar or array.

        Returns:
            Angular size of one lambda/D in arcsec, shaped like ``wavelength_nm``.
        """
        return lambda_d_to_arcsec(1.0, wavelength_nm, self.diameter_m)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class SkyOrientation:
    """Position angle of detector +y, north through east, and handedness.

    Let c=cos(pa_y_deg), s=sin(pa_y_deg). Detector +y has sky direction
    (E,N)=(s,c); the orthogonal +x direction is parity*(c,-s). Thus
    x=parity*(E*c-N*s), y=E*s+N*c, with determinant parity. For parity +1,
    x=E*c-N*s; for the inside-sphere parity -1, x=-E*c+N*s. The inverse
    is the transpose since both detector axes are orthonormal.

    Array position angles travel with the grid as leaves. Only concrete
    angles can be compared on the host.

    Attributes:
        pa_y_deg: Position angle of detector +y, north through east, in degrees.
        parity: Handedness of the detector axes, -1 (default) or +1.
    """

    pa_y_deg: float
    parity: int = -1

    def __post_init__(self):
        """Canonicalize host values and reject undefined orientations."""
        if isinstance(self.pa_y_deg, jax.Array):
            object.__setattr__(self, "pa_y_deg", as_float_leaf(self.pa_y_deg))
        else:
            object.__setattr__(self, "pa_y_deg", float(self.pa_y_deg))
        if not is_traced(self.pa_y_deg) and not math.isfinite(self.pa_y_deg):
            raise ValueError("orientation needs finite pa_y_deg")
        object.__setattr__(self, "parity", index(self.parity))
        if self.parity not in (-1, 1):
            raise ValueError("orientation needs parity -1 or +1")

    def tree_flatten(self):
        """Keep header angles static and fitted angles dynamic.

        Returns:
            Array children and host orientation metadata.
        """
        if isinstance(self.pa_y_deg, float):
            return (), (self.pa_y_deg, self.parity)
        return (self.pa_y_deg,), (None, self.parity)

    @classmethod
    def tree_unflatten(cls, metadata, arrays):
        """Restore the roll without inspecting JAX placeholders.

        Args:
            metadata: Fixed angle and parity.
            arrays: Fitted angle, when present.

        Returns:
            Reconstructed orientation.
        """
        result = object.__new__(cls)
        object.__setattr__(result, "pa_y_deg", arrays[0] if arrays else metadata[0])
        object.__setattr__(result, "parity", metadata[1])
        return result

    def sky_to_detector(self, east, north, *, offset_xy=None):
        """Map east/north offsets to named detector (x, y) offsets.

        Args:
            east: East offsets in the sky plane.
            north: North offsets in the sky plane.
            offset_xy: Optional detector displacement in the same units.

        Returns:
            Named (x, y) detector offsets, in the unit of the inputs.
        """
        c, s = _cos_sin(self.pa_y_deg)
        east, north = jnp.asarray(east), jnp.asarray(north)
        x, y = self.parity * (east * c - north * s), east * s + north * c
        if offset_xy is not None:
            x, y = x + offset_xy[0], y + offset_xy[1]
        return _XY(x, y)

    def detector_to_sky(self, x, y):
        """Return named (east, north) offsets in the sky plane.

        Args:
            x: Detector x offsets.
            y: Detector y offsets.

        Returns:
            Named (east, north) offsets, in the unit of the inputs.
        """
        c, s = _cos_sin(self.pa_y_deg)
        x, y = jnp.asarray(x), jnp.asarray(y)
        return _Sky(self.parity * c * x + s * y, -self.parity * s * x + c * y)


class _Sky(NamedTuple):
    east: object
    north: object


def _checked_wavelength(wavelength_nm):
    """Return a concrete positive float, or a traced wavelength unchanged."""
    if is_traced(wavelength_nm):
        return wavelength_nm
    wavelength_nm = float(wavelength_nm)
    if not math.isfinite(wavelength_nm) or wavelength_nm <= 0:
        raise ValueError("wavelength_nm must be positive and finite")
    return wavelength_nm


@jax.tree_util.register_static
@dataclass(frozen=True)
class Measure:
    """Spatial meaning of a value and, for a density, its area denominator.

    Attributes:
        kind: ``"integral"`` (value integrated over the cell), ``"density"`` (point
            sample per unit area) or ``"intensive"`` (point sample with no area
            denominator).
        area: Area denominator of a density, ``"grid"`` or ``"sr"``; None
            otherwise.
    """

    kind: str
    area: str | None = None

    def __post_init__(self):
        """Require a denominator exactly when the stored values are densities."""
        if self.kind == "density":
            if self.area not in ("grid", "sr"):
                raise ValueError("density area must be 'grid' or 'sr'")
        elif self.kind not in ("integral", "intensive") or self.area is not None:
            raise ValueError("expected an integral, density or intensive measure")

    @classmethod
    def integral(cls) -> "Measure":
        """Value integrated over the cell.

        Returns:
            The integral measure.
        """
        return cls("integral")

    @classmethod
    def density(cls, area: str) -> "Measure":
        """Point sample of density per grid unit squared or per steradian.

        Args:
            area: ``"grid"`` for per grid unit squared or ``"sr"`` for per steradian.

        Returns:
            The density measure.
        """
        return cls("density", area)

    @classmethod
    def intensive(cls) -> "Measure":
        """Point sample with no area denominator, such as transmission.

        Returns:
            The intensive measure.
        """
        return cls("intensive")


@jax.tree_util.register_static
@dataclass(frozen=True, kw_only=True)
class Chart:
    """Fixed sample lattice and field convention, with no fitted coordinates.

    Attributes:
        shape: Array shape (rows, columns).
        unit: Coordinate unit, e.g. "arcsec" or "lod".
        center: Nominal optical axis (column, row), geometric by default.
        lattice: Fixed matrix taking pixel steps to chart axes at unit pitch.
        frame: Diffraction frame, required for "lod".
        measure: Spatial measure of samples on this chart.
        reconstruction: Interpolation kernel, as for Image.
        extension: "zero" outside the samples, as defined by Image.
    """

    shape: tuple[int, int] = field(kw_only=False)
    unit: str = field(kw_only=False)
    center: tuple[float, float] | None = None
    lattice: tuple[tuple[float, float], tuple[float, float]] = ((1.0, 0.0), (0.0, 1.0))
    frame: Frame | None = None
    measure: Measure = field(default_factory=Measure.intensive)
    reconstruction: str = "linear"
    extension: str = "zero"

    def __post_init__(self):
        """Freeze concrete geometry and reject unsupported field conventions."""
        shape = tuple(index(n) for n in self.shape)
        if len(shape) != 2 or min(shape) < 1:
            raise ValueError("shape must contain positive (ny, nx)")
        center = get_center(shape)[::-1] if self.center is None else self.center
        if holds_tracer((center, self.lattice)):
            raise ValueError("Chart is static. Put fitted coordinates in Pose")
        center = tuple(map(float, center))
        if len(center) != 2 or not all(map(math.isfinite, center)):
            raise ValueError("centers must be finite")
        basis = np.asarray(self.lattice, dtype=np.float64)
        if basis.shape != (2, 2) or not np.all(np.isfinite(basis)):
            raise ValueError("basis must be finite with shape (2, 2)")
        determinant = basis[0, 0] * basis[1, 1] - basis[0, 1] * basis[1, 0]
        if not np.isfinite(determinant) or determinant == 0:
            raise ValueError("basis must be nonsingular with finite determinant")
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "center", center)
        object.__setattr__(
            self, "lattice", tuple(tuple(map(float, row)) for row in basis)
        )
        if self.unit not in ("pupil_diameter", "meter", "lod", "arcsec", "pixel", "au"):
            raise ValueError("unknown grid unit")
        if self.unit == "lod" and self.frame is None:
            raise ValueError("a lod grid requires a frame")
        if self.frame is not None and not isinstance(self.frame, Frame):
            raise TypeError("frame must be a Frame")
        if not isinstance(self.measure, Measure):
            raise ValueError("measure must be a Measure")
        _validate_reconstruction(self.reconstruction)
        if self.extension != "zero":
            raise ValueError("only zero extension is supported")

    def image(
        self, data, pose: "Pose", *, quantity: str, leading_axes=(), orientation=None
    ) -> "Image":
        """Interpret samples using this chart's field convention.

        Args:
            data: Samples with trailing (rows, columns) axes.
            pose: Calibration of the sample lattice.
            quantity: Numerator unit.
            leading_axes: Names of nonspatial axes.
            orientation: Optional relation to east and north.

        Returns:
            Image carrying the bound geometry and field convention.
        """
        return Image(
            data,
            self.grid(pose, orientation=orientation),
            leading_axes,
            self.measure,
            quantity,
            self.reconstruction,
        )

    def grid(
        self, pose: "Pose", *, orientation: SkyOrientation | None = None
    ) -> "PixelGrid":
        """Bind a live calibration to this lattice.

        Args:
            pose: Pitch, registration and rotation.
            orientation: Optional relation to east and north.

        Returns:
            Grid with this chart and the supplied pose.
        """
        return PixelGrid(chart=self, pose=pose, orientation=orientation)


class Pose(eqx.Module):
    """Live calibration of a chart, with the same sign as detector registration.

    Attributes:
        pitch: Positive spacing in chart units per pixel. Affine calibrations
            may instead supply two signed spacings or a full 2 by 2 matrix.
        shift_xy_px: Displacement of the optical axis in (columns, rows).
        rotation_deg: Rotation of the lattice from +x toward +y, in degrees.
            None fixes the axes. Supply 0.0 for a fitted angle starting at zero.
    """

    pitch: jax.Array
    shift_xy_px: jax.Array
    rotation_deg: jax.Array | None

    def __init__(self, pitch=1.0, shift_xy_px=(0.0, 0.0), rotation_deg=None):
        """Use the pitch precision for all three fit coordinates.

        Args:
            pitch: Spacing or affine calibration in chart units per pixel.
            shift_xy_px: Active displacement in (columns, rows).
            rotation_deg: Optional fitted lattice rotation in degrees.
        """
        self.pitch = as_float_leaf(pitch)
        shift = _check_shift(shift_xy_px)
        if shift is None:
            raise ValueError("shift_xy_px must be a pair")
        self.shift_xy_px = like(shift, self.pitch)
        self.rotation_deg = (
            None
            if rotation_deg is None
            else like(as_float_leaf(rotation_deg), self.pitch)
        )

    def __check_init__(self):
        """Require one invertible calibration."""
        if self.pitch.shape not in ((), (2,), (2, 2)):
            raise ValueError("pitch must be scalar, a pair or a 2 by 2 matrix")
        if self.rotation_deg is not None and self.rotation_deg.ndim:
            raise ValueError("rotation_deg must be scalar")
        if not holds_tracer((self.pitch, self.rotation_deg)):
            pitch = np.asarray(self.pitch)
            if not np.isfinite(pitch).all() or (
                self.rotation_deg is not None and not np.isfinite(self.rotation_deg)
            ):
                raise ValueError("pose must be finite")
            if pitch.ndim == 0 and pitch <= 0:
                raise ValueError("step must be positive and finite")
            if (pitch.ndim == 1 and np.any(pitch == 0)) or (
                pitch.ndim == 2 and np.linalg.det(pitch) == 0
            ):
                raise ValueError("basis must be nonsingular")

    def _basis(self, lattice):
        if self.pitch.ndim == 2:
            matrix = self.pitch @ like(lattice, self.pitch)
        else:
            # Preserve structural zeros for the separable integration rules.
            sx, sy = (self.pitch, self.pitch) if self.pitch.ndim == 0 else self.pitch
            matrix = tuple(
                (a * sx if a else 0.0, b * sy if b else 0.0) for a, b in lattice
            )
        if self.rotation_deg is None:
            return matrix
        return ccw_rotation_matrix(self.rotation_deg) @ jnp.asarray(matrix)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, init=False)
class PixelGrid:
    """A Chart bound to a Pose and an optional sky orientation.

    The positional constructor describes a fixed calibration in host precision.
    Array pitches and fitted poses are PyTree children, including on Image.
    Use Chart.grid for fits and the fixed constructor for header geometry.

    Attributes:
        chart: Static geometry and field convention.
        pose: Live calibration or None for a fixed lattice.
        orientation: Relation of the unit plane to the east/north sky.
    """

    chart: Chart
    pose: Pose | None
    orientation: SkyOrientation | None

    def __init__(
        self,
        shape=None,
        center_x=None,
        center_y=None,
        basis=None,
        unit=None,
        frame=...,
        orientation=None,
        *,
        chart=None,
        pose=None,
    ):
        """Bind a chart, or supply the original pixel geometry.

        Args:
            shape: Array shape (ny, nx).
            center_x: Optical axis column in pixels.
            center_y: Optical axis row in pixels.
            basis: Pixel offsets to unit offsets, a nonsingular 2 by 2 matrix.
            unit: Grid unit.
            frame: Diffraction frame for lambda/D.
            orientation: Relation of the unit plane to the sky.
            chart: Static chart in place of individual geometry fields.
            pose: Optional fitted calibration.
        """
        if basis is not None and any(
            isinstance(v, jax.Array) for v in jax.tree.leaves(basis)
        ):
            (a, b), (c, d) = basis
            diagonal = all(not isinstance(v, jax.Array) and v == 0 for v in (b, c))
            pose = Pose(jnp.asarray((a, d) if diagonal else basis))
            basis = ((1.0, 0.0), (0.0, 1.0))
        if chart is None:
            chart = Chart(
                shape,
                unit,
                center=(center_x, center_y),
                lattice=basis,
                frame=None if frame is ... else frame,
            )
        elif frame is not ... or any(
            v is not None for v in (shape, center_x, center_y, basis, unit)
        ):
            # dataclasses.replace on the original named geometry fields.
            chart = replace(
                chart,
                shape=chart.shape if shape is None else shape,
                unit=chart.unit if unit is None else unit,
                center=(
                    chart.center[0] if center_x is None else center_x,
                    chart.center[1] if center_y is None else center_y,
                ),
                lattice=chart.lattice if basis is None else basis,
                frame=chart.frame if frame is ... else frame,
            )
        if not isinstance(chart, Chart):
            raise TypeError("chart must be a Chart")
        if pose is not None and not isinstance(pose, Pose):
            raise TypeError("pose must be a Pose")
        if orientation is not None and not isinstance(orientation, SkyOrientation):
            raise TypeError("orientation must be a SkyOrientation")
        object.__setattr__(self, "chart", chart)
        object.__setattr__(self, "pose", pose)
        object.__setattr__(self, "orientation", orientation)

    @property
    def shape(self):
        """Array shape (ny, nx)."""
        return self.chart.shape

    @property
    def unit(self):
        """Coordinate unit."""
        return self.chart.unit

    @property
    def frame(self):
        """Diffraction frame, when present."""
        return self.chart.frame

    @property
    def center_x(self):
        """Registered column of the optical axis."""
        return (
            self.chart.center[0]
            if self.pose is None
            else self.chart.center[0] + self.pose.shift_xy_px[0]
        )

    @property
    def center_y(self):
        """Registered row of the optical axis."""
        return (
            self.chart.center[1]
            if self.pose is None
            else self.chart.center[1] + self.pose.shift_xy_px[1]
        )

    @property
    def basis(self):
        """Pixel steps in physical coordinates."""
        return (
            self.chart.lattice
            if self.pose is None
            else self.pose._basis(self.chart.lattice)
        )

    @classmethod
    def regular(cls, shape, step, unit, *, center=None, frame=None, orientation=None):
        """Make an axis-aligned isotropic grid; center defaults to geometric (x,y).

        Args:
            shape: Array shape (ny, nx).
            step: Positive finite spacing in ``unit``. A JAX scalar is a leaf.
            unit: Grid unit, as for the ``unit`` attribute.
            center: Optical axis (x, y) in pixels; the geometric center when None.
            frame: Frame defining lambda/D; required for ``"lod"``.
            orientation: Relation of the unit plane to the sky, or None.

        Returns:
            The axis-aligned isotropic grid.
        """
        if center is None:
            cy, cx = get_center(shape)
            center = (cx, cy)
        if isinstance(step, jax.Array):
            return Chart(shape, unit, center=center, frame=frame).grid(
                Pose(step), orientation=orientation
            )
        step = float(step)
        if not math.isfinite(step) or step <= 0:
            raise ValueError("step must be positive and finite")
        return cls(
            shape,
            center[0],
            center[1],
            ((step, 0.0), (0.0, step)),
            unit,
            frame,
            orientation,
        )

    @classmethod
    def pupil(cls, npix):
        """Square grid spanning one pupil diameter, with geometric center.

        Args:
            npix: Number of pixels along each axis.

        Returns:
            Grid in units of the pupil diameter, with pixel spacing 1 / ``npix``.
        """
        npix = index(npix)
        if npix < 1:
            raise ValueError("npix must be positive")
        return cls.regular((npix, npix), 1 / npix, "pupil_diameter")

    @classmethod
    def focal(cls, npix, step_lod, frame):
        """Square focal grid in lambda/D, with geometric center.

        Args:
            npix: Number of pixels along each axis.
            step_lod: Pixel spacing in lambda/D.
            frame: Frame defining lambda/D.

        Returns:
            Square grid in lambda/D.
        """
        return cls.regular((npix, npix), step_lod, "lod", frame=frame)

    @classmethod
    def from_corner_count(
        cls, shape, center_x, center_y, basis, unit, frame=None, orientation=None
    ):
        """Construct from corner counts, subtracting 0.5 from each center count.

        Arguments match PixelGrid; only center_x and center_y change meaning
        here. For example, a header count 128 becomes center coordinate 127.5.

        Args:
            shape: Array shape (ny, nx).
            center_x: Column center as a corner count, in pixels (a header value);
                0.5 is subtracted.
            center_y: Row center as a corner count, in pixels; 0.5 is subtracted.
            basis: 2 by 2 matrix mapping pixel offsets to offsets in ``unit``.
            unit: Grid unit, as for the ``unit`` attribute.
            frame: Frame defining lambda/D; required for ``"lod"``.
            orientation: Relation of the unit plane to the sky, or None.

        Returns:
            The grid with pixel-center coordinates.
        """
        return cls(
            shape,
            float(center_x) - 0.5,
            float(center_y) - 0.5,
            basis,
            unit,
            frame,
            orientation,
        )

    def centered_axes(self) -> _XY:
        """Center the pixel axes before narrowing.

        Returns:
            Host column and row offsets in pixels, in (x, y) order.
        """
        return _XY(
            np.arange(self.shape[1]) - self.center_x,
            np.arange(self.shape[0]) - self.center_y,
        )

    def regular_axes(self) -> _XY:
        """Scale the axes of a diagonal grid on the host.

        Returns:
            Separable x and y axes in grid units.
        """
        (a, b), (c, d) = self.basis
        if holds_tracer(self.basis) or b != 0 or c != 0:
            raise ValueError("regular axes require a concrete diagonal basis")
        x, y = self.centered_axes()
        return _XY(x * a, y * d)

    def coordinates(self, *, dtype=None):
        """Return named (x, y) arrays of shape (ny, nx), in this grid's unit.

        Args:
            dtype: Real working dtype. Defaults to the traced basis dtype or the
                construction precision for a host grid.

        Returns:
            Named (x, y) arrays of shape (ny, nx) in the grid's unit.
        """
        if dtype is None:
            dtype = (
                jnp.result_type(*self.basis[0], *self.basis[1])
                if holds_tracer(self.basis)
                else float_dtype()
            )
        # A geometric center is an integer or half-integer. When the full
        # offset range is exact, generate indices in the compiled program so
        # a reverse scan can rematerialize them without storing node images.
        if (self.pose is not None or self.is_geometric) and max(
            self.shape
        ) <= 2 ** jnp.finfo(dtype).nmant:
            rows, columns = jnp.indices(self.shape, dtype=dtype)
            return self.pixel_to_unit(columns, rows)
        x, y = self.centered_axes()
        return self._offsets_to_unit(
            jnp.asarray(x, dtype)[None, :], jnp.asarray(y, dtype)[:, None]
        )

    def refined(self, factor: int, margin: int = 0) -> "PixelGrid":
        """Return this grid padded by a native margin and refined by an integer.

        Each native pixel becomes ``factor`` by ``factor`` sub-pixels. The
        basis is divided by ``factor``. The native pixel centre ``c`` sits at
        ``c + margin`` once ``margin`` native pixels are added on every side,
        and at ``factor * (c + margin + 0.5) - 0.5`` in sub-pixel coordinates,
        so every native pixel keeps its footprint and the optical axis keeps
        its physical position.

        Args:
            factor: Positive integer refinement per axis.
            margin: Nonnegative number of native pixels added on every side.

        Returns:
            The padded, refined grid in the same unit, frame and orientation.

        Raises:
            ValueError: If ``factor`` is not positive or ``margin`` is negative.
        """
        factor, margin = index(factor), index(margin)
        if factor < 1 or margin < 0:
            raise ValueError("factor must be positive and margin nonnegative")
        ny, nx = self.shape
        chart = replace(
            self.chart,
            shape=(factor * (ny + 2 * margin), factor * (nx + 2 * margin)),
            center=tuple(factor * (c + margin + 0.5) - 0.5 for c in self.chart.center),
            lattice=tuple(tuple(v / factor for v in row) for row in self.chart.lattice),
        )
        pose = self.pose
        if pose is not None:
            pose = replace(pose, shift_xy_px=pose.shift_xy_px * factor)
        return replace(self, chart=chart, pose=pose)

    def same_registration(self, other: "PixelGrid") -> bool:
        """Compare host grids for registration, allowing construction roundoff.

        Args:
            other: Grid expressed in the same physical coordinates.

        Returns:
            Whether shape, unit, frame and orientation agree exactly, basis
            columns to 1e-9 relative and centers to 1e-9 times the larger
            coordinate magnitude or one pixel, whichever is greater.
        """
        return (
            self.shape == other.shape
            and (self.unit, self.frame, self.orientation)
            == (other.unit, other.frame, other.orientation)
            and _same_basis(self.basis, other.basis)
            and math.isclose(
                self.center_x, other.center_x, rel_tol=_GRID_RTOL, abs_tol=_GRID_RTOL
            )
            and math.isclose(
                self.center_y, other.center_y, rel_tol=_GRID_RTOL, abs_tol=_GRID_RTOL
            )
        )

    def is_refinement_of(self, coarse: "PixelGrid", *, margin: int) -> bool:
        """Check a symmetric, cell-preserving refinement on the host.

        Args:
            coarse: Grid before padding and subdivision.
            margin: Nonnegative padding on each side in coarse pixels.

        Returns:
            Whether one integer factor reproduces both axes and their centers.
        """
        margin = index(margin)
        if margin < 0:
            raise ValueError("margin must be nonnegative")
        factor, rest = divmod(self.shape[0], coarse.shape[0] + 2 * margin)
        return (
            rest == 0
            and factor >= 1
            and self.same_registration(coarse.refined(factor, margin))
        )

    def relation_to(self, coarse: "PixelGrid") -> GridRelation:
        """Locate the coarse centers in this fine grid on the host.

        Args:
            coarse: Grid in the same unit, frame and orientation.

        Returns:
            Along either axis, center k is at start + phase + factor * k.
            Even cell-preserving refinements have a half-sample phase.

        Raises:
            ValueError: If the axes are incompatible, a step is not a positive
                integer multiple, or a center lies outside the fine array.
        """
        if (self.unit, self.frame, self.orientation) != (
            coarse.unit,
            coarse.frame,
            coarse.orientation,
        ):
            raise ValueError("grids must share unit, frame and orientation")
        fine = np.asarray(self.basis)
        ratios = np.hypot(*coarse.basis) / np.hypot(*fine)
        factors = tuple(map(round, ratios))
        if min(factors) < 1 or not _same_basis(fine * factors, coarse.basis):
            raise ValueError(
                "coarse basis must be positive integer multiples of the fine axes"
            )

        starts, phases = [], []
        for axis, (q, fine_c, coarse_c) in enumerate(
            zip(
                factors,
                (self.center_x, self.center_y),
                (coarse.center_x, coarse.center_y),
                strict=True,
            )
        ):
            first = fine_c - q * coarse_c
            nearest = round(first)
            if math.isclose(first, nearest, rel_tol=_GRID_RTOL, abs_tol=_GRID_RTOL):
                first = float(nearest)
            last = first + q * (coarse.shape[1 - axis] - 1)
            if first < 0 or last > self.shape[1 - axis] - 1 + _GRID_RTOL:
                raise ValueError("fine grid must contain every coarse pixel center")
            start = math.floor(first)
            starts.append(start)
            phases.append(first - start)
        return GridRelation(factors, tuple(starts), tuple(phases))

    def padded(self, margin: int) -> "PixelGrid":
        """Return this grid with ``margin`` native pixels added on every side.

        The pixel size, the unit, the frame and the physical position of every
        existing pixel are unchanged. The host helper behind the contract that
        a fine grid refines the target grid plus a margin.

        Args:
            margin: Nonnegative number of native pixels added on every side.

        Returns:
            The padded grid; this grid when ``margin`` is zero.

        Raises:
            ValueError: If ``margin`` is negative.
        """
        return self.refined(1, margin)

    def corners(self) -> np.ndarray:
        """Return the four outer (x, y) corners, starting at pixel (-0.5, -0.5).

        The corners follow increasing column index first, then increasing row
        index. Like the grid metadata, the result uses host precision.

        Returns:
            Array of shape (4, 2) of (x, y) corners in the grid's unit.
        """
        ny, nx = self.shape
        pixels = np.array(
            [(-0.5, -0.5), (nx - 0.5, -0.5), (nx - 0.5, ny - 0.5), (-0.5, ny - 0.5)]
        )
        return (pixels - (self.center_x, self.center_y)) @ np.asarray(self.basis).T

    def extent(self) -> tuple[float, float, float, float]:
        """Return outer edges (x0, x1, y0, y1) in increasing pixel-index order.

        Reflected axes have descending edges. Resample rotated or sheared
        grids before drawing with imshow.

        Returns:
            Outer edges (x0, x1, y0, y1) in the grid's unit.
        """
        if self.basis[0][1] != 0 or self.basis[1][0] != 0:
            raise ValueError("resample a rotated or sheared grid before display")
        first, _, last, _ = self.corners()
        return float(first[0]), float(last[0]), float(first[1]), float(last[1])

    def radius(self, *, dtype=None) -> jax.Array:
        """Distance from the optical axis at each pixel center, in grid units.

        Args:
            dtype: Real working dtype, as in :meth:`coordinates`.

        Returns:
            Array of shape (ny, nx) of distances in the grid's unit.
        """
        return jnp.hypot(*self.coordinates(dtype=dtype))

    def pixel_to_unit(self, x, y):
        """Map named pixel-center coordinates (x, y) to offsets in unit.

        Args:
            x: Pixel-center column coordinates.
            y: Pixel-center row coordinates.

        Returns:
            Named (x, y) offsets from the optical axis in the grid's unit.
        """
        dx, dy = jnp.asarray(x) - self.center_x, jnp.asarray(y) - self.center_y
        return self._offsets_to_unit(dx, dy)

    def _offsets_to_unit(self, dx, dy):
        (a, b), (c, d) = self.basis
        return _XY(a * dx + b * dy, c * dx + d * dy)

    def _basis_inverse(self, x, y):
        """Apply the inverse of the basis to (x, y): pixel offsets, no center."""
        (a, b), (c, d) = self.basis
        det = a * d - b * c
        return (d * x - b * y) / det, (a * y - c * x) / det

    def unit_to_pixel(self, x, y):
        """Invert the basis and center, returning named pixel coordinates (x,y).

        Args:
            x: Offsets along x in the grid's unit.
            y: Offsets along y in the grid's unit.

        Returns:
            Named (x, y) pixel coordinates.
        """
        dx, dy = self._basis_inverse(jnp.asarray(x), jnp.asarray(y))
        return _XY(dx + self.center_x, dy + self.center_y)

    def shift_to_pixels(self, shift):
        """Convert a displacement in the grid's unit to pixels, for ``shift_xy_px``.

        Applies the inverse of the basis alone: a displacement has no center.
        The (x, y) axes are the grid's own unit axes, so the result is the
        detector-frame pixel shift that does not turn with the sky orientation.
        Linear and differentiable in ``shift``, which may be traced.

        Args:
            shift: Displacement (x, y) in the grid's unit (arcsec, or lambda/D
                for a lod grid); shape (2,).

        Returns:
            Floating array (columns, rows) of shape (2,), in pixels of this grid.

        Raises:
            ValueError: If ``shift`` does not have shape (2,).
        """
        shift = jnp.asarray(shift)
        if shift.shape != (2,):
            raise ValueError("shift must have shape (2,): (x, y) in the grid's unit")
        shift = shift.astype(jnp.result_type(shift, 1.0))
        return jnp.stack(self._basis_inverse(shift[0], shift[1]))

    @property
    def is_geometric(self) -> bool:
        """Whether the center is exactly ((nx-1)/2, (ny-1)/2), in pixels.

        Tolerance is zero: integer and half-integer centers are exactly
        representable, and even a small displacement breaks pixel-flip
        symmetry. This does not constrain the basis or orientation.
        """
        cy, cx = get_center(self.shape)
        return self.center_x == cx and self.center_y == cy

    @property
    def step(self) -> float:
        """Positive scalar spacing; raise for rotated or anisotropic bases."""
        (a, b), (c, d) = self.chart.lattice
        if self.pose is not None and (
            self.pose.rotation_deg is not None or self.pose.pitch.ndim
        ):
            raise ValueError("step requires a positive isotropic axis-aligned basis")
        if b != 0 or c != 0 or a != d or a <= 0:
            raise ValueError("step requires a positive isotropic axis-aligned basis")
        return a if self.pose is None else a * self.pose.pitch

    @property
    def pixel_area(self) -> float:
        """Absolute basis determinant, in unit squared."""
        (a, b), (c, d) = self.basis
        return abs(a * d - b * c)

    def cell_area(self, area: str) -> float:
        """Return cell area in grid units squared or, for an arcsec grid, sr.

        Args:
            area: ``"grid"`` for grid units squared or ``"sr"`` for steradians.

        Returns:
            Area of one cell in the requested denominator.
        """
        if area == "grid":
            return self.pixel_area
        if area != "sr":
            raise ValueError("area must be 'grid' or 'sr'")
        if self.unit != "arcsec":
            raise ValueError("steradian cell area requires an arcsec grid")
        return self.pixel_area * arcsec2rad**2

    def _converted(self, unit, frame, scale, operation):
        chart = replace(self.chart, unit=unit, frame=frame)
        if self.pose is not None:
            pose = replace(self.pose, pitch=operation(self.pose.pitch, scale))
        elif isinstance(scale, jax.Array):
            pose = Pose(operation(1.0, scale))
        else:
            pose = None
            chart = replace(
                chart,
                lattice=tuple(
                    tuple(operation(v, scale) for v in row) for row in chart.lattice
                ),
            )
        return replace(self, chart=chart, pose=pose)

    def to_arcsec(self, wavelength_nm) -> "PixelGrid":
        """Convert a lod grid at a wavelength to arcsec geometry.

        The basis scales by lambda/D at wavelength_nm, preserving centers and
        retaining the frame. A traced wavelength scales the pose pitch.

        Args:
            wavelength_nm: Wavelength in nm; may be traced.

        Returns:
            The grid in arcsec.
        """
        if self.unit != "lod":
            raise ValueError("to_arcsec requires a lod grid")
        wavelength_nm = _checked_wavelength(wavelength_nm)
        scale = self.frame.lod_to_arcsec(wavelength_nm)
        return self._converted("arcsec", self.frame, scale, mul)

    def to_lod(self, wavelength_nm, frame: Frame) -> "PixelGrid":
        """Convert an arcsec grid to lambda/D geometry in the given frame.

        A traced wavelength scales the pose pitch.

        Args:
            wavelength_nm: Wavelength in nm; may be traced.
            frame: Frame defining lambda/D.

        Returns:
            The grid in lambda/D.
        """
        if self.unit != "arcsec":
            raise ValueError("to_lod requires an arcsec grid")
        wavelength_nm = _checked_wavelength(wavelength_nm)
        scale = frame.lod_to_arcsec(wavelength_nm)
        return self._converted("lod", frame, scale, truediv)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, eq=False)
class GridArray:
    """Array (..., y, x) with a grid and names for every leading axis.

    Construction validates shape and names. PyTree reconstruction bypasses
    construction checks, as JAX may insert placeholders or map away an axis.
    When returning a container with a changed rank, supply the new axis names.

    Attributes:
        data: Array of shape (..., ny, nx).
        grid: PixelGrid of the last two axes.
        leading_axes: One name per leading axis of ``data``.
    """

    data: jax.Array
    grid: PixelGrid
    leading_axes: tuple[str, ...]

    def __post_init__(self):
        """Convert data and validate spatial shape and leading-axis labels."""
        object.__setattr__(self, "data", jnp.asarray(self.data))
        object.__setattr__(self, "leading_axes", tuple(self.leading_axes))
        if self.data.ndim < 2 or self.data.shape[-2:] != self.grid.shape:
            raise ValueError("data spatial shape must match grid.shape")
        if len(self.leading_axes) != self.data.ndim - 2:
            raise ValueError("leading_axes count must match data leading dimensions")
        if any(not isinstance(name, str) or not name for name in self.leading_axes):
            raise ValueError("leading_axes must contain nonempty strings")

    def tree_flatten(self):
        """Expose data and geometry, retaining axis and field metadata.

        Returns:
            Data and grid children and the static metadata tuple.
        """
        metadata = tuple(getattr(self, field.name) for field in fields(self)[2:])
        return (self.data, self.grid), metadata

    @classmethod
    def tree_unflatten(cls, metadata, arrays):
        """Rebuild transformed containers without converting JAX placeholders.

        Args:
            metadata: Static fields in declaration order after the grid.
            arrays: Data and grid children.

        Returns:
            The rebuilt container.
        """
        result = object.__new__(cls)
        for attribute, value in zip(fields(cls), (*arrays, *metadata), strict=True):
            object.__setattr__(result, attribute.name, value)
        return result


PLANE_QUANTITIES = ("image", "variance", "standard_deviation")
"""Words naming what a plane of values is: the quantity itself, its variance or
its standard deviation. ExposureData and ZeroPoint read this one enumeration;
a unit string is derived from it for display only."""

_PLANE_FORMS = dict(
    zip(PLANE_QUANTITIES, ((1, "{}"), (2, "({})^2"), (1, "std({})")), strict=True)
)


def plane_power(plane: str) -> int:
    """Return the power of a unit conversion factor that a plane scales by.

    Args:
        plane: A member of ``PLANE_QUANTITIES``.

    Returns:
        1 for an image or a standard deviation, 2 for a variance.

    Raises:
        ValueError: If ``plane`` is not a member of ``PLANE_QUANTITIES``.
    """
    if plane not in _PLANE_FORMS:
        raise ValueError(f"plane must be one of {PLANE_QUANTITIES}, got {plane!r}")
    return _PLANE_FORMS[plane][0]


def plane_unit(unit: str, plane: str) -> str:
    """Derive the display unit string of a plane from its numerator unit.

    Args:
        unit: Numerator unit of the image values, such as ``"MJy"``.
        plane: A member of ``PLANE_QUANTITIES``.

    Returns:
        ``unit``, ``(unit)^2`` or ``std(unit)``.

    Raises:
        ValueError: If ``plane`` is not a member of ``PLANE_QUANTITIES``.
    """
    plane_power(plane)
    return _PLANE_FORMS[plane][1].format(unit)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, eq=False)
class Image(GridArray):
    """Image samples with their spatial measure and numerator unit.

    Reconstruction specifies nearest, linear, Keys cubic, cubic spline, or
    band-limited interpolation. Samples beyond the array are zero: an image ends
    where its data end. The local kernels (nearest, linear and cubic) sum those
    zero-extended samples and are not clipped, so their reconstruction reaches
    past the array by the kernel's reach; ``cubic_spline`` and ``band_limited``
    are restricted to the footprint ``[-1/2, N - 1/2]`` of each axis.

    ``cubic_spline`` is the interpolating cubic B-spline of the samples with the
    not-a-knot end condition: the coefficients are a linear map of the samples
    alone (a prefilter, the inverse of the tridiagonal 1/6, 2/3, 1/6 system
    closed by continuity of the third derivative at the second and the
    second-to-last sample), and the reconstruction is restricted to the
    footprint ``[-1/2, N - 1/2]`` of each axis. It reproduces cubic
    polynomials exactly over the whole footprint. Every coefficient depends on
    every sample, with a weight that falls by about 0.268 per cell, so like
    ``band_limited`` it has no finite reach. It suits products that are
    band-limited at the table pitch, including tables cut inside a bright
    field; it rings at a hard edge and is not for zero-filled masks.

    Attributes:
        measure: Spatial meaning of the values.
        quantity: Numerator unit of the values, without a per-steradian
            denominator.
        reconstruction: Interpolation, ``"nearest"``, ``"linear"``, ``"cubic"``,
            ``"cubic_spline"`` or ``"band_limited"``.
        footprint: ``"box"`` when the values are true cell integrals of a
            continuous field, so the pixel box is already in them, else None.
            A detector must not integrate such an image over its pixels again.
            Only an integral measure can carry it.
        cutoff_cycles_per_sample: Highest spatial frequency of a
            ``"band_limited"`` image as ``(x, y)`` cycles per sample of its own
            grid, set by the producer from the pupil extent, the shortest
            wavelength and the grid basis; None when not declared. The tag
            describes this grid; ``resample`` converts it to the new grid.
    """

    measure: Measure
    quantity: str
    reconstruction: str = "linear"
    footprint: str | None = field(default=None, kw_only=True)
    cutoff_cycles_per_sample: tuple[float, float] | None = field(
        default=None, kw_only=True
    )

    def __post_init__(self):
        """Validate array geometry and the interpretation of image values."""
        super().__post_init__()
        if not isinstance(self.measure, Measure):
            raise ValueError("measure must be a Measure")
        if self.measure.kind == "density":
            self.grid.cell_area(self.measure.area)
        _validate_reconstruction(self.reconstruction)
        if self.footprint not in (None, "box"):
            raise ValueError("footprint must be None or 'box'")
        if self.footprint == "box" and self.measure.kind != "integral":
            raise ValueError("only an integral image can carry the box footprint")
        if self.cutoff_cycles_per_sample is not None:
            cutoff = tuple(float(value) for value in self.cutoff_cycles_per_sample)
            if len(cutoff) != 2 or not all(
                math.isfinite(value) and value > 0 for value in cutoff
            ):
                raise ValueError(
                    "cutoff_cycles_per_sample must be a finite positive (x, y) pair"
                )
            if self.reconstruction != "band_limited":
                raise ValueError("only a band_limited image has a cutoff")
            object.__setattr__(self, "cutoff_cycles_per_sample", cutoff)
        if not isinstance(self.quantity, str) or not self.quantity.strip():
            raise ValueError("quantity must be a nonempty unit string")
        if re.search(r"/\s*sr\b|\bsr\s*(?:\^|\*\*)?\{?-1\b", self.quantity):
            raise ValueError("quantity must contain only the numerator unit")

    @property
    def chart(self) -> Chart:
        """The lattice with the field convention of these samples."""
        return replace(
            self.grid.chart, measure=self.measure, reconstruction=self.reconstruction
        )

    def sky_mapping(self, *, parity=None, roll_deg=None) -> "SkyMapping":
        """Read the sky orientation of a standalone angular image.

        Args:
            parity: Optional redundant hardware parity.
            roll_deg: Optional host roll, checked to one float32 spacing.

        Returns:
            The mapping with the orientation removed from its grid.
        """
        orientation = self.grid.orientation
        if orientation is None:
            raise ValueError("image grid requires a sky orientation")
        if parity is not None and orientation.parity != parity:
            raise ValueError("image orientation conflicts with hardware parity")
        if roll_deg is not None:
            angle = orientation.pa_y_deg
            roll = float(roll_deg)
            spacing = np.spacing(np.float32(max(abs(angle), abs(roll))))
            if not same_angle_deg(angle, roll, atol_deg=spacing):
                raise ValueError("image orientation conflicts with exposure roll")
        return SkyMapping(replace(self.grid, orientation=None), orientation)

    def integrated(self) -> "Image":
        """Convert a point density to a cell integral by the midpoint rule.

        Returns:
            The Image with an integral measure; itself when already integral.
        """
        area = self._integration_area()
        if area is None:
            return self
        return self._with_measure(self.data * area, Measure.integral())

    def _integration_area(self):
        """Area factor for density samples, or None for existing integrals."""
        if self.measure.kind == "intensive":
            raise ValueError("an intensive image has no cell integral")
        if self.measure.kind == "integral":
            return None
        return self.grid.cell_area(self.measure.area)

    def density(self, area: str) -> "Image":
        """Express values as density per unit area, averaging cell integrals.

        Args:
            area: ``"grid"`` for per grid unit squared or ``"sr"`` for per steradian.

        Returns:
            The Image with a density measure.
        """
        measure = Measure.density(area)
        target_area = self.grid.cell_area(area)
        if self.measure == measure:
            return self
        if self.measure.kind == "intensive":
            raise ValueError("an intensive image has no area denominator")
        if self.measure.kind == "integral":
            values = self.data / target_area
        else:
            values = self.data * (self.grid.cell_area(self.measure.area) / target_area)
        return self._with_measure(values, measure)

    def _with_measure(self, data, measure):
        # vmap can temporarily remove leading dimensions from the data.
        metadata = (
            self.leading_axes,
            measure,
            self.quantity,
            self.reconstruction,
            self.footprint if measure.kind == "integral" else None,
            self.cutoff_cycles_per_sample,
        )
        return Image.tree_unflatten(metadata, (data, self.grid))


class SkyMapping(eqx.Module):
    """One angular detector grid, sky orientation and optional target offset.

    Pixel pairs are (column, row). Sky pairs are (east, north) in arcseconds.
    The detector offset is added after rotation and stays fixed under roll.

    Attributes:
        grid: Unoriented angular detector geometry.
        roll_deg: Position angle of detector +y east of north.
        parity: Hardware handedness.
        offset_xy_arcsec: Optional detector displacement of the target.
    """

    grid: PixelGrid
    roll_deg: jax.Array
    parity: int = eqx.field(static=True)
    offset_xy_arcsec: jax.Array | None = eqx.field(converter=optional(as_float_leaf))

    def __init__(
        self, grid: PixelGrid, orientation: SkyOrientation, offset_xy_arcsec=None
    ):
        """Bind the sky transform of a single image.

        Args:
            grid: Unoriented detector grid in arcseconds.
            orientation: Roll and parity of this event.
            offset_xy_arcsec: Detector (x, y) pointing offset in arcseconds.
        """
        if grid.unit != "arcsec" or grid.orientation is not None:
            raise ValueError("require an unoriented arcsec grid")
        if not isinstance(orientation, SkyOrientation):
            raise TypeError("a SkyOrientation is required")
        self.grid = grid
        self.roll_deg = as_float_leaf(orientation.pa_y_deg)
        self.parity = orientation.parity
        self.offset_xy_arcsec = offset_xy_arcsec

    def __check_init__(self):
        """Require a single, finite pointing."""
        if self.roll_deg.ndim:
            raise ValueError("select one roll")
        offset = self.offset_xy_arcsec
        if offset is not None and (
            offset.shape != (2,)
            or (not is_traced(offset) and not np.isfinite(np.asarray(offset)).all())
        ):
            raise ValueError("offset_xy_arcsec must be a finite pair")

    @property
    def orientation(self) -> SkyOrientation:
        """The detector +y position angle and hardware parity."""
        return SkyOrientation(self.roll_deg, self.parity)

    def sky_to_pixel(self, east_arcsec, north_arcsec) -> _XY:
        """Project a target-relative sky position.

        Args:
            east_arcsec: Eastward separation in arcseconds.
            north_arcsec: Northward separation in arcseconds.

        Returns:
            Detector (column, row) at integer pixel centers.
        """
        x, y = self.orientation.sky_to_detector(
            east_arcsec, north_arcsec, offset_xy=self.offset_xy_arcsec
        )
        return self.grid.unit_to_pixel(x, y)

    def _to_sky(self, x, y):
        if self.offset_xy_arcsec is not None:
            x, y = x - self.offset_xy_arcsec[0], y - self.offset_xy_arcsec[1]
        return self.orientation.detector_to_sky(x, y)

    def pixel_to_sky(self, x_px, y_px) -> _Sky:
        """Invert the detector projection.

        Args:
            x_px: Pixel column.
            y_px: Pixel row.

        Returns:
            East and north offsets in arcseconds from the commanded target.
        """
        return self._to_sky(*self.grid.pixel_to_unit(x_px, y_px))

    def sky_coordinates(self) -> _Sky:
        """Evaluate the mapping at all pixel centers.

        Returns:
            Full (ny, nx) arrays of east and north offsets in arcseconds.
        """
        return self._to_sky(*self.grid.coordinates(dtype=self.roll_deg.dtype))

    def sky_axes(self) -> _Sky:
        """Read a separable sky grid with zero roll and a diagonal basis.

        Returns:
            East and north offsets along the column and row axes in arcseconds.
        """
        if is_traced(self.roll_deg) or not same_angle_deg(
            float(self.roll_deg), 0, atol_deg=0
        ):
            raise ValueError("sky axes require an unrotated orientation")
        x, y = self.grid.regular_axes()
        dx, dy = (0, 0) if self.offset_xy_arcsec is None else self.offset_xy_arcsec
        return _Sky(
            self.parity * (like(x, self.roll_deg) - dx), like(y, self.roll_deg) - dy
        )


def can_reconstruct(cutoff_cycles_per_sample: tuple[float, float]) -> bool:
    """Test a frequency box against the reconstruction limit on the host.

    Args:
        cutoff_cycles_per_sample: The (x, y) cutoff after mapping to the
            output grid, in cycles per output sample.

    Returns:
        Whether both components fit within Nyquist, allowing 32 float64
        epsilons of relative roundoff in the grid map. Collection with a
        Fourier response requires the stricter limit in require_band_limit.
    """
    limit = 0.5 * (1 + 32 * np.finfo(float).eps)
    return len(cutoff_cycles_per_sample) == 2 and all(
        0 <= value <= limit for value in cutoff_cycles_per_sample
    )


def require_band_limit(image: Image) -> tuple[float, float]:
    """Return the declared cutoff of a band-limited image, strictly sub-Nyquist.

    A Fourier operation on the samples is exact only when the field has no
    energy at or above the Nyquist frequency of its grid. The producer of the
    image declares that limit; an image without one is refused, so no builder
    can be bypassed.

    Args:
        image: Image with ``reconstruction="band_limited"``.

    Returns:
        The ``(x, y)`` cutoff in cycles per sample.

    Raises:
        ValueError: If the reconstruction is not band-limited, no cutoff is
            declared, or either cutoff is not strictly below 0.5.
    """
    if image.reconstruction != "band_limited":
        raise ValueError(
            "expected a band_limited image, got reconstruction "
            f"{image.reconstruction!r}"
        )
    cutoff = image.cutoff_cycles_per_sample
    if cutoff is None:
        raise ValueError(
            "a band_limited image must declare cutoff_cycles_per_sample "
            "(set by the producer from the pupil extent, the shortest wavelength "
            "and the grid basis)"
        )
    if not all(value < 0.5 for value in cutoff):
        raise ValueError(
            f"cutoff_cycles_per_sample {cutoff} must be strictly below 0.5: "
            "the field is under-sampled on this grid"
        )
    return cutoff


def _validate_reconstruction(reconstruction):
    """Reject unknown reconstruction names before tracing numeric operations."""
    if reconstruction not in _RECONSTRUCTION_MARGIN:
        raise ValueError(
            "reconstruction must be nearest, linear, cubic, cubic_spline, or "
            "band_limited"
        )


def _same_orientation(first, second):
    """Equality that never converts a traced angle to a host bool."""
    return first is second or (
        not holds_tracer((first.pa_y_deg, second.pa_y_deg)) and first == second
    )


def _map_angles(source, target):
    """Check the common frame and return the orientation angles, if any."""
    if source.unit != target.unit:
        raise ValueError("mapping requires matching grid units")
    if source.unit == "lod" and source.frame != target.frame:
        raise ValueError("lod mapping requires equal frames")
    if (source.orientation is None) != (target.orientation is None):
        raise ValueError("mapping requires both orientations or neither")
    return (
        ()
        if source.orientation is None
        else (source.orientation.pa_y_deg, target.orientation.pa_y_deg)
    )


def _orientation_transform(source, target, xp, dtype):
    """Map the target unit plane to the source unit plane through the sky."""

    def orientation_matrix(orientation):
        c, s = _cos_sin(orientation.pa_y_deg)
        return xp.array(
            [[orientation.parity * c, -orientation.parity * s], [s, c]], dtype=dtype
        )

    transform = xp.eye(2, dtype=dtype)
    if source.orientation is not None and not _same_orientation(
        source.orientation, target.orientation
    ):
        transform = (
            orientation_matrix(source.orientation)
            @ orientation_matrix(target.orientation).T
        )
    return transform


def _pixel_map(source, target):
    """Compose the target-to-source linear map through the sky plane.

    The map is a NumPy array for host grids and a JAX array when a basis or an
    orientation angle is traced.
    """
    angles = _map_angles(source, target)
    first, second = source.basis, target.basis
    traced = holds_tracer((first, second, angles, source.center_x, target.center_x))
    xp = jnp if traced else np
    dtype = (
        jnp.result_type(
            *first[0],
            *first[1],
            *second[0],
            *second[1],
            *angles,
        )
        if traced
        else None
    )
    transform = _orientation_transform(source, target, xp, dtype)
    return xp.linalg.solve(
        xp.asarray(first, dtype=dtype),
        transform @ xp.asarray(second, dtype=dtype),
    )


def _band_limited_matrix(n_source, positions, width, pad_factor, dtype, integrate):
    """Build one target-by-source DFT interpolation or box-integration matrix.

    Positions and width may be traced; the matrix is then built with JAX
    operations and is differentiable in both. Host inputs give a NumPy matrix.
    """
    xp = jnp if holds_tracer((positions, width)) else np
    positions = xp.asarray(positions)
    n_padded = math.ceil(pad_factor * n_source)
    frequencies = np.fft.fftfreq(n_padded).astype(dtype)
    phase_step = dtype.type(two_pi)
    low, high = positions.dtype.type(-0.5), positions.dtype.type(n_source - 0.5)
    if integrate:
        left = xp.clip(positions - width / 2, low, high)
        right = xp.clip(positions + width / 2, low, high)
        length = (right - left).astype(dtype)
        positions = ((left + right) / 2).astype(dtype)
        weights = (length / width)[:, None] * xp.sinc(frequencies * length[:, None])
    else:
        weights = ((positions >= low) & (positions <= high))[:, None]
        positions = xp.clip(positions, low, high).astype(dtype)
    evaluate = xp.exp(1j * (phase_step * positions[:, None] * frequencies))
    evaluate = evaluate * weights
    # At integer source indices the signed frequencies wrap exactly as in a DFT.
    transformed = xp.fft.fft(evaluate, axis=-1)
    return (transformed[:, :n_source] / n_padded).astype(evaluate.dtype)


def _box_antiderivative(t, xp):
    """Integral of the nearest (unit box) kernel from -inf to t, piecewise in t."""
    return xp.where(
        t < -0.5, t.dtype.type(0), xp.where(t < 0.5, t + 0.5, t.dtype.type(1))
    )


_LOCAL_ANTIDERIVATIVE = {
    "nearest": _box_antiderivative,
    "linear": kernels.hat_primitive,
    "cubic": kernels.keys_primitive,
}


@functools.lru_cache(maxsize=32)
def _not_a_knot_prefilter(n_source):
    """Map from N samples to the N + 4 cubic B-spline coefficients ``c_-2..c_N+1``.

    ``c_-1..c_N`` solve the interpolation conditions
    ``(c_n-1 + 4 c_n + c_n+1) / 6 = d_n`` and the not-a-knot conditions (zero
    fourth difference of the coefficients about knots 1 and N - 2, a continuous
    third derivative there). The ghosts ``c_-2`` and ``c_N+1`` continue the end
    pieces, so the expansion is the not-a-knot spline, end pieces extended, on
    [-1, N]. Host float64.
    """
    if n_source < 4:
        raise ValueError("cubic_spline needs at least 4 samples along each axis")
    m = n_source + 2  # unknowns c_-1 .. c_N at columns 0 .. N+1
    system = np.zeros((m, m))
    rows = np.arange(n_source)
    system[rows, rows] = 1 / 6
    system[rows, rows + 1] = 4 / 6
    system[rows, rows + 2] = 1 / 6
    fourth = np.array([-1.0, 4.0, -6.0, 4.0, -1.0])
    system[n_source, 0:5] = fourth
    system[n_source + 1, m - 5 : m] = fourth
    rhs = np.zeros((m, n_source))
    rhs[rows, rows] = 1.0
    inner = np.linalg.solve(system, rhs)
    low = fourth[1:] @ inner[0:4]
    high = fourth[1:][::-1] @ inner[m - 4 : m]
    prefilter = np.vstack([low, inner, high])
    prefilter.setflags(write=False)
    return prefilter


def _cubic_spline_matrix(n_source, positions, width, dtype, integrate):
    """Target-by-source matrix of a not-a-knot cubic spline along one axis.

    With ``integrate`` each row integrates the spline over [p - w/2, p + w/2]
    clipped to the footprint [-1/2, N - 1/2], in source pixels; otherwise it
    samples the spline at p, zero outside the footprint. Positions and width
    may be traced; the matrix is then built with JAX operations.
    """
    xp = jnp if holds_tracer((positions, width)) else np
    positions = xp.asarray(positions)
    knots = np.arange(-2, n_source + 2, dtype=positions.dtype)
    if integrate:
        left, right = positions.dtype.type(-0.5), positions.dtype.type(n_source - 0.5)
        low = xp.clip(positions - width / 2, left, right)
        high = xp.clip(positions + width / 2, left, right)
        basis = kernels.cardinal_cubic_primitive(
            high[:, None] - knots, xp=xp
        ) - kernels.cardinal_cubic_primitive(low[:, None] - knots, xp=xp)
    else:
        inside = (positions >= -0.5) & (positions <= n_source - 0.5)
        basis = xp.where(
            inside[:, None],
            kernels.cardinal_cubic(positions[:, None] - knots, xp=xp),
            positions.dtype.type(0),
        )
    prefilter = _not_a_knot_prefilter(n_source)
    if xp is np:
        return (basis @ prefilter).astype(dtype)
    return basis.astype(dtype) @ jnp.asarray(prefilter, dtype=dtype)


def _footprint_matrix(n_source, positions, width, reconstruction, dtype):
    """Integral of each source sample's cardinal function over each target pixel.

    Rows are target pixels [p - w/2, p + w/2] along one axis and columns are
    source samples, in source pixels. The local kernels sum zero-extended
    samples and are not clipped, so a covering grid collects the sum of the
    samples exactly; the cubic spline is restricted to the footprint.
    """
    if reconstruction == "cubic_spline":
        return _cubic_spline_matrix(n_source, positions, width, dtype, True)
    antiderivative = _LOCAL_ANTIDERIVATIVE[reconstruction]
    xp = jnp if holds_tracer((positions, width)) else np
    positions = xp.asarray(positions)
    samples = np.arange(n_source, dtype=positions.dtype)
    high = positions[:, None] + width / 2 - samples
    low = positions[:, None] - width / 2 - samples
    matrix = antiderivative(high, xp=xp) - antiderivative(low, xp=xp)
    return matrix.astype(dtype)


def _traced_geometry(*grids):
    """Whether comparing grid geometry would inspect a traced value."""
    # A pose captured by a compiled read has concrete leaves but computes
    # traced centers. A fit may also vary just the displacement.
    return any(
        holds_tracer((grid.center_x, grid.basis))
        or (grid.orientation is not None and is_traced(grid.orientation.pa_y_deg))
        for grid in grids
    )


def _unscaled_transform(source, target):
    """Return the relative orientation for known diagonal bases, else None."""
    angles = _map_angles(source, target)
    if holds_tracer(angles) and not _same_orientation(
        source.orientation, target.orientation
    ):
        return None
    # An angle leaf may change without a new trace, even at zero.
    for grid in (source, target):
        if grid.pose is not None and (
            grid.pose.rotation_deg is not None or grid.pose.pitch.ndim == 2
        ):
            return None
        if grid.chart.lattice[0][1] or grid.chart.lattice[1][0]:
            return None
    return _orientation_transform(source, target, np, None)


def _require_axis_aligned(name, source_grid, target_grid, mapping):
    """Require diagonal bases and a diagonal map independently of traced pitch."""
    if holds_tracer(mapping):
        transform = _unscaled_transform(source_grid, target_grid)
        if transform is None:
            raise NotImplementedError(
                f"{name} reconstruction needs axis-aligned bases and a known "
                "relative orientation"
            )
        matrices = (transform,)
    else:
        matrices = (source_grid.basis, target_grid.basis, mapping)
    for matrix in matrices:
        matrix = np.asarray(matrix)
        tolerance = 32 * np.finfo(float).eps * np.max(np.abs(matrix))
        if np.any(np.abs(matrix[[0, 1], [1, 0]]) > tolerance):
            raise NotImplementedError(
                f"{name} reconstruction does not support rotated or sheared "
                "grid bases or composed maps"
            )


def _shift_xy(shift_xy_px, shift_pix=None, *, center_shift=None):
    """Normalize legacy spellings once to active (column, row) displacement."""
    if center_shift is not None:
        if shift_xy_px is not None or shift_pix is not None:
            raise ValueError("supply only shift_xy_px or center_shift")
        return _check_shift(center_shift, name="center_shift")[::-1]
    if shift_pix is not None:
        if shift_xy_px is not None:
            raise ValueError("supply only shift_xy_px or shift_pix")
        shift_xy_px = shift_pix
    return _check_shift(shift_xy_px)


def _check_shift(shift_xy_px, *, name="shift_xy_px"):
    """Keep host displacements in float64 and traced ones in working precision."""
    if shift_xy_px is None:
        return None
    traced = holds_tracer(shift_xy_px)
    shift = jnp.asarray(shift_xy_px) if traced else np.asarray(shift_xy_px)
    if shift.shape != (2,):
        raise ValueError(f"{name} must have shape (2,)")
    if shift.dtype.kind not in "iuf" or (not traced and not np.all(np.isfinite(shift))):
        raise ValueError(f"{name} must be a pair of finite real numbers")
    if traced:
        return shift.astype(jnp.result_type(shift, 1.0))
    return np.asarray(shift, dtype=np.float64)


# Coverage counts a corner within this many float32 spacings (at the magnitude
# of the terms that place it) of a source edge as on the edge, in every
# precision, so host, traced, float32 and float64 reads make one decision.
_COVERAGE_ULPS = 16  # tol: algorithm, 16 float32 spacings of the corner terms


def require_grid_for_shift(grid, shift_xy_px):
    """Raise when a shift is requested without the grid it is measured on.

    Args:
        grid: The requested grid, or None for native samples.
        shift_xy_px: The requested ``shift_xy_px``, or None.

    Raises:
        ValueError: If ``shift_xy_px`` is given and ``grid`` is None.
    """
    if shift_xy_px is not None and grid is None:
        raise ValueError("shift_xy_px needs a grid; native samples are not shifted")


def _axis_positions(source_grid, target_grid, mapping, shift, data):
    """Target pixel centers in source pixels and pixel widths, for x then y.

    shift, when given, displaces the image by (x, y) target pixels: the target
    pixel samples the source where the unshifted image lay a shift earlier.
    ``data`` is the image read; a traced map or shift is cast like it, so the
    positions take the image's precision.
    """
    traced = holds_tracer((mapping, shift))
    xp = jnp if traced else np
    dtype = mapping.dtype
    if traced:
        dtype = precision_of(data)
        mapping = like(mapping, data)
        shift = None if shift is None else like(shift, data)
    axes = []
    for axis, source_center, target_center in (
        (0, source_grid.center_x, target_grid.center_x),
        (1, source_grid.center_y, target_grid.center_y),
    ):
        ratio = mapping[axis, axis]
        offset = target_center if shift is None else target_center + shift[axis]
        positions = (
            xp.arange(target_grid.shape[1 - axis], dtype=dtype) - offset
        ) * ratio + source_center
        axes.append((source_grid.shape[1 - axis], positions, abs(ratio)))
    return axes


# Density images whose ``on_grid`` read is the footprint integral of the
# declared reconstruction. A band-limited density is absent because its
# present read (cell integrals, then the box integral of ``resample``) is
# already the footprint integral of its reconstruction.
_FOOTPRINT_READS = frozenset({"nearest", "linear", "cubic", "cubic_spline"})


def _reads_footprint(measure, reconstruction):
    """Whether ``on_grid`` integrates the reconstruction over each pixel.

    The one predicate for the read and its margin: ``on_grid`` routes by it
    and ``_read_margins`` gives such a read the sampling margin, measured from
    the pixel corners.
    """
    return measure.kind == "density" and reconstruction in _FOOTPRINT_READS


def _footprint_integral(image, source_grid, target_grid, shift=None):
    """Integral of a density's declared reconstruction over each target pixel.

    The density is reconstructed from its point samples and integrated over the
    footprint of every target pixel, in the area the density is per: a
    ``grid`` density in the units of ``image.grid`` and an ``sr`` density in
    steradians, with the source cell area taken as ``Image.integrated`` takes
    it. ``source_grid`` is ``image.grid`` expressed in the target's unit. The
    result is a cell integral that keeps the reconstruction name. The read is
    axis-aligned only: a rotated or sheared map raises NotImplementedError.
    """
    mapping = _pixel_map(source_grid, target_grid)
    _require_axis_aligned(image.reconstruction, source_grid, target_grid, mapping)
    integral = _integrate_samples(image, source_grid, target_grid, mapping, shift)
    metadata = (
        image.leading_axes,
        Measure.integral(),
        image.quantity,
        image.reconstruction,
        None,
        None,
    )
    return Image.tree_unflatten(
        metadata, (integral * image._integration_area(), target_grid)
    )


def _integrate_samples(image, source_grid, target_grid, mapping, shift):
    """Integrate the field in source-pixel coordinates."""
    data = jnp.asarray(image.data, dtype=jnp.result_type(image.data, 1.0))
    wx, wy = (
        jnp.asarray(
            _footprint_matrix(
                n, positions, width, image.reconstruction, data.real.dtype
            ),
            dtype=data.dtype,
        )
        for n, positions, width in _axis_positions(
            source_grid, target_grid, mapping, shift, data
        )
    )
    return wy @ data @ wx.T


_RECONSTRUCTION_MARGIN = {
    "nearest": 0.0,
    "linear": 0.5,
    "cubic": 2.0,
    "cubic_spline": 2.0,
    "band_limited": 2.0,
}


# Kernel half-support in target pixels, for the deposit form of a read.
_DEPOSIT_HALF_SUPPORT = {"nearest": 0.5, "linear": 1.0, "cubic": 2.0}


def _deposits(source_grid, target_grid, measure, reconstruction):
    """Whether ``resample`` deposits cell integrals instead of sampling.

    True for a cell-integral measure, a nearest, linear or cubic
    reconstruction, and target pixels at least as large as source cells. The
    answer is a host bool for host geometry and a traced boolean when the
    pixel areas are traced.
    """
    if measure.kind != "integral" or reconstruction not in _DEPOSIT_HALF_SUPPORT:
        return False
    return target_grid.pixel_area / source_grid.pixel_area >= 1.0


def _read_margins(source_grid, target_grid, reconstruction, measure, mapping):
    """Margins along the source x and y axes of the read ``resample`` performs.

    Sampling reaches the reconstruction margin. Depositing reaches the kernel
    half-support k in target pixels, so a pixel whose extent along a source
    axis is g cells reaches ``(k - 1/2) g - 1/2`` cells past its edge, never
    less than the sampling margin. g is the row sum of absolute values of the
    target-to-source map, which is the bounding extent of a rotated pixel.
    """
    _validate_reconstruction(reconstruction)
    sampling = _RECONSTRUCTION_MARGIN[reconstruction]
    if (
        _reads_footprint(measure, reconstruction)
        or reconstruction not in _DEPOSIT_HALF_SUPPORT
    ):
        return sampling, sampling
    deposit = _deposits(source_grid, target_grid, measure, reconstruction)
    traced = holds_tracer((deposit, mapping))
    if not traced and not deposit:
        return sampling, sampling
    half_support = _DEPOSIT_HALF_SUPPORT[reconstruction]
    xp = jnp if traced else np
    extent = xp.sum(xp.abs(xp.asarray(mapping)), axis=1)
    margins = xp.maximum(sampling, (half_support - 0.5) * extent - 0.5)
    margins = xp.where(deposit, margins, margins.dtype.type(sampling))
    return margins[0], margins[1]


# Reconstructions whose read depends on samples at every distance.
_NO_FINITE_REACH = frozenset({"cubic_spline", "band_limited"})


def _all_valid(xp, valid, first_x, last_x, first_y, last_y):
    """Whether every cell of each inclusive index box is inside and valid.

    A summed-area table of ``valid`` counts the valid cells of each box,
    clipped to the array; the box is all valid when that count equals its
    unclipped area, so cells beyond the array count as missing.
    """
    ny, nx = valid.shape
    counts = xp.cumsum(xp.cumsum(xp.asarray(valid, dtype=xp.int32), axis=0), axis=1)
    table = xp.pad(counts, ((1, 0), (1, 0)))
    geometry = jnp if holds_tracer((first_x, last_x, first_y, last_y)) else np
    x0, x1 = (geometry.clip(i, 0, nx).astype(np.int32) for i in (first_x, last_x + 1))
    y0, y1 = (geometry.clip(i, 0, ny).astype(np.int32) for i in (first_y, last_y + 1))
    count = table[y1, x1] - table[y0, x1] - table[y1, x0] + table[y0, x0]
    area = (last_x - first_x + 1) * (last_y - first_y + 1)
    return count == area.astype(np.int32)


def coverage(
    source_grid: PixelGrid,
    target_grid: PixelGrid,
    margin: float = 0.0,
    *,
    reconstruction: str | None = None,
    measure: Measure | None = None,
    valid=None,
    shift_xy_px=None,
    shift_pix=None,
):
    """Boolean (ny, nx) of target pixels wholly inside the source footprint.

    A target pixel is covered when all four corners of its footprint map into
    the source footprint shrunk by a margin in source pixels on every side, so
    a pixel that straddles the edge is not covered. Orientation and basis are
    handled as in resample. The result is static geometry: a host array for
    host grids and a traced array when a basis is traced.

    The margin is either given or derived from the read. Pass ``margin``
    in source cells to exclude pixels whose sampled value depends on the
    zero beyond the data. Pass ``reconstruction``
    and ``measure`` together for the margin of the read ``resample`` performs
    on these grids: the reconstruction margin when the read samples, and the
    larger reach of the deposit form when a cell integral lands on pixels at
    least as large as the cells, computed per source axis from the pixel's
    extent along it (so it holds under rotation and for non-square pixels).
    The deposit margin is ``max(m, (k - 1/2) g - 1/2)`` cells for a pixel of g
    cells and kernel half-support k in pixels (1/2 nearest, 1 linear, 2
    cubic). The cubic spline and band-limited reconstructions have no finite
    reach. Their two-cell margin marks the support boundary. They never
    deposit, so their margin is the sampling margin for every measure.
    ``on_grid`` reads every density by the
    footprint integral of its reconstruction, over the whole pixel (a
    band-limited one through the box integral of ``resample``), so pass the
    native density measure for that read: its margin is the sampling margin
    measured from the pixel corners, which is what ``coverage`` tests. The
    integral measure of the ``on_grid`` output gives the deposit rule for
    nearest, linear and cubic, which is never too small and may be a ring too
    wide. An intensive map is sampled at the pixel centers, and its margin is
    the sampling margin.

    ``valid`` narrows the footprint to the source cells that hold data, for a
    product whose array is wider than its data (zero-filled where ``valid`` is
    False). A target pixel is then covered only when, in addition, no cell
    without data lies within the margin of its footprint: the bounding box of
    its four mapped corners, grown by the margin on each source axis, touches
    only cells where ``valid`` is True. For nearest, linear and cubic, whose
    kernels have finite reach, the read of a covered pixel is then the read of
    the unmasked product. ``cubic_spline`` and ``band_limited`` have no finite
    reach, so a mask cannot bound their read, and ``valid`` raises for them.

    Args:
        source_grid: Grid of the source footprint.
        target_grid: Grid whose pixels are tested.
        margin: Source pixels by which the source footprint is shrunk on every
            side. Must be zero when ``reconstruction`` and ``measure`` are
            given.
        reconstruction: Reconstruction of the read, given with ``measure``.
        measure: Measure of the product that is read, given with
            ``reconstruction``.
        valid: Optional boolean of ``source_grid.shape``, True where a source
            cell holds data; a host or JAX array. Requires ``reconstruction``
            and ``measure``. None means every cell holds data.
        shift_xy_px: Optional displacement (columns, rows) of the finished image in
            target pixels, as in ``resample``; shape (2,), may be traced. The
            target pixel corners are displaced by it, so the footprint tested is
            the one the shifted read samples. None is the unshifted footprint;
            a traced shift gives a traced array.
        shift_pix: Legacy spelling of shift_xy_px.

    Returns:
        Boolean array of shape ``target_grid.shape``, True where a target pixel is
        covered.

    Raises:
        ValueError: If only one of ``reconstruction`` and ``measure`` is given,
            or either is given with a nonzero ``margin``; if ``valid`` is given
            without them, with a reconstruction of no finite reach, or with a
            shape other than the source grid's.
    """
    if (reconstruction is None) != (measure is None):
        raise ValueError("pass reconstruction and measure together")
    if reconstruction is not None and margin != 0:
        raise ValueError(
            "margin must be zero when reconstruction and measure are given"
        )
    if valid is not None:
        if reconstruction is None:
            raise ValueError("valid requires reconstruction and measure")
        if reconstruction in _NO_FINITE_REACH:
            raise ValueError(
                f"{reconstruction} has no finite reach, so a data mask cannot "
                "bound its read; use a reconstruction of finite reach (nearest, "
                "linear or cubic) for a masked product"
            )
        if tuple(np.shape(valid)) != tuple(source_grid.shape):
            raise ValueError("valid must have the source grid's shape")
    shift = _shift_xy(shift_xy_px, shift_pix)
    mapping = _pixel_map(source_grid, target_grid)
    if reconstruction is None:
        margin_x = margin_y = margin
    else:
        margin_x, margin_y = _read_margins(
            source_grid, target_grid, reconstruction, measure, mapping
        )
    traced = holds_tracer((mapping, shift))
    xp = jnp if traced else np
    dtype = mapping.dtype
    if traced:
        # The traced values set the precision; mixed precisions are refused.
        owners = tuple(v for v in (mapping, shift) if is_traced(v))
        dtype = precision_of(owners)
        mapping = like(mapping, owners)
        shift = None if shift is None else like(shift, owners)
    rows, columns = xp.indices(target_grid.shape, dtype=dtype)
    dx = columns - target_grid.center_x
    dy = rows - target_grid.center_y
    # Magnitudes of the terms that place a corner, for the edge slack.
    reach_x, reach_y = xp.abs(dx) + 0.5, xp.abs(dy) + 0.5
    if shift is not None:
        reach_x, reach_y = reach_x + xp.abs(shift[0]), reach_y + xp.abs(shift[1])
        dx, dy = dx - shift[0], dy - shift[1]
    ny, nx = source_grid.shape
    unit = _COVERAGE_ULPS * eps(COARSEST)
    slack_x = unit * (
        xp.abs(mapping[0][0]) * reach_x
        + xp.abs(mapping[0][1]) * reach_y
        + abs(source_grid.center_x)
        + nx
    )
    slack_y = unit * (
        xp.abs(mapping[1][0]) * reach_x
        + xp.abs(mapping[1][1]) * reach_y
        + abs(source_grid.center_y)
        + ny
    )
    covered = xp.ones(target_grid.shape, dtype=bool)
    xs, ys = [], []
    for corner_x in (-0.5, 0.5):
        for corner_y in (-0.5, 0.5):
            u, v = dx + corner_x, dy + corner_y
            x = mapping[0][0] * u + mapping[0][1] * v + source_grid.center_x
            y = mapping[1][0] * u + mapping[1][1] * v + source_grid.center_y
            covered = (
                covered
                & (x >= -0.5 + margin_x - slack_x)
                & (x <= nx - 0.5 - margin_x + slack_x)
                & (y >= -0.5 + margin_y - slack_y)
                & (y <= ny - 0.5 - margin_y + slack_y)
            )
            xs.append(x)
            ys.append(y)
    if valid is None:
        return covered
    # Cells whose footprint [j - 1/2, j + 1/2] meets the grown bounding box,
    # with the same slack as the corner test.
    xs, ys = xp.stack(xs), xp.stack(ys)
    first_x = xp.floor(xs.min(axis=0) - margin_x + slack_x - 0.5) + 1
    last_x = xp.ceil(xs.max(axis=0) + margin_x - slack_x + 0.5) - 1
    first_y = xp.floor(ys.min(axis=0) - margin_y + slack_y - 0.5) + 1
    last_y = xp.ceil(ys.max(axis=0) + margin_y - slack_y + 0.5) - 1
    mask_backend = jnp if traced or holds_tracer(valid) else np
    return covered & _all_valid(mask_backend, valid, first_x, last_x, first_y, last_y)


def _field_samples(image):
    """An integral sample represents its mean density in grid units."""
    return image.density("grid") if image.measure.kind == "integral" else image


def evaluate(image: Image, target_grid: PixelGrid, *, shift_xy_px=None) -> jax.Array:
    """Evaluate a reconstructed field at target pixel centers.

    Args:
        image: Sampled field. Integral samples are divided by source pixel area.
        target_grid: Evaluation lattice in the source coordinate system.
        shift_xy_px: Extra content displacement toward larger (column, row).

    Returns:
        Point values with the input leading axes and target spatial shape.
        Density denominators are retained. Spline and Fourier reads require
        aligned axes.
    """
    mapping = _pixel_map(image.grid, target_grid)
    return _read_samples(
        _field_samples(image),
        target_grid,
        image.reconstruction,
        2,
        _check_shift(shift_xy_px),
        mapping,
        integral=False,
    )


def cell_average(
    image: Image, target_grid: PixelGrid, *, shift_xy_px=None, order: int = 8
) -> jax.Array:
    """Average the represented field over each full target cell.

    Aligned axes use analytic kernel integrals, conserving the sum of local
    kernels over a covering grid at any pitch. A rotated or sheared lattice
    uses tensor Gauss-Legendre quadrature for nearest, linear and cubic.
    This includes a fitted rotation at zero. Convergence depends on crossings
    of kernel knots. Refine order to assess flux error for the field in use.

    Args:
        image: Field as for evaluate, with zero extension.
        target_grid: Cell lattice in the source coordinate system.
        shift_xy_px: Extra content displacement toward larger (column, row).
        order: Positive quadrature order per axis for nonseparable geometry.

    Returns:
        Integral divided by full cell area, with the same units and shape as
        evaluate. Multiply by target cell area in the density denominator
        to collect flux. Cropped support is never renormalized.
    """
    order = index(order)
    if order < 1:
        raise ValueError("order must be positive")
    image = _field_samples(image)
    source = image.grid
    mapping = _pixel_map(source, target_grid)
    shift = _check_shift(shift_xy_px)
    kernel = image.reconstruction
    if kernel == "band_limited":
        integrated = _read_samples(
            image, target_grid, kernel, 2, shift, mapping, integral=True
        )
    else:
        transform = _unscaled_transform(source, target_grid)
        if transform is None or transform[0, 1] != 0 or transform[1, 0] != 0:
            if kernel == "cubic_spline":
                raise NotImplementedError("cubic_spline requires aligned axes")
            return _quadrature_average(image, target_grid, shift, mapping, order)
        integrated = _integrate_samples(image, source, target_grid, mapping, shift)
    return integrated / (target_grid.pixel_area / source.pixel_area)


def _quadrature_average(image, target, shift, mapping, order):
    """Integrate in target pixels so the normalized Jacobian is one."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    x, y = np.meshgrid(nodes / 2, nodes / 2)
    data = jnp.asarray(image.data, dtype=jnp.result_type(image.data, 1.0))
    offsets = like(np.stack((x.ravel(), y.ravel()), axis=-1), data)
    weights = like(np.outer(weights, weights).ravel() / 4, data)
    centers = _mapped_pixels(target, image.grid, mapping, shift, data, deposit=False)
    offsets = offsets @ like(mapping, data).T

    def accumulate(total, node):
        offset, weight = node
        pixels = _XY(centers.x + offset[0], centers.y + offset[1])
        value = _local_read(data, pixels, image.reconstruction)
        return total + weight * value, None

    initial = jnp.zeros((*data.shape[:-2], *target.shape), dtype=data.dtype)
    return jax.lax.scan(accumulate, initial, (offsets, weights))[0]


def resample(
    image: Image,
    target_grid: PixelGrid,
    *,
    reconstruction: str | None = None,
    pad_factor: float = 2,
    shift_xy_px=None,
    shift_pix=None,
) -> Image:
    """Resample in one affine interpolation, respecting centers and full bases.

    Both grids must have the same unit (and equal frames for lod). Convert
    units explicitly first. If both orientations are supplied, coordinates
    pass through the sky plane; if only one is supplied, orientation is unknown
    and must be reconciled explicitly before resampling.

    reconstruction overrides the image's declared reconstruction for this
    operation only. nearest, linear, and cubic use the existing kernels.
    reconstruction and pad_factor must be static when supplied under jit.
    Density and intensive values sample the source reconstruction
    at target pixel centers; values beyond the source array are zero.

    For these three kernels, per-pixel flux uses two forms,
    chosen on the host from the pixel areas. When target pixels are smaller
    than source pixels (refinement) the flux is converted to a density, sampled at
    target centers and multiplied by the target pixel area, which is the
    model of ``transforms.resample_flux`` with explicit centers and bases:
    the result is smooth, and the sum is conserved up to sampling error
    (exactly for an interior source at an integer refinement). When the
    target pixels are as large or larger (coarsening, equal scale, or a
    rotation at equal scale) each source pixel's flux is deposited onto the
    target with the transpose of the interpolation kernel; its partition of
    unity conserves the sum to roundoff whenever the target contains every
    nonzero source pixel's stencil. Cropping loses flux in both forms.
    Use ``integrate_footprints`` to integrate a piecewise-constant field.

    cubic_spline uses the not-a-knot cubic spline of the samples, restricted
    to the footprint [-1/2, N-1/2] on each axis (see ``Image``). Density and
    intensive values sample it at target centers. A cell integral is converted
    to density samples (data / source_pixel_area), and the spline of those is
    integrated over each target pixel's footprint, clipped at the boundary;
    this one form holds at every pixel scale, with no switch to deposition.
    Both bases and the composed map must be diagonal, as for band_limited.

    band_limited uses the interpolant of a zero-padded array:
    data are assumed zero outside the source array. Each padded axis has
    P=ceil(pad_factor*N) samples (default 2; 1 means no padding). Padding
    controls zero-extension accuracy inside the footprint [-1/2,N-1/2] on
    each axis. The interpolant is restricted to that footprint and is exactly
    zero outside it, regardless of the padded period. Point samples at the
    boundary retain the interpolant value; box integrals clip at the boundary.
    Both bases and the composed target-to-source map must be diagonal;
    rotation or shear raises NotImplementedError. Reflections are supported.

    Per-axis derivation, in source-pixel coordinates (sinc(z)=sin(pi*z)/(pi*z)):
    c_k = sum_n d_n exp(-2*pi*i*k*n/P) / P, with FFT-ordered k.
    A_jn = sum_k exp(2*pi*i*k*(t_j-n)/P) / P evaluates the density.
    Intersect [t-w/2,t+w/2] with [-1/2,N-1/2] to get [a,b].
    Let ell=max(b-a,0), m=(a+b)/2; empty intersections contribute zero.
    Integral_a^b exp(2*pi*i*k*u/P) du = ell*exp(2*pi*i*k*m/P)*sinc(k*ell/P).
    Thus B_jn=sum_k (ell/w)*sinc(k*ell/P)*exp(2*pi*i*k*(m-n)/P)/P.
    For densities and intensive values return A_y @ data @ A_x.T at target centers.
    For cell integrals, density samples are data / source_pixel_area; integrating
    yields target_pixel_area/source_pixel_area * B_y @ data @ B_x.T.
    Real inputs use the cosine Nyquist convention separately on each even
    axis; complex inputs retain the FFT-ordered signed Nyquist mode.

    Matrices are built on the host from static geometry, in the input's real
    and complex precision, then applied with JAX; integer inputs are promoted
    to floating point. float32 has a rounding floor (typically 1e-5 for small
    grids, increasing with phase arguments and matrix size); use float64 for
    precision photometry. No positivity clamp or flux renormalization is used.
    Footprint clipping creates a value jump unless the interpolant vanishes
    at the edge: the restricted field is no longer globally band-limited.
    A well-sampled Gaussian with negligible edges makes this cost small; for
    sigma=0.8, center=(1,0), a 24x24 grid at 0.5 has its nearest edge 6.25 sigma
    away (analytic edge/peak <3.3e-9, omitted Gaussian mass <2.1e-10).
    With pad_factor=2 in float64, the reconstructed jump at (6,0) is about
    -5.15e-7 of peak; the clipped integral differs from the sample sum by
    3.58e-9 relative. float32 adds its rounding floor.
    This is not a bound for undersampled PSFs or bright/truncated wings:
    their edge jump and discarded interpolant tails can appreciably change
    flux. Total flux is the integral over the footprint, not in general the
    source sample sum. Coarsening aliases the density, so subsequent
    reconstruction need not conserve flux.

    The output retains the source reconstruction,
    regardless of an override, except that a band_limited source becomes linear
    when the target Nyquist region cannot contain its source frequency box.
    If p_source=M*p_target+b,
    target frequencies are M.T*f_source; the condition is each column's
    absolute sum <= 1 (for a diagonal M, each absolute spacing ratio <= 1).
    Coarsening either axis fails this guarantee even if pixel area decreases.

    A declared ``cutoff_cycles_per_sample`` is converted with the same map:
    a field of frequency f_source cycles per source sample has
    f_target = M.T f_source cycles per target sample, so the target cutoff on
    axis j is the sum over i of ``abs(M[i, j]) * cutoff[i]`` (for a diagonal M,
    the cutoff times the target-to-source sample pitch ratio; the absolute sum
    bounds a rotation or shear). A tagged image stays band_limited with that
    cutoff while it is at most 0.5 on both axes, even when it coarsens: a
    diffraction-limited spectrum vanishes at its cutoff, so a band that just
    fills the Nyquist range (an identity resample of a critically sampled
    image, for one) is still reconstructed exactly. Above 0.5 (beyond float
    rounding) the target undersamples the band and the result is linear and
    untagged. A traced map cannot be converted on the host: the tag is dropped
    and the source reconstruction kept, as for an untagged image.

    Args:
        image: Image to resample.
        target_grid: Grid of the result, in the same unit as ``image.grid``.
        reconstruction: Reconstruction for this operation; the Image's own when
            None.
        pad_factor: Padding factor of the band-limited zero extension, at least
            one; ignored for other reconstructions.
        shift_xy_px: Optional displacement of the finished image, shape (2,),
            (columns, rows) in pixels of ``target_grid``; may be traced. A
            positive x moves the content toward increasing column. None (the
            default) is the unshifted read, number for number. It displaces the
            sampling points only, so it composes with any pointing already in
            the grids, and it does not turn with the grid orientation. Convert a
            displacement in arcsec or lambda/D with ``PixelGrid.shift_to_pixels``.
            The linear and nearest reads are piecewise linear in the shift, so
            their gradient has a kink at every whole-pixel shift.
        shift_pix: Legacy spelling of shift_xy_px.

    Returns:
        The Image on ``target_grid``.
    """
    return _resample(
        image,
        target_grid,
        reconstruction,
        pad_factor,
        _shift_xy(shift_xy_px, shift_pix),
    )


def _resample(image, target_grid, reconstruction, pad_factor, shift):
    """Body of ``resample``; shift is a displacement in target pixels or None."""
    source_grid = image.grid
    selected = image.reconstruction if reconstruction is None else reconstruction
    _validate_reconstruction(selected)
    mapping = _pixel_map(source_grid, target_grid)
    traced = holds_tracer(mapping)
    output_reconstruction = image.reconstruction
    cutoff = None
    # A traced scale cannot pick the output reconstruction on the host; the
    # source reconstruction is kept.
    if output_reconstruction == "band_limited" and not traced:
        source_cutoff = image.cutoff_cycles_per_sample
        mapped = np.abs(mapping).T @ (source_cutoff or (0.5, 0.5))
        if not can_reconstruct(mapped):
            output_reconstruction = "linear"
        elif source_cutoff is not None:
            cutoff = tuple(map(float, mapped))
    metadata = (
        image.leading_axes,
        image.measure,
        image.quantity,
        output_reconstruction,
        None,  # the footprint describes the source grid
        cutoff,
    )
    data = _read_samples(
        image,
        target_grid,
        selected,
        pad_factor,
        shift,
        mapping,
        integral=image.measure.kind == "integral",
    )
    return Image.tree_unflatten(metadata, (data, target_grid))


def _read_samples(
    image, target_grid, selected, pad_factor, shift, mapping, *, integral
):
    """Read point values or apply the legacy integral-image convention."""
    source_grid = image.grid
    traced = holds_tracer(mapping)
    area_ratio = target_grid.pixel_area / source_grid.pixel_area
    data = jnp.asarray(image.data, dtype=jnp.result_type(image.data, 1.0))
    if selected == "cubic_spline":
        _require_axis_aligned(selected, source_grid, target_grid, mapping)
        wx, wy = (
            jnp.asarray(
                _cubic_spline_matrix(n, positions, width, data.real.dtype, integral),
                dtype=data.dtype,
            )
            for n, positions, width in _axis_positions(
                source_grid, target_grid, mapping, shift, data
            )
        )
        return wy @ data @ wx.T
    if selected == "band_limited":
        _require_axis_aligned(selected, source_grid, target_grid, mapping)
        pad_factor = float(pad_factor)
        if not math.isfinite(pad_factor) or pad_factor < 1:
            raise ValueError("pad_factor must be finite and at least 1")
        matrices = []
        for n_source, positions, width in _axis_positions(
            source_grid, target_grid, mapping, shift, data
        ):
            matrix = _band_limited_matrix(
                n_source,
                positions,
                width,
                pad_factor,
                data.real.dtype,
                integral,
            )
            # A real cosine choice on EACH axis avoids a mixed Nyquist term.
            if not jnp.iscomplexobj(data):
                matrix = matrix.real
            matrices.append(jnp.asarray(matrix, dtype=data.dtype))
        wx, wy = matrices
        data = wy @ data @ wx.T
        if integral:
            data = data * area_ratio
        return data

    def kernel(deposit_flux):
        scale = area_ratio if integral and not deposit_flux else 1.0
        # Deposition is the transpose of sampling on the reverse grid.
        start, end = (
            (source_grid, target_grid) if deposit_flux else (target_grid, source_grid)
        )
        pixels = _mapped_pixels(start, end, mapping, shift, data, deposit=deposit_flux)
        shape = target_grid.shape if deposit_flux else None
        return _local_read(data, pixels, selected, shape) * scale

    if integral:
        deposit = _deposits(source_grid, target_grid, image.measure, selected)
        if traced:
            # The host cannot compare traced pixel areas: build both forms and
            # keep the one the areas select.
            data = jnp.where(deposit, kernel(True), kernel(False))
        else:
            data = kernel(deposit)
    else:
        data = kernel(False)
    return data


def _mapped_pixels(from_grid, to_grid, mapping, shift, data, *, deposit):
    """Transform centers once, before visiting subpixel quadrature nodes."""
    dtype = data.real.dtype
    if shift is None:
        delta = None
    else:
        # Sampling moves the sampling points opposite to the image;
        # deposition moves the target pixels with it. A traced shift or
        # map is cast like the image, whose precision the read keeps.
        if holds_tracer((mapping, shift)):
            step, step_map = like(shift, data), like(mapping, data)
        else:
            step, step_map = shift, mapping
        delta = step if deposit else -(step_map @ step)
    if holds_tracer(mapping):
        x, y = from_grid.coordinates(dtype=dtype)
        if not _same_orientation(from_grid.orientation, to_grid.orientation):
            east, north = from_grid.orientation.detector_to_sky(x, y)
            x, y = to_grid.orientation.sky_to_detector(east, north)
        pixels = to_grid.unit_to_pixel(x, y)
        if delta is not None:
            pixels = _XY(pixels.x + delta[0], pixels.y + delta[1])
    else:
        transform = _pixel_map(to_grid, from_grid) if deposit else mapping
        origin = np.array([to_grid.center_x, to_grid.center_y]) - transform @ (
            from_grid.center_x,
            from_grid.center_y,
        )
        traced_delta = is_traced(delta)
        if delta is not None:
            # A traced displacement joins the host origin at the image's
            # precision, never the x64 flag's.
            origin = like(origin, data) + delta if traced_delta else origin + delta
        rows, columns = np.indices(from_grid.shape, sparse=True)
        pixels = _XY(
            *(
                jnp.asarray(a * columns + b * rows, dtype=dtype) + c
                if traced_delta
                else jnp.asarray(a * columns + b * rows + c, dtype=dtype)
                for (a, b), c in zip(transform, origin, strict=True)
            )
        )

    return pixels


def _local_read(data, pixels, reconstruction, deposit_shape=None):
    """Sample each plane, or transpose that same interpolation to deposit."""
    order = {"nearest": 0, "linear": 1, "cubic": 3}[reconstruction]

    def sample(plane):
        return map_coordinates(
            plane,
            (pixels.y, pixels.x),
            order=order,
            mode="constant",
            cval=plane.dtype.type(0),
        )

    def deposit(plane):
        _, transpose = jax.vjp(sample, jnp.zeros(deposit_shape, dtype=plane.dtype))
        return transpose(plane)[0]

    read = sample if deposit_shape is None else deposit
    for _ in range(data.ndim - 2):
        read = jax.vmap(read)
    return read(data)


def _clip(polygon, axis, bound, sign):
    """Clip a convex polygon to sign * (coordinate - bound) >= 0."""
    if not polygon:
        return []
    clipped = []
    previous = polygon[-1]
    prev_distance = sign * (previous[axis] - bound)
    for current in polygon:
        distance = sign * (current[axis] - bound)
        if (distance >= 0) != (prev_distance >= 0):
            fraction = prev_distance / (prev_distance - distance)
            crossing = [
                previous[k] + fraction * (current[k] - previous[k]) for k in (0, 1)
            ]
            crossing[axis] = bound
            clipped.append(tuple(crossing))
        if distance >= 0:
            clipped.append(current)
        previous, prev_distance = current, distance
    return clipped


def _polygon_overlaps(source, target, mapping):
    """Yield target index, source index and fractional area in source pixels."""
    ny, nx = source.shape
    corners = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
    offsets = (corners - [target.center_x, target.center_y]) @ mapping.T
    offsets += [source.center_x, source.center_y]
    for row, col in np.ndindex(target.shape):
        polygon = offsets + mapping @ [col, row]
        lo_x, lo_y = np.floor(polygon.min(axis=0) + 0.5).astype(int)
        hi_x, hi_y = np.ceil(polygon.max(axis=0) + 0.5).astype(int)
        for y in range(max(0, lo_y), min(ny, hi_y)):
            for x in range(max(0, lo_x), min(nx, hi_x)):
                # Clipping in local coordinates keeps the shoelace sum accurate.
                clipped = [tuple(p) for p in polygon - [x, y]]
                for axis in (0, 1):
                    clipped = _clip(clipped, axis, -0.5, 1)
                    clipped = _clip(clipped, axis, 0.5, -1)
                if len(clipped) >= 3:
                    area = (
                        abs(
                            math.fsum(
                                p[0] * q[1] - p[1] * q[0]
                                for p, q in zip(
                                    clipped, clipped[1:] + clipped[:1], strict=True
                                )
                            )
                        )
                        / 2
                    )
                    if area:
                        yield row * target.shape[1] + col, y * nx + x, area


def _axis_overlaps(n_source, n_target, source_center, target_center, step):
    """Lengths of overlapping intervals measured in source pixels."""
    src = np.arange(n_source)
    edges = (np.arange(n_target + 1) - 0.5 - target_center) * step + source_center
    left = np.minimum(edges[1:], edges[:-1])
    right = np.maximum(edges[1:], edges[:-1])
    return np.maximum(
        0, np.minimum(right[:, None], src + 0.5) - np.maximum(left[:, None], src - 0.5)
    )


def _traced_footprint_steps(source, target, traced_geometry, dtype):
    """Return signed (x, y) pitches only for a statically diagonal map."""
    error = (
        "traced footprints require an axis-aligned map; rotated or sheared "
        "grids need concrete geometry"
    )
    if traced_geometry:
        mapping = _unscaled_transform(source, target)
        if mapping is None:
            raise ValueError(error)
    else:
        # A shift alone can also move between equally rotated or sheared bases.
        mapping = _pixel_map(source, target)
    diagonal = np.diag(mapping)
    tolerance = 64 * np.finfo(np.float64).eps * np.abs(diagonal).max()
    if abs(mapping[0, 1]) > tolerance or abs(mapping[1, 0]) > tolerance:
        raise ValueError(error)
    if not traced_geometry:
        return diagonal

    def pitches(grid):
        return jnp.asarray((grid.basis[0][0], grid.basis[1][1]), dtype=dtype)

    return jnp.asarray(diagonal, dtype=dtype) * pitches(target) / pitches(source)


def _axis_overlaps_traced(
    n_source, n_target, source_center, target_center, step, shift, dtype
):
    """Traced twin of ``_axis_overlaps`` for a moving center or pitch.

    For concrete pitches, form distances in binary64 and snap roundoff-sized
    misalignments so a zero shift sits exactly on the kink. For traced pitches,
    subtract the grid centers before scaling to limit cancellation.
    """
    if holds_tracer((step, source_center, target_center)):
        offsets = (
            jnp.arange(n_target + 1, dtype=dtype)
            - 0.5
            - jnp.asarray(target_center, dtype)
        )
        edges = offsets * step
        centers = jnp.arange(n_source, dtype=dtype) - jnp.asarray(source_center, dtype)
        relative = edges[:, None] - centers
    else:
        offsets = np.arange(n_target + 1) - 0.5 - target_center
        edges = offsets * step + source_center
        distance = edges[:, None] - np.arange(n_source)
        aligned = np.round(distance - 0.5) + 0.5
        scale = max(1, n_source, n_target * abs(step))
        roundoff = 64 * np.finfo(np.float64).eps * scale
        distance = np.where(np.abs(distance - aligned) < roundoff, aligned, distance)
        relative = jnp.asarray(distance, dtype=dtype)
    relative = relative - jnp.asarray(shift, dtype=dtype) * jnp.asarray(step, dtype)
    left = jnp.minimum(relative[1:], relative[:-1])
    right = jnp.maximum(relative[1:], relative[:-1])
    return jnp.maximum(0, jnp.minimum(right, 0.5) - jnp.maximum(left, -0.5))


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class CellOverlap:
    """Reusable overlap operator with grid children and numeric weight leaves.

    Construct with footprint_overlap, which stores the weights as strong JAX
    leaves (indices int32, fractions in the active float dtype). The matrix
    shape is (cells, source pixels).

    Attributes:
        source: Source grid.
        target: Target grid, or None for a sequence of grids.
        shape: Matrix shape (cells, source pixels).
        flat_output: Whether the result has a flat cell axis.
        blocks: Block factors (by, bx) for aligned tiles, or None.
        axes: Pair of one-dimensional overlap matrices for a diagonal map, or None.
        sparse: Triples of cell index, source pixel index and covered fraction, or
            None.
    """

    source: PixelGrid
    target: PixelGrid | None
    shape: tuple[int, int] = field(metadata={"static": True})
    flat_output: bool = field(metadata={"static": True})
    # Aligned tiles use block sums. Other diagonal maps use two 1D matrices.
    # Affine or disjoint grids use sparse (cell, source pixel, fraction) triples.
    blocks: tuple[int, int] | None = field(metadata={"static": True}, default=None)
    axes: tuple | None = None
    sparse: tuple | None = None


def footprint_overlap(
    source: PixelGrid,
    cells: Sequence[PixelGrid] | PixelGrid,
    *,
    dtype=None,
    shift_xy_px=None,
    center_shift=None,
) -> CellOverlap:
    """Compute pixel overlaps for grids in a common frame.

    A single grid produces a gridded result. A sequence concatenates the cells
    of its grids in row-major order. Overlapping cells collect independently.
    A diagonal map to a single grid stores two per-axis weight matrices or,
    for exactly aligned tiles, just the block factors.

    Concrete geometry uses binary64 host arithmetic. Weights are stored as
    JAX arrays of the requested dtype. An overlap built in float32 keeps its
    float32 weight accuracy when used with a float64 image.

    ``shift_xy_px`` moves content toward increasing target indices and
    keeps the nominal grid on the result. A concrete shift moves the center
    before building the weights.

    Under ``jit`` or ``grad``, a traced pitch on either grid or a traced shift
    builds separable ``axes`` weights in the requested dtype. Use the overlap
    with the same source geometry. Fitted pitches require a single target
    grid, fixed diagonal axes and no relative rotation. A traced
    shift alone also accepts a one-grid sequence and any concrete diagonal map.
    Traced values are assumed finite and bases nonsingular. At a coincident
    pixel edge the weights have a kink and autodiff takes a midpoint slope.

    Args:
        source: Source grid.
        cells: Target grid, or a sequence of grids whose cells are concatenated.
        dtype: Dtype for the stored weights. Defaults to construction precision.
        shift_xy_px: Optional (dx, dy) displacement in target pixels, concrete
            or traced. Positive x moves content toward larger columns.
        center_shift: Legacy (dy, dx) spelling of shift_xy_px=(dx, dy).

    Returns:
        The reusable overlap operator.

    Raises:
        ValueError: Invalid shift, non-diagonal traced map, or unsupported
            sequence of grids with traced geometry.
    """
    dtype = float_dtype() if dtype is None else dtype
    shift = _shift_xy(shift_xy_px, center_shift=center_shift)
    flat = not isinstance(cells, PixelGrid)
    targets = tuple(cells) if flat else (cells,)
    shape = (sum(math.prod(t.shape) for t in targets), math.prod(source.shape))
    # The collected image always carries the nominal target geometry.
    target = targets[0] if len(targets) == 1 else None
    traced_geometry = _traced_geometry(source, *targets)
    if is_traced(shift) and target is None:
        raise ValueError("a traced shift needs one target grid, not a sequence")
    if traced_geometry and flat:
        raise ValueError("traced geometry requires a single grid, not a sequence")
    if traced_geometry or is_traced(shift):
        dtype = canonical(np.zeros(()), precision=dtype).dtype
        grid = targets[0]
        sx, sy = _traced_footprint_steps(source, grid, traced_geometry, dtype)
        dx, dy = (0, 0) if shift is None else shift
        wy = _axis_overlaps_traced(
            source.shape[0],
            grid.shape[0],
            source.center_y,
            grid.center_y,
            sy,
            dy,
            dtype,
        )
        wx = _axis_overlaps_traced(
            source.shape[1],
            grid.shape[1],
            source.center_x,
            grid.center_x,
            sx,
            dx,
            dtype,
        )
        return CellOverlap(source, target, shape, flat, axes=(wy, wx))

    offset = 0
    rows, cols, fractions = [], [], []
    for grid in targets:
        if shift is not None:
            cx, cy = grid.chart.center
            chart = replace(grid.chart, center=(cx + shift[0], cy + shift[1]))
            grid = replace(grid, chart=chart)
        mapping = _pixel_map(source, grid)
        if target is not None:
            # Compare stored bases directly. Recovering the integer ratio by
            # division can miss exact block alignment at decimal plate scales.
            by, bx = (n // m for n, m in zip(source.shape, grid.shape, strict=True))
            if (
                source.orientation == grid.orientation
                and (by * grid.shape[0], bx * grid.shape[1]) == source.shape
                and (grid.center_x + 0.5) * bx == source.center_x + 0.5
                and (grid.center_y + 0.5) * by == source.center_y + 0.5
                and np.array_equal(np.asarray(source.basis) * [bx, by], grid.basis)
            ):
                return CellOverlap(source, target, shape, flat, blocks=(by, bx))
        if mapping[0, 1] == 0 and mapping[1, 0] == 0:
            sx, sy = np.diag(mapping)
            wx = _axis_overlaps(
                source.shape[1], grid.shape[1], source.center_x, grid.center_x, sx
            )
            wy = _axis_overlaps(
                source.shape[0], grid.shape[0], source.center_y, grid.center_y, sy
            )
            if target is not None:
                return CellOverlap(
                    source,
                    target,
                    shape,
                    flat,
                    axes=canonical((wy, wx), precision=dtype),
                )
            # Form only products of nonzero intervals for a sequence of grids.
            ty, y = np.nonzero(wy)
            tx, x = np.nonzero(wx)
            rows.extend((offset + ty[:, None] * grid.shape[1] + tx).ravel())
            cols.extend((y[:, None] * source.shape[1] + x).ravel())
            fractions.extend((wy[ty, y, None] * wx[tx, x]).ravel())
        else:
            for row, col, area in _polygon_overlaps(source, grid, mapping):
                rows.append(offset + row)
                cols.append(col)
                fractions.append(area)
        offset += math.prod(grid.shape)
    sparse = (
        as_leaf(np.asarray(rows, dtype=np.int32)),
        as_leaf(np.asarray(cols, dtype=np.int32)),
        canonical(np.asarray(fractions), precision=dtype),
    )
    return CellOverlap(source, target, shape, flat, sparse=sparse)


def integrate_footprints(image: Image, overlap: CellOverlap) -> Image | jax.Array:
    """Collect integral or density samples as a piecewise-constant field.

    A target pixel receives the covered fraction of each source integral.
    Outside the source, the field is zero. Leading dimensions are preserved.
    A sequence of grids returns a final, flat cell axis.

    Args:
        image: Integral or density Image on the overlap's source grid.
        overlap: Operator from ``footprint_overlap``.

    Returns:
        Integral Image on the target grid, or a plain array with a flat cell axis
        for a sequence of grids.
    """
    area = image._integration_area()
    data = jnp.asarray(image.data, dtype=jnp.result_type(image.data, 1.0))
    if image.grid is not overlap.source:
        matches = eqx.tree_equal(image.grid, overlap.source)
        message = "image grid must match the overlap source grid"
        if is_traced(matches):
            data = eqx.error_if(data, ~matches, message)
        elif not matches:
            raise ValueError(message)
    leading = data.shape[:-2]
    if overlap.blocks is not None:
        by, bx = overlap.blocks
        ny, nx = overlap.target.shape
        data = data.reshape(*leading, ny, by, nx, bx).sum(axis=(-3, -1))
    elif overlap.axes is not None:
        wy, wx = (jnp.asarray(w, dtype=data.dtype) for w in overlap.axes)
        data = wy @ data @ wx.T
    else:
        rows, cols, fractions = overlap.sparse
        weighted = data.reshape(*leading, overlap.shape[1])[..., cols] * jnp.asarray(
            fractions, dtype=data.dtype
        )
        data = jnp.zeros((*leading, overlap.shape[0]), dtype=data.dtype)
        data = data.at[..., rows].add(weighted)
    if area is not None:
        data = data * area
    if overlap.flat_output:
        return data.reshape(*leading, overlap.shape[0])
    metadata = (
        image.leading_axes,
        Measure.integral(),
        image.quantity,
        "nearest",
        None,
        None,
    )
    return Image.tree_unflatten(
        metadata, (data.reshape(*leading, *overlap.target.shape), overlap.target)
    )
