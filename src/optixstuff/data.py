"""Measured detector images, their exposures and aligned host records."""

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_bulk_leaf, is_traced
from hwoutils.precision import float_dtype, like
from hwoutils.provenance import Stamps, build_stamps

from optixstuff.exposure import Exposure
from optixstuff.grids import PLANE_QUANTITIES, Image, SkyMapping, SkyOrientation

ELECTRON_COUNT_QUANTITIES = ("electron", "electrons")
"""Image quantity spellings that name electron counts."""

_VARIANCE, _STANDARD_DEVIATION = PLANE_QUANTITIES[1:]
_AXES = ("draw", "event")
_LEADING_AXES = (("band",), ("event", "band"), ("draw", "band"), (*_AXES, "band"))


def _square_deviation(deviation, valid):
    """Square a standard-deviation plane in the widest available precision.

    This is the one place a delivered standard deviation becomes a variance.
    A negative or non-finite value on a valid pixel raises before the
    square can hide its sign. A bad value on an invalid pixel becomes NaN.

    Args:
        deviation: Standard-deviation plane.
        valid: Boolean usability mask of the same shape.

    Returns:
        Variance plane in the widest available floating dtype.

    Raises:
        ValueError: If a valid pixel holds a concrete negative or non-finite value.
        equinox.EquinoxRuntimeError: If the same check fails under filter_jit.
    """
    wide = jnp.asarray(deviation, dtype=float_dtype())
    good = jnp.isfinite(wide) & (wide >= 0)
    bad = jnp.any(valid & ~good)
    message = "standard_deviation must be finite and nonnegative on valid pixels"
    if is_traced(bad):
        wide = eqx.error_if(wide, bad, message)
    elif bool(bad):
        raise ValueError(message)
    # Square a sanitized copy: the transpose of squaring a NaN would leak one.
    return jnp.where(good, jnp.where(good, wide, 0.0) ** 2, jnp.nan)


class ExposureData(eqx.Module):
    """Measured detector values, their quality arrays and the exposure.

    Attributes:
        image: Values with axes drawn from (draw, event, band, y, x). Floating
            values are standard. Integral electron counts may be stored as
            integers, independently of the delivered uncertainty.
        variance: Per-pixel variance of the stored values, in the square of
            the image quantity, including every noise term the producer models.
            None delegates the variance to the consumer's noise model.
        valid: Boolean usability mask with the same shape as the image.
        flags: Optional unsigned quality bits, one value per pixel.
        exposure: Exposure, batched only when the image has an event axis.
        flag_names: Names of the flag bits in order from least significant.
        invalid_flags: Names of the bits that make a pixel unusable.
        built_at: Static build facts made with `hwoutils.provenance.build_stamps`.
        origin_yx: Static ``(row, column)`` of the image's first pixel on the
            detector's native pixel array; ``(0, 0)`` for a full frame.
    """

    image: Image
    variance: jax.Array | None
    valid: jax.Array
    flags: jax.Array | None
    exposure: Exposure
    flag_names: tuple[str, ...] = eqx.field(static=True, default=())
    invalid_flags: tuple[str, ...] = eqx.field(static=True, default=())
    built_at: Stamps = eqx.field(static=True, default=())
    origin_yx: tuple[int, int] = eqx.field(static=True, default=(0, 0))

    def __init__(
        self,
        image,
        exposure,
        *,
        variance=None,
        standard_deviation=None,
        valid=None,
        flags=None,
        flag_names=(),
        invalid_flags=(),
        built_at=(),
        origin_yx=(0, 0),
    ):
        """Store the image, the exposure and aligned quality arrays.

        Args:
            image: Band image without orientation on its grid.
            exposure: Exposure matching the image's bands and events.
            variance: Optional pixel variances at full image shape. An Image
                plane must declare quantity="variance".
            standard_deviation: Alternative uncertainty plane in the image
                unit. An Image plane must declare quantity="standard_deviation".
                Valid pixels must be finite and nonnegative, including under
                JIT. The square is computed in the widest available precision
                before conversion to the stored variance dtype.
            valid: Optional boolean mask at pixel or full image shape.
            flags: Optional unsigned flag array at full image shape.
            flag_names: Bit names in order from least significant.
            invalid_flags: Flag names that invalidate a pixel.
            built_at: Static build facts shared by all draws and events.
            origin_yx: Detector ``(row, column)`` of the image's first pixel.

        Raises:
            ValueError: If uncertainty planes conflict or have the wrong quantity
                or layout, when flags or validity do not match the image, or
                when the origin is not two non-negative integers.
        """
        origin = tuple(origin_yx)
        if len(origin) != 2 or any(
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value < 0
            for value in origin
        ):
            raise ValueError(
                f"origin_yx must be two non-negative integers, got {origin_yx!r}"
            )
        self.origin_yx = (int(origin[0]), int(origin[1]))
        pixels = image.data
        if not isinstance(pixels, jax.Array) or getattr(pixels, "weak_type", False):
            image = replace(image, data=as_bulk_leaf(pixels))
        self.image = image
        self.exposure = exposure
        if variance is not None and standard_deviation is not None:
            raise ValueError("supply variance or standard_deviation, not both")
        kind = _VARIANCE if standard_deviation is None else _STANDARD_DEVIATION
        uncertainty = variance if standard_deviation is None else standard_deviation
        if isinstance(uncertainty, Image):
            if uncertainty.quantity != kind:
                raise ValueError(f"{kind} Image must declare quantity={kind!r}")
            if (
                uncertainty.grid != image.grid
                or uncertainty.leading_axes != image.leading_axes
                or uncertainty.measure != image.measure
            ):
                raise ValueError(f"{kind} Image must match the image layout")
            uncertainty = uncertainty.data
        self.flag_names = tuple(flag_names)
        self.invalid_flags = tuple(invalid_flags)
        self.built_at = tuple(built_at)
        if standard_deviation is not None:
            self.built_at = tuple(
                sorted(
                    self.built_at
                    + build_stamps(variance_derived_from=_STANDARD_DEVIATION)
                )
            )
        self.flags = None if flags is None else jnp.asarray(flags)
        if (
            self.flags is not None
            and getattr(flags, "dtype", self.flags.dtype) != self.flags.dtype
        ):
            raise ValueError("flags dtype must be enabled in JAX")

        if valid is not None:
            valid = jnp.asarray(valid)
            if valid.shape == image.grid.shape:
                valid = jnp.broadcast_to(valid, image.data.shape)
            if valid.shape != image.data.shape or valid.dtype != jnp.bool_:
                raise ValueError("valid must be boolean at pixel or full image shape")
        if self.flags is None:
            self.valid = (
                jnp.ones(image.data.shape, dtype=jnp.bool_) if valid is None else valid
            )
        elif valid is None or is_traced(valid) or is_traced(self.flags):
            self.valid = self._flag_valid()
        else:
            self.valid = valid
        if uncertainty is None:
            self.variance = None
        else:
            dtype = (
                image.data.dtype
                if jnp.issubdtype(image.data.dtype, jnp.floating)
                else jnp.asarray(uncertainty).dtype
            )
            if not jnp.issubdtype(dtype, jnp.floating):
                dtype = jnp.result_type(1.0)
            if standard_deviation is not None:
                squared = _square_deviation(uncertainty, self.valid)
                self.variance = like(squared, jnp.empty((), dtype=dtype))
            else:
                self.variance = jnp.asarray(uncertainty, dtype=dtype)

    def _flag_mask(self) -> int:
        """Validate the named bit policy and return its integer mask."""
        if self.flags is None:
            if self.flag_names or self.invalid_flags:
                raise ValueError("flag_names and invalid_flags require flags")
            return 0
        if not jnp.issubdtype(self.flags.dtype, jnp.unsignedinteger):
            raise ValueError("flags must have an unsigned integer dtype")
        for name, names in (
            ("flag_names", self.flag_names),
            ("invalid_flags", self.invalid_flags),
        ):
            if any(not isinstance(bit, str) or not bit for bit in names) or len(
                set(names)
            ) != len(names):
                raise ValueError(f"{name} must contain unique nonempty names")
        if len(self.flag_names) > jnp.iinfo(self.flags.dtype).bits:
            raise ValueError("flag_names exceeds the number of bits in flags dtype")
        if not set(self.invalid_flags).issubset(self.flag_names):
            raise ValueError("invalid_flags must name bits in flag_names")
        return sum(
            1 << i
            for i, name in enumerate(self.flag_names)
            if name in self.invalid_flags
        )

    def _flag_valid(self) -> jax.Array:
        """Evaluate the configured flag policy for every pixel."""
        mask = jnp.asarray(self._flag_mask(), dtype=self.flags.dtype)
        return (self.flags & mask) == 0

    def __check_init__(self):
        """Enforce array geometry and quality rules at construction."""
        image = self.image
        if image.grid.orientation is not None:
            raise ValueError(
                "image.grid.orientation must be None; roll lives on exposure"
            )
        if image.leading_axes not in _LEADING_AXES:
            raise ValueError(
                "image.leading_axes must be ordered as (draw, event, band)"
            )
        if image.data.shape[-3] != len(self.exposure.bands):
            raise ValueError("image band axis must match exposure.bands")
        if not jnp.issubdtype(image.data.dtype, jnp.floating) and not (
            jnp.issubdtype(image.data.dtype, jnp.integer)
            and image.quantity in (*ELECTRON_COUNT_QUANTITIES, "counted frame")
            and image.measure.kind == "integral"
        ):
            raise ValueError(
                "image.data must be floating unless it holds integral counts"
            )
        for field in ("variance", "valid", "flags"):
            array = getattr(self, field)
            if array is not None and array.shape != image.data.shape:
                raise ValueError(f"{field} shape must match image.data")
        if self.valid.dtype != jnp.bool_:
            raise ValueError("valid must have boolean dtype")
        if "event" in image.leading_axes:
            n_event = image.data.shape[image.leading_axes.index("event")]
            if any(
                leaf.shape[:1] != (n_event,) for leaf in jax.tree.leaves(self.exposure)
            ):
                raise ValueError("exposure leaves must match the leading event axis")
        mask = self._flag_mask()
        if self.flags is not None and not (
            is_traced(self.flags) or is_traced(self.valid)
        ):
            if not np.array_equal(self.valid, (np.asarray(self.flags) & mask) == 0):
                raise ValueError(
                    "valid disagrees with the flags and invalid_flags policy"
                )

    def _arcsec_grid(self) -> None:
        """Require detector coordinates in arcseconds."""
        if self.image.grid.unit != "arcsec":
            raise ValueError("coordinate methods require image.grid.unit='arcsec'")

    def acquisition_key(self) -> tuple:
        """Identify one cutout of a recorded acquisition.

        Returns:
            The exposure key followed by the (row, column) origin.
        """
        return (*self.exposure.acquisition_key(), self.origin_yx)

    def plane(
        self,
        *,
        band: int | None = None,
        quantity: str,
        leading_axes=None,
        measure=None,
        grid=None,
    ) -> Image:
        """Select a band while retaining the draw and event axes, if present.

        Args:
            band: Zero-based index, optional only for a single band.
            quantity: Required image numerator unit.
            leading_axes: Optional required axes after band selection.
            measure: Optional required image measure.
            grid: Optional required pixel geometry.

        Returns:
            Image on the recorded grid with the selected band axis removed.
        """
        if leading_axes is not None and self.image.leading_axes[:-1] != leading_axes:
            raise ValueError(f"plane requires leading axes {leading_axes}")
        if measure is not None and measure != self.image.measure:
            raise ValueError("plane measure differs from required measure")
        if grid is not None and grid != self.image.grid:
            raise ValueError("plane grid differs from required grid")
        if quantity != self.image.quantity:
            raise ValueError(
                f"expected quantity {quantity!r}, got {self.image.quantity!r}"
            )
        count = len(self.exposure.bands)
        if band is None and count == 1:
            band = 0
        if (
            isinstance(band, bool)
            or not isinstance(band, (int, np.integer))
            or not 0 <= band < count
        ):
            raise ValueError(f"select a band index in [0, {count})")
        return replace(
            self.image,
            data=self.image.data[..., band, :, :],
            leading_axes=self.image.leading_axes[:-1],
        )

    def sky_mapping(self, parity: int) -> SkyMapping:
        """Bind the hardware parity and recorded pointing to one detector grid.

        Args:
            parity: Hardware handedness, -1 or +1.

        Returns:
            A mapping relative to the target of this event.
        """
        if "event" in self.image.leading_axes:
            raise ValueError(
                "use take(index, axis='event') before mapping sky coordinates"
            )
        self._arcsec_grid()
        pointing = self.exposure.pointing
        return SkyMapping(
            self.image.grid,
            SkyOrientation(pointing.roll_deg, parity),
            pointing.offset_xy_arcsec,
        )

    def target_px(self) -> jax.Array:
        """Locate the commanded target on the detector.

        Returns:
            A pixel (x, y) pair, or one pair per stacked event.
        """
        self._arcsec_grid()
        grid = self.image.grid
        offset = self.exposure.pointing.offset_xy_arcsec
        if offset is not None:
            return jnp.stack(
                grid.unit_to_pixel(offset[..., 0], offset[..., 1]), axis=-1
            )
        center = like((grid.center_x, grid.center_y), self.exposure.pointing.roll_deg)
        return jnp.broadcast_to(center, (*self.exposure.pointing.roll_deg.shape, 2))

    def sky_to_pixel(
        self, east_arcsec, north_arcsec, parity
    ) -> tuple[jax.Array, jax.Array]:
        """Use sky_mapping(parity).sky_to_pixel(east_arcsec, north_arcsec).

        Args:
            east_arcsec: Eastward offset in arcseconds.
            north_arcsec: Northward offset in arcseconds.
            parity: Hardware handedness.

        Returns:
            Detector (column, row).
        """
        return self.sky_mapping(parity).sky_to_pixel(east_arcsec, north_arcsec)

    def take(self, index: int, *, axis: str = "event") -> "ExposureData":
        """Select an event or draw and remove that axis from the image.

        Args:
            index: Position on the named axis, with negative indices from the end.
            axis: An existing `"event"` or `"draw"` axis.

        Returns:
            The selected measurement.
        """
        leading = self.image.leading_axes
        if axis not in _AXES or axis not in leading:
            raise ValueError(
                f"image.leading_axes has no event or draw axis named {axis!r}"
            )
        position = leading.index(axis)
        index = range(self.image.data.shape[position])[index]
        selection = (slice(None),) * position + (index,)
        image = replace(
            self.image,
            data=self.image.data[selection],
            leading_axes=leading[:position] + leading[position + 1 :],
        )
        exposure = (
            jax.tree.map(lambda leaf: leaf[index], self.exposure)
            if axis == "event"
            else self.exposure
        )
        return ExposureData(
            image,
            exposure,
            variance=None if self.variance is None else self.variance[selection],
            valid=self.valid[selection],
            flags=None if self.flags is None else self.flags[selection],
            flag_names=self.flag_names,
            invalid_flags=self.invalid_flags,
            built_at=self.built_at,
            origin_yx=self.origin_yx,
        )


def _require_homogeneous(first: ExposureData, current: ExposureData, item: int) -> None:
    """Check that two measurements have the same image and quality layout."""
    for field in (
        "grid",
        "measure",
        "quantity",
        "reconstruction",
        "leading_axes",
        "footprint",
        "cutoff_cycles_per_sample",
    ):
        if getattr(first.image, field) != getattr(current.image, field):
            raise ValueError(f"item {item}: image.{field} differs")
    for field in ("shape", "dtype"):
        if getattr(first.image.data, field) != getattr(current.image.data, field):
            raise ValueError(f"item {item}: image.data {field} differs")
    for field in ("variance", "flags"):
        if (getattr(first, field) is None) != (getattr(current, field) is None):
            raise ValueError(f"item {item}: {field} presence differs")
    for field in ("flag_names", "invalid_flags", "built_at", "origin_yx"):
        if getattr(first, field) != getattr(current, field):
            raise ValueError(f"item {item}: {field} differs")
    if first.flags is not None and first.flags.dtype != current.flags.dtype:
        raise ValueError(f"item {item}: flags dtype differs")
    if first.variance is not None and first.variance.dtype != current.variance.dtype:
        raise ValueError(f"item {item}: variance dtype differs")
    left, right = first.exposure.layout, current.exposure.layout
    if left != right:
        name = next(
            f.name
            for f in dataclasses.fields(left)
            if getattr(left, f.name) != getattr(right, f.name)
        )
        label = "leaf shape" if name == "leaf_shapes" else name
        raise ValueError(f"item {item}: exposure {label} differs")
    if jax.tree.structure(first.exposure) != jax.tree.structure(current.exposure):
        raise ValueError(f"item {item}: exposure pytree structure differs")
    if any(
        a.dtype != b.dtype
        for a, b in zip(
            jax.tree.leaves(first.exposure),
            jax.tree.leaves(current.exposure),
            strict=True,
        )
    ):
        raise ValueError(f"item {item}: exposure leaf dtype differs")


def stack_exposure_data(
    items: Sequence[ExposureData], *, axis: str = "event"
) -> ExposureData:
    """Stack compatible measurements on an outer event or draw axis.

    Args:
        items: Nonempty sequence with matching image, quality and exposure layouts.
            Draws must also share the same exposure values.
        axis: `"event"` for distinct exposures or `"draw"` for repeat measurements.

    Returns:
        Measurements with the new axis. Event stacks batch the exposure leaves.
    """
    if not items:
        raise ValueError("items must contain at least one measurement")
    if axis not in _AXES:
        raise ValueError("item 0: axis must be 'event' or 'draw'")
    first = items[0]
    for item, current in enumerate(items):
        leading = current.image.leading_axes
        if axis in leading or (axis == "event" and "draw" in leading):
            raise ValueError(
                f"item {item}: cannot stack {axis!r} over image.leading_axes {leading}"
            )
        if item:
            _require_homogeneous(first, current, item)
            if axis == "draw":
                equal = eqx.tree_equal(first.exposure, current.exposure)
                if is_traced(equal) or not equal:
                    raise ValueError(
                        f"item {item}: draw exposure must be equal on concrete data"
                    )

    exposure = first.exposure
    if axis == "event":
        exposure = jax.tree.map(
            lambda *leaves: jnp.stack(leaves), *(item.exposure for item in items)
        )
    image = replace(
        first.image,
        data=jnp.stack([item.image.data for item in items]),
        leading_axes=(axis, *first.image.leading_axes),
    )
    return ExposureData(
        image,
        exposure,
        variance=None
        if first.variance is None
        else jnp.stack([item.variance for item in items]),
        valid=jnp.stack([item.valid for item in items]),
        flags=None
        if first.flags is None
        else jnp.stack([item.flags for item in items]),
        flag_names=first.flag_names,
        invalid_flags=first.invalid_flags,
        built_at=first.built_at,
        origin_yx=first.origin_yx,
    )


@dataclass(frozen=True)
class HostRecords:
    """Host values aligned with measured events or draws.

    Attributes:
        axis: `"event"` or `"draw"`.
        columns: Ordered mapping from column names to tuples of host values.
    """

    axis: str
    columns: Mapping[str, tuple]

    def __post_init__(self):
        """Store immutable columns, requiring one host value per row."""
        if self.axis not in _AXES:
            raise ValueError("axis must be 'event' or 'draw'")
        columns = {name: tuple(values) for name, values in self.columns.items()}
        if len({len(values) for values in columns.values()}) > 1:
            raise ValueError("columns must have equal lengths")
        if any(not isinstance(name, str) for name in columns):
            raise ValueError("columns must have string names")
        if any(
            value is not None and not isinstance(value, (str, int, float, bool))
            for values in columns.values()
            for value in values
        ):
            raise ValueError(
                "columns must contain host strings, numbers, booleans or None"
            )
        object.__setattr__(self, "columns", MappingProxyType(columns))

    def __len__(self) -> int:
        """Count the rows shared by the columns.

        Returns:
            The number of rows, zero for a table without columns.
        """
        return len(next(iter(self.columns.values()), ()))

    def row(self, index: int) -> dict:
        """Read one row as a dictionary.

        Args:
            index: Row position, with negative indices from the end.

        Returns:
            The values at this row, in column order.
        """
        index = range(len(self))[index]
        return {name: values[index] for name, values in self.columns.items()}

    @classmethod
    def concatenate(cls, records: Sequence["HostRecords"]) -> "HostRecords":
        """Join tables of the same axis and ordered columns.

        Args:
            records: Nonempty sequence of compatible tables.

        Returns:
            A table with rows in input order.
        """
        if not records:
            raise ValueError("records must contain at least one table")
        first = records[0]
        names = tuple(first.columns)
        for index, table in enumerate(records[1:], start=1):
            if table.axis != first.axis:
                raise ValueError(f"records item {index}: axis differs")
            if tuple(table.columns) != names:
                raise ValueError(f"records item {index}: columns differ")
        return cls(
            first.axis,
            {
                name: tuple(value for table in records for value in table.columns[name])
                for name in names
            },
        )

    def require_aligned(self, data: ExposureData) -> None:
        """Require one row per item on this axis of the measurement.

        Args:
            data: The measurement the rows describe.
        """
        axes = data.image.leading_axes
        size = data.image.data.shape[axes.index(self.axis)] if self.axis in axes else 1
        if len(self) != size:
            raise ValueError(
                f"{self.axis} axis has {size} items but records has {len(self)} rows"
            )
