"""An optic and a detector reduced to weighted sums of pixels.

A calculator or a survey needs the light inside one aperture, not an image. An
``ApertureTable`` holds that light at a lattice of aperture positions, and
``ApertureTable.at`` reads it at any position between them.
"""

from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.leaves import holds_tracer, is_concrete, require_range
from hwoutils.status import as_status
from jaxtyping import Array, ArrayLike

from optixstuff.apertures import Circular
from optixstuff.grids import PixelGrid
from optixstuff.light import (
    SOURCE_UNKNOWN,
    _as_float64,
    _nonfinite,
)
from optixstuff.status import INFEASIBLE_RATE

__all__ = ["ApertureSums", "ApertureTable", "IdealCircle"]

_REGISTERED = 1e-9  # tol: algorithm, a lattice step or a relative diameter


@dataclass(frozen=True)
class IdealCircle:
    """A circle on the light itself, before any pixel blurs it.

    No pixel detector measures it. It collects the light inside the circle and pays the
    noise of the circle's area. Use :class:`~optixstuff.apertures.Circular` for the sum
    of pixels, each weighted by its share inside the circle.

    Attributes:
        radius_lod: Radius in lambda/D of the frame of the table's lattice.
    """

    radius_lod: float

    def __post_init__(self):
        """Refuse a circle without an area."""
        require_range("radius_lod", self.radius_lod, 0.0, open_low=True)


class ApertureSums(eqx.Module):
    """The sums of an :class:`ApertureTable` at one position and stellar diameter.

    The fields are those of the table without the axes of position and diameter. The
    first axis is still (mean, variance).

    Attributes:
        source: Sums for a point at the center of the aperture, shape (2[, Q]).
        star: Sums for the star on the axis, shape (2[, Q]).
        sky: Sums for an even sky, shape (2[, Q]).
        disk: Sums for the light in each cell, shape (2[, Q], *cells), or None.
        charge: Sums for a charge that is the same in every pixel, shape (2,).
        read: Sums for a value added at the read of every pixel, shape (2,).
        status: One status word for all of them.
    """

    source: Array
    star: Array
    sky: Array
    disk: Array | None
    charge: Array
    read: Array
    status: Array


class ApertureTable(eqx.Module):
    """Sums under an aperture at a lattice of positions.

    A measurement is a weighted sum of pixels. Its mean is ``sum(w * mean)`` and its
    variance, for independent pixels, ``sum(w**2 * variance)``. Row 0 of every array is
    the first sum and row 1 the second, per unit of what is being collected. For photon
    noise the variance of the light is its mean, so row 1 times the light is its part
    of the variance.

    The aperture is centered on the position, and so is the point of ``source``. An
    array has the axis of the nodes, or lacks it and is the same at every node.
    ``P`` is the shape of the lattice.

    Every sum is a moment of light or of noise, so none is negative. A value that is
    negative or not finite stays and marks its position, with ``INFEASIBLE_RATE`` or
    ``NONFINITE`` of ``optixstuff.status``. The axes are checked also when the table is
    built inside a compiled function.

    Attributes:
        offsets_arcsec: Lattice of positions on the detector's axes, in arcsec. Its
            frame defines the lambda/D of the aperture. The outermost points only
            serve the interpolation: :meth:`at` reads from the second one inward.
        diameters_arcsec: Increasing diameters of the star, shape (D,).
        nodes_nm: Wavelengths of the sums, shape (Q,). They hold for no others.
        source: Per unit light of a source, shape (2, *P[, Q]).
        star: Per unit light of the star on the axis, shape (2, D, *P[, Q]).
        sky: Per unit light per steradian, shape (2, *P[, Q]).
        charge: For one electron in every pixel, shape (2, *P).
        read: For one electron, or one squared electron of noise, added to every pixel
            when it is read, shape (2, *P).
        status: Status words of each position, shape P.
        aperture: The weights: a circle on the pixels or an ideal one.
        disk: Per unit light in each cell, shape (2, *P[, Q], *cells.shape), or None.
        cells: The cells of ``disk``, in arcsec, or None.
    """

    offsets_arcsec: PixelGrid = eqx.field(static=True)
    diameters_arcsec: Array
    nodes_nm: Array
    source: Array
    star: Array
    sky: Array
    charge: Array
    read: Array
    status: Array
    aperture: Circular | IdealCircle = eqx.field(static=True)
    disk: Array | None
    cells: PixelGrid | None = eqx.field(static=True)

    def __init__(
        self,
        offsets_arcsec,
        diameters_arcsec,
        nodes_nm,
        *,
        source,
        star,
        sky,
        charge,
        read,
        status,
        aperture,
        disk=None,
        cells=None,
    ):
        """Store the sums, and mark positions that have a value that cannot be one.

        Args:
            offsets_arcsec: Lattice of positions, at least 4 by 4.
            diameters_arcsec: Diameters of the star.
            nodes_nm: Wavelengths of the sums.
            source: Sums for a point.
            star: Sums for the star.
            sky: Sums for an even sky.
            charge: Sums for an even charge.
            read: Sums for an even read.
            status: Integer status words that broadcast to the lattice.
            aperture: The weights.
            disk: Sums for the cells, or None.
            cells: The cells of ``disk``, or None.
        """
        self.offsets_arcsec = offsets_arcsec
        self.diameters_arcsec = _as_float64(diameters_arcsec)
        self.nodes_nm = _as_float64(nodes_nm)
        self.source, self.star, self.sky = map(_as_float64, (source, star, sky))
        self.charge, self.read = map(_as_float64, (charge, read))
        self.disk = None if disk is None else _as_float64(disk)
        self.aperture = aperture
        self.cells = cells
        self._check_shapes()
        self._check_axes()
        words = jnp.broadcast_to(as_status(status), offsets_arcsec.shape)
        for name, at in self._position_axes().items():
            sums = getattr(self, name)
            rest = tuple(i for i in range(sums.ndim) if i not in (at, at + 1))
            wrong = jnp.where(sums < 0, INFEASIBLE_RATE, 0) | _nonfinite(sums)
            words = words | jnp.bitwise_or.reduce(wrong, axis=rest)
        self.status = words.astype(jnp.int32)

    def _check_axes(self) -> None:
        """Refuse diameters that do not increase and wavelengths that are not positive.

        A traced axis is checked when the program runs. Every array of sums depends on
        that check, because a read may use any one of them and no axis.
        """
        diameters, nodes = self.diameters_arcsec, self.nodes_nm
        if not diameters.size or not nodes.size:
            raise ValueError("diameters_arcsec and nodes_nm must not be empty")
        good = jnp.all(jnp.isfinite(diameters)) & (diameters[0] >= 0)
        good = good & jnp.all(diameters[1:] > diameters[:-1])
        good = good & jnp.all((nodes > 0) & jnp.isfinite(nodes))
        message = (
            "diameters_arcsec must increase from 0 or more, and nodes_nm must be "
            "positive and finite"
        )
        if is_concrete(good):
            if not good:
                raise ValueError(message)
            return
        names = ["diameters_arcsec", "nodes_nm", *self._position_axes()]
        checked = eqx.error_if([getattr(self, n) for n in names], ~good, message)
        for name, value in zip(names, checked, strict=True):
            setattr(self, name, value)

    def _position_axes(self) -> dict[str, int]:
        """Return the first axis of the positions in every array of sums."""
        names = ("source", "sky", "charge", "read") + ("disk",) * (
            self.disk is not None
        )
        return {"star": 2, **dict.fromkeys(names, 1)}

    def _check_shapes(self) -> None:
        positions, nodes = self.offsets_arcsec.shape, self.nodes_nm.shape
        if self.diameters_arcsec.ndim != 1 or self.nodes_nm.ndim != 1:
            raise ValueError("diameters_arcsec and nodes_nm must have one axis")
        if (self.disk is None) != (self.cells is None):
            raise ValueError("give disk and cells together")
        last = {} if self.cells is None else {"disk": self.cells.shape}
        for name, at in self._position_axes().items():
            first = (2, *self.diameters_arcsec.shape) if at == 2 else (2,)
            tail = last.get(name, ())
            allowed = [(*first, *positions, *tail)]
            if name not in ("charge", "read"):
                allowed.append((*first, *positions, *nodes, *tail))
            shape = getattr(self, name).shape
            if shape not in allowed:
                raise ValueError(f"{name} has shape {shape}, expected {allowed}")

    def __check_init__(self):
        """Refuse a lattice, a star or an aperture that cannot be read."""
        lattice = self.offsets_arcsec
        if lattice.unit != "arcsec" or lattice.frame is None:
            raise ValueError(
                "offsets_arcsec must be in arcsec, with a frame that defines the "
                "lambda/D of the aperture"
            )
        if holds_tracer(lattice.basis) or min(lattice.shape) < 4:
            raise ValueError("offsets_arcsec must be fixed and at least 4 by 4")
        if self.cells is not None and self.cells.unit != "arcsec":
            raise ValueError("cells must be in arcsec")
        if not isinstance(self.aperture, Circular | IdealCircle):
            raise TypeError("aperture must be a Circular or an IdealCircle")
        if getattr(self.aperture, "centre", "source") != "source":
            raise ValueError("the aperture must be centered on the position")

    def at(self, offset_arcsec: ArrayLike, diameter_arcsec: ArrayLike) -> ApertureSums:
        """Read the sums at one position and one diameter of the star.

        Map over positions with ``jax.vmap``.

        **Between positions** it is a cubic along y and then along x, through the
        nearest 4 by 4 points and exact at the points. A slope that would take the cubic
        below zero is reduced until it does not, so no sum is ever negative. The value
        and its first derivatives are continuous, apart from jumps of a derivative
        where such a reduction sets in. For smooth sums the error falls with the third
        power of the step.

        The sum over pixels is not smooth: it changes as the circle moves across a
        pixel. So the step has to resolve a *pixel*, and resolving lambda/D is not
        enough. The largest errors for a circle of 0.7 lambda/D on pixels of half a
        lambda/D, over 200 positions in a model coronagraph and relative to the largest
        value:

        =============== ============= ============= ===========
        Steps per pixel ``source[0]`` ``source[1]`` ``read[1]``
        =============== ============= ============= ===========
        1               0.7 percent   3 percent     3 percent
        2               0.6 percent   2 percent     2 percent
        4               0.4 percent   1 percent     2 percent
        8               0.03 percent  0.1 percent   0.2 percent
        =============== ============= ============= ===========

        An ideal circle has no pixels, and two steps per lambda/D give 0.1 percent.

        **Near a deep null** the error against the value itself is what counts, and it
        depends on the steps from the null alone. For an ideal circle near a mask whose
        light falls as the fourth power of the distance, at any of the spacings above:

        =============== ========================
        Steps from null Largest error of a value
        =============== ========================
        0 to 1          too large by any factor
        1 to 2          25 percent
        2 to 3          3 percent
        3 to 4          1 percent
        more than 4     0.4 percent
        =============== ========================

        So a table for planets at small separations needs a step of a third of the
        smallest separation, or of a pixel's eighth if that is less. Closer in, form the
        sum from the optic instead of reading it.

        **Between diameters** it is the same kind of cubic, in the square of the
        diameter because the light of a star is an even function of it. It reads the
        nearest four diameters and no others. Two diameters give a straight line in the
        square, and one holds for that diameter only. For a star behind that mask, whose
        leak grows with the fourth power of the diameter, diameters of 0, 0.1 and 0.2
        lambda/D give 1.5 percent, and 0, 0.2 and 0.4 give 6 percent. With only 0 and
        0.2 the leak at 0.05 is 16 times too large.

        Args:
            offset_arcsec: Position (x, y) of the aperture, shape (2,).
            diameter_arcsec: Diameter of the star.

        Returns:
            The sums and one status word: all words of the 4 by 4 points,
            ``SOURCE_UNKNOWN`` for a position or a diameter outside the table, and
            ``NONFINITE`` if a sum is not finite. A value that cannot be a sum is read
            as zero. Next to it and outside the table the result means nothing, and its
            derivatives are finite.
        """
        offset = _as_float64(offset_arcsec)
        if offset.shape != (2,):
            raise ValueError("offset_arcsec must have shape (2,): (x, y)")
        diameter, stored = _as_float64(diameter_arcsec), self.diameters_arcsec
        if diameter.shape != ():
            raise ValueError("diameter_arcsec must be one number; map with vmap")
        x, y = self.offsets_arcsec.unit_to_pixel(offset[0], offset[1])
        ny, nx = self.offsets_arcsec.shape
        first_x, x, inside_x = _cell(x, nx)
        first_y, y, inside_y = _cell(y, ny)
        slack = _REGISTERED * stored[-1]
        inside = (diameter >= stored[0] - slack) & (diameter <= stored[-1] + slack)
        square = jnp.where(inside, diameter, stored[0]) ** 2

        def block(values, at):
            values = jax.lax.dynamic_slice_in_dim(values, first_y, 4, at)
            return jax.lax.dynamic_slice_in_dim(values, first_x, 4, at + 1)

        sums, points = {"disk": None}, jnp.arange(4.0)
        for name, at in self._position_axes().items():
            near = jnp.moveaxis(block(getattr(self, name), at), (at, at + 1), (0, 1))
            near = jnp.where(jnp.isfinite(near) & (near >= 0), near, 0.0)
            sums[name] = _cubic(points, _cubic(points, near, y), x)
        sums["star"] = _cubic(stored**2, jnp.moveaxis(sums["star"], 1, 0), square)
        known = inside_x & inside_y & inside
        status = jnp.bitwise_or.reduce(block(self.status, 0), axis=(0, 1))
        status = status | jnp.where(known, 0, SOURCE_UNKNOWN)
        for value in jax.tree.leaves(sums):
            status = status | jnp.bitwise_or.reduce(jnp.ravel(_nonfinite(value)))
        return ApertureSums(**sums, status=status.astype(jnp.int32))


def _cell(at, size) -> tuple[Array, Array, Array]:
    """Return the first of four points, the place among them, and whether all exist."""
    inside = (at >= 1 - _REGISTERED) & (at <= size - 2 + _REGISTERED)
    at = jnp.where(inside, at, 1.0)
    first = jnp.clip(jnp.floor(at), 1, size - 3).astype(jnp.int32) - 1
    return first, at - first, inside


@jax.jit
def _cubic(knots, values, at) -> Array:
    """Interpolate values that are not negative along their first axis.

    A cubic between two knots is a mean of four numbers, its Bernstein coefficients:
    the two values, and each value moved along its slope by a third of the step. The
    slope at a knot is that of the parabola through it and its two neighbors, limited
    so that none of these numbers is negative. The two cells at a knot share its slope.

    Args:
        knots: Increasing positions, shape (n,).
        values: Values at the knots, shape (n, ...), none negative.
        at: Position between the first and the last knot.

    Returns:
        Interpolated values, shape (...), none negative.
    """
    count = knots.size
    if count == 1:
        return values[0]
    steps = jnp.diff(knots).reshape(-1, *(1,) * (values.ndim - 1))
    rise = jnp.diff(values, axis=0) / steps
    slopes = jnp.concatenate([rise, rise[-1:]])
    if count > 2:
        left, right = steps[:-1], steps[1:]
        inner = (right * rise[:-1] + left * rise[1:]) / (left + right)
        ends = 2 * rise[:1] - inner[:1], 2 * rise[-1:] - inner[-1:]
        slopes = jnp.concatenate([ends[0], inner, ends[1]])
    lowest = jnp.concatenate(
        [-3 * values[:-1] / steps, -jnp.inf * jnp.ones_like(rise[:1])]
    )
    highest = jnp.concatenate(
        [jnp.inf * jnp.ones_like(rise[:1]), 3 * values[1:] / steps]
    )
    slopes = jnp.clip(slopes, lowest, highest)

    i = jnp.clip(jnp.searchsorted(knots, at, side="right") - 1, 0, count - 2)
    step = knots[i + 1] - knots[i]
    # The limits hold exactly, and these two only take away the last bit of roundoff.
    after = jnp.maximum(values[i] + slopes[i] * step / 3, 0.0)
    before = jnp.maximum(values[i + 1] - slopes[i + 1] * step / 3, 0.0)
    t = (at - knots[i]) / step
    ends = (1 - t) ** 3 * values[i] + t**3 * values[i + 1]
    return ends + 3 * t * (1 - t) * ((1 - t) * after + t * before)
