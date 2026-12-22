"""An optic and a detector reduced to weighted sums of pixels.

A calculator or a survey needs the light inside one aperture, not an image. An
``ApertureTable`` holds that light at a lattice of aperture positions, and
``ApertureTable.at`` reads it at any position between them.
"""

from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.kernels import keys_cubic
from hwoutils.leaves import holds_tracer, is_concrete, require_range
from jaxtyping import Array, ArrayLike

from optixstuff.apertures import Circular
from optixstuff.grids import PixelGrid
from optixstuff.light import (
    SOURCE_UNKNOWN,
    _as_float64,
    _as_words,
    _nonfinite,
)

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

    A value that is not finite stays and marks its position.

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
        """Store the sums, and mark positions that have a value that is not finite.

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
        words = jnp.broadcast_to(_as_words(status), offsets_arcsec.shape)
        for name, at in self._position_axes().items():
            sums = getattr(self, name)
            rest = tuple(i for i in range(sums.ndim) if i not in (at, at + 1))
            words = words | jnp.bitwise_or.reduce(_nonfinite(sums), axis=rest)
        self.status = words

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
        if is_concrete(self.diameters_arcsec, self.nodes_nm):
            diameters = np.asarray(self.diameters_arcsec)
            if not (
                diameters.size
                and np.all(np.isfinite(diameters))
                and diameters[0] >= 0
                and np.all(np.diff(diameters) > 0)
            ):
                raise ValueError("diameters_arcsec must increase from 0 or more")
            require_range("nodes_nm", self.nodes_nm, 0.0, open_low=True)

    def at(self, offset_arcsec: ArrayLike, diameter_arcsec: ArrayLike) -> ApertureSums:
        """Read the sums at one position and one diameter of the star.

        Map over positions with ``jax.vmap``.

        Between positions it is a cubic through the nearest 4 by 4 points, exact at
        the points and with a continuous first derivative. For smooth sums the error
        falls with the third power of the step.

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

        Between diameters it is the polynomial in the square of the diameter through
        all of them, because the light of a star is an even function of its diameter.
        A few diameters are enough while the star is small against lambda/D, and many
        make the polynomial unstable. One diameter holds for that diameter only.

        Args:
            offset_arcsec: Position (x, y) of the aperture, shape (2,).
            diameter_arcsec: Diameter of the star.

        Returns:
            The sums and one status word: all words of the 4 by 4 points, and
            ``SOURCE_UNKNOWN`` for a position or a diameter outside the table. The
            values are finite there and mean nothing.
        """
        offset = _as_float64(offset_arcsec)
        if offset.shape != (2,):
            raise ValueError("offset_arcsec must have shape (2,): (x, y)")
        x, y = self.offsets_arcsec.unit_to_pixel(offset[0], offset[1])
        ny, nx = self.offsets_arcsec.shape
        first_x, taps_x, inside_x = _taps(x, nx)
        first_y, taps_y, inside_y = _taps(y, ny)
        across, inside = self._diameter_weights(diameter_arcsec)

        def block(values, at):
            values = jax.lax.dynamic_slice_in_dim(values, first_y, 4, at)
            return jax.lax.dynamic_slice_in_dim(values, first_x, 4, at + 1)

        sums = {"disk": None}
        for name, at in self._position_axes().items():
            rows = jnp.tensordot(taps_y, block(getattr(self, name), at), axes=(0, at))
            sums[name] = jnp.tensordot(taps_x, rows, axes=(0, at))
        sums["star"] = jnp.tensordot(across, sums["star"], axes=(0, 1))
        known = inside_x & inside_y & inside
        status = jnp.bitwise_or.reduce(block(self.status, 0), axis=(0, 1))
        status = status | jnp.where(known, 0, SOURCE_UNKNOWN).astype(jnp.int32)
        return ApertureSums(**sums, status=status)

    def _diameter_weights(self, diameter_arcsec) -> tuple[Array, Array]:
        """Return the weight of each diameter, and whether the table covers this one."""
        diameter, stored = _as_float64(diameter_arcsec), self.diameters_arcsec
        slack = _REGISTERED * stored[-1]
        inside = (diameter >= stored[0] - slack) & (diameter <= stored[-1] + slack)
        square = jnp.where(inside, diameter, stored[0]) ** 2
        weights = []
        for i in range(stored.size):
            others = stored[np.arange(stored.size) != i] ** 2
            weights.append(jnp.prod((square - others) / (stored[i] ** 2 - others)))
        return jnp.stack(weights), inside


def _taps(at, size) -> tuple[Array, Array, Array]:
    """Return the first of four points, their weights, and whether all four exist."""
    inside = (at >= 1 - _REGISTERED) & (at <= size - 2 + _REGISTERED)
    at = jnp.where(inside, at, 1.0)
    first = jnp.clip(jnp.floor(at), 1, size - 3).astype(jnp.int32) - 1
    return first, keys_cubic(at - (first + jnp.arange(4))), inside
