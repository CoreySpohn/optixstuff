"""The light of a planet under an aperture around it, for many places at once.

The image of a planet behind a coronagraph depends on where the planet is. A survey that
tries a hundred thousand places cannot form each image, so an ``ApertureTable`` holds
the light under the aperture at a lattice of places, and ``ApertureTable.at`` reads
between them. What is around the planet does not belong here: it depends on the star.
"""

import math
from dataclasses import dataclass
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import HostGrid, holds_tracer, require_range
from hwoutils.status import as_status, is_unknown
from jaxtyping import Array, ArrayLike

from optixstuff.apertures import Circular
from optixstuff.grids import PixelGrid
from optixstuff.light import SOURCE_UNKNOWN, _as_float64, _nonfinite
from optixstuff.status import INFEASIBLE_RATE

__all__ = ["ApertureTable", "IdealCircle"]

_REGISTERED = 1e-9  # tol: algorithm, a step of the lattice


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

    def weights_on(self, frame, grid, center_arcsec) -> Array:
        """Weigh the samples of a density so that they give its integral in the circle.

        The density is band limited, so sinc functions read it between its samples. The
        points of the integral are even in angle and Gaussian in the radius squared.

        Args:
            frame: Frame that defines lambda/D at its reference wavelength.
            grid: Grid of the samples, in arcsec.
            center_arcsec: Middle of the circle (x, y) on that grid.

        Returns:
            Weights in arcsec^2, in the shape of the grid.
        """
        lod = frame.lod_to_arcsec(frame.reference_wavelength_nm)
        radius = self.radius_lod * lod
        order = 8 + 4 * math.ceil(self.radius_lod)
        square, part = np.polynomial.legendre.leggauss(order)
        angle = np.pi * np.arange(2 * order) / order
        out = radius * np.sqrt((square + 1) / 2)[:, None]
        x = center_arcsec[0] + out * np.cos(angle)
        y = center_arcsec[1] + out * np.sin(angle)
        columns, rows = grid.unit_to_pixel(x, y)
        across = jnp.sinc(columns[..., None] - jnp.arange(grid.shape[1]))
        up = jnp.sinc(rows[..., None] - jnp.arange(grid.shape[0]))
        weights = jnp.einsum("r,ray,rax->yx", part, up, across)
        return weights * np.pi * radius**2 / (4 * order)


class ApertureTable(eqx.Module):
    """What an aperture collects from a planet in its middle, at a lattice of places.

    A measurement is a weighted sum of pixels. Row 0 is ``sum(w * light)``, the mean,
    and row 1 ``sum(w**2 * light)``, the photon noise of independent electrons. Both are
    per unit light of the planet, and none can be negative. A value that is negative or
    not finite stays, and marks its place with ``INFEASIBLE_RATE`` or ``NONFINITE`` of
    ``optixstuff.status``.

    Attributes:
        offsets_arcsec: Lattice of places on the detector's axes, in arcsec. Its frame
            defines the lambda/D of the aperture. The outermost points only serve the
            interpolation: :meth:`at` reads from the second one inward.
        throughput: The sums, shape (2, *P[, Q]) for a lattice of shape P. Without
            the last axis they are the same at every node.
        status: Status words of each place, shape P.
        aperture: The weights: a circle on the pixels or an ideal one.
        made_of: What the sums were computed from, in a form that its maker chose, so
            that whoever reads them can compare it with their own. None for sums that
            nobody can check.
    """

    offsets_arcsec: PixelGrid = eqx.field(static=True)
    throughput: Array
    status: Array
    aperture: Circular | IdealCircle = eqx.field(static=True)
    _nodes: HostGrid = eqx.field(static=True)
    made_of: Any

    def __init__(
        self, offsets_arcsec, nodes_nm, throughput, status, aperture, made_of=None
    ):
        """Store the sums, and mark places that have a value that cannot be one.

        Args:
            offsets_arcsec: Lattice of places, at least 4 by 4.
            nodes_nm: Wavelengths of the sums, fixed numbers. They hold for no others.
            throughput: The sums.
            status: Integer status words that broadcast to the lattice.
            aperture: The weights.
            made_of: What they were computed from, or None.
        """
        require_range("nodes_nm", nodes_nm, 0.0, open_low=True)
        self._nodes = HostGrid(nodes_nm)
        self.offsets_arcsec, self.aperture = offsets_arcsec, aperture
        self.made_of = made_of
        self.throughput = _as_float64(throughput)
        shape = (2, *offsets_arcsec.shape)
        if self.throughput.shape not in (shape, (*shape, self.nodes_nm.size)):
            raise ValueError(
                f"throughput has shape {self.throughput.shape}, expected {shape}, then "
                f"{self.nodes_nm.size} nodes if it has their axis"
            )
        words = jnp.broadcast_to(as_status(status), offsets_arcsec.shape)
        wrong = jnp.where(self.throughput < 0, INFEASIBLE_RATE, 0)
        wrong = wrong | _nonfinite(self.throughput)
        rest = (0, *range(3, self.throughput.ndim))
        words = words | jnp.bitwise_or.reduce(wrong, axis=rest)
        self.status = words.astype(jnp.int32)

    def __check_init__(self):
        """Refuse a lattice or an aperture that cannot be read."""
        lattice = self.offsets_arcsec
        if lattice.unit != "arcsec" or lattice.frame is None:
            raise ValueError(
                "offsets_arcsec must be in arcsec, with a frame that defines the "
                "lambda/D of the aperture"
            )
        if holds_tracer(lattice.basis) or min(lattice.shape) < 4:
            raise ValueError("offsets_arcsec must be fixed and at least 4 by 4")
        if not isinstance(self.aperture, Circular | IdealCircle):
            raise TypeError("aperture must be a Circular or an IdealCircle")
        if getattr(self.aperture, "centre", "source") != "source":
            raise ValueError("the aperture must be centered on the place")

    @property
    def nodes_nm(self) -> np.ndarray:
        """Wavelengths of the sums in nm, shape (Q,)."""
        return self._nodes.values

    @property
    def peak_throughput(self) -> Array:
        """Largest ``throughput[0]`` of the places that are known, shape () or (Q,)."""
        unknown = is_unknown(self.status)
        unknown = unknown.reshape(unknown.shape + (1,) * (self.throughput.ndim - 3))
        light = self.throughput[0]
        return jnp.max(jnp.where(unknown, 0.0, light), axis=(0, 1))

    def at(self, offset_arcsec: ArrayLike) -> tuple[Array, Array]:
        """Read the sums at one place. Map over places with ``jax.vmap``.

        **Between the points** it is a cubic along y and then along x, through the
        nearest 4 by 4 points and exact at the points. A slope that would take the cubic
        below zero is reduced until it does not, so no sum is ever negative. The value
        and its first derivatives are continuous, apart from jumps of a derivative
        where such a reduction sets in. For smooth sums the error falls with the third
        power of the step.

        The sum over pixels is not smooth: it changes as the circle moves across a
        pixel. So the step has to resolve a *pixel*, and resolving lambda/D is not
        enough. The largest errors for a circle of 0.7 lambda/D on pixels of half a
        lambda/D, over 200 places in a model coronagraph and relative to the largest
        value:

        =============== ============= =============
        Steps per pixel Light         Squared
        =============== ============= =============
        1               0.7 percent   3 percent
        2               0.6 percent   2 percent
        4               0.4 percent   1 percent
        8               0.03 percent  0.1 percent
        =============== ============= =============

        An ideal circle has no pixels. With four steps per lambda/D its error against
        the value is 0.1 percent where half of the best place's light passes, and 0.8
        percent down to a tenth of it. Two steps give 1.3 and 5 percent behind a vortex,
        which is too coarse near the mask. Use four.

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
        smallest separation, or of a pixel's eighth if that is less.

        Args:
            offset_arcsec: Place (x, y) of the planet and its aperture, shape (2,).

        Returns:
            The sums, shape (2[, Q]), and one status word: all words of the 4 by 4
            points, and ``SOURCE_UNKNOWN`` for a place outside the table. A value that
            cannot be a sum is read as zero. Next to it and outside the table the sums
            mean nothing, and their derivatives are finite.
        """
        offset = _as_float64(offset_arcsec)
        if offset.shape != (2,):
            raise ValueError("offset_arcsec must have shape (2,): (x, y)")
        x, y = self.offsets_arcsec.unit_to_pixel(offset[0], offset[1])
        ny, nx = self.offsets_arcsec.shape
        first_x, x, inside_x = _cell(x, nx)
        first_y, y, inside_y = _cell(y, ny)

        def block(values, axis):
            values = jax.lax.dynamic_slice_in_dim(values, first_y, 4, axis)
            return jax.lax.dynamic_slice_in_dim(values, first_x, 4, axis + 1)

        near = jnp.moveaxis(block(self.throughput, 1), (1, 2), (0, 1))
        near = jnp.where(jnp.isfinite(near) & (near >= 0), near, 0.0)
        status = jnp.bitwise_or.reduce(block(self.status, 0), axis=(0, 1))
        status = status | jnp.where(inside_x & inside_y, 0, SOURCE_UNKNOWN)
        return _cubic(_cubic(near, y), x), status.astype(jnp.int32)


def _cell(at, size) -> tuple[Array, Array, Array]:
    """Return the first of four points, how far past the second, and if all exist."""
    inside = (at >= 1 - _REGISTERED) & (at <= size - 2 + _REGISTERED)
    at = jnp.where(inside, at, 1.0)
    first = jnp.clip(jnp.floor(at), 1, size - 3).astype(jnp.int32) - 1
    return first, at - first - 1, inside


def _cubic(values, t) -> Array:
    """Interpolate between the middle two of four values that are not negative.

    A cubic between two points is a mean of four numbers, its Bernstein coefficients:
    the two values, and each value moved along its slope by a third of the step. The
    slope at a point is that of the parabola through it and its two neighbors, limited
    so that none of these numbers is negative on either side of the point. The two
    cells at a point share its slope.

    Args:
        values: Values at four points, shape (4, ...), none negative.
        t: Place between the second (0) and the third (1).

    Returns:
        Interpolated values, shape (...), none negative.
    """
    before, left, right, after = values
    rising = jnp.clip((right - before) / 2, -3 * left, 3 * left)
    falling = jnp.clip((after - left) / 2, -3 * right, 3 * right)
    second, third = left + rising / 3, right - falling / 3
    ends = (1 - t) ** 3 * left + t**3 * right
    cubic = ends + 3 * t * (1 - t) * ((1 - t) * second + t * third)
    # The limits hold exactly, and this only takes away the last bit of roundoff.
    return jnp.maximum(cubic, 0.0)
