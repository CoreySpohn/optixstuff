"""Sampled light: images that say what is unknown, and what an optic is told.

``Image`` holds values on a pixel grid together with a status word per value.
``BandRule`` is the wavelength rule of one band, ``Wavefront`` what an exposure adds
to the wavefront of an optic, and ``Pose`` where the detector sits.

The bits of a status word are those of ``hwoutils.status``, which also says which of
them stop a read. A value that is not finite always carries ``NONFINITE``, which does.
"""

from collections.abc import Iterable
from dataclasses import replace
from operator import index
from typing import Literal, Self

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import HostGrid, HostTable, as_float_leaf, holds_tracer
from hwoutils.numerics import same
from hwoutils.precision import float_dtype, require_float64
from hwoutils.status import (
    LEFT_OUT_BITS,
    NONFINITE,
    PIXEL_UNKNOWN,
    SOURCE_LEFT_OUT,
    SOURCE_UNKNOWN,
    as_status,
    is_left_out,
    is_unknown,
)
from jaxtyping import Array, ArrayLike

from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band, Quadrature, SpectralBreaks

__all__ = [
    "AXES",
    "LEFT_OUT_BITS",
    "PIXEL_UNKNOWN",
    "SOURCE_LEFT_OUT",
    "SOURCE_UNKNOWN",
    "BandRule",
    "Image",
    "Pose",
    "Wavefront",
    "is_left_out",
    "is_unknown",
]

AXES = ("component", "source", "node", "exposure", "mode")
"""The names an axis of an image can have."""


def _check_axes(names) -> None:
    """Refuse a name outside AXES: a misspelled one would pass as an absent axis."""
    unlisted = [name for name in names if name not in AXES]
    if unlisted:
        raise ValueError(f"{unlisted} are not names of axes; use one of {AXES}")


def _as_float64(value) -> Array:
    """Store a real value in 64 bits, widening a narrower one."""
    require_float64("sampled light")
    return as_float_leaf(value).astype(float_dtype())


def _nonfinite(data) -> Array:
    """Return the word NONFINITE where a value is not finite, and 0 elsewhere."""
    return jnp.where(jnp.isfinite(data), 0, NONFINITE).astype(jnp.int32)


class Image(eqx.Module):
    """Values on a pixel grid, each with a status word.

    ``axes`` names the axes to the left of (y, x), counted from the right. An
    axis without a name in ``axes`` is absent, which means that the image is
    the same along it. The constructor wants a name for every axis.

    An axis without a name sits to the left of all named ones, and
    ``jax.vmap`` adds one there. To map over sources, leave the result on the
    left (``out_axes=0``) and name it before summing over anything::

        images = jax.vmap(one_source)(offsets)
        images = dataclasses.replace(images, axes=("source", *images.axes))

    To map over an axis that has a name, take its name out of ``axes`` first
    thing inside the mapped function. An array whose axes were moved by hand,
    or by another ``out_axes``, keeps its old names. If two of the moved axes
    have the same length, nothing in the image shows it, and sums are wrong.

    A value that is not finite stays as it is and is marked. A producer with a
    singular calculation guards its input before that calculation: a NaN that
    is only masked later still spoils a reverse derivative.

    Attributes:
        data: Values, shape (..., ny, nx), 64-bit.
        status: Status words, int32, with the shape of ``data``.
        grid: Pixel grid of the last two axes.
        axes: Names of the axes just left of (y, x), each one of ``AXES``.
        measure: ``"total"`` for the light in each cell, or ``"density"`` for
            light per squared grid unit, sampled at the cell centers.
        cutoff: Highest spatial frequency of a density along either grid axis,
            in cycles per grid unit, or None when it is not stated. It is an
            upper bound. The samples fix the density between them only when
            the cutoff is below half a cycle per sample.
    """

    data: Array
    status: Array
    grid: PixelGrid = eqx.field(static=True)
    axes: tuple[str, ...] = eqx.field(static=True)
    measure: Literal["total", "density"] = eqx.field(static=True)
    cutoff: float | None = eqx.field(static=True)

    def __init__(self, data, status, grid, axes, measure, cutoff=None):
        """Store values and their status.

        Args:
            data: Real values, shape (*axes, ny, nx).
            status: Integer status words that broadcast to ``data``. A boolean
                mask is refused, because it does not say which value is good.
            grid: Pixel grid of the last two axes.
            axes: One name per axis left of (y, x).
            measure: ``"total"`` or ``"density"``.
            cutoff: Highest spatial frequency of a density, in cycles per grid
                unit, or None.
        """
        self.data = _as_float64(data)
        words = jnp.broadcast_to(as_status(status), self.data.shape)
        self.status = words | _nonfinite(self.data)
        self.grid = grid
        self.axes = tuple(axes)
        self.measure = measure
        self.cutoff = None if cutoff is None else float(cutoff)

    def __check_init__(self):
        """Refuse shapes, names, measures and cutoffs that contradict each other."""
        if self._count_unnamed():
            raise ValueError(
                f"{self.data.ndim - 2} axes left of (y, x) have the names "
                f"{self.axes}: give one name per axis"
            )
        _check_axes(self.axes)
        if len(set(self.axes)) != len(self.axes):
            raise ValueError(f"the axis names {self.axes} repeat")
        sky = self.grid.orientation
        if holds_tracer((self.grid.basis, sky and sky.pa_y_deg)):
            raise ValueError(
                "an image needs a grid whose pitch and roll are not traced"
            )
        if self.measure not in ("total", "density"):
            raise ValueError(
                f'measure must be "total" or "density", got {self.measure!r}'
            )
        if self.cutoff is not None:
            if self.measure != "density":
                raise ValueError("only a density has a cutoff")
            if not 0 < self.cutoff < float("inf"):
                raise ValueError("cutoff must be positive and finite")

    def _count_unnamed(self) -> int:
        """Count the axes left of the named ones, and refuse a shape that lost one."""
        unnamed = self.data.ndim - 2 - len(self.axes)
        if self.data.shape[-2:] != self.grid.shape or unnamed < 0:
            raise ValueError(
                f"data of shape {self.data.shape} do not hold the axes {self.axes} "
                f"and end in the grid's shape {self.grid.shape}; a named axis that "
                "is mapped away must leave axes"
            )
        return unnamed

    def weigh(self, axis: str, weights: ArrayLike) -> "Image":
        """Sum along a named axis with weights, and combine the status along it.

        An axis that is absent means "the same along it", so the image is then
        multiplied by the sum of the weights. An entry combines its status
        whatever its weight, zero included.

        Args:
            axis: Name of the axis to sum over, one of ``AXES``.
            weights: One real weight per entry of the axis.

        Returns:
            The image without that axis, with the same measure and cutoff.
        """
        _check_axes((axis,))
        weights = _as_float64(weights)
        unnamed = self._count_unnamed()
        if weights.ndim != 1:
            raise ValueError("weights must have one axis; map over more with vmap")
        if axis not in self.axes:
            scaled = self.data * jnp.sum(weights)
            return self._with(scaled, self.status)
        if unnamed:
            return jax.vmap(lambda image: image.weigh(axis, weights))(self)
        at = self.axes.index(axis)
        if weights.size != self.data.shape[at]:
            raise ValueError(
                f"{weights.size} weights for {self.data.shape[at]} entries of {axis!r}"
            )
        return replace(
            self,
            data=jnp.tensordot(weights, self.data, axes=(0, at)),
            status=jnp.bitwise_or.reduce(self.status, axis=at),
            axes=self.axes[:at] + self.axes[at + 1 :],
        )

    def __add__(self, other: "Image") -> "Image":
        """Add an image of the same kind, and combine the status of the two.

        Named axes must have equal lengths, one included. Only the unnamed axes
        on the left broadcast.

        Args:
            other: Image on the same grid, with the same axes, measure and cutoff.

        Returns:
            The sum.
        """
        if not isinstance(other, Image):
            return NotImplemented
        for name in ("axes", "measure", "cutoff"):
            mine, its = getattr(self, name), getattr(other, name)
            if mine != its:
                raise ValueError(f"cannot add images with {name} {mine!r} and {its!r}")
        if not self.grid.same_registration(other.grid):
            raise ValueError("cannot add images on different grids")
        mine = self.data.shape[self._count_unnamed() :]
        its = other.data.shape[other._count_unnamed() :]
        if mine != its:
            raise ValueError(f"cannot add images with named axes of {mine} and {its}")
        return self._with(self.data + other.data, self.status | other.status)

    def _with(self, data, status) -> "Image":
        """Replace values and status, also of a batch, and mark nonfinite values."""
        return eqx.tree_at(
            lambda image: (image.data, image.status),
            self,
            (data, status | _nonfinite(data)),
        )


class BandRule(eqx.Module):
    """Wavelength nodes and weights that integrate over one band.

    The weights carry the width of the band and nothing else. Throughput and
    detector response are factors of the integrand, evaluated at the nodes.

    The rule holds fixed numbers and no traced ones. They are known inside a compiled
    function, and another rule compiles another program.

    Attributes:
        band: The band.
        pieces: ``(low_nm, high_nm, order)`` of each Gauss-Legendre piece, in
            order, or None for a rule built from bare nodes and for a coarse one.
    """

    band: Band = eqx.field(static=True)
    pieces: tuple[tuple[float, float, int], ...] | None = eqx.field(static=True)
    _nodes: HostGrid = eqx.field(static=True)
    _weights: HostGrid = eqx.field(static=True)
    _shares: HostTable | None = eqx.field(static=True)

    def __init__(
        self,
        nodes_nm: ArrayLike,
        weights_nm: ArrayLike,
        band: Band,
        pieces: tuple[tuple[float, float, int], ...] | None = None,
        shares: ArrayLike | None = None,
    ):
        """Store the numbers of a rule, which cannot be traced.

        Args:
            nodes_nm: Increasing wavelength nodes in nm, shape (Q,).
            weights_nm: Integration weights in nm, shape (Q,). They sum to the width
                of the band.
            band: The band.
            pieces: Layout of the Gauss-Legendre pieces, or None.
            shares: For a coarse rule, its :attr:`shares`.
        """
        require_float64("a band rule")
        if np.ndim(nodes_nm) != 1 or np.shape(nodes_nm) != np.shape(weights_nm):
            raise ValueError("nodes_nm and weights_nm must both have shape (Q,)")
        self.band, self.pieces = band, pieces
        self._nodes, self._weights = HostGrid(nodes_nm), HostGrid(weights_nm)
        self._shares = None if shares is None else HostTable(shares, np.float64)

    def __check_init__(self):
        """Refuse a rule that does not integrate over its own band."""
        low, high, width = self.band.low_nm, self.band.high_nm, self.band.width_nm
        if width == 0:
            raise ValueError("a band rule needs a band of positive width")
        nodes, weights = self.nodes_nm, self.weights_nm
        size = nodes.size
        if self.pieces is not None:
            edges = [low, *(piece[1] for piece in self.pieces)]
            starts = [*(piece[0] for piece in self.pieces), high]
            if edges != starts or sum(piece[2] for piece in self.pieces) != size:
                raise ValueError("the pieces must span the band and hold every node")
        if self.shares is not None and self.shares.shape[:-1] != (size,):
            raise ValueError(f"shares must have shape ({size}, Q)")
        inside = np.all((nodes >= low) & (nodes <= high))
        if not (inside and np.all(np.diff(nodes) > 0)):
            raise ValueError("the nodes must increase and lie inside the band")
        if not np.all(weights >= 0) or not same(weights.sum(), width):
            raise ValueError(
                f"the weights must be nonnegative and sum to {width} nm, the width of "
                "the band; a throughput does not belong in them"
            )

    @property
    def nodes_nm(self) -> np.ndarray:
        """Increasing wavelength nodes in nm, shape (Q,)."""
        return self._nodes.values

    @property
    def weights_nm(self) -> np.ndarray:
        """Integration weights in nm, shape (Q,). They sum to the width of the band."""
        return self._weights.values

    @property
    def shares(self) -> np.ndarray | None:
        """How much of a value at each node of the full rule goes to each of its own.

        Shape (n, Q), or None for a rule that is not coarse. See :meth:`condense`.
        """
        return None if self._shares is None else self._shares.values

    @classmethod
    def from_band(
        cls,
        band: Band,
        *models: SpectralBreaks,
        order: int = 4,
        breaks_nm: ArrayLike = (),
        field_lod: float | None = 0.0,
    ) -> Self:
        """Build a Gauss-Legendre rule on each piece of a band between breaks.

        The breaks, their merging and the nodes per piece are those of
        :meth:`optixstuff.spectral.Quadrature.build`. The rule keeps the layout in
        ``pieces``.

        Args:
            band: The band to integrate over.
            *models: Models whose ``spectral_breaks_nm()`` are breaks.
            order: Nodes per piece, before those that ``field_lod`` adds.
            breaks_nm: More break wavelengths in nm.
            field_lod: Largest separation read, in lambda/D at the band center.
                It adds nodes that follow the diffraction rings.

        Returns:
            The rule of the band.
        """
        rule = Quadrature.build(
            (band,), *models, order=order, breaks_nm=breaks_nm, field_lod=field_lod
        )
        return cls(rule.nodes_nm[0], rule.weights_nm[0], band, rule.pieces[0])

    def coarse(self, n: int) -> "BandRule":
        """Return the Gauss rule with ``n`` nodes of this rule's own sums.

        For a polynomial in wavelength of degree up to ``2 * n - 1`` over the
        whole band it gives the sum that this rule gives. It is not exact for an
        integrand with a kink or a jump, even where this rule has a break. Its
        nodes are generally not among the nodes of this rule.

        It is meant for a preconditioner, which only has to be close. Never
        report a number computed with it. Factors that are known on the full rule
        come to its nodes with :meth:`condense`.

        Args:
            n: Number of nodes, an integer from 1 to the size of this rule.

        Returns:
            The coarse rule, or this rule itself at its full size.
        """
        n = self._count(n)
        if n == self.nodes_nm.size:
            return self
        # Multiplication by wavelength, restricted to the polynomials of degree below
        # n, has the Gauss nodes as eigenvalues (Golub and Welsch 1969). The columns
        # are Chebyshev polynomials times the root of the weights.
        center, half = self.band.center_nm, self.band.width_nm / 2
        scaled = (self.nodes_nm - center) / half
        root = np.sqrt(self.weights_nm)
        columns = [root, scaled * root]
        for _ in range(2, n):
            columns.append(2 * scaled * columns[-1] - columns[-2])
        basis, _ = np.linalg.qr(np.stack(columns[:n], axis=1))
        nodes, vectors = np.linalg.eigh(basis.T @ (scaled[:, None] * basis))
        # Column i is the root of the weights times the polynomial that is zero at every
        # coarse node but the i-th, up to a factor, which its own sum removes.
        columns = basis @ vectors
        sums = root @ columns
        shares = (root[:, None] * columns / sums).T
        nodes = center + half * nodes
        return BandRule(nodes, sums**2, self.band, shares=self._chain(shares))

    def subset(self, n: int) -> "BandRule":
        """Return a rule with ``n`` of this rule's own nodes.

        The nodes are split into ``n`` runs of nearly equal length. Each run gives
        its whole weight to its node nearest to its weighted mean. The sum of the
        weights is kept, and no higher moment is exact.

        It is for an optic that has maps only at the nodes of this rule. Any other
        optic is better served by :meth:`coarse`. Like that one, it is meant for a
        preconditioner and never for a number that is reported.

        Args:
            n: Number of nodes, an integer from 1 to the size of this rule.

        Returns:
            The coarse rule. Its nodes equal nodes of this rule bit for bit.
        """
        n = self._count(n)
        if n == self.nodes_nm.size:
            return self
        nodes, weights = np.empty(n), np.empty(n)
        shares = np.zeros((n, self.nodes_nm.size))
        for i, run in enumerate(np.array_split(np.arange(self.nodes_nm.size), n)):
            here, weight = self.nodes_nm[run], self.weights_nm[run]
            weights[i] = weight.sum()
            share = weight / (weights[i] or 1.0)
            nodes[i] = here[np.argmin(np.abs(here - share @ here))]
            shares[i, run] = share
        return BandRule(nodes, weights, self.band, shares=self._chain(shares))

    def condense(self, values: ArrayLike, axis: int = 0) -> Array:
        """Bring values from the nodes of the full rule to the nodes of this one.

        A preconditioner needs dear factors, the optics, on a few nodes, and can have
        cheap ones, the sky, on all of them. For any values ``f`` on the full rule and
        a polynomial ``p`` in wavelength::

            sum(w_coarse * condense(f) * p(x_coarse)) == sum(w * f * p(x))

        ``f`` need not be smooth: a stellar line keeps its light. It holds for ``p`` up
        to degree ``n - 1`` after :meth:`coarse`, and only for a constant ``p`` after
        :meth:`subset`, where each node takes the weighted mean of its run. A constant
        ``f`` stays that constant. After :meth:`coarse` a condensed value can be
        negative where ``f`` is rough, so this is a sum and not a spectrum.

        A coarse rule of a coarse rule condenses from the full rule at the start. A
        full rule returns the values as they are.

        Args:
            values: Values at the nodes of the full rule, with Q entries along ``axis``.
            axis: The axis of the nodes.

        Returns:
            The values with n entries along ``axis``.
        """
        values = _as_float64(values)
        count = self.nodes_nm.size if self.shares is None else self.shares.shape[1]
        if values.shape[axis] != count:
            raise ValueError(
                f"{values.shape[axis]} values along axis {axis} for {count} nodes of "
                "the full rule"
            )
        if self.shares is None:
            return values
        return jnp.moveaxis(jnp.tensordot(self.shares, values, (1, axis)), 0, axis)

    def _chain(self, shares) -> np.ndarray:
        """Return shares of the full rule for shares of this one."""
        return shares if self.shares is None else shares @ self.shares

    def _count(self, n) -> int:
        """Return a number of nodes, refusing one that this rule cannot give."""
        n, size = index(n), self.nodes_nm.size
        if not 1 <= n <= size:
            raise ValueError(f"n must be from 1 to {size}, got {n}")
        return n


class Wavefront(eqx.Module):
    """What a mirror or a drift adds to an optic's own wavefront during one exposure.

    An optic adds each coefficient to its own one of the same name, and a mode without
    a name here stays where it is.

    The coefficients are ``mean_nm + spread_nm @ z``, where the entries of ``z`` are
    independent standard normals. An image is the average over them. Light is quadratic
    in the field, so another law with the same covariance gives another image as soon
    as the spread is not small against a wave, or where a mask leaves a deep null.
    Without a spread it is the wavefront of one instant.

    Attributes:
        names: Names of the modes.
        mean_nm: Mean coefficient of each mode in nm, shape (M,).
        spread_nm: Root of the covariance of a normal law about the mean in nm, shape
            (M, R), or None.
    """

    names: tuple[str, ...] = eqx.field(static=True, converter=tuple)
    mean_nm: Array = eqx.field(converter=_as_float64)
    spread_nm: Array | None = eqx.field(
        default=None, converter=lambda x: None if x is None else _as_float64(x)
    )

    def __check_init__(self):
        """Refuse repeated names and coefficients that do not match the names."""
        count = len(self.names)
        if len(set(self.names)) != count:
            raise ValueError(f"the mode names {self.names} repeat")
        if self.mean_nm.shape != (count,):
            raise ValueError(f"mean_nm must have shape ({count},)")
        if self.spread_nm is not None and (
            self.spread_nm.ndim != 2 or self.spread_nm.shape[0] != count
        ):
            raise ValueError(f"spread_nm must have shape ({count}, R)")

    def match(self, names: Iterable[str]) -> "Wavefront":
        """Put the modes in the order of an optic's own, to be added to them.

        Args:
            names: The names of the optic's modes, in its order.

        Returns:
            The same wavefront with one coefficient per name, zero for a mode that this
            wavefront does not name.

        Raises:
            ValueError: If the optic lacks one of these modes.
        """
        names = tuple(names)
        places = {name: i for i, name in enumerate(names)}
        unknown = [name for name in self.names if name not in places]
        if unknown:
            raise ValueError(
                f"the wavefront has the modes {unknown}, and the optic has {names}"
            )
        rows = np.array([places[name] for name in self.names], dtype=np.int32)

        def fill(values):
            return jnp.zeros((len(names), *values.shape[1:])).at[rows].set(values)

        spread = None if self.spread_nm is None else fill(self.spread_nm)
        return Wavefront(names, fill(self.mean_nm), spread)

    def __add__(self, other: "Wavefront") -> "Wavefront":
        """Add a wavefront that varies independently, such as a command to a drift.

        Args:
            other: A wavefront, which may name other modes.

        Returns:
            The sum, with the modes of both.
        """
        if not isinstance(other, Wavefront):
            return NotImplemented
        names = tuple(dict.fromkeys(self.names + other.names))
        one, two = self.match(names), other.match(names)
        spreads = [x.spread_nm for x in (one, two) if x.spread_nm is not None]
        spread = jnp.concatenate(spreads, axis=1) if spreads else None
        return Wavefront(names, one.mean_nm + two.mean_nm, spread)


class Pose(eqx.Module):
    """Where the detector sits behind the optics.

    Attributes:
        shift_arcsec: Displacement (x, y) of the image along the detector's own
            axes, in arcsec, shape (2,). Light at ``p`` on the grid without a
            pose falls at ``p + shift_arcsec``. The source keeps its place on
            the focal-plane mask, so this is not a change of pointing.
    """

    shift_arcsec: Array = eqx.field(converter=_as_float64)

    def __check_init__(self):
        """Refuse anything but one (x, y) pair."""
        if self.shift_arcsec.shape != (2,):
            raise ValueError("shift_arcsec must have shape (2,): (x, y)")
