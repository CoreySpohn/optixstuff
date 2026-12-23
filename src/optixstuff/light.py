"""Sampled light: images that say what is unknown, and what an optic is told.

``Image`` holds values on a pixel grid together with a status word per value.
``BandRule`` is the wavelength rule of one band, ``Wavefront`` what an exposure adds
to the wavefront of an optic, and ``Pose`` where the detector sits. ``Lattice`` reads
values between the points on which they are known, and puts light onto those points.

The bits of a status word are those of ``hwoutils.status``, which also says which of
them stop a read. A value that is not finite always carries ``NONFINITE``, which does.
"""

import math
from collections.abc import Iterable
from dataclasses import replace
from operator import index
from typing import Literal, Self

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.kernels import kaiser_sinc
from hwoutils.leaves import (
    HostGrid,
    HostTable,
    as_float_leaf,
    holds_tracer,
    optional,
)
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
from optixstuff.spectral import (
    Band,
    Quadrature,
    SpectralBreaks,
    gauss_legendre_cells,
)

__all__ = [
    "AXES",
    "LEFT_OUT_BITS",
    "PIXEL_UNKNOWN",
    "SOURCE_LEFT_OUT",
    "SOURCE_UNKNOWN",
    "BandRule",
    "Image",
    "Lattice",
    "Pose",
    "Wavefront",
    "is_left_out",
    "is_unknown",
]

AXES = ("component", "source", "node", "exposure", "mode")
"""The names an axis of an image can have."""

_REGISTERED = 1e-9  # tol: algorithm, a step of a lattice
_RIDGE = 1e-11  # tol: algorithm, keeps the solve for the weights of a lattice bounded
_RING_ERROR = 0.035  # tol: physical, error of a ring that a rule still holds
_NODES = 4
"""Nodes per piece of a rule whose caller did not say, before any that are added."""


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


def _ending_in(shape, name, values) -> Array:
    """Refuse other last axes: a sum would take one of length 1 for all entries."""
    values = jnp.asarray(values)
    if values.shape[-len(shape) :] != shape:
        raise ValueError(f"{name} of shape {values.shape} must end in {shape}")
    return values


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


def _cycles_held(n: int) -> float:
    """Return the periods of a cosine across a piece that ``n`` Gauss nodes hold.

    The error of the rule on ``cos(a x)`` over (-1, 1), over the length of the
    interval, is ``a**(2n) 4**n n!**4 / ((2n + 1) (2n)!**3)``, and ``a`` is pi times
    the number of periods.
    """
    log = math.log(_RING_ERROR * (2 * n + 1))
    log += 3 * math.lgamma(2 * n + 1) - 4 * math.lgamma(n + 1)
    return math.exp(log / (2 * n)) / (2 * math.pi)


class BandRule(eqx.Module):
    """Wavelength nodes and weights that integrate over one band.

    The weights carry the width of the band and nothing else. Throughput and
    detector response are factors of the integrand, evaluated at the nodes.

    The rule holds fixed numbers and no traced ones. They are known inside a compiled
    function, and another rule compiles another program.

    Away from the source an image moves with the wavelength: a ring at a separation
    of ``s`` lambda/D slides by ``s`` times the relative width of a piece. Where that
    is too much for the nodes of the piece, the sum is wrong.
    :meth:`held_lod` says how far a rule holds.

    Attributes:
        band: The band.
        pieces: ``(low_nm, high_nm, order)`` of each Gauss-Legendre piece, in
            order, or None for a rule built from bare nodes and for a coarse one.
        open: Whether nobody said how many nodes to take, so that whoever knows how
            far from the source the rule is read may add some, with :meth:`reaching`.
    """

    band: Band = eqx.field(static=True)
    pieces: tuple[tuple[float, float, int], ...] | None = eqx.field(static=True)
    _nodes: HostGrid = eqx.field(static=True)
    _weights: HostGrid = eqx.field(static=True)
    _shares: HostTable | None = eqx.field(static=True)
    open: bool = eqx.field(static=True)

    def __init__(
        self,
        nodes_nm: ArrayLike,
        weights_nm: ArrayLike,
        band: Band,
        pieces: tuple[tuple[float, float, int], ...] | None = None,
        shares: ArrayLike | None = None,
        open: bool = False,
    ):
        """Store the numbers of a rule, which cannot be traced.

        Args:
            nodes_nm: Increasing wavelength nodes in nm, shape (Q,).
            weights_nm: Integration weights in nm, shape (Q,). They sum to the width
                of the band.
            band: The band.
            pieces: Layout of the Gauss-Legendre pieces, or None.
            shares: For a coarse rule, its :attr:`shares`.
            open: Whether :meth:`reaching` may add nodes.
        """
        require_float64("a band rule")
        if np.ndim(nodes_nm) != 1 or np.shape(nodes_nm) != np.shape(weights_nm):
            raise ValueError("nodes_nm and weights_nm must both have shape (Q,)")
        self.band, self.pieces, self.open = band, pieces, open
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
        order: int | None = None,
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
            order: Nodes per piece, before those that ``field_lod`` adds. None takes
                4 and, where no ``field_lod`` is given either, leaves the rule open:
                an observatory then adds the nodes that its pixels need.
            breaks_nm: More break wavelengths in nm.
            field_lod: Largest separation read, in lambda/D at the band center.
                It adds nodes that follow the diffraction rings.

        Returns:
            The rule of the band.
        """
        rule = Quadrature.build(
            (band,),
            *models,
            order=_NODES if order is None else order,
            breaks_nm=breaks_nm,
            field_lod=field_lod,
        )
        unsaid = order is None and field_lod == 0
        return cls(
            rule.nodes_nm[0],
            rule.weights_nm[0],
            band,
            rule.pieces[0],
            open=unsaid,
        )

    def held_lod(self) -> float:
        """Return the largest separation that the nodes hold, in lambda/D.

        Lambda/D is that at the center of the band. A piece with ``n`` nodes holds a
        ring that slides by a number ``c`` of its periods, for which the error of
        Gauss quadrature on ``cos(2 pi c x)`` stays at or below 3.5 percent: ``c`` is
        0.6 for two nodes, 1.5 for four and 4.4 for ten. The error grows steeply
        beyond.
        """
        low, high = self.band.low_nm, self.band.high_nm
        pieces = self.pieces or ((low, high, self.nodes_nm.size),)
        return min(
            _cycles_held(n) / (self.band.center_nm * (1 / a - 1 / b))
            for a, b, n in pieces
        )

    def reaching(self, separation_lod: float) -> "BandRule":
        """Return a rule that holds to a separation, or this one if it is not open.

        Each piece of an open rule gets the fewest nodes that hold, and no fewer
        than it has. The rule that comes back is not open: the number is chosen.

        Args:
            separation_lod: Largest distance from a source at which the image is
                read, in lambda/D at the center of the band.
        """
        if not self.open:
            return self
        pieces, parts = [], []
        for a, b, n in self.pieces:
            cycles = separation_lod * self.band.center_nm * (1 / a - 1 / b)
            while _cycles_held(n) < cycles:
                n += 1
            pieces.append((a, b, n))
            parts.append(gauss_legendre_cells((a, b), n))
        nodes, weights = (np.concatenate(x) for x in zip(*parts, strict=True))
        return BandRule(nodes, weights, self.band, tuple(pieces))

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


class Lattice(eqx.Module):
    """Regularly spaced points, and how to read values at any place between them.

    Behind a pupil of width D nothing varies faster than one cycle per lambda/D:
    neither an image, nor the share of the light from each place of the sky that
    reaches one point of an image. A field varies half as fast. So points closer than
    half of the shortest wave hold everything, and a value between them is a weighted
    sum of the points around it::

        grid = PixelGrid.regular((93, 93), 0.375 * lod, "arcsec")
        lattice = Lattice(grid, cutoff=1 / lod)
        there, words = lattice.read(values, places)  # (..., y, x) to (..., S)
        onto, words = lattice.deposit(light, places)  # (..., S) to (..., y, x)

    :meth:`deposit` is the exact transpose of :meth:`read`. So an optic that gets the
    light on the points gives the image of the light at its places, and the sum of the
    light stays the same.

    **Two ways to weigh the points:**

    - From ``half`` points on each side of a place, by a sinc under a Kaiser window. The
      error is about ``exp(-pi * half * (1 - 2 * cutoff * step))``, everywhere alike.
      Around the places the lattice needs ``half - 1`` more points on each side. This is
      for light from all over the sky.
    - From all points, with ``half=None``. The weights are those with the least mean
      error over all waves up to the cutoff, and no point beyond the places is needed.
      The error is largest at the rim and falls steeply inward. This is for a small
      patch, where the points around it would outnumber those in it.

    The field anywhere in a patch of 2.5 lambda/D around a planet, with the points that
    :meth:`around` lays or, for a sinc, those of them that a read uses. Errors are
    shares of the amplitude:

    ======== ============== ======== ========= =======
    ``half`` Step, lambda/D Rms      Largest   Points
    ======== ============== ======== ========= =======
    None     0.5            2e-4     3e-3      121
    None     0.45           8e-6     3e-4      169
    4        0.45           6e-4     2e-3      337
    5        0.6            5e-4     2e-3      312
    6        0.45           2e-5     7e-5      505
    ======== ============== ======== ========= =======

    A smaller patch needs a smaller step for ``half=None``: a quarter of a lambda/D for
    a radius of 0.7, which takes 49 points for a largest error of 1e-4.

    Solved weights near the rim are large and of both signs, so whatever in the values
    is no wave grows there, such as rounding in 32 bits: about 20 times at the rim of
    this patch for a step of 0.5 and 40 times for 0.45, 4 times in most of it, and more
    in the corners beyond it. For a sinc it is 2 to 5 times everywhere.

    **A place outside the room** is marked, as an optic marks a source that it cannot
    place: its word is ``SOURCE_LEFT_OUT | SOURCE_UNKNOWN``, which stops a read. It is
    not an error, because one planet beyond the points must not stop a map over planets.
    The number beside such a word is zero and says nothing. Its derivative is finite.

    The lattice holds fixed numbers. Values, light and places may be traced, and every
    result can be differentiated in the places.

    Attributes:
        grid: The points, in arcsec on the axes of the image and from the optical axis.
            They may be turned.
        cutoff: Highest frequency of the values in any direction, in cycles per arcsec.
            Beyond it a read fails fast. With 16 points on each side, 0.375 of the
            shortest wave apart, a wave at the cutoff is right to 2e-6 along each axis,
            one at 1.05 times the cutoff to 7e-4 and one at 1.13 times to 2 percent.
        half: Points on each side of a place along each axis, or None for all points.
        values_error: Largest error that the values on the points have by themselves, in
            the unit of :attr:`error`. An optic that blends a table states it, and an
            exact one leaves it at zero.
    """

    grid: PixelGrid = eqx.field(static=True)
    cutoff: float = eqx.field(static=True, converter=float)
    half: int | None = eqx.field(static=True, default=16, converter=optional(index))
    values_error: float = eqx.field(static=True, default=0.0, converter=float)

    def __check_init__(self):
        """Refuse points that cannot hold the values, or that leave no room."""
        if self.grid.unit != "arcsec" or holds_tracer(self.grid.basis):
            raise ValueError("a lattice needs a fixed grid in arcsec")
        if not 0 < self.cutoff < math.inf:
            raise ValueError("cutoff must be positive and finite")
        if self.half is not None and self.half < 1:
            raise ValueError("half must be at least 1, or None")
        cycles = max(self._cycles(axis) for axis in (0, 1))
        if cycles >= 0.5:
            raise ValueError(
                f"the points are {cycles:.3g} of the shortest wave apart, and waves of "
                f"up to {self.cutoff:.6g} cycles per arcsec need less than 0.5"
            )
        if min(self.grid.shape) <= 2 * self._margin:
            raise ValueError(
                f"{self.grid.shape} points leave no room for a place with "
                f"{self.half} on each side: lay more, or use half=None"
            )

    @classmethod
    def around(
        cls,
        places_arcsec: ArrayLike,
        cutoff: float,
        step_arcsec: float,
        half: int | None = None,
        clock_rad: float = 0.0,
    ) -> Self:
        """Lay the fewest points that hold some places in their room.

        Args:
            places_arcsec: Places (x, y), fixed numbers of shape (S, 2).
            cutoff: Highest frequency of the values, in cycles per arcsec.
            step_arcsec: Distance between the points. For a field and ``half=None`` a
                quarter of the shortest wave is a good choice, half a lambda/D.
            half: Points on each side of a place, or None for no margin.
            clock_rad: Turn of the points from x toward y, such as that of the pupil.

        Returns:
            The lattice. Its ``grid`` says where the points are.
        """
        c, s = math.cos(clock_rad), math.sin(clock_rad)
        # In steps along the axes of the points.
        places = np.asarray(places_arcsec, np.float64) / step_arcsec
        places = places @ np.array([[c, -s], [s, c]])
        low, high = places.min(axis=0), places.max(axis=0)
        margin = 0 if half is None else half - 1
        nx, ny = np.ceil(high - low - _REGISTERED).astype(int) + 1 + 2 * margin
        x, y = (low + high) / 2
        c, s = c * step_arcsec, s * step_arcsec
        grid = PixelGrid(
            (int(ny), int(nx)),
            float((nx - 1) / 2 - x),
            float((ny - 1) / 2 - y),
            ((c, -s), (s, c)),
            "arcsec",
        )
        return cls(grid, cutoff, half)

    @property
    def error(self) -> float:
        """Largest error of a read, as a share of what a clear pupil gives at most.

        It is that of the worst wave in the worst place, and ``values_error`` on top. No
        optic that only takes light away has a larger one. It is worked out from the
        weights, and nobody has to state it.
        """
        kept = 1.0
        for axis, count in enumerate(self.grid.shape[::-1]):
            # With a margin every step is like the next. Without one the rim is worst.
            steps = 1 if self.half else max(count - 1, 1)
            at = self._margin + (np.arange(32 * steps) + 0.5) / 32
            at = np.minimum(at, count - 1 - self._margin)
            turn = 2j * np.pi * np.linspace(0, self._cycles(axis), 65)[:, None]
            read = np.exp(turn * np.arange(count)) @ self._along(at, axis, np).T
            kept *= 1 + np.abs(read - np.exp(turn * at)).max()
        return self.values_error + float(kept - 1)

    @property
    def room_arcsec(self) -> float:
        """Half the width of the square in which places may lie.

        It is about the middle of the points and along their axes. Light that spreads
        over more of the sky needs more points.
        """
        steps = np.hypot(*np.asarray(self.grid.basis))
        counts = np.array(self.grid.shape[::-1])
        return float(np.min(steps * (counts - 1 - 2 * self._margin)) / 2)

    def weights(self, at_arcsec: ArrayLike) -> tuple[Array, Array]:
        """Return the weight of every point in the read of every place.

        The other methods use the same weights one axis at a time, which costs less.

        Args:
            at_arcsec: Places (x, y), shape (S, 2).

        Returns:
            A real matrix of shape (S, J) and a status word per place. The J points run
            along x first, as in ``values.reshape(..., J)``. The weights of a place add
            to 1, so an even value is read as itself.
        """
        along_y, along_x, words = self._place(at_arcsec)
        weights = along_y[:, :, None] * along_x[:, None, :]
        return weights.reshape(len(words), -1), words

    def read(self, values: ArrayLike, at_arcsec: ArrayLike) -> tuple[Array, Array]:
        """Read values between the points.

        Args:
            values: Real or complex values on the points, shape (..., y, x).
            at_arcsec: Places (x, y), shape (S, 2).

        Returns:
            Values at the places, shape (..., S), and a status word per place.
        """
        along_y, along_x, words = self._place(at_arcsec)
        values = _ending_in(self.grid.shape, "values", values)
        rows = jnp.einsum("...yx,sx->...ys", values, along_x)
        return jnp.einsum("...ys,sy->...s", rows, along_y), words

    def deposit(self, light: ArrayLike, at_arcsec: ArrayLike) -> tuple[Array, Array]:
        """Put light at some places onto the points: the transpose of :meth:`read`.

        The light on a point can be negative.

        Args:
            light: Real or complex light at each place, shape (..., S).
            at_arcsec: Places (x, y), shape (S, 2).

        Returns:
            Light on the points, shape (..., y, x), and a status word per place. Light
            of a place outside the room is not in it.
        """
        along_y, along_x, words = self._place(at_arcsec)
        light = _ending_in(words.shape, "light", light)
        rows = jnp.einsum("...s,sy->...ys", light, along_y)
        return jnp.einsum("...ys,sx->...yx", rows, along_x), words

    def deposit_cells(self, light: ArrayLike, cells: PixelGrid) -> Array:
        """Put the light of cells onto the points, as :meth:`deposit` does.

        Each cell counts as a point in its middle. Along each axis one small matrix does
        it, and these are made once, on the host.

        Args:
            light: Real or complex light of each cell, shape (..., *cells.shape).
            cells: Cells in arcsec, on the axes of the points and with the same origin,
                all of them in the room. Their size is free.

        Returns:
            Light on the points, shape (..., y, x).
        """
        turned = np.linalg.solve(self.grid.basis, np.asarray(cells.basis))
        steps = np.diag(turned)
        if cells.unit != "arcsec" or np.any(
            np.abs(turned - np.diag(steps)) > _REGISTERED * np.abs(steps).max()
        ):
            raise ValueError("cells must be in arcsec and on the axes of the points")
        x, y = cells.centered_axes()
        columns = self.grid.center_x + steps[0] * x
        rows = self.grid.center_y + steps[1] * y
        if not (np.all(self._holds(columns, 0)) and np.all(self._holds(rows, 1))):
            raise ValueError(
                f"the middles of some cells are beyond the room of {self.room_arcsec} "
                "arcsec: lay more points, or leave these cells out"
            )
        light = _ending_in(cells.shape, "light", light)
        along_x, along_y = self._along(columns, 0, np), self._along(rows, 1, np)
        rows = jnp.einsum("...ba,by->...ya", light, along_y)
        return jnp.einsum("...ya,ax->...yx", rows, along_x)

    @property
    def _margin(self) -> int:
        """Points on each side that only serve the reads of places further in."""
        return 0 if self.half is None else self.half - 1

    def _cycles(self, axis) -> float:
        """Return the step along x (0) or y (1) in shortest waves."""
        return self.cutoff * math.hypot(*(row[axis] for row in self.grid.basis))

    def _holds(self, at, axis) -> Array:
        """Return whether the room holds places along one axis, in points."""
        last = self.grid.shape[1 - axis] - 1 - self._margin
        return (at >= self._margin - _REGISTERED) & (at <= last + _REGISTERED)

    def _place(self, at_arcsec) -> tuple[Array, Array, Array]:
        """Return the weights along y and along x and the status word of each place."""
        at = _as_float64(at_arcsec)
        if at.ndim != 2 or at.shape[1] != 2:
            raise ValueError("at_arcsec must have shape (S, 2): one (x, y) per place")
        columns, rows = self.grid.unit_to_pixel(at[:, 0], at[:, 1])
        held = self._holds(columns, 0) & self._holds(rows, 1)
        # A place that cannot be read must not reach the weights: it may be infinite.
        along_x, along_y = (
            jnp.where(held[:, None], self._along(jnp.where(held, x, 0.0), axis), 0.0)
            for axis, x in enumerate((columns, rows))
        )
        words = jnp.where(held, 0, SOURCE_LEFT_OUT | SOURCE_UNKNOWN)
        return along_y, along_x, words.astype(jnp.int32)

    def _along(self, at, axis, xp=jnp) -> Array:
        """Return the weights of the points of one axis for places in points."""
        points = np.arange(self.grid.shape[1 - axis])
        cycles, away = self._cycles(axis), at[:, None] - points
        if self.half is None:
            # The least mean error over all waves up to the cutoff, equally likely.
            # Eigenvectors, as an inverse would lose the digits that matter.
            alike = np.sinc(2 * cycles * (points[:, None] - points))
            sizes, shapes = np.linalg.eigh(alike)
            parts = xp.sinc(2 * cycles * away) @ (shapes / (sizes + _RIDGE))
            weights = parts @ shapes.T
        else:
            beta = np.pi * self.half * (1 - 2 * cycles)
            weights = kaiser_sinc(away, self.half, beta, xp=xp)
        return weights / weights.sum(axis=1, keepdims=True)
