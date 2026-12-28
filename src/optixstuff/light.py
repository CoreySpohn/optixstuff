"""Sampled light: images that say what is unknown, and what an optic is told.

``Image`` holds values on a pixel grid together with a status word per value.
``BandRule`` is the wavelength rule of one band, and ``Passband`` that rule with what an
instrument makes of light at every wavelength. ``Wavefront`` is what an exposure adds
to the wavefront of an optic, and ``Pose`` where the detector sits. ``Lattice`` reads
values between the points on which they are known, and puts light onto those points.

The bits of a status word are those of ``hwoutils.status``, which also says which of
them stop a read. A value that is not finite always carries ``NONFINITE``, which does.
"""

import math
from collections.abc import Callable, Iterable
from dataclasses import replace
from operator import index
from typing import Literal, Self

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import (
    HostGrid,
    HostTable,
    as_float64,
    holds_tracer,
    optional,
    require_range,
)
from hwoutils.numerics import same
from hwoutils.precision import complex_of, require_float64
from hwoutils.short_read import ShortRead
from hwoutils.status import (
    LEFT_OUT_BITS,
    PIXEL_UNKNOWN,
    SOURCE_LEFT_OUT,
    SOURCE_UNKNOWN,
    as_status,
    is_left_out,
    is_unknown,
    nonfinite_status,
)
from jaxtyping import Array, ArrayLike

from optixstuff.grids import PixelGrid
from optixstuff.spectral import (
    Band,
    Knots,
    ProductEdges,
    Quadrature,
    Reduction,
    SpectralBreaks,
    _merge_breaks,
    gauss_legendre_cells,
)

__all__ = [
    "LEFT_OUT_BITS",
    "PIXEL_UNKNOWN",
    "SOURCE_LEFT_OUT",
    "SOURCE_UNKNOWN",
    "BandRule",
    "FocalField",
    "Image",
    "Lattice",
    "Passband",
    "Pose",
    "Wavefront",
    "as_passband",
    "is_left_out",
    "is_unknown",
]

_AXES = ("component", "source", "node", "exposure", "mode")
"""The names an axis of an image can have."""

_REGISTERED = 1e-9  # tol: algorithm, a step of a lattice
_RIDGE = 1e-11  # tol: algorithm, keeps the solve for the weights of a lattice bounded
_RING_ERROR = 0.035  # tol: physical, error of a ring that a rule still holds
_WINGS_LOD = 8.0  # tol: physical, sky drawn point by point around an image, in lambda/D
_NODES = 4
"""Nodes per piece of a rule whose caller did not say, before any that are added."""
_SMOOTH = 4
_SMOOTH_CELLS = 16
"""A smooth function counts as a polynomial of that degree over a cell that is no wider
than this part of the band. Planck's law is then right to 1e-9 where it falls by a
factor of a thousand across the band."""
_FAINT = 1e-6  # tol: algorithm, share of its mean that a curve keeps where it is zero
_JUMP_NM = 1e-7  # tol: algorithm, over which a curve falls to zero beyond its table


def _check_axes(names) -> None:
    """Refuse a name that no axis has: a misspelled one would pass as an absent axis."""
    unlisted = [name for name in names if name not in _AXES]
    if unlisted:
        raise ValueError(f"{unlisted} are not names of axes; use one of {_AXES}")


def _ending_in(shape, name, values) -> Array:
    """Refuse other last axes: a sum would take one of length 1 for all entries."""
    values = jnp.asarray(values)
    if values.shape[-len(shape) :] != shape:
        raise ValueError(f"{name} of shape {values.shape} must end in {shape}")
    return values


class FocalField(eqx.Module):
    """Complex amplitudes at one wavelength just before a spectrograph.

    Each copy along the leading axis is one wave across the whole focal plane.
    Relay it through all illuminated apertures together. Different copies
    (points on a resolved star, polarizations or pointing draws) have no
    mutual phase. Add their powers with the signed quadrature weights.

    **Sign.** An optical path difference ``opd`` in nm in the pupil multiplies the
    wave there by ``exp(+2 pi i opd / nm)``. The field is the transform of the pupil
    with ``exp(-2 pi i u x)``, so ``exp(+2 pi i u x)`` leads back to the pupil.

    **A negative sum.** With signed weights the weighted sum of squares can be
    negative, and is then unknown: :meth:`intensity` marks such a sample with
    ``PIXEL_UNKNOWN``, and so does a camera behind which it happens.

    Attributes:
        data: Complex amplitudes of shape (copies, y, x), in inverse arcsec
            for unit light incident on the entrance pupil.
        weights: One real weight per copy. A flux multiplies these weights.
        status: Status words on (y, x), shared by the copies.
        grid: Samples in arcsec from the optical axis.
        cutoff: Upper frequency of the intensity in cycles per arcsec: the width
            of the pupil over the wavelength. The amplitudes reach half of it.
    """

    data: Array
    weights: Array
    status: Array
    grid: PixelGrid = eqx.field(static=True)
    cutoff: float = eqx.field(static=True)

    def __init__(self, data, weights, status, grid, cutoff):
        """Check the sampling and replace nonfinite amplitudes by marked zeros."""
        data = jnp.asarray(data)
        weights = as_float64(weights)
        if not jnp.iscomplexobj(data):
            raise TypeError("a focal field needs complex amplitudes")
        if grid.unit != "arcsec" or not 0 < cutoff < math.inf:
            raise ValueError(
                "a focal field needs an arcsec grid and a finite positive cutoff"
            )
        if (
            weights.ndim != 1
            or not weights.size
            or data.shape != (weights.size, *grid.shape)
        ):
            raise ValueError(
                "expected (copies, y, x) on the grid and one weight per copy"
            )
        words = jnp.bitwise_or.reduce(nonfinite_status(data), axis=0)
        self.status = jnp.broadcast_to(as_status(status), grid.shape) | words
        self.data = jnp.where(jnp.isfinite(data), data, 0).astype(
            complex_of(weights.dtype)
        )
        self.weights = weights
        self.grid = grid
        self.cutoff = float(cutoff)

    def intensity(self) -> "Image":
        """Return the weighted sum of the squares of the copies, per square arcsec."""
        power = self.data.real**2 + self.data.imag**2
        density = jnp.einsum("c,cyx->yx", self.weights, power)
        words = self.status | jnp.where(density < 0, PIXEL_UNKNOWN, 0)
        return Image(density, words, self.grid, (), "density", self.cutoff)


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
        axes: Names of the axes just left of (y, x), each ``"component"``,
            ``"source"``, ``"node"``, ``"exposure"`` or ``"mode"``.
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
        self.data = as_float64(data)
        words = jnp.broadcast_to(as_status(status), self.data.shape)
        self.status = words | nonfinite_status(self.data)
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
            axis: Name of the axis to sum over: ``"component"``, ``"source"``,
                ``"node"``, ``"exposure"`` or ``"mode"``.
            weights: One real weight per entry of the axis.

        Returns:
            The image without that axis, with the same measure and cutoff.
        """
        _check_axes((axis,))
        weights = as_float64(weights)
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
            (data, status | nonfinite_status(data)),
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


def _gauss(points, weights, n, center, half):
    """Return the Gauss nodes and weights of a sum, and the shares of its terms."""
    # Multiplication by wavelength, restricted to the polynomials of degree below n, has
    # the Gauss nodes as eigenvalues (Golub and Welsch 1969). The columns are Chebyshev
    # polynomials times the root of the weights.
    scaled, root = (points - center) / half, np.sqrt(weights)
    columns = [root, scaled * root]
    for _ in range(2, n):
        columns.append(2 * scaled * columns[-1] - columns[-2])
    basis, _ = np.linalg.qr(np.stack(columns[:n], axis=1))
    nodes, vectors = np.linalg.eigh(basis.T @ (scaled[:, None] * basis))
    # Column i is the root of the weights times the polynomial that is zero at every
    # node but the i-th, up to a factor, which its own sum removes.
    columns = basis @ vectors
    sums = root @ columns
    return center + half * nodes, sums**2, (root[:, None] * columns / sums).T


class BandRule(eqx.Module):
    """The wavelengths at which images of one band are drawn, and their weights.

    By itself it is the rule of an ideal filter: the weights carry the width of the band
    and nothing else. What a real filter and a detector pass is on the
    :class:`Passband`, which an instrument makes from its rule.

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
        of_instrument: Whether this is the rule of an instrument. It then says where
            that instrument draws its images, and not how much light it passes. A sky
            is read with the instrument's passband, and refuses this rule.
    """

    band: Band = eqx.field(static=True)
    pieces: tuple[tuple[float, float, int], ...] | None = eqx.field(static=True)
    _nodes: HostGrid = eqx.field(static=True)
    _weights: HostGrid = eqx.field(static=True)
    _shares: HostTable | None = eqx.field(static=True)
    open: bool = eqx.field(static=True)
    of_instrument: bool = eqx.field(static=True)

    def __init__(
        self,
        nodes_nm: ArrayLike,
        weights_nm: ArrayLike,
        band: Band,
        pieces: tuple[tuple[float, float, int], ...] | None = None,
        shares: ArrayLike | None = None,
        open: bool = False,
        of_instrument: bool = False,
    ):
        """Store the numbers of a rule, which cannot be traced.

        Args:
            nodes_nm: Increasing wavelength nodes in nm, shape (Q,).
            weights_nm: Integration weights in nm, shape (Q,). They sum to the width
                of the band.
            band: The band.
            pieces: Layout of the Gauss-Legendre pieces, or None.
            shares: For a coarse rule, its :attr:`_held_shares`.
            open: Whether :meth:`reaching` may add nodes.
            of_instrument: Whether the rule is that of an instrument, which sets it.
        """
        require_float64("a band rule")
        if np.ndim(nodes_nm) != 1 or np.shape(nodes_nm) != np.shape(weights_nm):
            raise ValueError("nodes_nm and weights_nm must both have shape (Q,)")
        self.band, self.pieces, self.open = band, pieces, open
        self.of_instrument = of_instrument
        self._nodes, self._weights = HostGrid(nodes_nm), HostGrid(weights_nm)
        self._shares = None if shares is None else HostTable(shares, np.float64)

    def __check_init__(self):
        """Refuse a rule that does not integrate over its own band."""
        low, high, width = self.band.low_nm, self.band.high_nm, self.band.width_nm
        if width == 0:
            raise ValueError("a band rule needs a band of positive width")
        nodes, weights = self.nodes_nm, self.weights_nm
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
    def _held_shares(self) -> np.ndarray | None:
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
        field_lod: float = 0.0,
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

    def owned(self) -> "BandRule":
        """Return this rule as that of an instrument, whose constructor asks for it."""
        return self._changed(self.nodes_nm, self.weights_nm, of_instrument=True)

    def held_lod(self) -> float:
        """Return the largest separation that the nodes hold, in lambda/D.

        Lambda/D is that at the center of the band. A piece with ``n`` nodes holds a
        ring that slides by a number ``c`` of its periods, for which the error of
        Gauss quadrature on ``cos(2 pi c x)`` stays at or below 3.5 percent: ``c`` is
        0.6 for two nodes, 1.5 for four and 4.4 for ten. The error grows steeply
        beyond.

        Bare nodes hold as far as their own error on such rings allows, and no farther
        than as many nodes of Gauss.

        It is for light that is smooth, or has many lines. For a source with much of its
        light in one line see :meth:`Passband.held_lod`.
        """
        low, high = self.band.low_nm, self.band.high_nm
        pieces = self.pieces or ((low, high, self.nodes_nm.size),)
        reach = min(
            _cycles_held(n) / (self.band.center_nm * (1 / a - 1 / b))
            for a, b, n in pieces
        )
        if self.pieces is not None:
            return reach
        ring = 2j * np.pi * self.band.center_nm * np.linspace(0, reach, 65)[1:, None]
        x, w = gauss_legendre_cells((low, high), 4 * self.nodes_nm.size + 32)
        missed = np.exp(ring / self.nodes_nm) @ self.weights_nm - np.exp(ring / x) @ w
        beyond = np.flatnonzero(np.abs(missed) > _RING_ERROR * self.band.width_nm)
        return reach if not beyond.size else float(reach * beyond[0] / 64)

    def reaching(self, separation_lod: float) -> "BandRule":
        """Return a rule that holds to a separation, or this one if it is not open.

        Each piece of an open rule gets the fewest nodes that hold, and no fewer
        than it has. The rule that comes back is not open: the number is chosen.

        Args:
            separation_lod: Largest distance from a source at which the image is
                read, in lambda/D at the center of the band.
        """
        require_range("separation_lod", separation_lod, 0.0)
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
        return self._changed(nodes, weights, pieces=tuple(pieces), open=False)

    def following(self, wavelength_nm: ArrayLike, passed: ArrayLike) -> "BandRule":
        """Return the rule with its nodes placed for light that a curve lets pass.

        Each piece keeps its number of nodes. They are those of Gauss for the curve as
        the weight, so none is spent where hardly any light passes, and the image of a
        star with a smooth spectrum is right with the fewest images. The weights hold
        the shape of the curve, scaled to the width of the band.

        The curve only decides where images are drawn. How much light there is comes
        from the live curve of a :class:`Passband`, so a curve that has moved since
        leaves the light right.

        Args:
            wavelength_nm: Increasing wavelengths of the curve in nm, fixed numbers.
            passed: Its values there, linear between them and zero beyond. Their scale
                does not matter.

        Returns:
            The rule, now that of an instrument, as its weights are not those of an
            ideal filter. A curve that is flat over the band, or passes nothing there,
            leaves it as it is.
        """
        if self.pieces is None:
            raise ValueError("a rule of bare nodes has no pieces to place nodes in")
        nm, passed = np.asarray(wavelength_nm, float), np.asarray(passed, float)
        nm = np.concatenate(([nm[0] - _JUMP_NM], nm, [nm[-1] + _JUMP_NM]))
        passed = np.concatenate(([0.0], passed, [0.0]))
        low, high = self.band.low_nm, self.band.high_nm
        knots = [edge for piece in self.pieces for edge in piece[:2]]
        knots = np.unique([*knots, *nm[(nm > low) & (nm < high)]])
        passed = np.interp(knots, nm, passed, left=0.0, right=0.0)
        mean = np.trapezoid(passed, knots) / self.band.width_nm
        if not mean > 0 or same(passed.min(), passed.max()):
            return self
        passed = (passed / mean + _FAINT) / (1 + _FAINT)
        parts = []
        for a, b, n in self.pieces:
            edges = knots[(knots >= a) & (knots <= b)]
            x, w = gauss_legendre_cells(edges, n + 1)
            w = w * np.interp(x, knots, passed)
            parts.append(_gauss(x, w, n, (a + b) / 2, (b - a) / 2)[:2])
        nodes, weights = (np.concatenate(x) for x in zip(*parts, strict=True))
        if np.all(same([nodes, weights], [self.nodes_nm, self.weights_nm])):
            return self  # another scale of the same curve, up to rounding
        return self._changed(nodes, weights, of_instrument=True)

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
        # The moment matrix has rank at most the number of active nodes.
        # Keep them all and fill any unused slots with zero-weight nodes.
        active = np.flatnonzero(self.weights_nm)
        if active.size <= n:
            empty = np.flatnonzero(self.weights_nm == 0)
            keep = np.sort(np.concatenate((active, empty[: n - active.size])))
            shares = np.zeros((n, self.nodes_nm.size))
            shares[np.arange(n), keep] = 1.0
            return self._fewer(self.nodes_nm[keep], self.weights_nm[keep], shares)
        center, half = self.band.center_nm, self.band.width_nm / 2
        nodes, weights, shares = _gauss(self.nodes_nm, self.weights_nm, n, center, half)
        return self._fewer(nodes, weights, shares)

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
            share = (
                weight / weights[i] if weights[i] else np.full(run.size, 1 / run.size)
            )
            nodes[i] = here[np.argmin(np.abs(here - share @ here))]
            shares[i, run] = share
        return self._fewer(nodes, weights, shares)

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
        values = as_float64(values)
        count = (
            self.nodes_nm.size
            if self._held_shares is None
            else self._held_shares.shape[1]
        )
        if values.shape[axis] != count:
            raise ValueError(
                f"{values.shape[axis]} values along axis {axis} for {count} nodes of "
                "the full rule"
            )
        if self._held_shares is None:
            return values
        return jnp.moveaxis(
            jnp.tensordot(self._held_shares, values, (1, axis)), 0, axis
        )

    def _fewer(self, nodes, weights, shares) -> "BandRule":
        """Return a coarse rule, with its shares of the full rule at the start."""
        if self._held_shares is not None:
            shares = shares @ self._held_shares
        return self._changed(nodes, weights, pieces=None, shares=shares, open=False)

    def _changed(self, nodes, weights, **changes) -> "BandRule":
        """Return a rule with other numbers, and what else changes with them."""
        rest = {
            "pieces": self.pieces,
            "shares": self._held_shares,
            "open": self.open,
            "of_instrument": self.of_instrument,
        }
        return BandRule(nodes, weights, self.band, **{**rest, **changes})

    def _count(self, n) -> int:
        """Return a number of nodes, refusing one that this rule cannot give."""
        n, size = index(n), self.nodes_nm.size
        if not 1 <= n <= size:
            raise ValueError(f"n must be from 1 to {size}, got {n}")
        return n


class Passband(eqx.Module):
    """What an instrument makes of light against wavelength, and where it draws images.

    An image changes slowly with wavelength, so a few nodes are enough for it. Spectra,
    filters and quantum efficiencies do not, and none of them is read at the nodes: a
    spectrum comes to the nodes multiplied by the whole curve, as moments that leave
    the light of the band exact, whatever the nodes are. With ``f`` the values of a
    spectrum at the nodes (:meth:`moments`) and any polynomial ``p`` of a degree below
    the number of nodes::

        sum(weights_nm * response * f * p(nodes_nm)) == integral(curve * spectrum * p)

    An instrument makes it from its filter and its detector, with their values as they
    are now, so nobody stores one. A fit may move those values: the nodes stay where
    they are, and the light of the band and its slopes stay exact. The slope of a pixel
    for one point of the curve is the image of a narrow slice of light: right near the
    source, and off far from it, as for a line (:meth:`held_lod`).

    Attributes:
        rule: Where images are drawn, fixed numbers.
        curve: Function of wavelength in nm that says how much a photon counts, in any
            unit. None counts every photon once, as an ideal filter does.
        breaks_nm: Wavelengths between which the curve is a polynomial.
        degree: Its degree there.
    """

    rule: BandRule
    curve: Callable[[Array], Array] | None = None
    breaks_nm: HostGrid = eqx.field(static=True, default=(), converter=HostGrid)
    degree: int = eqx.field(static=True, default=1)

    def __check_init__(self):
        """Refuse an instrument without its curve: it would pass for an ideal filter."""
        if self.curve is None and self.rule.of_instrument:
            raise ValueError("the rule of an instrument needs the curve that it passes")

    @property
    def nodes_nm(self) -> np.ndarray:
        """Wavelengths in nm at which images are drawn, shape (Q,)."""
        return self.rule.nodes_nm

    @property
    def weights_nm(self) -> np.ndarray:
        """Weights of the rule in nm, shape (Q,)."""
        return self.rule.weights_nm

    @property
    def response(self) -> Array:
        """The curve as light without color meets it at each node, shape (Q,).

        Times the weights it adds up to the integral of the curve over the band.
        """
        if self.curve is None:
            return jnp.ones(self.nodes_nm.shape)
        if self.rule.pieces is None:
            return self.curve(jnp.asarray(self.nodes_nm))
        with jax.ensure_compile_time_eval():
            operator = self._reduce((), 0)
        return operator.apply(self.curve(operator.fine_nm))[0]

    def quadrature(self) -> Quadrature:
        """Return the rule as tables are reduced on it, with room for the curve."""
        if self.rule.pieces is None:
            raise ValueError(
                "a spectrum needs a full rule with pieces, from BandRule.from_band. "
                "Read the light on the full rule, then use coarse = rule.coarse(n) and "
                "coarse.condense on the full values"
            )
        return Quadrature(
            (self.rule.band,),
            self.nodes_nm[None],
            self.weights_nm[None],
            (self.rule.pieces,),
            None if self.curve is None else self.breaks_nm,
            0 if self.curve is None else self.degree,
        )

    def moments(
        self,
        spectrum: Callable[[Array], Array],
        breaks_nm: ArrayLike = (),
        degree: int | None = None,
    ) -> Array:
        """Return the values at the nodes that stand for a whole spectrum.

        Each is a mean of the spectrum, weighed by the curve and by the polynomial that
        is one at its node and zero at the others. A flat spectrum gives itself. One
        line gives values of both signs, so they are no spectrum. A rule of bare nodes
        has no such polynomials: it reads a smooth spectrum at its nodes and refuses
        one with breaks.

        Args:
            spectrum: Function of wavelengths in nm of any shape. It returns that shape
                with any axes to the right, and may be traced.
            breaks_nm: Wavelengths between which it is smooth, or a polynomial. Give
                the ``Knots`` of a table that ends, and a band that leaves the table is
                refused.
            degree: Its degree there, or None for a smooth function.

        Returns:
            The values, shape (Q, ...).
        """
        if self.rule.pieces is None and not np.size(breaks_nm):
            return spectrum(jnp.asarray(self.nodes_nm))
        with jax.ensure_compile_time_eval():
            operator = self._reduce(breaks_nm, degree)
        nm = operator.fine_nm
        if nm is None:
            nm = jnp.asarray(self.nodes_nm)[None]
        if self.curve is not None:
            operator = operator.through(self.curve)
        return operator.apply(spectrum(nm))[0]

    def held_lod(
        self,
        spectrum: Callable[[Array], Array],
        breaks_nm: ArrayLike = (),
        degree: int | None = None,
    ) -> float:
        """Return how far from a source its image holds, in lambda/D.

        :meth:`BandRule.held_lod` says it for smooth light, by the error of a ring that
        slides with the wavelength. This does the same with the light of one source.
        Within the answer the image is right to about 2 percent of what is there. For a
        star with much of its light in one line that can be less than half as far as
        for the rule. Farther out the image of a line is wrong by as much as it is
        bright, and more nodes help.

        Args:
            spectrum: As for :meth:`moments`, with fixed numbers.
            breaks_nm: As for :meth:`moments`.
            degree: As for :meth:`moments`.

        Returns:
            The separation, at most that of the rule.
        """
        rule = self.rule
        # The ring must be sampled more finely than the rule it tests, even when
        # a piece integrates the spectrum exactly.
        orders = [n for *_, n in rule.pieces or ()]
        degree = max(_SMOOTH, degree or 0, max(orders, default=0) + 1)
        operator = self._reduce(self._in_cells(breaks_nm), degree)
        nm = operator.fine_nm
        light = np.asarray(spectrum(nm))
        if self.curve is not None:
            light = light * np.asarray(self.curve(nm))
        ends = np.cumsum(orders)[:-1]
        weights, nodes = np.split(self.weights_nm, ends), np.split(self.nodes_nm, ends)
        reach = rule.held_lod()
        ring = 2j * np.pi * rule.band.center_nm * np.linspace(0, reach, 65)[1:, None]
        missed, whole = 0.0, 0.0
        for block, x, y, w, at in zip(
            np.asarray(operator.blocks),
            np.asarray(nm),
            light,
            weights,
            nodes,
            strict=True,
        ):
            # Light of each point at each node. The nodes' polynomials add up to one.
            share = block[: w.size] * w[:, None] * y
            missed = missed + np.exp(ring / x) @ share.sum(axis=0)
            missed = missed - np.exp(ring / at) @ share.sum(axis=1)
            whole = whole + share.sum()
        # Light that is not a number holds nowhere.
        beyond = np.flatnonzero(~(np.abs(missed) <= _RING_ERROR * abs(whole)))
        return reach if not beyond.size else float(reach * beyond[0] / 64)

    def _in_cells(self, breaks_nm):
        """Return the breaks with those of cells that make smooth light simple."""
        band = self.rule.band
        cells = np.linspace(band.low_nm, band.high_nm, _SMOOTH_CELLS + 1)
        if not isinstance(breaks_nm, Knots):
            return np.append(np.ravel(breaks_nm), cells)
        # Still a table with ends, and a band beyond them is refused.
        nm = breaks_nm.nm
        cells = cells[(cells > nm[0]) & (cells < nm[-1])]
        return Knots(_merge_breaks(nm, cells))

    def _reduce(self, breaks_nm, degree) -> Reduction:
        """Return the operator of a spectrum, without breaks beyond the band."""
        quadrature, band = self.quadrature(), self.rule.band
        if degree is None:
            breaks_nm, degree = self._in_cells(breaks_nm), _SMOOTH
        if isinstance(breaks_nm, Knots):
            return Reduction.build(quadrature, breaks_nm, degree=degree)
        knots = np.unique([band.low_nm, band.high_nm, *np.ravel(breaks_nm)])
        knots = knots[(knots >= band.low_nm) & (knots <= band.high_nm)]
        return Reduction.build(quadrature, ProductEdges(knots), degree=degree)


def as_passband(passband: Passband | BandRule) -> Passband:
    """Return a passband, or that of an ideal filter for a rule that nobody owns.

    Args:
        passband: A passband, or a rule for a filter that passes all light of its band.

    Raises:
        ValueError: For the rule of an instrument, which says nothing about the light
            that its filter and its detector pass.
    """
    if isinstance(passband, Passband):
        return passband
    if not isinstance(passband, BandRule):
        raise TypeError(
            "expected a Passband, or a BandRule for an ideal filter, got "
            f"{type(passband).__name__}"
        )
    if passband.of_instrument:
        raise ValueError(
            "this is the rule of an instrument, which says where images are drawn and "
            "not what its filter passes: read the sky with the instrument's passband, "
            "which is ready.passband for a prepared exposure"
        )
    return Passband(passband)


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
    mean_nm: Array = eqx.field(converter=as_float64)
    spread_nm: Array | None = eqx.field(default=None, converter=optional(as_float64))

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

    shift_arcsec: Array = eqx.field(converter=as_float64)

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
    light stays the same, to :attr:`error`.

    A map that is read many times is filtered once::

        table = lattice.filtered(values)
        there, words = lattice.at(table, places)

    **Two ways to weigh the points:**

    - From 10 by 10 filtered points around a place (:class:`hwoutils.ShortRead`). Around
      the places the lattice needs 7 more points on each side. This is for light from
      all over the sky, and for maps.
    - From all points, with ``points=None``. The weights are those with the least mean
      error over all waves up to the cutoff, and no point beyond the places is needed.
      The error is largest at the rim and falls steeply inward. This is for a small
      patch, where the points around it would outnumber those in it.

    The field anywhere in a patch of 2.5 lambda/D around a planet, with the points that
    :meth:`around` lays or, for a short read, those in the patch and 7 around it. Errors
    are shares of the amplitude:

    ========== ============== ======== ========= =======
    ``points`` Step, lambda/D Rms      Largest   Points
    ========== ============== ======== ========= =======
    None       0.5            2e-4     3e-3      121
    None       0.45           8e-6     3e-4      169
    10         0.6            2e-8     2e-7      576
    ========== ============== ======== ========= =======

    A smaller patch needs a smaller step for ``points=None``: a quarter of a lambda/D
    for a radius of 0.7, which takes 49 points for a largest error of 1e-4.

    Solved weights near the rim are large and of both signs, so whatever in the values
    is no wave grows there, such as rounding in 32 bits: about 20 times at the rim of
    this patch for a step of 0.5 and 40 times for 0.45, 4 times in most of it, and more
    in the corners beyond it. ``ShortRead.noise`` says it for a short read.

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
            Beyond it a read fails fast. With points 0.375 of the shortest wave apart, a
            wave at the cutoff is right to 2e-6 along each axis, one at 1.05 times the
            cutoff to 4e-5 and one at 1.13 times to 5e-3. On the rim of the room these
            are 2e-5, 8e-3 and 0.3.
        points: Points that a read weighs along each axis, or None for all points.
        margin: Points on each side that only serve the reads of places further in. None
            are needed with ``points=None``.
        values_error: Largest error that the values on the points have by themselves, in
            the unit of :attr:`error`. An optic that blends a table states it, and an
            exact one leaves it at zero.
    """

    grid: PixelGrid = eqx.field(static=True)
    cutoff: float = eqx.field(static=True, converter=float)
    points: int | None = eqx.field(static=True, default=10, converter=optional(index))
    margin: int = eqx.field(static=True, default=7, converter=index)
    values_error: float = eqx.field(
        static=True, default=0.0, converter=float, kw_only=True
    )

    def __check_init__(self):
        """Refuse points that cannot hold the values, or that leave no room."""
        if self.grid.unit != "arcsec" or holds_tracer(self.grid.basis):
            raise ValueError("a lattice needs a fixed grid in arcsec")
        if not 0 < self.cutoff < math.inf:
            raise ValueError("cutoff must be positive and finite")
        cycles = max(self._cycles)
        if cycles >= 0.5:
            raise ValueError(
                f"the points are {cycles:.3g} of the shortest wave apart, and waves of "
                f"up to {self.cutoff:.6g} cycles per arcsec need less than 0.5"
            )
        if self.points is not None:
            self.short  # noqa: B018  (it refuses points that leave no room)

    @classmethod
    def around(
        cls,
        places_arcsec: ArrayLike,
        cutoff: float,
        step_arcsec: float,
        clock_rad: float = 0.0,
    ) -> Self:
        """Lay the fewest points that hold some places, for reads from all of them.

        Args:
            places_arcsec: Places (x, y), fixed numbers of shape (S, 2).
            cutoff: Highest frequency of the values, in cycles per arcsec.
            step_arcsec: Distance between the points. For a field a quarter of the
                shortest wave is a good choice, half a lambda/D.
            clock_rad: Turn of the points from x toward y, such as that of the pupil.

        Returns:
            The lattice, with ``points=None``. Its ``grid`` says where the points are.
        """
        c, s = math.cos(clock_rad), math.sin(clock_rad)
        # In steps along the axes of the points.
        places = np.asarray(places_arcsec, np.float64) / step_arcsec
        places = places @ np.array([[c, -s], [s, c]])
        low, high = places.min(axis=0), places.max(axis=0)
        nx, ny = np.ceil(high - low - _REGISTERED).astype(int) + 1
        x, y = (low + high) / 2
        c, s = c * step_arcsec, s * step_arcsec
        grid = PixelGrid(
            (int(ny), int(nx)),
            float((nx - 1) / 2 - x),
            float((ny - 1) / 2 - y),
            ((c, -s), (s, c)),
            "arcsec",
        )
        return cls(grid, cutoff, points=None)

    @property
    def error(self) -> float:
        """Largest error of a read, as a share of what a clear pupil gives at most.

        It is that of the worst wave in the worst place, and ``values_error`` on top. No
        optic that only takes light away has a larger one. It is worked out from the
        weights, on places close enough together to find it to 0.2 percent of itself,
        and nobody has to state it. ``values_error`` counts once. What in the
        values is no wave grows in the read, as the class says.
        """
        if self.points is not None:
            return self.values_error + self.short.error
        kept = 1.0
        for count, cycles in zip(self.grid.shape, self._cycles, strict=True):
            at = (np.arange(32 * max(count - 1, 1)) + 0.5) / 32
            at = np.minimum(at, count - 1)
            turn = 2j * np.pi * np.linspace(0, cycles, 65)[:, None]
            read = np.exp(turn * np.arange(count)) @ _solved(at, count, cycles, np).T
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

    @staticmethod
    def room_for(farthest_arcsec: float, lod_arcsec: float) -> float:
        """Return the room that the image of extended light needs, for every optic.

        It is the image and 8 lambda/D of sky around it. The light from beyond comes
        through the wings alone, and :class:`~optixstuff.far_sky.FarSky` stands for it.
        For dust that falls as the first to the third power of the distance, behind a
        round stop, the image is then right to 1e-3 of its value everywhere, on a
        detector of 3 to 40 lambda/D. With 4 lambda/D it is right to 4e-3.

        Args:
            farthest_arcsec: Distance of the farthest place of the image from the middle
                of the points, along one of their axes.
            lod_arcsec: The longest wavelength over the diameter of the pupil.

        Returns:
            Half the width of the square, to hold against :attr:`room_arcsec`.
        """
        return farthest_arcsec + _WINGS_LOD * lod_arcsec

    def end_is_near(
        self, x_arcsec: ArrayLike, y_arcsec: ArrayLike, distance_arcsec: float
    ) -> Array:
        """Tell the places that lie beyond the room, or this close to its end.

        Args:
            x_arcsec: Places on the sky along x, of any shape. They may be traced.
            y_arcsec: The same along y.
            distance_arcsec: How far the end of the room has to be.
        """
        i, j = self.grid.unit_to_pixel(jnp.asarray(x_arcsec), jnp.asarray(y_arcsec))
        (ny, nx), (across, up) = self.grid.shape, np.hypot(*np.asarray(self.grid.basis))
        far = jnp.maximum(
            jnp.abs(i - (nx - 1) / 2) * across, jnp.abs(j - (ny - 1) / 2) * up
        )
        return far + distance_arcsec > self.room_arcsec * (1 + _REGISTERED)

    def weights(self, at_arcsec: ArrayLike) -> tuple[Array, Array]:
        """Return the weight of every point in the read of every place.

        The other methods use the same weights, and cost less.

        Args:
            at_arcsec: Places (x, y), shape (S, 2).

        Returns:
            A real matrix of shape (S, J) and a status word per place. The J points run
            along x first, as in ``values.reshape(..., J)``. The weights of a place add
            to 1, so an even value is read as itself, to :attr:`error`.
        """
        columns, rows, held = self._place(at_arcsec)
        along_x, along_y = self._along(columns, 1), self._along(rows, 0)
        weights = along_y[:, :, None] * along_x[:, None, :]
        return weights.reshape(len(held), -1), _words(held)

    def disk(self, reach_arcsec: float) -> np.ndarray:
        """Return the points that reads up to a distance from the axis take, (y, x).

        For values that cost much for each point, and for :meth:`filtered`.
        """
        if self.points is None:
            return np.ones(self.grid.shape, dtype=bool)
        grid, (rows, columns) = self.grid, np.indices(self.grid.shape)
        # On the host, for a program that is being traced.
        basis = np.asarray(grid.basis)
        away = np.stack((columns - grid.center_x, rows - grid.center_y), axis=-1)
        away = np.linalg.norm(away @ basis.T, axis=-1)
        step = np.hypot(*basis).max()
        return away <= reach_arcsec + math.sqrt(2) * self._margin * step

    def filtered(self, values: ArrayLike, known: np.ndarray | None = None) -> Array:
        """Return what :meth:`at` reads, for values that are read more than once.

        Args:
            values: Real or complex values on the points, shape (..., y, x).
            known: The points that have a value, such as those of :meth:`disk`, or None
                for all. The others are not used.

        Returns:
            A table of the same shape: the filtered values, or the values themselves
            with ``points=None``. One value that is not finite spoils all of it.
        """
        values = _ending_in(self.grid.shape, "values", values)
        if self.points is not None:
            return self.short.filtered(values, known)
        if known is not None and not np.all(known):
            raise ValueError("reads from all points need a value on each")
        return values

    def at(self, table: ArrayLike, at_arcsec: ArrayLike) -> tuple[Array, Array]:
        """Read filtered values between the points.

        Args:
            table: What :meth:`filtered` returns, shape (..., y, x).
            at_arcsec: Places (x, y), shape (S, 2).

        Returns:
            Values at the places, shape (..., S), and a status word per place.
        """
        columns, rows, held = self._place(at_arcsec)
        table = _ending_in(self.grid.shape, "values", table)
        if self.points is None:
            return self._sum(table, columns, rows), _words(held)
        return self.short.at(table, columns, rows), _words(held)

    def read(self, values: ArrayLike, at_arcsec: ArrayLike) -> tuple[Array, Array]:
        """Read values between the points once.

        It is :meth:`at` of :meth:`filtered`. For fewer places than points along the
        axes the weights of all points cost less than the filter, and it takes these.

        Args:
            values: Real or complex values on the points, shape (..., y, x).
            at_arcsec: Places (x, y), shape (S, 2).

        Returns:
            Values at the places, shape (..., S), and a status word per place.
        """
        if np.shape(at_arcsec)[0] >= sum(self.grid.shape) or self.points is None:
            return self.at(self.filtered(values), at_arcsec)
        columns, rows, held = self._place(at_arcsec)
        values = _ending_in(self.grid.shape, "values", values)
        return self._sum(values, columns, rows), _words(held)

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
        columns, rows, held = self._place(at_arcsec)
        light = _ending_in(held.shape, "light", light)
        if self.points is not None:
            return self.short.deposit(light, columns, rows), _words(held)
        part = jnp.einsum("...s,sy->...ys", light, self._along(rows, 0))
        onto = jnp.einsum("...ys,sx->...yx", part, self._along(columns, 1))
        return onto, _words(held)

    def deposit_cells(self, light: ArrayLike, cells: PixelGrid) -> Array:
        """Put the light of cells onto the points, as :meth:`deposit` does.

        Each cell counts as a point in its middle. Along each axis one small matrix does
        it, and these are made once, on the host.

        Args:
            light: Real or complex light of each cell, shape ``(..., *cells.shape)``.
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
        if not (np.all(self._holds(columns, 1)) and np.all(self._holds(rows, 0))):
            raise ValueError(
                f"the middles of some cells are beyond the room of {self.room_arcsec} "
                "arcsec: lay more points, or leave these cells out"
            )
        light = _ending_in(cells.shape, "light", light)
        part = jnp.einsum("...ba,by->...ya", light, self._along(rows, 0))
        return jnp.einsum("...ya,ax->...yx", part, self._along(columns, 1))

    @property
    def short(self) -> ShortRead:
        """The short read, for values that are kept in a way of their own."""
        return ShortRead(self._cycles, self.grid.shape, self.points, self.margin)

    @property
    def _margin(self) -> int:
        """Points on each side that only serve the reads of places further in."""
        return 0 if self.points is None else self.margin

    @property
    def _cycles(self) -> tuple[float, float]:
        """Return the step along y and along x in shortest waves."""
        steps = np.hypot(*np.asarray(self.grid.basis))
        return tuple((self.cutoff * steps[::-1]).tolist())

    def _holds(self, at, axis) -> Array:
        """Return whether the room holds places along y (0) or x (1), in points."""
        last = self.grid.shape[axis] - 1 - self._margin
        return (at >= self._margin - _REGISTERED) & (at <= last + _REGISTERED)

    def _place(self, at_arcsec) -> tuple[Array, Array, Array]:
        """Return the places in points along x and y, and if the room holds them."""
        at = as_float64(at_arcsec)
        if at.ndim != 2 or at.shape[1] != 2:
            raise ValueError("at_arcsec must have shape (S, 2): one (x, y) per place")
        columns, rows = self.grid.unit_to_pixel(at[:, 0], at[:, 1])
        held = self._holds(columns, 1) & self._holds(rows, 0)
        return columns, rows, held

    def _along(self, at, axis) -> Array:
        """Return the weights of the points along y (0) or x (1), for places in points.

        Those of a place that the room does not hold are zero.
        """
        if self.points is not None:
            return self.short.weights(at, axis)
        held = self._holds(at, axis)
        at = jnp.where(held, at, 0.0)
        return held[:, None] * _solved(at, self.grid.shape[axis], self._cycles[axis])

    def _sum(self, values, columns, rows) -> Array:
        """Read values with the weights of all points."""
        part = jnp.einsum("...yx,sx->...ys", values, self._along(columns, 1))
        return jnp.einsum("...ys,sy->...s", part, self._along(rows, 0))


def _solved(at, count, cycles, xp=jnp) -> Array:
    """Return the weights of all points of an axis with the least mean error.

    The mean is over all waves up to the cutoff, equally likely.
    """
    points = np.arange(count)
    # Eigenvectors, as an inverse would lose the digits that matter.
    alike = np.sinc(2 * cycles * (points[:, None] - points))
    sizes, shapes = np.linalg.eigh(alike)
    parts = xp.sinc(2 * cycles * (at[:, None] - points)) @ (shapes / (sizes + _RIDGE))
    weights = parts @ shapes.T
    return weights / weights.sum(axis=1, keepdims=True)


def _words(held) -> Array:
    """Return the status word of each place: a mark for one beyond the room."""
    words = jnp.where(held, 0, SOURCE_LEFT_OUT | SOURCE_UNKNOWN)
    return words.astype(jnp.int32)
