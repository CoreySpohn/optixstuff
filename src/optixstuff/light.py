"""Sampled light: images that say what is unknown, and what an optic is told.

``Image`` holds values on a pixel grid together with a status word per value.
``BandRule`` is the wavelength rule of one band, ``Wavefront`` the wavefront an
optic sees during one exposure, and ``Pose`` where the detector sits.

Status 0 means known, and combining values combines their words bit by bit.
There are two kinds of bits:

- *Unknown*: the value of this pixel cannot be computed, so a read of the pixel
  stops. Bits 0 to 15 are of this kind, and so is bit 31.
- *Left out*: the value is right for everything it includes, and something is
  not included. A read goes on and reports it. Bits 16 to 30 are of this kind.

A reason that nobody has named yet therefore still has a kind.
"""

from collections.abc import Iterable
from dataclasses import replace
from typing import Literal, Self

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, holds_tracer, is_concrete
from hwoutils.numerics import same
from hwoutils.precision import float_dtype, require_float64
from jaxtyping import Array, ArrayLike

from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band, Quadrature, SpectralBreaks, within_band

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

# Bits 0 to 5 have names in optixstuff.status, so the reasons here start above them.
SOURCE_UNKNOWN = 1 << 8
"""A source that the optics cannot place may put light on this pixel."""
PIXEL_UNKNOWN = 1 << 9
"""The data of the optics end before this pixel."""
SOURCE_LEFT_OUT = 1 << 16
"""The light of a source that the optics cannot place is missing from the image."""
LEFT_OUT_BITS = 0x7FFF0000
"""The bits, 16 to 30, that report something left out and do not stop a read."""


def is_unknown(status: ArrayLike) -> Array:
    """Return where a status word stops a read.

    Args:
        status: Status words of any shape.

    Returns:
        Boolean array of the shape of ``status``.
    """
    return (jnp.asarray(status) & ~LEFT_OUT_BITS) != 0


def is_left_out(status: ArrayLike) -> Array:
    """Return where a status word reports that something is not included.

    Args:
        status: Status words of any shape.

    Returns:
        Boolean array of the shape of ``status``.
    """
    return (jnp.asarray(status) & LEFT_OUT_BITS) != 0


def _check_axes(names) -> None:
    """Refuse a name outside AXES: a misspelled one would pass as an absent axis."""
    unlisted = [name for name in names if name not in AXES]
    if unlisted:
        raise ValueError(f"{unlisted} are not names of axes; use one of {AXES}")


def _as_float64(value) -> Array:
    """Store a real value in 64 bits, widening a narrower one."""
    require_float64("sampled light")
    return as_float_leaf(value).astype(float_dtype())


class Image(eqx.Module):
    """Values on a pixel grid, each with a status word.

    ``axes`` names the axes to the left of (y, x), counted from the right. An
    axis without a name in ``axes`` is absent, which means that the image is
    the same along it. The constructor wants a name for every axis it is
    given. ``jax.vmap`` then adds its axis on the left, without a name, and the
    names that were there stay true. To name the mapped axis, use
    ``dataclasses.replace(image, axes=("source", *image.axes))``. To map over
    an axis that has a name, drop the name first thing inside the mapped
    function.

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
        words = jnp.asarray(status)
        if not jnp.issubdtype(words.dtype, jnp.integer):
            raise TypeError("status must hold integer words, with 0 for known")
        self.status = jnp.broadcast_to(words.astype(jnp.int32), self.data.shape)
        self.grid = grid
        self.axes = tuple(axes)
        self.measure = measure
        self.cutoff = None if cutoff is None else float(cutoff)

    def __check_init__(self):
        """Refuse shapes, names, measures and cutoffs that contradict each other."""
        if self.data.shape[-2:] != self.grid.shape:
            raise ValueError(
                f"data of shape {self.data.shape} does not end in the grid's "
                f"shape {self.grid.shape}"
            )
        if self.data.ndim != 2 + len(self.axes):
            raise ValueError(
                f"{self.data.ndim - 2} axes left of (y, x) have the names "
                f"{self.axes}: give one name per axis"
            )
        _check_axes(self.axes)
        if len(set(self.axes)) != len(self.axes):
            raise ValueError(f"the axis names {self.axes} repeat")
        if holds_tracer(self.grid.basis):
            raise ValueError("an image needs a grid whose pitch is not traced")
        if self.measure not in ("total", "density"):
            raise ValueError(
                f'measure must be "total" or "density", got {self.measure!r}'
            )
        if self.cutoff is not None:
            if self.measure != "density":
                raise ValueError("only a density has a cutoff")
            if not 0 < self.cutoff < float("inf"):
                raise ValueError("cutoff must be positive and finite")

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
        weights = jnp.asarray(weights)
        if weights.ndim != 1:
            raise ValueError("weights must have one axis; map over more with vmap")
        if axis not in self.axes:
            scaled = self.data * jnp.sum(weights)
            return eqx.tree_at(lambda image: image.data, self, scaled)
        unnamed = self.data.ndim - 2 - len(self.axes)
        if unnamed < 0:
            raise ValueError(f"one of the axes {self.axes} was mapped away")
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
        return eqx.tree_at(
            lambda image: (image.data, image.status),
            self,
            (self.data + other.data, self.status | other.status),
        )


class BandRule(eqx.Module):
    """Wavelength nodes and weights that integrate over one band.

    The weights carry the width of the band and nothing else. Throughput and
    detector response are factors of the integrand, evaluated at the nodes.

    Attributes:
        nodes_nm: Increasing wavelength nodes in nm, shape (Q,).
        weights_nm: Integration weights in nm, shape (Q,). They sum to the
            width of the band.
        band: The band.
    """

    nodes_nm: Array = eqx.field(converter=_as_float64)
    weights_nm: Array = eqx.field(converter=_as_float64)
    band: Band = eqx.field(static=True)

    def __check_init__(self):
        """Refuse a rule that does not integrate over its own band."""
        if self.nodes_nm.ndim != 1 or self.nodes_nm.shape != self.weights_nm.shape:
            raise ValueError("nodes_nm and weights_nm must both have shape (Q,)")
        if is_concrete(self.nodes_nm, self.weights_nm):
            nodes, weights = np.asarray(self.nodes_nm), np.asarray(self.weights_nm)
            low, high, width = self.band.low_nm, self.band.high_nm, self.band.width_nm
            if not np.all(within_band(nodes, low, high)) or np.any(np.diff(nodes) <= 0):
                raise ValueError("the nodes must increase and lie inside the band")
            if np.any(weights < 0) or not same(weights.sum(), width):
                raise ValueError(
                    f"the weights must be nonnegative and sum to {width} nm, the "
                    "width of the band; a throughput does not belong in them"
                )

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
        :meth:`optixstuff.spectral.Quadrature.build`.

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
        return cls(rule.nodes_nm[0], rule.weights_nm[0], band)

    def coarse(self, n: int) -> "BandRule":
        """Return the Gauss rule with ``n`` nodes of this rule's own sums.

        For a polynomial in wavelength of degree up to ``2 * n - 1`` over the
        whole band it gives the sum that this rule gives. It is not exact for an
        integrand with a kink or a jump, even where this rule has a break. Its
        nodes are generally not among the nodes of this rule.

        It is meant for a preconditioner, which only has to be close. Never
        report a number computed with it.

        Args:
            n: Number of nodes, from 1 to the size of this rule.

        Returns:
            The coarse rule. It can be built inside a compiled function.
        """
        if not 1 <= n <= self.nodes_nm.size:
            raise ValueError(f"n must be from 1 to {self.nodes_nm.size}, got {n}")
        # Multiplication by wavelength, restricted to the polynomials of degree below
        # n, has the Gauss nodes as eigenvalues (Golub and Welsch 1969).
        center, half = self.band.center_nm, self.band.width_nm / 2
        scaled = jnp.clip((self.nodes_nm - center) / half, -1, 1)
        chebyshev = jnp.cos(jnp.arccos(scaled)[:, None] * jnp.arange(n))
        root = jnp.sqrt(self.weights_nm)
        basis, _ = jnp.linalg.qr(root[:, None] * chebyshev)
        nodes, vectors = jnp.linalg.eigh(basis.T @ (scaled[:, None] * basis))
        weights = (root @ basis @ vectors) ** 2
        return BandRule(center + half * nodes, weights, self.band)


class Wavefront(eqx.Module):
    """The wavefront during one exposure, as coefficients of named modes.

    The coefficients are ``mean_nm + spread_nm @ z``, where the entries of
    ``z`` are independent with zero mean and unit variance. Without a spread it
    is the wavefront of one instant.

    Attributes:
        names: Names of the modes.
        mean_nm: Mean coefficient of each mode in nm, shape (M,).
        spread_nm: Root of the covariance about the mean in nm, shape (M, R),
            or None.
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
        """Put the modes in the order of an optic's own.

        Args:
            names: The names of the optic's modes, in its order.

        Returns:
            The same wavefront with its modes in that order.

        Raises:
            ValueError: If the optic lacks one of these modes, or this
                wavefront lacks one of the optic's.
        """
        names = tuple(names)
        missing = [name for name in names if name not in self.names]
        unknown = [name for name in self.names if name not in names]
        if missing or unknown:
            raise ValueError(
                f"the wavefront lacks the optic's modes {missing} and has modes "
                f"{unknown} that the optic does not know"
            )
        order = jnp.array([self.names.index(name) for name in names], dtype=jnp.int32)
        spread = None if self.spread_nm is None else self.spread_nm[order]
        return Wavefront(names, self.mean_nm[order], spread)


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
