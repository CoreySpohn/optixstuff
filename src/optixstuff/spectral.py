"""Wavelength bands and the band quadrature rule.

Build quadrature on the host from band edges, declared breaks and the field
the response is read over. Evaluate integrands at its nodes and reduce the
values with JAX transformations.
"""

import functools
import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from operator import index
from typing import Literal, NamedTuple, Protocol, Self, runtime_checkable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.interpolation import interp_linear
from hwoutils.leaves import (
    HostGrid,
    as_float_leaf,
    is_concrete,
    is_traced,
    require_range,
)
from hwoutils.numerics import COARSEST, same, same_tolerance, ulp
from hwoutils.precision import host_build
from numpy.polynomial.legendre import leggauss

__all__ = [
    "Band",
    "Knots",
    "ProductEdges",
    "ProductKey",
    "Quadrature",
    "Reduction",
    "Resolution",
    "SpectralBreaks",
    "SpectralResponse",
    "SpectralRow",
    "SpectralTable",
    "Transmission",
    "as_knots",
    "digest_knots",
    "gauss_legendre_cells",
    "lagrange_basis",
    "merge_tolerance_nm",
    "same_wavelength",
    "spectral_breaks",
    "trapezoid_weights",
    "within_band",
]


@runtime_checkable
class SpectralBreaks(Protocol):
    """Model declaring wavelength breaks needed for piecewise integration."""

    def spectral_breaks_nm(self) -> np.ndarray:
        """Return concrete break wavelengths [nm], or an empty 1D array.

        Returns:
            Break wavelengths in nm as a 1D array; empty when the model declares none.
        """
        ...


def _break_array(breaks_nm):
    breaks = np.asarray(breaks_nm, dtype=float)
    if breaks.ndim != 1 or not np.all(np.isfinite(breaks)):
        raise ValueError("spectral breaks must be a finite 1D array")
    return breaks


def spectral_breaks(*models: SpectralBreaks) -> np.ndarray:
    """Return the sorted union of model-declared spectral breaks [nm] on the host.

    Args:
        *models: Models that each declare ``spectral_breaks_nm()``.

    Returns:
        Sorted unique break wavelengths in nm.
    """
    tables = []
    for model in models:
        if not isinstance(model, SpectralBreaks) or not callable(
            model.spectral_breaks_nm
        ):
            raise TypeError(
                f"{type(model).__name__} must implement spectral_breaks_nm()"
            )
        tables.append(_break_array(model.spectral_breaks_nm()))
    return np.unique(np.concatenate(tables)) if tables else np.empty(0)


MERGE_TOLERANCE_ULPS = 4
"""Float32 ULPs of a wavelength within which two wavelengths are one."""

_TOLERANCE_FLOOR_NM = 1e-9
_MICRONS = 30.0  # tol: physical, nm; a grid that ends below it was given in micrometres
"""Minimum wavelength separation [nm] that a spectral layout can resolve."""


def merge_tolerance_nm(wavelength_nm):
    """Distance [nm] within which two wavelengths are the same, at a wavelength.

    Four float32 ULPs of the wavelength, floored at 1e-9 nm, in x32 and in x64
    alike, so a quadrature layout and every digest built on it do not depend
    on the precision flag: about 1.2e-4 nm at 450 nm, and from 2.4e-7 to 4.8e-7 of
    any wavelength. Host float64 arithmetic.

    Args:
        wavelength_nm: Wavelength [nm], scalar or array.

    Returns:
        The tolerance [nm], float64, with the shape of the input.
    """
    return same_tolerance(
        wavelength_nm, ulps=MERGE_TOLERANCE_ULPS, floor=_TOLERANCE_FLOOR_NM
    )


def same_wavelength(a, b, *, xp=np):
    """Whether two wavelengths [nm] are closer than the merge tolerance.

    The one comparison of two wavelengths from different sources: a table
    knot against a band edge, a break against another break, a header
    wavelength against a band. The tolerance is taken at the larger of the
    two, so the test is symmetric. Never compare such wavelengths with ``==``,
    ``<`` or a literal tolerance.

    Args:
        a: Wavelength [nm], scalar or array.
        b: Wavelength [nm], scalar or array, broadcast against ``a``.
        xp: NumPy for host geometry or jax.numpy for traced reads.

    Returns:
        Boolean scalar or array of the broadcast shape.
    """
    if xp is np:
        return np.bool_(
            same(a, b, ulps=MERGE_TOLERANCE_ULPS, floor=_TOLERANCE_FLOOR_NM)
        )
    dtype = jnp.result_type(a, b, 1.0)
    a, b = jnp.asarray(a, dtype), jnp.asarray(b, dtype)
    magnitude = jnp.maximum(jnp.abs(a), jnp.abs(b))
    spacing = ulp(jax.lax.stop_gradient(magnitude), dtype=COARSEST).astype(dtype)
    tolerance = jnp.maximum(MERGE_TOLERANCE_ULPS * spacing, _TOLERANCE_FLOOR_NM)
    return (a == b) | (jnp.abs(a - b) < tolerance)


def within_band(wavelength_nm, low_nm, high_nm, *, xp=np):
    """Test inclusive band membership after rounding all coordinates to float32.

    Args:
        wavelength_nm: Query wavelengths in nm, broadcast against the edges.
        low_nm: Lower edge in nm.
        high_nm: Upper edge in nm.
        xp: NumPy on the host or jax.numpy under transformations.

    Returns:
        Boolean mask. Nonpositive or nonfinite wavelengths miss. Outside an
        edge the distance must be strictly below the registration tolerance.
    """
    return _band_membership(wavelength_nm, low_nm, high_nm, xp=xp, register=True)


def _band_membership(wavelength_nm, low_nm, high_nm, *, xp, register):
    """Use exact rounded limits for calibrated masks and slack for dispatch."""
    wave, low, high = (
        xp.asarray(x, dtype=COARSEST) for x in (wavelength_nm, low_nm, high_nm)
    )
    valid = xp.isfinite(wave) & (wave > 0)
    above, below = low <= wave, wave <= high
    if register:
        wave = xp.where(valid, wave, 0)
        above = above | same_wavelength(wave, low, xp=xp)
        below = below | same_wavelength(wave, high, xp=xp)
    return valid & above & below


def _require_nm(last: float) -> None:
    """Refuse wavelengths in micrometres, which make every photon count wrong."""
    if last < _MICRONS:
        raise ValueError(
            f"wavelengths are in nm, and these end at {last:.6g} nm. Multiply "
            "micrometres by 1000"
        )


class Knots(HostGrid):
    """The wavelength grid [nm] of a tabulated spectrum, static host data.

    Immutable float64, hashed and compared by its SHA-256, so it is stored on
    a ``static=True`` field and is never a leaf: no fit can free a knot, and
    an operator built on the host for these knots can be found by their
    digest inside a traced program. The knots must be concrete, finite,
    positive and strictly increasing, at least two, and adjacent knots must
    not be within :func:`merge_tolerance_nm` of each other (a ceiling on the
    resolving power of a table of about 2e6 to 4e6). The float32 cast of such
    a grid stays strictly increasing.

    Build from file knots as host arrays, never through ``jnp``: under x32 a
    ``jnp`` array has already rounded them, and its digest differs from that
    of the float64 file. ``nm`` is the float64 host array; ``array()`` is a
    JAX constant in the active dtype for traced reads.
    """

    __slots__ = ()

    def __init__(self, knots_nm):
        """Validate concrete knots and store them as read-only float64.

        Args:
            knots_nm: Knot wavelengths [nm], any concrete 1D array-like.

        Raises:
            TypeError: If the knots are traced.
            ValueError: If the knots are not a valid grid, or in micrometres.
        """
        super().__init__(knots_nm)
        knots = self.values
        if knots.size < 2 or np.any(knots <= 0) or np.any(np.diff(knots) <= 0):
            raise ValueError(
                "the knots of a spectral table must be a finite, positive, "
                "strictly increasing 1D array of at least two wavelengths"
            )
        _require_nm(float(knots[-1]))
        close = np.flatnonzero(same_wavelength(knots[:-1], knots[1:]))
        if close.size:
            a, b = knots[close[0]], knots[close[0] + 1]
            raise ValueError(
                f"the knots {float(a)!r} and {float(b)!r} nm are closer than the "
                f"wavelength tolerance of {float(merge_tolerance_nm(b)):.3g} nm "
                "(four float32 ULPs); a table cannot resolve them"
            )

    @property
    def nm(self) -> np.ndarray:
        """The read-only float64 knots [nm]."""
        return self.values

    def union(self, *others: "Knots") -> "Knots":
        """Return the merged grid of this and other knot grids.

        Knots of different grids that are within the merge tolerance are one
        knot, the smallest of them, so the union is a valid grid. Cached on
        the digests.

        Args:
            *others: Further knot grids.

        Returns:
            The merged knots.
        """
        return _union((self, *others))


class ProductEdges(HostGrid):
    """The cell edges [nm] of a product of tables, static host data.

    For a table whose edges are the raw union of its component tables' knots,
    such as a planet spectrum times its star: edges closer than the wavelength
    tolerance are allowed, so each cell of the product is integrated exactly.
    Used for exact integration cells and product tables. The
    edges must be finite, positive and strictly increasing, at least two.
    """

    __slots__ = ()

    def __init__(self, edges_nm):
        """Validate concrete edges and store them as read-only float64.

        Args:
            edges_nm: Edge wavelengths [nm], any concrete 1D array-like.

        Raises:
            TypeError: If the edges are traced.
            ValueError: If the edges are not a valid grid.
        """
        super().__init__(edges_nm)
        edges = self.values
        if edges.size < 2 or np.any(edges <= 0) or np.any(np.diff(edges) <= 0):
            raise ValueError(
                "the edges of a product table must be a finite, positive, "
                "strictly increasing 1D array of at least two wavelengths"
            )


# Keyed by the grids' digests; each entry is one merged knot array, about 14 MB
# per grid at R = 1e6, so 32 entries hold about 450 MB in the extreme case.
@functools.lru_cache(maxsize=32)
def _union(grids: tuple[Knots, ...]) -> Knots:
    values = np.concatenate([grid.nm for grid in grids])
    return Knots(_merge_breaks(np.unique(values), np.empty(0)))


def _as_grid(grid) -> Knots | ProductEdges:
    """``Knots`` or ``ProductEdges`` unchanged, else validated ``Knots``.

    A product table, such as a planet times its star, holds the raw union of
    its components' knots as ``ProductEdges``: its cell edges may lie closer
    than the wavelength tolerance, which ``Knots`` refuses. A plain
    ``HostGrid`` is validated as ``Knots`` like any array.
    """
    return grid if isinstance(grid, ProductEdges) else as_knots(grid)


def as_knots(knots_nm) -> Knots:
    """Return knots unchanged, or build :class:`Knots` from an array-like.

    The converter for a ``knots`` field.

    Args:
        knots_nm: A ``Knots`` or concrete knot wavelengths [nm].

    Returns:
        The ``Knots``.
    """
    return knots_nm if isinstance(knots_nm, Knots) else Knots(knots_nm)


@dataclass(frozen=True)
class Band:
    """Positive wavelength interval [nm], stored as hashable host floats.

    Attributes:
        low_nm: Short edge of the band in nm.
        high_nm: Long edge of the band in nm, at least ``low_nm``.
    """

    low_nm: float
    high_nm: float

    def __post_init__(self):
        """Canonicalize concrete edges and reject reversed or unbounded bands."""
        object.__setattr__(self, "low_nm", float(self.low_nm))
        object.__setattr__(self, "high_nm", float(self.high_nm))
        if not (0 < self.low_nm <= self.high_nm < float("inf")):
            raise ValueError("Band edges must be finite and satisfy 0 < lo <= hi")
        _require_nm(self.high_nm)

    @property
    def center_nm(self) -> float:
        """Arithmetic band center [nm]."""
        return self.low_nm + self.width_nm / 2

    @property
    def geometric_center_nm(self) -> float:
        """Geometric band center sqrt(low_nm * high_nm) [nm]."""
        return math.sqrt(self.low_nm * self.high_nm)

    @property
    def width_nm(self) -> float:
        """Full band width [nm]."""
        return self.high_nm - self.low_nm

    def split(self, n: int, spacing: str = "linear") -> tuple["Band", ...]:
        """Partition into n bands using one shared edge table, including endpoints.

        Args:
            n: Number of channels.
            spacing: ``"linear"`` or ``"log"`` edge spacing.

        Returns:
            The ``n`` contiguous bands covering this band.
        """
        n = index(n)
        if n < 1:
            raise ValueError("n must be a positive integer")
        if spacing == "linear":
            edges = np.linspace(self.low_nm, self.high_nm, n + 1)
        elif spacing == "log":
            edges = np.geomspace(self.low_nm, self.high_nm, n + 1)
        else:
            raise ValueError("spacing must be 'linear' or 'log'")
        edges[0], edges[-1] = self.low_nm, self.high_nm
        return tuple(Band(lo, hi) for lo, hi in pairwise(edges))

    def mean_rule(self, count: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the rule of an even average over the band.

        Args:
            count: Gauss-Legendre nodes. A band without width has one node.

        Returns:
            The nodes in nm, and weights that add to one.
        """
        if not self.width_nm:
            return np.array([self.center_nm]), np.ones(1)
        nodes, weights = gauss_legendre_cells((self.low_nm, self.high_nm), count)
        return nodes, weights / weights.sum()


def trapezoid_weights(x):
    """Integration weights along the last axis of an increasing grid x.

    ``sum(weights * y, axis=-1)`` is the composite trapezoid integral, with
    half-width endpoint cells and centered interior widths. Leading axes
    are independent grids. A singleton has zero weight (zero integration
    span); an empty axis raises. Concrete inputs must be finite and strictly
    increasing; under JAX tracing the caller must maintain these conditions.

    Args:
        x: Increasing grid, with leading axes as independent grids.

    Returns:
        Trapezoid weights with the shape of ``x``.
    """
    x = jnp.asarray(x)
    x = x.astype(jnp.result_type(x, 1.0))
    if x.ndim < 1 or x.shape[-1] == 0:
        raise ValueError("x must have a nonempty last axis")
    if not is_traced(x):
        values = np.asarray(x)
        if not np.all(np.isfinite(values)) or np.any(np.diff(values, axis=-1) <= 0):
            raise ValueError("x must be finite and strictly increasing")
    half = jnp.diff(x, axis=-1) / 2
    zero = jnp.zeros_like(x[..., :1])
    return jnp.concatenate((half, zero), axis=-1) + jnp.concatenate(
        (zero, half), axis=-1
    )


class SpectralResponse(eqx.Module):
    """A measured power response with a declared wavelength boundary rule.

    Attributes:
        wavelength_nm: Increasing, positive host knots in nm.
        values: Dimensionless powers at the knots, one per wavelength.
        quantity: QE or split fraction in [0, 1], or nonnegative weighted power.
        outside: Zero outside the measured passband or clamp to the end powers.
    """

    wavelength_nm: Knots = eqx.field(static=True, converter=as_knots)
    values: jax.Array = eqx.field(converter=as_float_leaf)
    quantity: Literal["qe", "split", "weighted"] = eqx.field(static=True)
    outside: Literal["zero", "clamp"] = eqx.field(static=True)

    def __check_init__(self):
        """Reject nonphysical powers and unknown interpolation conventions."""
        if self.quantity not in ("qe", "split", "weighted"):
            raise ValueError("quantity must be qe, split or weighted")
        if self.outside not in ("zero", "clamp"):
            raise ValueError("outside must be zero or clamp")
        if self.values.shape != (len(self.wavelength_nm),):
            raise ValueError("response must have one power per wavelength")
        name = "QE" if self.quantity == "qe" else self.quantity
        require_range(
            name, self.values, 0.0, np.inf if self.quantity == "weighted" else 1.0
        )

    def __call__(self, wavelength_nm):
        """Interpolate power before any amplitude conversion.

        Args:
            wavelength_nm: Scalar or array of wavelengths in nm.

        Returns:
            Dimensionless powers with the query shape.
        """
        if self.outside == "zero":
            # Retain the one-dimensional passband arithmetic at narrow knots.
            return interp_linear(
                wavelength_nm, self.wavelength_nm, self.values, left=0, right=0
            )
        return interp_linear(
            wavelength_nm, self.wavelength_nm, self.values, axis=0, tail="clamp"
        )

    def spectral_breaks_nm(self) -> np.ndarray:
        """Include both passband edges in a spectral integration rule.

        Returns:
            Measured knots in nm.
        """
        return self.wavelength_nm.nm


class Transmission(eqx.Module):
    """Tabulated dimensionless response, linear in wavelength, zero outside.

    Construct with concrete, matching 1D arrays of at least two samples:
    positive strictly increasing ``wavelength_nm`` and finite nonnegative
    ``transmission``. Values above one and identically zero responses are
    allowed (relative responses and opaque elements). Values at endpoints
    retain the tabulated response, with no extrapolated wings.

    The wavelength table is a static :class:`Knots`, kept at host float64
    precision and carried in the pytree's auxiliary data, so the breaks it
    declares never depend on a leaf. ``transmission`` is the one leaf, in the
    working float dtype, for jit, vmap and parameter gradients; evaluation
    uses the precision of its wavelength and response inputs. Transformed
    tables must preserve the construction constraints. A photon spectrum
    multiplied by this response integrates detected photons; no
    energy-to-photon weighting or normalization is implicit.

    Attributes:
        response: Weighted spectral powers with zero exterior transmission.
    """

    response: SpectralResponse

    def __init__(self, wavelength_nm, transmission):
        """Store a weighted response with zero power outside its knots.

        Args:
            wavelength_nm: Strictly increasing wavelengths in nm.
            transmission: Dimensionless response at those wavelengths.
        """
        self.response = SpectralResponse(
            wavelength_nm, transmission, "weighted", "zero"
        )

    @property
    def wavelength_nm(self) -> Knots:
        """Return the measured wavelength knots in nm."""
        return self.response.wavelength_nm

    @property
    def transmission(self) -> jax.Array:
        """Return dimensionless power at each knot."""
        return self.response.values

    @classmethod
    def from_band(cls, band: Band) -> "Transmission":
        """Unit response between the two supplied wavelength edges [nm].

        Args:
            band: Band whose edges bound the response.

        Returns:
            A Transmission equal to one between the band edges.
        """
        return cls([band.low_nm, band.high_nm], [1.0, 1.0])

    def __call__(self, wavelength_nm):
        """Evaluate at scalar or array wavelengths [nm], with zero extrapolation.

        Args:
            wavelength_nm: Wavelength in nm, scalar or array.

        Returns:
            Dimensionless response, shaped like ``wavelength_nm``, zero outside the
            table.
        """
        return self.response(wavelength_nm)

    def spectral_breaks_nm(self) -> np.ndarray:
        """All breakpoints [nm], including support endpoints for zero extension.

        Returns:
            The tabulated wavelengths in nm.
        """
        return self.response.spectral_breaks_nm()

    @property
    def low_nm(self) -> float:
        """Lower edge of the tabulated support [nm]."""
        return float(self.wavelength_nm.nm[0])

    @property
    def high_nm(self) -> float:
        """Upper edge of the tabulated support [nm]."""
        return float(self.wavelength_nm.nm[-1])

    @property
    def mean_nm(self):
        """Response-weighted mean wavelength [nm], NaN for an opaque table.

        Exact linear-segment area and quadratic first moment; this is the
        detected mean for a flat incident photon flux density.

        Returns:
            Response-weighted mean in nm.
        """
        response = self.transmission
        wave = self.wavelength_nm.nm
        offset = jnp.asarray(wave - wave[0], dtype=response.dtype)
        widths = jnp.asarray(np.diff(wave), dtype=response.dtype)
        a, b = offset[:-1], offset[1:]
        ta, tb = response[:-1], response[1:]
        area = jnp.sum(widths * (ta + tb) / 2)
        moment = jnp.sum(widths * ((2 * a + b) * ta + (a + 2 * b) * tb) / 6)
        return response.dtype.type(wave[0]) + moment / area

    def integrate(self, band: Band, fn=None, *, order: int = 4, breaks_nm=()):
        """Integrate response times fn over the supplied edges, in fn units times nm.

        Construct the rule on the host from this table and any additional
        breaks in fn. With no fn the result is the equivalent width [nm].
        A scalar-wavelength fn may return any fixed shape.

        Args:
            band: Wavelength interval of the integral.
            fn: Optional function of one wavelength in nm; the response alone when
                None.
            order: Quadrature order per panel.
            breaks_nm: Extra break wavelengths in nm for ``fn``.

        Returns:
            The integral in units of ``fn`` times nm, or the equivalent width in nm.
        """
        rule = Quadrature.build(
            (band,),
            self,
            order=order,
            breaks_nm=breaks_nm,
            dtype=self.transmission.dtype,
        )
        if fn is None:
            return rule.integrate(self(rule.nodes_nm))[0]
        values = jax.vmap(lambda w: self(w) * fn(w))(rule.nodes_nm[0])
        return rule.integrate(values[None])[0]


NODES_PER_CYCLE = 3
"""Nodes ``Quadrature.build`` adds to a piece per chromatic cycle it holds."""


def _field_radii(bands, field_lod):
    """Field radius [lambda/D] of each band."""
    radii = np.asarray(field_lod, dtype=float)
    if radii.ndim == 0:
        radii = np.full(len(bands), float(radii))
    if radii.shape != (len(bands),):
        raise ValueError("field_lod must be a number or one value per band")
    if not np.all(np.isfinite(radii)) or np.any(radii < 0):
        raise ValueError("field_lod must be finite and nonnegative")
    return radii


def _piece_order(order, cycles):
    """Nodes of a piece: ``order`` without cycles, else raised to an even count."""
    if cycles == 0:
        return order
    return max(order, 2 * math.ceil((order + NODES_PER_CYCLE * cycles) / 2))


def _merge_breaks(declared, extra):
    """Sorted breaks of both sources; breaks within the merge tolerance merge.

    Host float64, with the tolerance of :func:`same_wavelength` in x32 and x64
    alike. Within a run of breaks each within the tolerance of the next, a
    declared break is kept over an extra one, and among several declared
    breaks the smallest is kept, so two breaks that differ by rounding (a
    float32 copy of a float64 grid, say) never make a sliver piece. The kept
    value is bitwise one of the inputs.

    Raises:
        ValueError: If a chain of breaks, each within the tolerance of the
            next, spans more than one tolerance: collapsing it would move a
            break by more than the tolerance, so the breaks are named instead.
    """
    values = np.concatenate([declared, extra]).astype(np.float64)
    is_declared = np.concatenate(
        [np.ones(declared.size, bool), np.zeros(extra.size, bool)]
    )
    order = np.argsort(values, kind="stable")
    values, is_declared = values[order], is_declared[order]
    close = same_wavelength(values[:-1], values[1:])
    kept = []
    start = 0
    for i in range(1, values.size + 1):
        if i == values.size or not close[i - 1]:
            cluster = slice(start, i)
            if not same_wavelength(values[start], values[i - 1]):
                raise ValueError(
                    f"{i - start} breaks from {float(values[start])!r} to "
                    f"{float(values[i - 1])!r} nm each lie within the wavelength "
                    f"tolerance of {float(merge_tolerance_nm(values[i - 1])):.3g} "
                    "nm of the next but span more than one tolerance, so merging "
                    "them would move a break too far; remove or align the "
                    "breaks that differ by rounding"
                )
            first = start + int(np.argmax(is_declared[cluster]))
            kept.append(values[first])
            start = i
    return np.asarray(kept, dtype=float)


_legendre_rule = functools.lru_cache(maxsize=32)(leggauss)


def gauss_legendre_cells(edges_nm, order: int) -> tuple[np.ndarray, np.ndarray]:
    """Build a fixed-order host rule without merging any wavelength intervals.

    Args:
        edges_nm: At least two strictly increasing positive cell edges in nm.
        order: Positive integer number of nodes per cell.

    Returns:
        Flat float64 arrays of wavelengths and integration weights in nm,
        ordered by cell and then by increasing wavelength within the cell.
    """
    order = index(order)
    if order < 1:
        raise ValueError("order must be a positive integer")
    edges = ProductEdges(edges_nm).values
    x, w = _legendre_rule(order)
    length = np.diff(edges)[:, None]
    points = edges[:-1, None] + length * ((x + 1) / 2)
    return points.ravel(), (length * w / 2).ravel()


def _check_spectral_values(bands, nodes_nm, weights_nm):
    """Validate concrete rows without reading device tracers."""
    for name, table in (("nodes_nm", nodes_nm), ("weights_nm", weights_nm)):
        if is_traced(table):
            continue
        values = np.asarray(table)
        if values.dtype.kind not in "iuf":
            raise ValueError(f"{name} must contain real numbers")
        if not np.all(np.isfinite(values)):
            at = tuple(int(i) for i in np.argwhere(~np.isfinite(values))[0])
            raise ValueError(
                f"{name} must be finite; {name}{list(at)} is {values[at].item()!r}"
            )
        nodes = name == "nodes_nm"
        invalid = values <= 0 if nodes else values < 0
        if np.any(invalid):
            at = tuple(int(i) for i in np.argwhere(invalid)[0])
            constraint = (
                "nodes_nm must be positive" if nodes else "weights must be nonnegative"
            )
            raise ValueError(f"{constraint}; {name}{list(at)} is {values[at].item()!r}")
        if not nodes:
            totals = values.sum(axis=1, dtype=np.float64)
            bad = np.flatnonzero(~np.isfinite(totals) | (totals <= 0))
            if bad.size:
                row = bad[0]
                raise ValueError(
                    "weights_nm must have a positive sum; "
                    f"the sum is {float(totals[row])!r} in row {row}"
                )
        for i, band in enumerate(bands):
            if band.width_nm:
                continue
            valid = (
                same_wavelength(values[i, 0], band.low_nm)
                if nodes
                else values[i, 0] == 1
            )
            if values.shape[1] != 1 or not valid:
                raise ValueError(
                    "a monochromatic band needs one node at its wavelength "
                    "with unit weight"
                )


@dataclass(frozen=True)
class SpectralRow:
    """Concrete wavelength rule for one band in the supplied node order.

    Attributes:
        band: Wavelength interval, or a line for an already integrated rate.
        wavelengths_nm: Real node wavelengths in nm, excluding padding.
        weights_nm: Integration weights in nm, or (1.0,) for a line.
        layout_digest: Layout identity of the one-band rule, None if handmade.
    """

    band: Band
    wavelengths_nm: tuple[float, ...]
    weights_nm: tuple[float, ...]
    layout_digest: str | None = None

    def __post_init__(self):
        """Freeze concrete host values and check the paired samples."""
        nodes = tuple(map(float, self.wavelengths_nm))
        weights = tuple(map(float, self.weights_nm))
        if not nodes or len(nodes) != len(weights):
            raise ValueError(
                "a spectral row needs equally many nonempty nodes and weights"
            )
        _check_spectral_values((self.band,), [nodes], [weights])
        object.__setattr__(self, "wavelengths_nm", nodes)
        object.__setattr__(self, "weights_nm", weights)

    @property
    def relative_weights(self) -> tuple[float, ...]:
        """Unit-sum fractions for averaging before applying source color."""
        total = sum(self.weights_nm)
        return tuple(weight / total for weight in self.weights_nm)


def _layout_digest(bands, pieces):
    """Identify exactly the selected bands and their static piece orders."""
    if pieces is None:
        return None
    edges = tuple((band.low_nm, band.high_nm) for band in bands)
    return hashlib.sha256(repr((edges, pieces)).encode()).hexdigest()


class Quadrature(eqx.Module):
    """Shared wavelength nodes of shape (W, Q) with one row of plain weights.

    Summed with values at the nodes, ``weights_nm`` integrate those values
    over each band, in value units times nm: each piece of a band carries
    Gauss-Legendre weights that sum to its width. The rule never depends on a
    source spectrum. A rough tabulated spectrum sampled at the nodes is
    integrated only as well as its samples represent it; declare its knots as
    breaks for an exact integral.

    ``pieces`` records the layout of a built rule: for each band a tuple of
    ``(low_nm, high_nm, order)``, one entry per piece between declared breaks.
    It is ``None`` for a rule constructed by hand. ``pieces`` and ``bands``
    are static, so ``layout_digest`` can be read inside a traced program.

    The record is built on the host; nodes and weights are JAX leaves. Build
    with x64 enabled for float64 leaves. Padding has zero weight and sits at
    the band center. A monochromatic channel carries one integrated rate with
    unit weight.

    Attributes:
        bands: Wavelength bands, one per row.
        nodes_nm: Node wavelengths in nm, shape (W, Q).
        weights_nm: Quadrature weights in nm, shape (W, Q); zero on padding.
        pieces: Per band, the ``(low_nm, high_nm, order)`` of each piece, or
            None for a rule constructed by hand.
        factor_nm: Breaks in nm of a factor that joins every table reduced here, such
            as the curve of a filter, or None. See :meth:`Reduction.through`.
        factor_degree: Polynomial degree of that factor between its breaks.
    """

    bands: tuple[Band, ...] = eqx.field(static=True)
    nodes_nm: jax.Array
    weights_nm: jax.Array
    pieces: tuple[tuple[tuple[float, float, int], ...], ...] | None = eqx.field(
        static=True
    )
    factor_nm: HostGrid | None = eqx.field(static=True)
    factor_degree: int = eqx.field(static=True)

    def __init__(
        self,
        bands,
        nodes_nm,
        weights_nm,
        pieces=None,
        factor_nm=None,
        factor_degree=0,
    ):
        """Store nodes, weights and, for a built rule, the piece layout.

        Args:
            bands: Wavelength bands, one per row of nodes.
            nodes_nm: Node wavelengths in nm, shape (W, Q).
            weights_nm: Weights in nm, shape (W, Q).
            pieces: Per band, the ``(low_nm, high_nm, order)`` of each piece, or
                None for a rule constructed by hand.
            factor_nm: Breaks of a factor that joins every table, or None. The nodes
                then need not be those of Gauss, and cannot be traced.
            factor_degree: Degree of the factor between its breaks.

        Raises:
            ValueError: If the tables are not rectangular, a concrete node or
                weight is not finite, a node is not positive, a weight is
                negative, a row lacks positive weight, or the
                pieces do not span their bands. The message names the first
                offending entry.
        """
        self.bands = tuple(bands)
        self.nodes_nm = jnp.asarray(nodes_nm)
        self.weights_nm = jnp.asarray(weights_nm)
        self.pieces = (
            None
            if pieces is None
            else tuple(
                tuple((float(lo), float(hi), index(n)) for lo, hi, n in row)
                for row in pieces
            )
        )
        self.factor_nm, self.factor_degree = factor_nm, index(factor_degree)

    def __check_init__(self):
        """Validate the rectangular tables, the weight signs and the layout."""
        shape = self.nodes_nm.shape
        if (
            not self.bands
            or self.nodes_nm.ndim != 2
            or shape[0] != len(self.bands)
            or not shape[1]
        ):
            raise ValueError(
                "each band must have a nonempty row of nodes, shape (W, Q)"
            )
        if self.weights_nm.shape != shape:
            raise ValueError("weights_nm must match nodes_nm, shape (W, Q)")
        _check_spectral_values(self.bands, self.nodes_nm, self.weights_nm)
        if self.pieces is not None and len(self.pieces) != len(self.bands):
            raise ValueError("pieces must hold one row per band")
        # A rule constructed by hand has no layout to check.
        for i, (band, row) in enumerate(
            zip(self.bands, self.pieces or (), strict=False)
        ):
            edges = [lo for lo, _, _ in row] + [row[-1][1]] if row else []
            joined = all(a[1] == b[0] for a, b in pairwise(row))
            if not edges or (edges[0], edges[-1]) != (band.low_nm, band.high_nm):
                raise ValueError("the pieces of a band must span it")
            if not joined or any(n < 1 for *_, n in row):
                raise ValueError("pieces must be contiguous with positive orders")
            count = sum(n for *_, n in row)
            if count > shape[1]:
                raise ValueError("the pieces of a band hold more nodes than Q")
            if count < shape[1] and not is_traced(self.weights_nm):
                if np.any(np.asarray(self.weights_nm)[i, count:] != 0):
                    raise ValueError("padding must have zero weight")

    @classmethod
    def build(
        cls,
        bands: Sequence[Band],
        *models: SpectralBreaks,
        order: int = 4,
        breaks_nm=(),
        field_lod=0.0,
        dtype=None,
    ) -> Self:
        """Build a Gauss-Legendre rule on each piece between declared breaks.

        Everything here is concrete host data.

        Declared breaks, from ``models`` and ``breaks_nm``, split a band into
        pieces. Breaks within :func:`merge_tolerance_nm` of each other are one
        break (the model's knot is kept over the one in ``breaks_nm``, and the
        smallest of several model knots), and a break within it of a band edge
        is dropped and the edge kept, so no break makes a piece narrower than
        the tolerance. The tolerance is fixed at float32 resolution in both
        precisions, so the layout does not depend on the x64 flag. Declare a
        break for any factor that is evaluated at the nodes and has a kink or a
        feature narrower than about the band width over ``order``; such a
        feature is otherwise integrated to a few percent at any practical
        order.

        The node count of a piece is set by the response it is read through.
        A pixel at separation s from the axis (in lambda/D at the band center
        c) sees the diffraction pattern slide across a piece from a to b by
        ``cycles = s * c * (1 / a - 1 / b)`` chromatic cycles. For a smooth
        response, the rings of a source at separation ``q`` are resolved
        everywhere with ``field_lod`` of the half-diagonal plus ``q``; on a
        tabulated product the extra nodes do not remove the floor set by how
        the pixels read the table. With ``field_lod`` the largest separation
        read, a piece that holds no cycles gets exactly ``order`` nodes;
        otherwise it gets
        ``max(order, 2 * ceil((order + NODES_PER_CYCLE * cycles) / 2))``.
        A ``field_lod`` of zero, the default, is right for a response read at
        one band-center separation for every node, and gives ``order`` nodes
        per piece.

        Args:
            bands: Wavelength bands to integrate over.
            *models: Models whose ``spectral_breaks_nm()`` are declared as breaks.
            order: Nodes per piece that holds no chromatic cycles.
            breaks_nm: Extra break wavelengths in nm.
            field_lod: Largest separation, in lambda/D at the band center, at which
                the response is read: a number, or one value per band.
            dtype: Real dtype for the nodes and weights. Defaults to construction
                precision.

        Returns:
            The Quadrature holding nodes, weights and the piece layout.
        """
        order = index(order)
        if order < 1:
            raise ValueError("order must be a positive integer")
        bands = tuple(bands)
        if not bands:
            raise ValueError("at least one band is required")
        if any(band.width_nm == 0 for band in bands):
            raise ValueError("use Quadrature.monochromatic for a zero-width band")
        breaks = _merge_breaks(spectral_breaks(*models), _break_array(breaks_nm))
        radii = _field_radii(bands, field_lod)
        pieces, rows = [], []
        for band, radius in zip(bands, radii, strict=True):
            inside = breaks[
                (breaks > band.low_nm)
                & (breaks < band.high_nm)
                & ~same_wavelength(breaks, band.low_nm)
                & ~same_wavelength(breaks, band.high_nm)
            ]
            edges = np.concatenate(([band.low_nm], inside, [band.high_nm]))
            layout, waves, weights = [], [], []
            for lo, hi in pairwise(edges):
                cycles = radius * band.center_nm * (1 / lo - 1 / hi)
                n = _piece_order(order, cycles)
                piece_nodes, piece_weights = gauss_legendre_cells((lo, hi), n)
                if np.any(np.diff(piece_nodes.astype(np.float32)) <= 0):
                    raise ValueError(
                        f"band {band.low_nm:g} to {band.high_nm:g} nm: the "
                        f"{n} nodes of the piece {float(lo)!r} to {float(hi)!r} "
                        "nm are not distinct at float32 resolution, so an "
                        "operator on them would be NaN. Merge breaks that "
                        "differ by rounding, widen the band, or lower the order."
                    )
                waves.append(piece_nodes)
                weights.append(piece_weights)
                layout.append((lo, hi, n))
            pieces.append(tuple(layout))
            rows.append((np.concatenate(waves), np.concatenate(weights)))

        q = max(wave.size for wave, _ in rows)
        waves = np.array([[band.center_nm] * q for band in bands])
        weights = np.zeros_like(waves)
        for i, (wave, weight) in enumerate(rows):
            waves[i, : wave.size] = wave
            weights[i, : wave.size] = weight
        return cls(
            bands,
            jnp.asarray(waves, dtype=dtype),
            jnp.asarray(weights, dtype=dtype),
            pieces,
        )

    @classmethod
    def monochromatic(cls, wavelength_nm: float) -> Self:
        """Select an already integrated rate at one wavelength, with unit weight.

        Args:
            wavelength_nm: Wavelength in nm.

        Returns:
            A one-band, one-node Quadrature with unit weight.
        """
        band = Band(wavelength_nm, wavelength_nm)
        return cls((band,), [[band.low_nm]], [[1.0]])

    @property
    def is_monochromatic(self) -> bool:
        """Whether this rule selects one already integrated spectral line."""
        return len(self.bands) == 1 and self.bands[0].width_nm == 0

    @property
    def real_counts(self) -> tuple[int, ...]:
        """Real prefix lengths, including inactive nodes with zero weight."""
        if self.pieces is None:
            return (self.nodes_nm.shape[1],) * len(self.bands)
        return tuple(sum(n for _, _, n in row) for row in self.pieces)

    def slots(self) -> np.ndarray:
        """Return row-local gather indices for real nodes and padding.

        Returns:
            Host int32 array (B, Q). Every real node keeps its index, even
            with zero weight. Padding repeats the first node of its own row.
        """
        columns = np.arange(self.nodes_nm.shape[1], dtype=np.int32)
        return np.where(columns < np.asarray(self.real_counts)[:, None], columns, 0)

    def row(self, band_index: int) -> SpectralRow:
        """Read one concrete band for an optical path, without padding.

        Args:
            band_index: Index in bands.

        Returns:
            Frozen host values in the same order as the corresponding planes.

        Raises:
            TypeError: If nodes or weights are traced.
        """
        if not is_concrete(self.nodes_nm, self.weights_nm):
            raise TypeError(
                "Quadrature.row requires concrete nodes and weights on the host"
            )
        count = self.real_counts[band_index]
        return SpectralRow(
            self.bands[band_index],
            tuple(np.asarray(self.nodes_nm)[band_index, :count]),
            tuple(np.asarray(self.weights_nm)[band_index, :count]),
            self.band(band_index).layout_digest,
        )

    def weights(self) -> jax.Array:
        """Return the (W, Q) weights in nm.

        Returns:
            Weights of shape (W, Q), in nm.
        """
        return self.weights_nm

    @property
    def active(self) -> jax.Array:
        """Boolean (W, Q) mask of nonzero weights, excluding padding."""
        return self.weights_nm != 0

    @property
    def digest(self) -> str:
        """Full 64-hex SHA-256 identity of the bands, nodes, weights and pieces.

        Every exact comparison and cache key uses this value. A hand-built rule
        and a built rule with equal numbers differ, and so do two layouts with
        equal numbers. Host-side only: the leaves must be concrete.

        Raises:
            TypeError: If a leaf is traced, that is, under ``jit``.
        """
        if not is_concrete(self):
            raise TypeError(
                "Quadrature.digest is host-only: build the rule on the host, "
                "outside jit, and read its digest there"
            )
        state = hashlib.sha256()
        for band in self.bands:
            state.update(np.array([band.low_nm, band.high_nm]).tobytes())
        state.update(np.asarray(self.nodes_nm, dtype=float).tobytes())
        state.update(np.asarray(self.weights_nm, dtype=float).tobytes())
        state.update(repr(self.pieces).encode())
        return state.hexdigest()

    @property
    def layout_digest(self) -> str | None:
        """Full 64-hex SHA-256 identity of the bands and pieces, or None.

        None marks a hand-made rule. Computed from static fields only, so it is
        available inside a traced program. It is the layout identity (see
        ``digest`` for the value identity) and is stamped as ``layout``.
        """
        digest = _layout_digest(self.bands, self.pieces)
        if digest is None or self.factor_nm is None:
            return digest
        # Such nodes do not follow from the pieces, so they are in the layout too.
        nodes = HostGrid(np.ravel(self.nodes_nm)).digest
        words = f"{digest} {nodes} {self.factor_nm.digest} {self.factor_degree}"
        return hashlib.sha256(words.encode()).hexdigest()

    def integrate(self, values: jax.Array) -> jax.Array:
        """Sum values of shape (W, Q, ...) with the weights into (W, ...).

        Values on padding are ignored, including NaN.

        Args:
            values: Values at the nodes, shape (W, Q, ...).

        Returns:
            The integral over each band, shape (W, ...).
        """
        values = jnp.asarray(values)
        if values.shape[:2] != self.nodes_nm.shape:
            raise ValueError("values must have leading shape (W, Q)")
        active = self.active.reshape(self.active.shape + (1,) * (values.ndim - 2))
        values = jnp.where(active, values, 0)
        return jnp.einsum("wq,wq...->w...", self.weights_nm, values)

    def mean(self, values: jax.Array) -> jax.Array:
        """Return the weighted mean over each positive-width band.

        The integral is divided by the sum of the weights, the band width.

        Args:
            values: Values at the nodes, shape (W, Q, ...).

        Returns:
            The weighted mean over each band, shape (W, ...).
        """
        if any(band.width_nm == 0 for band in self.bands):
            raise ValueError("a monochromatic integrated rate has no band-width mean")
        integral = self.integrate(values)
        total = self.weights_nm.sum(-1)
        return integral / total.reshape((-1,) + (1,) * (integral.ndim - 1))

    def band(self, i: int) -> Self:
        """Select a single band, preserving its row, padding, and wavelength axis.

        Args:
            i: Index of the band.

        Returns:
            A Quadrature holding only that band.
        """
        return type(self)(
            (self.bands[i],),
            self.nodes_nm[i][None],
            self.weights_nm[i][None],
            None if self.pieces is None else (self.pieces[i],),
            self.factor_nm,
            self.factor_degree,
        )


def digest_knots(knots_nm, method: str) -> str:
    """Return the knot digest of a tabulated spectrum: its method and its knots.

    The digest has the form ``"<method>:<hash>"``, with the hash of
    ``Knots.digest``. A table's ``knot_digest`` is this, computed from its
    static knots whenever it is read, so it can never go stale and a rule can
    be looked up for the table inside a traced program.

    Args:
        knots_nm: A ``Knots`` or ``ProductEdges``, or concrete table
            wavelengths in nm.
        method: Name of the interpolation between the knots, such as
            ``"linear"`` or ``"cubic"``; it must not contain a colon.

    Returns:
        The digest string.
    """
    if ":" in method:
        raise ValueError("the interpolation method name must not contain ':'")
    return f"{method}:{_as_grid(knots_nm).digest}"


@runtime_checkable
class SpectralTable(Protocol):
    """A tabulated source spectrum that a ``Reduction`` integrates exactly.

    The table is linear in its values through its own interpolant, so the
    integral of the source against each node's Lagrange polynomial is a fixed
    linear map of the values. The protocol carries what the host build needs:

    - ``knots``: the table's :class:`Knots`, a static field (or a property
      over static data, for a composite). The first and the last are the ends
      of the interval on which the table is defined. The values of the table
      are its leaves; the knots never are, so no fit can move them.
    - ``knot_digest``: ``digest_knots(knots, method)``, a property computed
      from the static knots and the name of the interpolation, never stored.
      Replacing the knots gives another digest, for which a built
      ``Resolution`` has no rule.
    - ``spectral_degree``: the polynomial degree of the source between knots
      (1 for a linear table, 3 for a cubic one, the sum for a product).

    ``spectral_breaks_nm()`` is not part of the contract: it is for sources
    that declare breaks without being tables. A table that also declares its
    knots as breaks returns ``knots.nm`` from it.

    Optionally, ``spectral_interpolant()`` returns the table's own
    interpolation as a function ``f(values, wavelength_nm)``, linear in the
    values of shape (T,). With it the build returns the ``"table"`` kind, which
    acts on the values; without it the ``"fine"`` kind, which acts on the
    source evaluated at ``Reduction.fine_nm``.

    Attributes:
        knots: The static knot grid.
        knot_digest: Digest of the knots and the interpolation method.
        spectral_degree: Polynomial degree of the source between knots.
    """

    knots: Knots
    knot_digest: str
    spectral_degree: int


def lagrange_basis(nodes: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Return the Lagrange basis on distinct host nodes, shape (nodes, points).

    Both vectors use the same interpolation coordinate. Each column
    gives the weights of the tabulated values at one requested point.
    """
    basis = np.ones((nodes.size, points.size))
    for i, node in enumerate(nodes):
        for other in np.delete(nodes, i):
            basis[i] *= (points - other) / (node - other)
    return basis


def _compose(interpolant, size, moments, points):
    """Per-piece matrices (moment @ interpolation) by transposing the interpolant.

    ``moments`` (P, Q, M) and ``points`` (P, M) are padded to common sizes.
    Returns, for each piece, the first table column it reads and its float64
    block over the columns from there to the last it reads.
    """

    def rows(moment, wave):
        # A VJP supplies primal values for interpolation branches that need them.
        _, pullback = jax.vjp(
            lambda values: moment @ interpolant(values, wave),
            jnp.zeros(size, dtype=moment.dtype),
        )
        return jax.vmap(lambda row: pullback(row)[0])(
            jnp.eye(moment.shape[0], dtype=moment.dtype)
        )

    compose = jax.jit(rows)

    def build(moments, points):
        blocks = []
        for moment, wave in zip(moments, points, strict=True):
            dense = np.asarray(compose(jnp.asarray(moment), jnp.asarray(wave)))
            used = np.flatnonzero(np.any(dense != 0, axis=0))
            first, last = (used[0], used[-1] + 1) if used.size else (0, 1)
            # A view would retain the entire operator until all pieces are packed.
            blocks.append((first, dense[:, first:last].copy()))
            del dense
        return blocks

    # The blocks are a host float64 table; the Reduction narrows them once.
    return host_build(build, moments, points, what="the quadrature operator")


# Host rules keyed by digests, never by array. Each entry holds the padded blocks
# of one operator (about n_pieces x n_nodes x block width float64: a few MB for a
# survey-size table, about 14 MB per grid at R = 1e6), so 32 entries hold about
# 450 MB in the extreme case.
_RULE_CACHE: dict = {}
_RULE_CACHE_SIZE = 32


class Reduction(eqx.Module):
    """Node-effective values of one tabulated source on one band rule.

    On a piece with nodes ``lambda_k``, weights ``w_k`` and Lagrange
    polynomials ``l_k``, a source ``phi`` has the node-effective value
    ``phibar_k = (1 / w_k) * integral of phi * l_k``. Summed with the weights
    and a response ``R`` at the nodes it gives the integral of ``phi * R`` over
    the piece, exactly for any ``R`` of degree below the piece's order and with
    no error from the source, however rough. A tabulated source is linear in
    its values, so ``phibar`` is a fixed linear map of them, built on the host
    from the nodes and the knots and never from a value.

    Three kinds, recorded in the static ``kind``:

    - ``"identity"``: every knot inside the bands is a piece edge (and no
      piece has fewer nodes than the source's degree), so a Gauss rule on each
      piece is already exact. ``apply`` takes the source at the
      nodes, (W, Q, ...).
    - ``"table"``: ``apply`` takes the table values, (T, ...), and applies one
      block per piece to the columns that piece reads.
    - ``"fine"``: ``apply`` takes the source evaluated at ``fine_nm``,
      (P, M, ...), for a source without ``spectral_interpolant()``, such as
      a product of two tables.

    Every kind returns (W, Q, ...) on the quadrature's nodes. A padded node
    copies the first real node of its band, so a ratio of two node rows stays
    finite there. The record belongs to one quadrature and one knot grid, named
    by the static ``layout_digest`` and ``knot_digest``; build it with
    ``Reduction.build`` or, for a set of tables, ``Resolution.build``.

    Attributes:
        layout_digest: ``layout_digest`` of the quadrature the record was built for.
        knot_digest: Digest of the knot grid the record was built for.
        kind: ``"identity"``, ``"table"`` or ``"fine"``.
        slots: Static (W, Q) index of each node into the per-piece values
            (into the node values for the identity kind).
        blocks: Per-piece matrices, (P, Q_max, T_max) for the table kind and
            (P, Q_max, M_max) for the fine kind; None for the identity kind.
        columns: Table columns each piece reads, (P, T_max); table kind only.
        fine_nm: Wavelengths in nm where the fine kind reads the source,
            (P, M_max); fine kind only.
        n_knots: Number of table values the table kind takes.
    """

    layout_digest: str = eqx.field(static=True)
    knot_digest: str = eqx.field(static=True)
    kind: str = eqx.field(static=True)
    slots: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    blocks: jax.Array | None = None
    columns: jax.Array | None = None
    fine_nm: jax.Array | None = None
    n_knots: int = eqx.field(static=True, default=0)

    def __check_init__(self):
        """Require arrays that match the kind."""
        arrays = {
            "identity": (False, False, False),
            "table": (True, True, False),
            "fine": (True, False, True),
        }
        if self.kind not in arrays:
            raise ValueError("kind must be 'identity', 'table' or 'fine'")
        present = tuple(
            x is not None for x in (self.blocks, self.columns, self.fine_nm)
        )
        if present != arrays[self.kind]:
            raise ValueError(f"the {self.kind!r} kind holds the wrong arrays")

    @classmethod
    def build(
        cls,
        quadrature: Quadrature,
        knots_nm,
        *,
        degree: int,
        interpolant=None,
        knot_digest: str | None = None,
    ) -> Self:
        """Build the operator of one table grid on a built quadrature, on the host.

        Runs in float64 on concrete data and refuses tracers. Every piece of
        every band must lie inside the table, from its first knot to its last;
        a piece outside it, or one that straddles its end, is refused, because
        the table says nothing there. An end within :func:`merge_tolerance_nm`
        of the piece's edge is at the edge. End the band at the table end, or
        load the table over the band.

        A knot within the tolerance of a piece edge is that edge only when
        ``(d / h) ** 2 <= 1e-12``, with ``d`` its distance from the edge and
        ``h`` the smaller of the table's two knot spacings beside it; the
        error of treating it so is then below 1e-12 of the cells it touches.
        Otherwise it stays an interior knot and its cell edges are the true
        knots, which is exact. A fine table (a line-by-line spectrum) that
        meets another grid's knot within the tolerance therefore loses the
        identity kind for an exact rule. That costs build time, memory and
        source evaluations, not accuracy: for a table of resolving power
        1.5e5 over one 50 nm band (15,806 knots), the build takes 1.65 s
        against 0.35 s, the operator holds 1.9 MB (x32) or 3.8 MB (x64)
        against none, and a read evaluates the source 1.5 times as often.

        The moments use ``ceil((order + degree) / 2)`` Gauss points on every
        cell between knots, which is exact for a source of polynomial degree
        ``degree`` between knots. Where every knot is a piece edge and no piece
        has fewer nodes than ``degree``, the Gauss rule of each piece is
        already exact and the build returns the identity kind. With
        ``interpolant`` the moments are composed with the interpolation by
        transposing that function, so the scheme is never restated here.

        Args:
            quadrature: A rule from ``Quadrature.build`` (its ``pieces`` set).
            knots_nm: The table's ``Knots``, or concrete table wavelengths in nm.
            degree: Polynomial degree of the source between knots.
            interpolant: The source's interpolation ``f(values, wavelength_nm)``,
                linear in values of shape (T,); None for the fine kind.
            knot_digest: Digest of the knots and the name of the interpolation, under
                which the operator is kept for the next call; ``digest_knots(knots_nm,
                f"degree {degree}")`` when None, which names no ``interpolant``, so
                with one it is built anew each time.

        Returns:
            The Reduction for this quadrature and knot grid.
        """
        if quadrature.pieces is None:
            raise ValueError(
                "a hand-made quadrature has no piece layout; build it with "
                "Quadrature.build"
            )
        if not is_concrete(quadrature.nodes_nm, quadrature.weights_nm):
            raise TypeError("build the operator on the host, outside any trace")
        degree = index(degree)
        if degree < 0:
            raise ValueError("degree must be a nonnegative integer")
        grid = _as_grid(knots_nm)
        knots = grid.values
        known = knot_digest is not None or interpolant is None
        if knot_digest is None:
            knot_digest = digest_knots(grid, f"degree {degree}")
        all_nodes = np.asarray(quadrature.nodes_nm, dtype=float)
        all_weights = np.asarray(quadrature.weights_nm)
        for w, (band, row) in enumerate(
            zip(quadrature.bands, quadrature.pieces, strict=True)
        ):
            first = 0
            for lo, hi, n in row:
                if np.any(all_weights[w, first : first + n] <= 0):
                    raise ValueError(
                        "a reduction needs positive weights on every real node"
                    )
                piece_nodes = all_nodes[w, first : first + n]
                first += n
                # Quadrature.build makes no such piece; a hand-made rule can.
                if (
                    hi <= lo
                    or same_wavelength(lo, hi)
                    or np.any(np.diff(piece_nodes) <= 0)
                ):
                    raise ValueError(
                        f"band {band.low_nm:g} to {band.high_nm:g} nm: the piece "
                        f"{lo!r} to {hi!r} nm is narrower than the wavelength "
                        f"tolerance of {float(merge_tolerance_nm(hi)):.3g} nm or "
                        "its nodes are not distinct, so the operator would be "
                        "NaN. Merge breaks that differ by rounding."
                    )
                before = lo < knots[0] and not same_wavelength(lo, knots[0])
                after = hi > knots[-1] and not same_wavelength(hi, knots[-1])
                if before or after:
                    word, end = ("begins", knots[0]) if before else ("ends", knots[-1])
                    # Shortest round-trip digits, so a one-ULP overrun reads as one.
                    raise ValueError(
                        f"band {float(band.low_nm)!r} to {float(band.high_nm)!r} "
                        f"nm: the piece {float(lo)!r} to {float(hi)!r} nm leaves "
                        f"the table, which {word} at {float(end)!r} nm. End the "
                        "band at the table end, or load the table over the band."
                    )
        key = (
            quadrature.layout_digest,
            quadrature.digest,
            knot_digest,
            degree,
            interpolant is not None,
            quadrature.nodes_nm.dtype.name,
        )
        cached = _RULE_CACHE.get(key) if known else None
        if cached is None:
            cached = _build_arrays(quadrature, grid, degree, interpolant)
            if known:
                if len(_RULE_CACHE) >= _RULE_CACHE_SIZE:
                    _RULE_CACHE.pop(next(iter(_RULE_CACHE)))
                _RULE_CACHE[key] = cached
        kind, slots, arrays = cached
        # Leaves follow the configured precision, like the quadrature's own.
        return cls(
            quadrature.layout_digest,
            knot_digest,
            kind,
            slots,
            **{name: jnp.asarray(value) for name, value in arrays.items()},
            n_knots=knots.size if kind == "table" else 0,
        )

    def through(self, factor) -> "Reduction":
        """Return the operator for light that has passed a factor.

        ``apply`` then gives the value at each node that light has per unit of the
        factor: ``sum(moment * factor * source) / sum(moment * factor)``. For a flat
        source that is the source, whatever the factor.

        Args:
            factor: Function of wavelength in nm, a polynomial between the breaks
                ``factor_nm`` of the quadrature. Its values may be traced.

        Returns:
            An operator of the fine kind. A node that gets nothing gives zero, and one
            whose factor is not a number gives none. A node where light of both signs
            cancels, as that of a narrow filter around the place where its polynomial
            changes sign, gives NaN: put the nodes where the filter is
            (:meth:`~optixstuff.light.BandRule.following`).
        """
        blocks = self.blocks * factor(self.fine_nm)[:, None, :]
        whole = blocks.sum(axis=-1, keepdims=True)
        size = jnp.abs(blocks).sum(axis=-1, keepdims=True)
        dark = size <= _DARK * jnp.max(size)
        lost = ~dark & (jnp.abs(whole) <= _DARK * size)
        whole = jnp.where(lost, jnp.nan, jnp.where(dark, 1.0, whole))
        blocks = jnp.where(dark, 0.0, blocks / whole)
        return eqx.tree_at(lambda rule: rule.blocks, self, blocks)

    @property
    def nbytes(self) -> int:
        """Bytes held by the operator's arrays."""
        return sum(
            x.nbytes for x in (self.blocks, self.columns, self.fine_nm) if x is not None
        )

    def apply(self, values: jax.Array) -> jax.Array:
        """Return node-effective values, (W, Q, ...), from the source's values.

        Args:
            values: The source in the form the kind takes: at the quadrature's
                nodes, (W, Q, ...), for the identity kind; the table values,
                (T, ...), for the table kind; at ``fine_nm``, (P, M, ...), for the
                fine kind. Trailing axes are carried through.

        Returns:
            Node-effective values on the quadrature's nodes, (W, Q, ...).
        """
        values = jnp.asarray(values)
        slots = jnp.asarray(self.slots)
        if self.kind == "identity":
            if values.shape[:2] != slots.shape:
                raise ValueError(f"values must have leading shape {slots.shape}")
            flat = values.reshape((math.prod(values.shape[:2]), *values.shape[2:]))
            return flat[slots]
        if self.kind == "table":
            if values.shape[:1] != (self.n_knots,):
                raise ValueError(f"values must have leading shape ({self.n_knots},)")
            per_piece = jnp.einsum(
                "pqt,pt...->pq...", self.blocks, values[self.columns]
            )
        else:
            if values.shape[:2] != self.fine_nm.shape:
                raise ValueError(f"values must have leading shape {self.fine_nm.shape}")
            per_piece = jnp.einsum("pqm,pm...->pq...", self.blocks, values)
        # A size of -1 cannot be worked out where another is zero, as without a planet.
        flat = per_piece.reshape((math.prod(per_piece.shape[:2]), *per_piece.shape[2:]))
        return flat[slots]


_NARROW = 0.1  # tol: algorithm, cell over the finest detail of the nodes' polynomials
_DARK = 1e-12  # tol: algorithm, share of the light under which a node gets none
EDGE_GUARD = 1e-12  # tol: algorithm, 1e-12 dimensionless squared gap ratio
"""Largest ``(d / h) ** 2`` at which a knot near a piece edge counts as the edge."""


def _interior_knots(knots, lo, hi):
    """Knots strictly inside a piece, less those that count as its edges.

    A knot within the merge tolerance of an edge counts as that edge when
    ``(d / h) ** 2 <= EDGE_GUARD``, with ``d`` its distance from the edge and
    ``h`` the smaller of the table's knot spacings beside it. The test is
    geometric, so it needs no table values and is the same in both precisions.
    """
    start = np.searchsorted(knots, lo, side="right")
    stop = np.searchsorted(knots, hi, side="left")
    inside = knots[start:stop]
    edge = np.where(np.abs(inside - lo) <= np.abs(hi - inside), lo, hi)
    near = same_wavelength(inside, edge)
    if not near.any():
        return inside
    # A neighbor just outside the piece still sets the local knot spacing.
    index = start + np.flatnonzero(near)
    values = knots[index]
    left = np.where(index > 0, values - knots[np.maximum(index - 1, 0)], np.inf)
    right = np.where(
        index + 1 < knots.size,
        knots[np.minimum(index + 1, knots.size - 1)] - values,
        np.inf,
    )
    ratio = np.abs(values - edge[near]) / np.minimum(left, right)
    keep = np.ones(inside.size, dtype=bool)
    keep[near] = ratio**2 > EDGE_GUARD
    return inside[keep]


def _points_in_cells(edges, n, degree):
    """Points and weights that integrate a table times a polynomial of ``n`` nodes.

    Exact is ``ceil((n + degree) / 2)`` points in each cell. Over a narrow cell the
    polynomial is a parabola to 1e-9, and then the points for that are enough.
    """
    full, few = math.ceil((n + degree) / 2), math.ceil((degree + 3) / 2)
    # Toward its ends a polynomial of degree n changes over 1 / n^2 of the piece.
    narrow = np.diff(edges) * n**2 < _NARROW * (edges[-1] - edges[0])
    if few >= full or not narrow.any():
        return gauss_legendre_cells(edges, full)
    parts = []
    for order, cells in ((few, narrow), (full, ~narrow)):
        unit, weight = _legendre_rule(order)
        low, width = edges[:-1][cells, None], np.diff(edges)[cells, None]
        parts.append(((low + width * (unit + 1) / 2).ravel(), width * weight / 2))
    (x, w), (more_x, more_w) = parts
    return np.concatenate((x, more_x)), np.concatenate((w.ravel(), more_w.ravel()))


def _build_arrays(quadrature, grid, degree, interpolant):
    """Host arrays of a Reduction: its kind, its slots and its padded blocks."""
    knots = _as_grid(grid).values
    nodes = np.asarray(quadrature.nodes_nm, dtype=float)
    weights = np.asarray(quadrature.weights_nm, dtype=float)
    n_bands, n_nodes = nodes.shape
    degree = degree + quadrature.factor_degree
    identity = quadrature.factor_nm is None
    pieces = []  # (band, first node, nodes, weights, cell edges)
    for w, row in enumerate(quadrature.pieces):
        start = 0
        for lo, hi, n in row:
            inside = _interior_knots(knots, lo, hi)
            if quadrature.factor_nm is not None:
                more = quadrature.factor_nm.values
                inside = np.union1d(inside, more[(more > lo) & (more < hi)])
            # Gauss on a piece is exact for the source times a response of
            # degree n - 1 only while the source's degree is at most n.
            identity &= inside.size == 0 and degree <= n
            stop = start + n
            edges = np.concatenate(([lo], inside, [hi]))
            pieces.append(
                (w, start, nodes[w, start:stop], weights[w, start:stop], edges)
            )
            start = stop
    local = quadrature.slots()
    if identity:
        slots = np.arange(n_bands)[:, None] * n_nodes + local
        return "identity", _tuple(slots), {}
    q_max = max(p[2].size for p in pieces)
    moments, points = [], []
    for _, _, piece_nodes, piece_weights, edges in pieces:
        n = piece_nodes.size
        if quadrature.factor_nm is None:
            x, wx = gauss_legendre_cells(edges, math.ceil((n + degree) / 2))
        else:
            x, wx = _points_in_cells(edges, n, degree)
        moments.append(lagrange_basis(piece_nodes, x) * wx / piece_weights[:, None])
        points.append(x)
    m_max = max(x.size for x in points)
    blocks = np.zeros((len(pieces), q_max, m_max))
    fine = np.empty((len(pieces), m_max))
    for p, (moment, x) in enumerate(zip(moments, points, strict=True)):
        blocks[p, : moment.shape[0], : x.size] = moment
        fine[p, : x.size] = x
        fine[p, x.size :] = x[0]
    piece_of = {}
    for p, (w, start, piece_nodes, *_) in enumerate(pieces):
        for r in range(piece_nodes.size):
            piece_of[w, start + r] = p * q_max + r
    slots = [[piece_of[w, j] for j in local[w]] for w in range(n_bands)]
    if interpolant is None or quadrature.factor_nm is not None:
        return "fine", _tuple(slots), {"blocks": blocks, "fine_nm": fine}
    composed = _compose(interpolant, knots.size, blocks, fine)
    t_max = max(block.shape[1] for _, block in composed)
    table_blocks = np.zeros((len(pieces), q_max, t_max))
    columns = np.zeros((len(pieces), t_max), dtype=int)
    for p, (first, block) in enumerate(composed):
        table_blocks[p, :, : block.shape[1]] = block
        columns[p] = np.clip(first + np.arange(t_max), 0, knots.size - 1)
    return "table", _tuple(slots), {"blocks": table_blocks, "columns": columns}


def _table_grid(table, name):
    """Static knots and digest of a table."""
    knots = table.knots
    if not isinstance(knots, Knots | ProductEdges):
        raise TypeError(
            f"{name} holds its knots as {type(knots).__name__}; a SpectralTable "
            "holds a static Knots (a product table, ProductEdges)"
        )
    return knots, table.knot_digest


def _tuple(rows):
    return tuple(tuple(int(x) for x in row) for row in rows)


class ProductKey(NamedTuple):
    """Static identity of a product of spectral factors.

    Attributes:
        model_digest: Full knot digest of the tabulated model.
        star_digest: Full stellar knot digest, or "smooth".
        degree: Combined polynomial degree between merged knots.
    """

    model_digest: str
    star_digest: str
    degree: int


class Resolution(eqx.Module):
    """The ``Reduction`` of every tabulated source an exposure or term reads.

    One rule per pair of a quadrature and a table grid, found by the two
    static digests, so a source cannot be integrated by an operator built for
    another table or another layout. ``quadratures`` lists the rules it was
    built for: the exposure's own, then any auxiliary one (such as the
    calibration band of a disk). ``Resolution()`` is empty.

    A rule belongs to the full quadrature: ``Quadrature.band(i)`` has its own
    layout digest and no rule. A route that works band by band computes the
    node values once on the full rule and carries the rows of each band.

    Attributes:
        quadratures: The quadratures the rules were built for.
        keys: Static ``(layout_digest, knot_digest)`` of each rule.
        rules: The Reductions, in the order of ``keys``.
        product_slots: Static (layout, product key, rule index) links.
    """

    quadratures: tuple[Quadrature, ...] = ()
    keys: tuple[tuple[str, str], ...] = eqx.field(static=True, default=())
    rules: tuple[Reduction, ...] = ()
    product_slots: tuple[tuple[str, ProductKey, int], ...] = eqx.field(
        static=True, default=()
    )

    def __check_init__(self):
        """Require one rule per key, and keys that name their rule."""
        if len(self.keys) != len(self.rules):
            raise ValueError("a Resolution needs one rule per key")
        for (layout, knots), rule in zip(self.keys, self.rules, strict=True):
            if (rule.layout_digest, rule.knot_digest) != (layout, knots):
                raise ValueError("each key must be the digests of its rule")

        seen = {}
        for quadrature in self.quadratures:
            layout = quadrature.layout_digest
            if layout is None or not is_concrete(
                quadrature.nodes_nm, quadrature.weights_nm
            ):
                continue
            digest = quadrature.digest
            if seen.setdefault(layout, digest) != digest:
                raise ValueError(
                    "two quadratures share a layout but differ in nodes or "
                    "weights; a rule is found by the layout, so build one "
                    "Resolution for each"
                )
        links = {}
        for layout, product, slot in self.product_slots:
            if not isinstance(product, ProductKey):
                raise TypeError("product_key must be a ProductKey")
            if not 0 <= slot < len(self.rules) or self.keys[slot][0] != layout:
                raise ValueError("a product slot must point to a rule on its layout")
            if links.setdefault((layout, product), slot) != slot:
                raise ValueError("conflicting rules for one spectral product")

    @classmethod
    def merge(cls, *resolutions: "Resolution") -> Self:
        """Combine independently built rules without extending table domains.

        Args:
            *resolutions: Host resolutions in read order.

        Returns:
            All quadratures in order and the first rule for each distinct key.
            Product slots refer to the corresponding merged rules.

        Raises:
            ValueError: If one layout has conflicting quadrature values or
                one product key names different rules on the same layout.
        """
        quadratures = []
        slots = {}
        rules = []
        products = []
        for resolution in resolutions:
            quadratures.extend(resolution.quadratures)
            for key, rule in zip(resolution.keys, resolution.rules, strict=True):
                if key not in slots:
                    slots[key] = len(rules)
                    rules.append(rule)
            for layout, product, slot in resolution.product_slots:
                products.append((layout, product, slots[resolution.keys[slot]]))
        return cls(
            tuple(quadratures),
            tuple(slots),
            tuple(rules),
            tuple(dict.fromkeys(products)),
        )

    @classmethod
    def build(
        cls, quadratures: Quadrature | Sequence[Quadrature], *tables: SpectralTable
    ) -> Self:
        """Build one rule per pair of a quadrature and a table, on the host.

        Reads each table's static knots. Rules are cached on the digests, so a
        runner that builds an exposure per roll pays for each operator once.
        Tables that share a knot grid share a rule.

        Args:
            quadratures: The exposure's quadrature, or a sequence of quadratures
                (the exposure's first, then any auxiliary one).
            *tables: Tabulated sources implementing ``SpectralTable``. A
                product may also declare a static ``product_key`` (ProductKey)
                alongside its full merged-grid knot digest.

        Returns:
            The Resolution holding every rule.
        """
        if isinstance(quadratures, Quadrature):
            quadratures = (quadratures,)
        quadratures = tuple(quadratures)
        slots = {}
        rules = []
        products = []
        for table in tables:
            name = type(table).__name__
            if not isinstance(table, SpectralTable):
                raise TypeError(f"{name} does not implement SpectralTable")
            knots, digest = _table_grid(table, name)
            product = getattr(table, "product_key", None)
            if product is not None and not isinstance(product, ProductKey):
                raise TypeError("product_key must be a ProductKey")
            if product is not None and product.degree != table.spectral_degree:
                raise ValueError("product degree must match the table degree")
            get = getattr(table, "spectral_interpolant", None)
            interpolant = get() if callable(get) else None
            for quadrature in quadratures:
                key = (quadrature.layout_digest, digest)
                slot = slots.setdefault(key, len(rules))
                if product is not None:
                    products.append((key[0], product, slot))
                if slot < len(rules):
                    continue
                try:
                    rule = Reduction.build(
                        quadrature,
                        knots,
                        degree=table.spectral_degree,
                        interpolant=interpolant,
                        knot_digest=digest,
                    )
                except ValueError as error:
                    raise ValueError(f"{name}: {error}") from None
                rules.append(rule)
        return cls(
            quadratures, tuple(slots), tuple(rules), tuple(dict.fromkeys(products))
        )

    def _check_nodes(self, quadrature, layout):
        """Refuse a concrete quadrature that is not the one the rule was built for."""
        if not is_concrete(quadrature.nodes_nm, quadrature.weights_nm):
            return
        for built in self.quadratures:
            if (
                built.layout_digest == layout
                and is_concrete(built.nodes_nm, built.weights_nm)
                and built.digest != quadrature.digest
            ):
                raise LookupError(
                    "this quadrature has the layout of the one the rule was "
                    "built for but other nodes or weights; build the "
                    "Resolution again over it"
                )

    def product_rule(
        self, quadrature: Quadrature, product_key: ProductKey
    ) -> Reduction:
        """Read the precomputed rule of two factors without rebuilding edges.

        Args:
            quadrature: The full quadrature checked on the host before tracing.
            product_key: Both live factor identities and their combined degree.

        Returns:
            The rule on this layout for exactly this product.

        Raises:
            LookupError: If the product was not built on these nodes and weights.
        """
        if not isinstance(product_key, ProductKey):
            raise TypeError("product_key must be a ProductKey")
        layout = quadrature.layout_digest
        for built_layout, key, slot in self.product_slots:
            if built_layout == layout and key == product_key:
                self._check_nodes(quadrature, layout)
                return self.rules[slot]
        raise LookupError("no rule for this product on this quadrature")

    def rule(self, quadrature: Quadrature, table: SpectralTable) -> Reduction:
        """Return the rule of a table on a quadrature, found by static digests.

        Works inside a traced program, since both digests are static, and
        raises at trace time when there is no rule.

        Args:
            quadrature: The quadrature whose nodes the values are wanted on.
            table: The tabulated source.

        Returns:
            The Reduction built for that pair.
        """
        layout = quadrature.layout_digest
        if layout is None:
            raise LookupError(
                "a hand-made quadrature has no piece layout and no rule; build "
                "it with Quadrature.build"
            )
        digest = getattr(table, "knot_digest", None)
        name = type(table).__name__
        if digest is None:
            raise LookupError(f"{name} declares no knots and has no rule")
        for key, rule in zip(self.keys, self.rules, strict=True):
            if key == (layout, digest):
                self._check_nodes(quadrature, layout)
                return rule
        raise LookupError(
            f"no rule for {name} on this quadrature: build the Resolution with "
            "Resolution.build over this quadrature and the table. A band slice "
            "has no rule of its own; carry the rows of the full rule's values"
        )
