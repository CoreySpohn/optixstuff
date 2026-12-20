"""Calibration domains and latent corrections with certified scope."""

import abc
import math
from collections.abc import Mapping
from dataclasses import dataclass
from operator import index
from typing import TYPE_CHECKING, Literal, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, as_leaf, is_data, is_traced, require_range
from hwoutils.precision import float_dtype
from hwoutils.provenance import (
    UNKNOWN,
    StampMismatchError,
    Stamps,
    check_stamps,
    stamp_tree,
    stamp_value,
)
from jax.typing import ArrayLike
from jaxtyping import Array
from scipy.spatial import ConvexHull, QhullError

from optixstuff.grids import PixelGrid
from optixstuff.observation import Observation
from optixstuff.spectral import Band

if TYPE_CHECKING:
    from optixstuff.observatory import SelectedInstrument

MIN_FOLDS = 3
UNIT_RMS_TOLERANCE = 1e-6  # tol: algorithm, 1e-6 on an RMS computed in float64


class CalibrationDomain(eqx.Module):
    """A calibrated region in the affine span of the training conditions.

    Attributes:
        names: Coordinate names with units, in column order.
        scale: Positive raw-unit scales, shape (d,).
        origin: Raw-unit affine origin, shape (d,).
        span: Orthonormal columns in scaled coordinates, shape (d, k).
        normals: Facet normals in span coordinates, shape (f, k).
        offsets: Inclusive facet bounds, including the margin, shape (f,).
        off_span_tolerance: Positive residual distance allowed in scaled units.
        margin: Hull growth per coordinate in scaled units, shape (d,).
        training_points: Training coordinates in raw units, shape (n, d).
        zero_point: Digest defining any stellar-rate coordinate.
    """

    names: tuple[str, ...] = eqx.field(static=True, converter=tuple)
    scale: Array = eqx.field(converter=as_float_leaf)
    origin: Array = eqx.field(converter=as_float_leaf)
    span: Array = eqx.field(converter=as_float_leaf)
    normals: Array = eqx.field(converter=as_float_leaf)
    offsets: Array = eqx.field(converter=as_float_leaf)
    off_span_tolerance: Array = eqx.field(converter=as_float_leaf)
    margin: Array = eqx.field(converter=as_float_leaf)
    training_points: Array = eqx.field(converter=as_float_leaf)
    zero_point: str = eqx.field(static=True, default="")

    def __check_init__(self):
        """Check compatible geometry, finite coordinates and calibration identity."""
        d = len(self.names)
        if any("stellar_rate" in name for name in self.names):
            if not self.zero_point:
                raise ValueError("stellar_rate coordinates require a zero_point")
        if self.span.ndim != 2 or self.span.shape[0] != d or self.span.shape[1] > d:
            raise ValueError("span must have shape (d, k) with k <= d")
        if self.normals.ndim != 2 or self.normals.shape[1] != self.span.shape[1]:
            raise ValueError("normals must have shape (f, k)")
        if self.span.shape[1] and self.normals.shape[0] <= self.span.shape[1]:
            raise ValueError("a bounded hull of rank k needs at least k + 1 facets")
        if self.training_points.ndim != 2 or self.training_points.shape[1] != d:
            raise ValueError("training_points must have shape (n, d)")
        shapes = {
            "scale": (d,),
            "origin": (d,),
            "offsets": self.normals.shape[:1],
            "off_span_tolerance": (),
            "margin": (d,),
        }
        for name, shape in shapes.items():
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
        require_range("scale", self.scale, 0.0, open_low=True)
        require_range("margin", self.margin, 0.0)
        require_range("off_span_tolerance", self.off_span_tolerance, 0.0, open_low=True)
        for name in ("origin", "span", "normals", "offsets", "training_points"):
            require_range(name, getattr(self, name))

    @classmethod
    def from_points(
        cls, points, *, names, scale, margin, off_span_tolerance, zero_point=""
    ) -> "CalibrationDomain":
        """Fit a margin-grown hull on the host in float64.

        Args:
            points: Training coordinates in raw units, shape (n, d), n >= 1.
            names: Coordinate names with units, in column order.
            scale: Positive raw-unit scale per coordinate, shape (d,).
            margin: Growth per coordinate in scaled units, shape (d,).
            off_span_tolerance: Positive distance limit and singular-value cutoff in
                scaled units.
            zero_point: Digest defining any stellar-rate coordinate.

        Returns:
            Domain at the active construction precision.

        Raises:
            ValueError: If inputs have invalid shapes or values, the hull
                cannot be fit, a stellar-rate coordinate lacks its zero point,
                or the construction precision cannot resolve a coordinate's
                spread or, for a domain of lower rank than its dimension, its
                scale against the tolerance.
        """
        names = tuple(names)
        points = _training_array(points, names)
        if not len(points):
            raise ValueError(
                "a calibration domain requires at least one training point"
            )
        scale, tolerance = _domain_scales(scale, off_span_tolerance, len(names))
        margin = np.asarray(margin, dtype=np.float64)
        if margin.shape != scale.shape:
            raise ValueError("margin must have one entry per coordinate")
        require_range("margin", margin, 0.0)

        origin, span, normals, offsets = _fit_hull(points, scale, tolerance)
        _check_resolution(points, names, scale, tolerance, span.shape[1])
        # Narrowing raw coordinates before centering may shift a training face.
        dtype = float_dtype()
        scaled = (points.astype(dtype) - origin.astype(dtype)) / scale.astype(dtype)
        projected = (scaled @ span.astype(dtype)) @ normals.astype(dtype).T
        offsets = np.maximum(offsets, projected.max(axis=0))
        offsets = offsets + np.abs(normals @ span.T) @ margin
        domain = cls(
            names,
            scale,
            origin,
            span,
            normals,
            offsets,
            tolerance,
            margin,
            points,
            zero_point=zero_point,
        )
        if names and not bool(jnp.all(domain.contains(domain.training_points))):
            raise ValueError(
                "the construction precision cannot represent the training points "
                "inside their own domain; use float64 or a larger off_span_tolerance"
            )
        return domain

    def contains(self, point: ArrayLike | Mapping[str, ArrayLike]) -> Array:
        """Test membership, including the boundary, without host value checks.

        A rank-zero domain uses the margin box around each training point
        and measures off-span distance beyond the margin in each coordinate.

        Args:
            point: Array with final axis d, or a coordinate mapping with
                broadcastable values.

        Returns:
            Boolean membership for each point, over its leading axes.

        Raises:
            ValueError: If a named coordinate is missing or the array lacks
                the required final axis.
        """
        if not self.names:
            shape = () if isinstance(point, Mapping) else jnp.shape(point)[:-1]
            return jnp.ones(shape, dtype=bool)
        point = _point_array(point, self.names, xp=jnp)
        rank_zero = self.span.shape[1] == 0
        if rank_zero:
            point = point.astype(jnp.result_type(self.training_points, self.scale))
        inside = _contains_scaled(
            (point - self.origin) / self.scale,
            self.span,
            self.normals,
            self.offsets,
            self.off_span_tolerance,
            xp=jnp,
            margin=self.margin,
        )
        if rank_zero:
            inside &= _within_training_margin(
                point, self.training_points, self.scale, self.margin, xp=jnp
            )
        return inside

    def contains_training(self, point: ArrayLike | Mapping[str, ArrayLike]) -> Array:
        """Test membership in the margin boxes around the training points alone.

        This is the coverage of a certificate that does not license
        interpolation.

        Args:
            point: Array with final axis d, or a coordinate mapping with
                broadcastable values.

        Returns:
            Boolean membership for each point, over its leading axes.

        Raises:
            ValueError: If a named coordinate is missing or the array lacks
                the required final axis.
        """
        if not self.names:
            shape = () if isinstance(point, Mapping) else jnp.shape(point)[:-1]
            return jnp.ones(shape, dtype=bool)
        point = _point_array(point, self.names, xp=jnp)
        point = point.astype(jnp.result_type(self.training_points, self.scale))
        return jnp.all(jnp.isfinite(point), axis=-1) & _within_training_margin(
            point, self.training_points, self.scale, self.margin, xp=jnp
        )

    @property
    def digest(self) -> str:
        """Return the provenance digest of the geometry and coordinate metadata."""
        return stamp_tree(self, label="calibration_domain")


def _training_array(points, names):
    """Read a finite host matrix with one column per coordinate."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != len(names):
        raise ValueError("points must have shape (n, d), with d coordinate names")
    require_range("points", points)
    return points


def _domain_scales(scale, tolerance, d):
    """Read the coordinate scales and singular-value cutoff on the host."""
    scale = np.asarray(scale, dtype=np.float64)
    tolerance = np.asarray(tolerance, dtype=np.float64)
    if scale.shape != (d,) or tolerance.shape != ():
        raise ValueError(
            "scale must have shape (d,) and off_span_tolerance must be scalar"
        )
    require_range("scale", scale, 0.0, open_low=True)
    require_range("off_span_tolerance", tolerance, 0.0, open_low=True)
    return scale, tolerance


def _check_resolution(points, names, scale, tolerance, rank):
    """Refuse geometry the construction precision cannot represent.

    A coordinate near magnitude m is known to a few units in the last place
    of m. A nonzero spread below that is rounding, and a scaled resolution
    above the off-span tolerance makes the residual test meaningless.
    """
    magnitude = np.max(np.abs(points), axis=0).astype(float_dtype())
    resolution = 4 * np.spacing(magnitude).astype(np.float64)
    spread = np.ptp(points, axis=0)
    for name, step, width in zip(names, resolution, spread, strict=True):
        if 0 < width < step:
            raise ValueError(
                f"the spread of {name} is {width:.3g}, below the {step:.3g} the "
                "construction precision can resolve there; use float64 or "
                "recenter the coordinate"
            )
    if rank < len(names):
        scaled = resolution / scale
        if np.any(scaled > tolerance):
            name = names[int(np.argmax(scaled))]
            raise ValueError(
                f"the construction precision cannot resolve {name} to the "
                f"off_span_tolerance in units of its scale ({scaled.max():.3g} > "
                f"{tolerance:g}); use float64, a larger scale or a larger "
                "tolerance"
            )


def _fit_hull(points, scale, tolerance):
    """Build the affine span and its ungrown facet equations in float64."""
    origin = points.mean(axis=0)
    scaled = (points - origin) / scale
    _, _, directions = np.linalg.svd(scaled, full_matrices=False)
    rank = _affine_rank(scaled, directions, tolerance, len(points) - 1)
    # A full span needs no rotation. This also avoids rounding the coordinates
    # before the facet dot product.
    span = np.eye(scaled.shape[1]) if rank == scaled.shape[1] else directions[:rank].T
    k = span.shape[1]
    coords = scaled @ span
    if k == 0:
        normals, offsets = np.empty((0, 0)), np.empty((0,))
    elif k == 1:
        normals = np.array([[-1.0], [1.0]])
        offsets = np.array([-coords.min(), coords.max()])
    else:
        try:
            equations = ConvexHull(coords).equations
        except QhullError as exc:
            raise ValueError("cannot fit a hull to degenerate training points") from exc
        normals, offsets = equations[:, :-1], -equations[:, -1]
    return origin, span, normals, offsets


def _affine_rank(scaled, directions, tolerance, limit):
    """Fewest principal directions that leave every row within the tolerance.

    Judging each row's residual distance, not the singular values, keeps the
    rank independent of repeated rows and keeps every training row on the span.
    """
    for rank in range(min(limit, len(directions)) + 1):
        kept = directions[:rank]
        residual = scaled - (scaled @ kept.T) @ kept
        if np.max(np.linalg.norm(residual, axis=1), initial=0.0) <= tolerance:
            return rank
    return min(limit, len(directions))


def _point_array(point, names, *, xp):
    """Align named coordinates or check the supplied final axis."""
    if isinstance(point, Mapping):
        missing = tuple(name for name in names if name not in point)
        if missing:
            raise ValueError(f"missing calibration conditions: {', '.join(missing)}")
        values = xp.broadcast_arrays(*(xp.asarray(point[name]) for name in names))
        return xp.stack(values, axis=-1)
    point = xp.asarray(point)
    if point.ndim == 0 or point.shape[-1] != len(names):
        raise ValueError(f"point must have final axis of length {len(names)}")
    return point


def _contains_scaled(point, span, normals, offsets, tolerance, *, xp, margin=0.0):
    """Test the residual and inclusive facets with a dot-product error allowance."""
    rank = span.shape[1]
    rounding = (rank + 2) * xp.finfo(point.dtype).eps
    coords = point @ span
    facet_slack = rounding * xp.maximum(1.0, xp.abs(coords) @ xp.abs(normals).T)
    within_facets = xp.all(coords @ normals.T <= offsets + facet_slack, axis=-1)
    inside = xp.all(xp.isfinite(point), axis=-1) & within_facets
    if rank < point.shape[-1]:
        residual = point - coords @ span.T
        if rank == 0:
            residual = xp.maximum(xp.abs(residual) - margin, 0.0)
        residual_slack = rounding * xp.max(xp.abs(point), axis=-1, initial=1.0)
        inside &= xp.linalg.norm(residual, axis=-1) <= tolerance + residual_slack
    return inside


def _within_training_margin(point, training, scale, margin, *, xp):
    """Test whether any training row covers the point with its margin box."""
    point = point[..., None, :]
    distance = xp.abs((training - point) / scale)
    magnitude = xp.maximum(xp.abs(training), xp.abs(point)) / scale
    # A zero margin is an exact comparison: slack would widen it to a box.
    slack = xp.where(margin > 0, 4 * xp.finfo(distance.dtype).eps * magnitude, 0.0)
    return xp.any(xp.all(distance <= margin + slack, axis=-1), axis=-1)


def eligible_holdouts(points, *, names, scale, off_span_tolerance) -> tuple[bool, ...]:
    """Find training points covered by the ungrown hull of their peers.

    Args:
        points: Training coordinates in raw units, shape (n, d).
        names: Coordinate names with units, in column order.
        scale: Positive raw-unit scale per coordinate, shape (d,).
        off_span_tolerance: Positive scaled distance limit and singular-value cutoff.

    Returns:
        One eligibility flag per row, in input order. A fold needs at least
        two other rows.

    Raises:
        ValueError: If the points, scales or tolerance are invalid, or a fold's
            hull cannot be fit.
    """
    names = tuple(names)
    points = _training_array(points, names)
    scale, tolerance = _domain_scales(scale, off_span_tolerance, len(names))
    if len(points) < 3:
        return (False,) * len(points)

    eligible = []
    for i, held_out in enumerate(points):
        training = np.delete(points, i, axis=0)
        origin, span, normals, offsets = _fit_hull(training, scale, tolerance)
        inside = _contains_scaled(
            (held_out - origin) / scale, span, normals, offsets, tolerance, xp=np
        )
        if span.shape[1] == 0:
            inside &= _within_training_margin(held_out, training, scale, 0.0, xp=np)
        eligible.append(bool(inside))
    return tuple(eligible)


@jax.tree_util.register_static
@dataclass(frozen=True)
class EstimandResult:
    """Certification outcome for one estimand.

    Attributes:
        kind: Point-source or disk estimand.
        definition: Identifier of the estimand definition.
        information_ratio: Information retained after calibration.
        recovered_over_injected: Recovery ratio estimate, lower and upper bounds.
        accepted: Whether the estimand meets the calibration criteria.
    """

    kind: Literal["point", "disk"]
    definition: str
    information_ratio: float
    recovered_over_injected: tuple[float, float, float]
    accepted: bool

    def __post_init__(self):
        """Validate the estimand kind and the three-part recovery interval."""
        if self.kind not in ("point", "disk"):
            raise ValueError("estimand kind must be 'point' or 'disk'")
        if not math.isfinite(self.information_ratio):
            raise ValueError("information_ratio must be finite")
        if len(self.recovered_over_injected) != 3:
            raise ValueError(
                "recovered_over_injected must hold an estimate and two bounds"
            )


@jax.tree_util.register_static
@dataclass(frozen=True)
class Certificate:
    """Immutable evidence and scope for a discrepancy record.

    Attributes:
        mode: Calibration mode. Hierarchical calibration is reserved.
        trained_on: Identities of exposures used to train the record.
        law: Digest from discrepancy_law of the detector class, its parameters
            and the variance source.
        masks: Digest of the wavelength-dependent scoring mask.
        zero_point: Digest of the installed zero point.
        forward: Build stamps of the forward model used for calibration.
        record: Digest of the correction geometry, calibration scope and prior.
        footprint: Digest of the validated detector footprint.
        folds: Eligible fold identifiers and their recorded metrics.
        budgets: Information and bias budgets.
        estimands: Outcomes for the tested estimands.
        source_free: Source-free counts and diagnostic statistic.
    """

    mode: Literal["disjoint", "hierarchical"]
    trained_on: tuple[str, ...]
    law: str
    masks: str
    zero_point: str
    forward: Stamps
    record: str
    footprint: str
    folds: tuple[tuple[str, float], ...]
    budgets: tuple[float, float]
    estimands: tuple[EstimandResult, ...]
    source_free: tuple[int, int, float]

    def __post_init__(self):
        """Validate the recorded calibration mode."""
        if self.mode not in ("disjoint", "hierarchical"):
            raise ValueError("certificate mode must be 'disjoint' or 'hierarchical'")
        if not all(math.isfinite(budget) for budget in self.budgets):
            raise ValueError("budgets must be finite")
        names = [name for name, _ in self.folds]
        if len(set(names)) != len(names):
            raise ValueError("fold identifiers must be distinct")


class AbstractBasis(eqx.Module):
    """Modes of a latent correction, evaluated per optical node.

    A dense array covers one node on one grid. A mask basis has one grid per
    wavelength node, so its modes are read through the node index.
    """

    @property
    @abc.abstractmethod
    def size(self) -> int:
        """Number of modes."""
        raise NotImplementedError

    @property
    def nodes(self) -> int:
        """Number of optical nodes the basis is defined on."""
        return 1

    @abc.abstractmethod
    def map(self, coeffs: Array, node: int = 0) -> Array:
        """Sum the modes with the coefficients on one node's grid.

        Args:
            coeffs: Coefficients, shape (size,).
            node: Index of the optical node, zero for a single-node basis.

        Returns:
            Image of shape (ny, nx), the sum of the coefficient-weighted modes.
        """
        raise NotImplementedError


@final
class IndexBasis(eqx.Module):
    """One mode per indexed pixel on a detector correction grid.

    Attributes:
        pixels: Unique integer row-column pairs, shape (k, 2).
        values: Real mode amplitudes, shape (k,), one per indexed pixel.
    """

    pixels: Array
    values: Array

    def __init__(self, pixels: ArrayLike, values: ArrayLike | None = None):
        """Build the indexed modes.

        Args:
            pixels: Row-column pairs on the correction grid.
            values: Optional amplitude per mode. Defaults to unit amplitudes.
        """
        self.pixels = as_leaf(pixels)
        self.values = (
            jnp.ones(self.pixels.shape[:1], dtype=float_dtype())
            if values is None
            else as_float_leaf(values)
        )

    def __check_init__(self):
        """Check mode dimensions, integer indices and finite amplitudes."""
        if self.pixels.ndim != 2 or self.pixels.shape[1] != 2:
            raise ValueError("pixels must have shape (k, 2)")
        if not jnp.issubdtype(self.pixels.dtype, jnp.integer):
            raise TypeError("pixels must have integer dtype")
        if self.values.shape != (self.size,):
            raise ValueError("values must have shape (k,)")
        require_range("values", self.values)
        if not is_traced(self.pixels):
            pixels = np.asarray(self.pixels)
            if np.unique(pixels, axis=0).shape[0] != self.size:
                raise ValueError("pixels must be unique")

    @property
    def size(self) -> int:
        """Number of indexed modes."""
        return self.pixels.shape[0]

    def evaluate(self, grid: PixelGrid) -> Array:
        """Materialize the individual modes on a grid containing the pixels.

        Args:
            grid: Correction grid containing every indexed pixel.

        Returns:
            Mode images of shape (k, ny, nx).
        """
        rows, cols = self.pixels.T
        modes = jnp.zeros((self.size, *grid.shape), dtype=self.values.dtype)
        return modes.at[jnp.arange(self.size), rows, cols].set(self.values)


class AbstractDiscrepancy(eqx.Module, strict=eqx.StrictConfig(force_abstract=True)):
    """Shared interface for a latent correction to an optical or detector model.

    Attributes:
        frame: Coordinate frame of the correction grid.
        basis: Dense mode images, an AbstractBasis read per node, or an index
            basis. Read through a stop-gradient: only the coefficients train.
        grid: Pixel geometry for the correction.
        support: Correction support, shape (ny, nx) on the correction grid.
        footprint: Validated pixels on the detector grid.
        coefficients: Shared live latent coordinates, shape (k,).
        prior_mean: Prior mean, shape (k,).
        prior_root: Prior covariance root, shape (k, r).
        domain: Calibrated exposure conditions.
        certificate: Evidence for scientific use, when available.
        built_at: Provenance stamps of the record's construction.
    """

    frame: eqx.AbstractVar[str]
    basis: eqx.AbstractVar[Array | AbstractBasis]
    grid: eqx.AbstractVar[PixelGrid]
    support: eqx.AbstractVar[Array]
    footprint: eqx.AbstractVar[Array]
    coefficients: eqx.AbstractVar[Array]
    prior_mean: eqx.AbstractVar[Array]
    prior_root: eqx.AbstractVar[Array]
    domain: eqx.AbstractVar[CalibrationDomain]
    certificate: eqx.AbstractVar[Certificate | None]
    built_at: eqx.AbstractVar[Stamps]

    @property
    def digest(self) -> str:
        """Digest the correction scope and prior, independent of live coefficients."""
        facts = dict(
            basis=self.basis,
            basis_type=f"{type(self.basis).__module__}.{type(self.basis).__qualname__}",
            prior_mean=self.prior_mean,
            prior_root=self.prior_root,
        )
        for name in (
            "kind",
            "origin_yx",
            "stage",
            "law",
            "frame",
            "grid",
            "support",
            "domain",
            "footprint",
        ):
            value = getattr(self, name, None)
            if value is None:
                continue
            if name == "domain":
                value = value.digest
                if value == UNKNOWN:
                    return UNKNOWN
            facts[name] = value
        return stamp_tree(facts, label="record")

    @property
    def interpolates(self) -> bool:
        """Whether the certificate licenses conditions between the training points.

        A record without a certificate is a training record and keeps the hull.
        """
        cert = self.certificate
        return cert is None or len(cert.folds) >= MIN_FOLDS

    def covers(self, conditions) -> Array:
        """Test exposure conditions against the domain the certificate licenses.

        Args:
            conditions: Exposure coordinates, as for CalibrationDomain.contains.

        Returns:
            Traced boolean membership: the hull with its margin when the
            certificate licenses interpolation, the training margin boxes alone
            otherwise.
        """
        if self.interpolates:
            return self.domain.contains(conditions)
        return self.domain.contains_training(conditions)

    @property
    def prior(self) -> tuple[Array, Array]:
        """Prior mean and covariance root, read through a stop-gradient.

        A fit loss reads the prior here so that only the coefficients train.
        """
        return (
            jax.lax.stop_gradient(self.prior_mean),
            jax.lax.stop_gradient(self.prior_root),
        )

    @property
    def map(self) -> Array:
        """Evaluate the latent correction as an image on the record's grid."""
        return self.map_at(0)

    def map_at(self, node: int) -> Array:
        """Evaluate the latent correction on one optical node's grid.

        Only the coefficients are differentiable: the basis is read through
        a stop-gradient, so a transform over the record cannot train it.

        Args:
            node: Index of the optical node. A dense array or an index basis
                has one node, zero.

        Returns:
            Image of shape (ny, nx).

        Raises:
            ValueError: If a single-node basis is read at another node.
        """
        basis = jax.tree.map(
            lambda leaf: (
                jax.lax.stop_gradient(leaf) if eqx.is_inexact_array(leaf) else leaf
            ),
            self.basis,
        )
        if isinstance(basis, AbstractBasis):
            return basis.map(self.coefficients, node)
        traced = is_traced(node)
        if not traced and index(node) != 0:
            raise ValueError("a dense or index basis has one node, 0")
        if isinstance(basis, IndexBasis):
            rows, cols = basis.pixels.T
            values = self.coefficients * basis.values
            image = (
                jnp.zeros(self.grid.shape, dtype=values.dtype)
                .at[rows, cols]
                .add(values)
            )
        else:
            image = jnp.tensordot(self.coefficients, basis, axes=1)
        # A traced node cannot raise, so an invalid one reads as NaN.
        return jnp.where(node == 0, image, jnp.nan) if traced else image


def _as_real_leaf(value):
    """Store a real floating leaf; discrepancy maps carry no phase."""
    if jnp.iscomplexobj(value):
        raise TypeError(
            "discrepancy maps are real and amplitude only; phase enters through "
            "law='opd'"
        )
    return as_float_leaf(value)


def _as_basis(value):
    """Keep a basis object intact and convert dense inputs to real leaves."""
    if isinstance(value, AbstractBasis | IndexBasis):
        return value
    if callable(getattr(value, "evaluate", None)):
        raise TypeError(
            "a basis object must subclass AbstractBasis and implement map(coeffs, node)"
        )
    return _as_real_leaf(value)


def _as_bool_array(value):
    """Store a mask as a strong boolean leaf."""
    return jnp.asarray(value, dtype=bool)


def _mode_images(record, node=0):
    """Return the dense mode images (k, ny, nx) of a non-indexed basis at a node."""
    basis = record.basis
    if is_data(basis):
        return basis
    unit = jnp.eye(index(basis.size), dtype=record.coefficients.dtype)
    return jax.vmap(lambda coeffs: basis.map(coeffs, node))(unit)


def _node_count(record):
    """Number of nodes whose modes a record must satisfy."""
    basis = record.basis
    return 1 if is_data(basis) else index(basis.nodes)


def _check_record(record):
    """Validate the dimensions and support of a concrete discrepancy record."""
    basis = record.basis
    shape = record.grid.shape
    dense = is_data(basis)
    if dense and (basis.ndim != 3 or basis.shape[1:] != shape):
        raise ValueError("basis must have shape (k, *grid.shape)")
    k = basis.shape[0] if dense else index(basis.size)
    if record.support.shape != shape:
        raise ValueError("support must have shape grid.shape")
    if record.footprint.ndim != 2:
        raise ValueError("footprint must be a two-dimensional detector mask")
    for name in ("coefficients", "prior_mean"):
        if getattr(record, name).shape != (k,):
            raise ValueError(f"{name} must have shape (k,)")
    if record.prior_root.ndim != 2 or record.prior_root.shape[0] != k:
        raise ValueError("prior_root must have shape (k, r)")
    for name in ("coefficients", "prior_mean", "prior_root"):
        require_range(name, getattr(record, name))
    if isinstance(basis, IndexBasis):
        _check_index_support(basis, shape, record.support)
        return
    check_rms = isinstance(record, FieldDiscrepancy)
    rms_error = None
    for node in range(_node_count(record)):
        modes = _mode_images(record, node)
        if modes.shape != (k, *shape):
            raise ValueError("evaluated basis must have shape (k, *grid.shape)")
        if jnp.iscomplexobj(modes):
            raise TypeError(
                "basis modes are real and amplitude only; phase enters through "
                "law='opd'"
            )
        require_range("basis", modes)
        if is_traced(modes) or is_traced(record.support):
            check_rms = False
            continue
        images = np.asarray(modes)
        support = np.asarray(record.support)
        if np.any(images[:, ~support] != 0):
            raise ValueError("basis must be exactly zero outside support")
        # Shape, range and support errors at any node take precedence.
        if check_rms and rms_error is None:
            rms_error = _unit_rms_error(images, support, node)
    if rms_error is not None:
        raise ValueError(rms_error)


def _unit_rms_error(images, support, node):
    """Return the first field normalization error at this node, if any."""
    if not support.any():
        return "a field record needs a nonempty support"
    inside = np.asarray(images, dtype=np.float64)[:, support]
    rms = np.sqrt(np.mean(inside**2, axis=1))
    bad = np.abs(rms - 1.0) > UNIT_RMS_TOLERANCE
    if not np.any(bad):
        return None
    first = int(np.argmax(bad))
    return (
        f"field modes must have unit RMS over the support within "
        f"{UNIT_RMS_TOLERANCE:g}; mode {first} at node {node} has RMS "
        f"{float(rms[first]):.9g}"
    )


def _check_index_support(basis, shape, support):
    """Validate indexed pixels directly without materializing mode images."""
    if is_traced(basis.pixels):
        return
    pixels = np.asarray(basis.pixels)
    if np.any(pixels < 0) or np.any(pixels >= shape):
        raise ValueError("indexed basis pixels must lie inside the grid")
    if not is_traced(support) and not np.all(np.asarray(support)[tuple(pixels.T)]):
        raise ValueError("indexed basis pixels must lie inside support")


@final
class FieldDiscrepancy(AbstractDiscrepancy, strict=True):
    """Correction on a mask or downstream pupil in a named optical stage.

    Attributes:
        frame: Coordinate frame of the correction grid.
        stage: Name of the optical stage being corrected.
        law: Transmission or optical path difference correction. Both maps
            are real: transmission is amplitude only and phase enters through
            the opd law. Every mode has unit RMS over the support.
        basis: Dense mode images, an AbstractBasis read per node, or an index
            basis. Read through a stop-gradient: only the coefficients train.
        grid: Pixel geometry for the correction.
        support: Correction support, shape (ny, nx) on the correction grid.
        footprint: Validated pixels on the detector grid.
        coefficients: Shared live latent coordinates, shape (k,).
        prior_mean: Prior mean, shape (k,).
        prior_root: Prior covariance root, shape (k, r).
        domain: Calibrated exposure conditions.
        certificate: Evidence for scientific use, when available.
        built_at: Provenance stamps of the record's construction.
    """

    frame: Literal["mask", "post_mask_pupil"] = eqx.field(static=True)
    stage: str = eqx.field(static=True)
    law: Literal["transmission", "opd"] = eqx.field(static=True)
    basis: Array | AbstractBasis = eqx.field(converter=_as_basis)
    grid: PixelGrid
    support: Array = eqx.field(converter=_as_bool_array)
    footprint: Array = eqx.field(converter=_as_bool_array)
    coefficients: Array = eqx.field(converter=_as_real_leaf)
    prior_mean: Array = eqx.field(converter=_as_real_leaf)
    prior_root: Array = eqx.field(converter=_as_real_leaf)
    domain: CalibrationDomain
    certificate: Certificate | None = eqx.field(static=True)
    built_at: Stamps = eqx.field(static=True)

    def __check_init__(self):
        """Refuse corrections in frames owned by the estimand or wavefront."""
        if self.frame == "sky":
            raise ValueError("sky is the estimand's own frame")
        if self.frame == "entrance_pupil":
            raise ValueError(
                "the entrance pupil is defined by the wavefront parameters"
            )
        if self.stage == "entrance_pupil":
            raise ValueError(
                "the entrance pupil is defined by the wavefront parameters"
            )
        if self.frame not in ("mask", "post_mask_pupil"):
            raise ValueError("field frame must be 'mask' or 'post_mask_pupil'")
        if self.law not in ("transmission", "opd"):
            raise ValueError("field law must be 'transmission' or 'opd'")
        if isinstance(self.basis, IndexBasis):
            raise TypeError("IndexBasis is only supported by PixelDiscrepancy")
        _check_record(self)


def _pixel_origin(origin):
    """Canonicalize the static detector row and column."""
    return tuple(index(value) for value in origin)


@final
class PixelDiscrepancy(AbstractDiscrepancy, strict=True):
    """Multiplicative response or electronic offset on detector pixels.

    The response map is dimensionless. The offset map is in electron/s per
    pixel. The detector row and column of the map's first pixel are origin_yx.

    Attributes:
        frame: Detector coordinate frame of the correction grid.
        kind: Multiplicative response or additive electronic offset.
        origin_yx: Detector row and column of grid pixel (0, 0).
        basis: Dense, evaluated or indexed basis on the correction grid.
        grid: Pixel geometry for the correction.
        support: Correction support, shape (ny, nx) on the correction grid.
        footprint: Validated pixels on the detector grid.
        coefficients: Shared live latent coordinates, shape (k,).
        prior_mean: Prior mean, shape (k,).
        prior_root: Prior covariance root, shape (k, r).
        domain: Calibrated exposure conditions.
        certificate: Evidence for scientific use, when available.
        built_at: Provenance stamps of the record's construction.
    """

    frame: Literal["detector"] = eqx.field(static=True)
    kind: Literal["response", "offset"] = eqx.field(static=True)
    origin_yx: tuple[int, int] = eqx.field(static=True, converter=_pixel_origin)
    basis: Array | AbstractBasis = eqx.field(converter=_as_basis)
    grid: PixelGrid
    support: Array = eqx.field(converter=_as_bool_array)
    footprint: Array = eqx.field(converter=_as_bool_array)
    coefficients: Array = eqx.field(converter=_as_real_leaf)
    prior_mean: Array = eqx.field(converter=_as_real_leaf)
    prior_root: Array = eqx.field(converter=_as_real_leaf)
    domain: CalibrationDomain
    certificate: Certificate | None = eqx.field(static=True)
    built_at: Stamps = eqx.field(static=True)

    def __check_init__(self):
        """Check the detector frame, correction kind and origin dimensions."""
        if self.frame != "detector":
            raise ValueError("pixel frame must be 'detector'")
        if self.kind not in ("response", "offset"):
            raise ValueError("pixel kind must be 'response' or 'offset'")
        if len(self.origin_yx) != 2:
            raise ValueError("origin_yx must contain a detector row and column")
        _check_record(self)


def discrepancy_law(selected: "SelectedInstrument", observation: Observation) -> str:
    """Digest the detector class, its parameters and the variance source.

    Args:
        selected: View whose detector scores the exposure.
        observation: Bound observation of the exposure.

    Returns:
        The value a certificate stores in `law`, or UNKNOWN when the
        observation does not record its detector class.
    """
    detector_class = dict(observation.built_at).get("detector_class", UNKNOWN)
    if detector_class == UNKNOWN:
        return UNKNOWN
    facts = dict(
        detector_class=detector_class,
        variance_source=observation.variance_source,
        detector=selected.detector,
    )
    return stamp_tree(facts, label="discrepancy_law")


def _zero_point_label(record, selected, observation, band):
    """Check the recorded radiometric scale against the selected band."""
    if band is None:
        return "unverified:zero_point"
    if band not in observation.bands:
        return "band"
    try:
        zero_point = selected.zero_point(band)
        current = stamp_tree(zero_point, label="zero_point")
    except ValueError:
        return "unverified:zero_point"
    if current == UNKNOWN:
        return "unverified:zero_point"
    if record.certificate.zero_point != current or (
        record.domain.zero_point and record.domain.zero_point != current
    ):
        return "zero_point"
    if any(label == "zero_point_conversion" for label, _ in observation.built_at):
        try:
            observation.check_zero_point(zero_point)
        except StampMismatchError:
            return "zero_point"
    return None


def _forward_label(expected, forward):
    """Check all forward stamps through the provenance comparison API."""
    if forward is None or not expected:
        return "unverified:forward"
    try:
        missing = check_stamps(expected, forward, what="discrepancy forward model")
    except StampMismatchError:
        return "forward"
    return "unverified:forward" if missing else None


def _domain_label(domain, folds, conditions):
    """Check interpolated coverage or the margin around each training point."""
    if not domain.names:
        return None
    if conditions is None or any(name not in conditions for name in domain.names):
        return "unverified:domain"
    if any(np.ndim(conditions[name]) != 0 for name in domain.names):
        raise ValueError("calibration conditions must be scalar")
    if len(folds) >= MIN_FOLDS:
        inside = domain.contains(conditions)
    else:
        training = np.asarray(domain.training_points)
        scale = np.asarray(domain.scale)
        point = _point_array(conditions, domain.names, xp=np).astype(
            np.result_type(training, scale), copy=False
        )
        inside = np.all(np.isfinite(point)) and _within_training_margin(
            point, training, scale, np.asarray(domain.margin), xp=np
        )
    return None if bool(inside) else "domain"


def check_discrepancy(
    record: AbstractDiscrepancy,
    selected: "SelectedInstrument",
    observation: Observation,
    estimands: tuple[tuple[str, str], ...],
    *,
    role: Literal["science", "training"] = "science",
    band: Band | None = None,
    forward: Stamps | None = None,
    conditions: Mapping[str, float] | None = None,
) -> tuple[str, ...]:
    """Check whether a disjoint discrepancy certificate covers an exposure.

    Args:
        record: Correction whose certificate is to be checked.
        selected: View that owns the radiometric calibration.
        observation: Individual bound observation, before stacking, whose
            scoring mask and exposure identity are used.
        estimands: Requested (kind, definition) pairs. Science requires at
            least one pair.
        role: Science requires every fact. Training returns the diagnostics.
        band: Band for the selected zero point.
        forward: Current forward-model stamps.
        conditions: Scalar exposure coordinates in raw units.

    Returns:
        Failed or unverifiable facts in training role, or an empty tuple
        when all checks pass.

    Raises:
        ValueError: If the role is unknown, conditions are nonscalar, or
            science has an empty estimand request or a failed or unverifiable fact.
        NotImplementedError: If the certificate uses hierarchical calibration.

    Interpolation between training conditions needs at least MIN_FOLDS eligible
    folds; with fewer, only the margin boxes around the training points are
    covered. A training exposure is recognized by the digest of its data or by
    its full binding stamp.
    """
    cert = record.certificate
    if cert is not None and cert.mode == "hierarchical":
        raise NotImplementedError("hierarchical calibration is reserved for future use")
    if role not in ("science", "training"):
        raise ValueError("role must be 'science' or 'training'")

    labels = () if estimands else ("no_estimands",)
    if cert is None:
        labels += ("no_certificate",)
    else:
        valid = observation.valid
        scored = np.asarray(valid).any(axis=0)
        footprint = np.asarray(record.footprint)
        law = discrepancy_law(selected, observation)
        exposure = dict(observation.built_at).get("data", UNKNOWN)
        accepted = {
            (item.kind, item.definition)
            for item in cert.estimands
            if item.accepted and item.information_ratio >= cert.budgets[0]
        }
        labels += tuple(
            label
            for label in (
                "unverified:exposure"
                if exposure == UNKNOWN
                else (
                    "scored_in_training"
                    if exposure in cert.trained_on
                    or stamp_value(observation.built_at) in cert.trained_on
                    else None
                ),
                "record" if cert.record != record.digest else None,
                "footprint"
                if cert.footprint != stamp_value(record.footprint)
                or scored.shape != footprint.shape
                or np.any(scored & ~footprint)
                else None,
                "unverified:law"
                if law == UNKNOWN
                else ("law" if law != cert.law else None),
                "masks" if cert.masks != stamp_value(valid) else None,
                _zero_point_label(record, selected, observation, band),
                _forward_label(cert.forward, forward),
                *(
                    f"estimand:{kind}:{definition}"
                    for kind, definition in estimands
                    if (kind, definition) not in accepted
                ),
                _domain_label(record.domain, cert.folds, conditions),
            )
            if label is not None
        )

    if role == "science" and labels:
        raise ValueError(f"discrepancy certificate failed: {', '.join(labels)}")
    return labels
