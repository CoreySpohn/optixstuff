"""Relative field error bounds for first-order command models."""

from collections.abc import Callable, Sequence
from math import sqrt
from typing import Literal, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, as_leaf, is_traced, require_range
from hwoutils.numerics import roundoff
from jax.typing import ArrayLike
from jaxtyping import Array
from scipy.stats import beta

from optixstuff.status import NO_LINEAR_BOUND, NONFINITE, OUT_OF_LINEAR_RANGE


def _sqrt_at_zero(squared):
    """Take a square root with a zero derivative at zero."""
    zero = squared == 0
    return jnp.where(zero, 0, jnp.sqrt(jnp.where(zero, 1, squared)))


@eqx.filter_jit
def l2_norm(values: ArrayLike, axis: int | tuple[int, ...] | None = None) -> Array:
    """Euclidean norm that keeps range when the sum of squares would not.

    Where the peak magnitude along the reduced axes could overflow or underflow
    once squared, the values are scaled by the power of two nearest that peak
    first and the norm is scaled back, both exactly. The derivative at a zero
    vector is zero, not NaN.

    Args:
        values: Floating or complex values; an integer array is not accepted.
        axis: Axis or axes to reduce; None reduces all of them.

    Returns:
        The norm along ``axis``, real, in the dtype of ``abs(values)``.
    """
    magnitude = jnp.abs(values)
    peak = jnp.max(magnitude, axis=axis, keepdims=True, initial=0)
    limits = jnp.finfo(magnitude.dtype)
    min_peak = sqrt(limits.tiny)
    max_peak = sqrt(float(limits.max) / max(magnitude.size, 1))
    rescale = (peak < min_peak) | (peak >= max_peak)
    usable = rescale & (peak > 0) & jnp.isfinite(peak)
    # Dividing by a peak near the largest float multiplies by a subnormal
    # reciprocal, which the CPU flushes to zero; a power of two is exact.
    exponent = jnp.where(usable, jnp.frexp(peak)[1], 0)
    squared = jnp.sum(jnp.ldexp(magnitude, -exponent) ** 2, axis=axis)
    return jnp.ldexp(_sqrt_at_zero(squared), jnp.squeeze(exponent, axis=axis))


@jax.jit
def peak_row_norm(
    basis: ArrayLike, factors: ArrayLike, scale: ArrayLike, light: ArrayLike
) -> Array:
    """Largest norm over the modes at one point of the grid that holds light.

    Args:
        basis: Command modes with shape ``(m, *grid)``.
        factors: Real or complex factor of each mode, shape ``(m, ...)``. Its further
            axes, such as wavelength, stand in front of those of the grid.
        scale: Physical command scale for each of the m modes.
        light: Field at the command, broadcastable to ``(..., *grid)``. Points where it
            is zero do not count, because a command changes no light there.

    Returns:
        The largest root of the sum of squares over the modes, zero without a mode.
    """
    basis, factors, scale = map(jnp.asarray, (basis, factors, scale))
    (count, *more), (rows, *rest) = factors.shape, basis.shape[1:]
    size = factors * scale.reshape(count, *(1 for _ in more))
    size = size.reshape(count, *more, *(1 for _ in rest))

    def norms(i):
        maps = basis[:, i].reshape(count, *(1 for _ in more), *rest)
        return l2_norm(size * maps, axis=0)

    # One row of the grid at a time, because all scaled modes would be a second basis.
    norm = jnp.moveaxis(jax.lax.map(norms, jnp.arange(rows)), 0, len(more))
    return jnp.max(jnp.where(jnp.asarray(light) == 0, 0, norm))


def _command(eps, modes):
    """Require real floating command vectors before any promotion."""
    eps = jnp.asarray(eps)
    if not jnp.issubdtype(eps.dtype, jnp.floating):
        raise TypeError("commands must have real floating dtype")
    if eps.shape[-1:] != (modes,):
        raise ValueError(f"commands must have trailing shape ({modes},)")
    return eps


@final
class LinearRemainder(eqx.Module):
    """Worst-direction field-error bound and optional probe measurements.

    Attributes:
        command_law: Static field dependence on the command.
        bounded: Whether the field path has a declared norm bound.
        pure_phase: Whether the perturbation is purely imaginary.
        path_gain: Product of the subsequent field operator-norm bounds.
        row_gain: Maximum row norm of the scaled, factored basis over the grid points
            that hold light.
        scale: Physical command scale for each of the m modes.
        wavelength_domain_nm: Lower and upper wavelengths in nm.
        center: Integer digest words identifying the expansion center.
        probe_radii: Euclidean physical norms per probe and sampled radius.
        probe_errors: Relative field errors per probe and sampled radius.
        suggested_radius: Largest scaled radius that passed selection probes,
            or zero if the held-out measurement was unusable.
        exceedance_upper: One-sided 95 percent upper bound at that radius,
            or one if the held-out measurement was unusable.
        probe_status: Int32 diagnostic word, keyword-only. A nonfinite probe or
            held-out error sets NONFINITE. The analytic bound is evaluated
            separately.
        is_exact: Explicit certification that the path is affine.

    Before measurement, both probe arrays have shape (0, 0), with a suggested
    radius of zero and an exceedance upper bound of one.
    """

    command_law: Literal["affine", "exponential"] = eqx.field(static=True)
    bounded: bool = eqx.field(static=True)
    pure_phase: bool = eqx.field(static=True)
    path_gain: Array = eqx.field(converter=as_float_leaf)
    row_gain: Array = eqx.field(converter=as_float_leaf)
    scale: Array = eqx.field(converter=as_float_leaf)
    wavelength_domain_nm: Array = eqx.field(converter=as_float_leaf)
    center: Array = eqx.field(converter=as_leaf)
    probe_radii: Array = eqx.field(converter=as_float_leaf)
    probe_errors: Array = eqx.field(converter=as_float_leaf)
    suggested_radius: Array = eqx.field(converter=as_float_leaf)
    exceedance_upper: Array = eqx.field(converter=as_float_leaf)
    probe_status: Array = eqx.field(default=0, converter=jnp.int32, kw_only=True)

    is_exact: bool = eqx.field(static=True, kw_only=True, default=False)

    @property
    def exact(self) -> bool:
        """Whether the builder certified an exact affine field path."""
        return self.is_exact

    def __check_init__(self):
        """Validate the command metric and the certified wavelength interval."""
        if self.command_law not in ("affine", "exponential"):
            raise ValueError("unknown command_law")
        if self.is_exact and self.command_law != "affine":
            raise ValueError("only an affine command path can be exact")
        if self.scale.ndim != 1 or self.wavelength_domain_nm.shape != (2,):
            raise ValueError("require scale (M,) and wavelength_domain_nm (low, high)")
        require_range("scale", self.scale, 0, open_low=True)
        require_range(
            "wavelength_domain_nm", self.wavelength_domain_nm, 0, open_low=True
        )
        if not is_traced(self.wavelength_domain_nm):
            low, high = np.asarray(self.wavelength_domain_nm)
            if low > high:
                raise ValueError("reversed wavelength domain")

    def norm(self, eps: ArrayLike) -> Array:
        """Return the Euclidean norm in scaled command coordinates.

        Args:
            eps: Physical coefficients with shape (..., m).

        Returns:
            The scaled norm for each proposal.
        """
        return l2_norm(_command(eps, self.scale.size) / self.scale, axis=-1)

    def bound(self, eps: ArrayLike) -> Array:
        """Bound the relative field error in the worst direction.

        Args:
            eps: Physical coefficients with shape (..., m).

        Returns:
            The bound per proposal, zero for exact laws and infinity for
            unbounded laws.
        """
        eps = _command(eps, self.scale.size)
        finite = jnp.all(jnp.isfinite(eps), axis=-1)
        if self.exact or not self.bounded:
            fill = 0 if self.exact else jnp.inf
            return jnp.where(finite, jnp.asarray(fill, self.scale.dtype), jnp.inf)

        max_z = self.row_gain * self.norm(jnp.where(finite[..., None], eps, 0))
        if self.pure_phase:
            bound = (jnp.sqrt(self.path_gain / 2) * max_z) ** 2
        else:
            bound = (self.path_gain / 2) * max_z**2 * jnp.exp(max_z)
        zero_gain = (self.path_gain == 0) | (self.row_gain == 0)
        bound = jnp.where(zero_gain, 0, bound)
        return jnp.where(finite & ~jnp.isnan(bound), bound, jnp.inf)

    def status(self, eps: ArrayLike, tolerance: ArrayLike) -> Array:
        """Return the linear-range status bit for each command proposal.

        Args:
            eps: Physical coefficients with shape (..., m).
            tolerance: Allowed relative field error per proposal.

        Returns:
            Int32 words with shape (...): NONFINITE where a coefficient is not
            finite, the tolerance is NaN, or a bounded law has a NaN path gain;
            else NO_LINEAR_BOUND where the law is neither exact nor bounded,
            and OUT_OF_LINEAR_RANGE where its bound exceeds the tolerance or
            overflows. Tolerances must be finite and nonnegative.
        """
        eps = _command(eps, self.scale.size)
        tolerance = jnp.asarray(tolerance)
        finite = jnp.all(jnp.isfinite(eps), axis=-1) & jnp.isfinite(tolerance)
        if self.bounded and not self.exact:
            finite &= ~jnp.isnan(self.path_gain)
        bound = self.bound(eps)
        outside = OUT_OF_LINEAR_RANGE if self.bounded or self.exact else NO_LINEAR_BOUND
        word = jnp.where(
            jnp.isfinite(bound) & (bound <= tolerance), jnp.int32(0), jnp.int32(outside)
        )
        return jnp.where(finite, word, jnp.int32(NONFINITE))

    @staticmethod
    def intensity_error_bound(region_norm: ArrayLike, delta: ArrayLike) -> Array:
        """Bound summed intensity error from a relative field-error bound.

        Args:
            region_norm: Linear field norm in the region divided by the
                fixed input field norm.
            delta: Relative bound on the field error in the region.

        Returns:
            The intensity-error bound as a fraction of incident flux.
        """
        delta = jnp.asarray(delta)
        return delta * (2 * jnp.asarray(region_norm) + delta)

    @staticmethod
    def pointwise_bound(
        path_gain: ArrayLike,
        field: ArrayLike,
        basis: ArrayLike,
        eps: ArrayLike,
        *,
        factor: ArrayLike = 1.0,
        pure_phase: bool = False,
    ) -> Array:
        """Bound the propagated Taylor remainder for each command proposal.

        Unlike :meth:`bound`, which bounds the worst direction from the row
        gain, this evaluates the remainder pixel by pixel on the field grid for
        the given coefficients.

        Args:
            path_gain: Product of the subsequent field operator-norm bounds.
            field: Fixed real or complex input field on the grid.
            basis: Command basis with shape ``(m, *grid)``.
            eps: Physical coefficients with shape (..., m).
            factor: Real or complex multiplier broadcastable to the perturbation.
            pure_phase: Whether the perturbation is purely imaginary. This is
                a static argument under JIT.

        Returns:
            The relative field-error bound per proposal, normalized by the fixed
            input field norm. The bound also applies after weighting by sqrt(w)
            for any focal-plane weights w between zero and one.

        Raises:
            ValueError: If the reference field has zero norm on the host.
        """
        eps = _command(eps, jnp.shape(basis)[0])
        magnitude = jnp.abs(field)
        peak = jnp.max(magnitude, initial=0)
        if not is_traced(peak) and peak == 0:
            raise ValueError("reference field must have nonzero norm")
        normalized_field = magnitude / peak

        z = jnp.asarray(factor) * jnp.tensordot(eps, basis, axes=((-1,), (0,)))
        # The remainder vanishes at dark input pixels even if exp(z) overflows.
        z = jnp.where(magnitude == 0, 0, z)
        path_gain = jnp.asarray(path_gain)
        half_gain = path_gain / 2
        if pure_phase:
            # Fold the gain in before squaring so a small phase keeps its bound.
            pointwise = jnp.abs(jnp.sqrt(half_gain) * z) ** 2
            gain = 1
        else:
            pointwise = jnp.abs(z) ** 2 * jnp.exp(jnp.maximum(z.real, 0))
            gain = half_gain
        grid_axes = tuple(range(-magnitude.ndim, 0))
        relative = l2_norm(normalized_field * pointwise, axis=grid_axes)
        relative = relative / jnp.linalg.norm(normalized_field)
        return jnp.where(path_gain == 0, 0, gain * relative)

    @classmethod
    def from_basis(
        cls,
        *,
        command_law: Literal["affine", "exponential"],
        bounded: bool,
        pure_phase: bool,
        path_gain: ArrayLike,
        field: ArrayLike,
        basis: ArrayLike,
        scale: ArrayLike,
        factor: ArrayLike = 1.0,
        wavelength_domain_nm: ArrayLike | Sequence[float],
        center: ArrayLike = 0,
        exact: bool | None = None,
    ) -> "LinearRemainder":
        """Compute a field-error bound from a command basis.

        Args:
            command_law: Static field dependence on the command.
            bounded: Whether the field path has a declared norm bound.
            pure_phase: Whether the perturbation is purely imaginary.
            path_gain: Product of the subsequent field operator-norm bounds.
            field: Reference input field on the grid.
            basis: Command basis with shape ``(m, *grid)``.
            scale: Physical command scale for each of the m modes.
            factor: Real or complex multiplier broadcastable over the field grid.
            wavelength_domain_nm: Lower and upper wavelengths in nm.
            center: Integer digest words identifying the expansion center.
            exact: Explicit affine proof, inferred for bounded affine bases if omitted.

        Returns:
            A record with the maximum scaled row norm and empty diagnostics.
        """
        field = jnp.asarray(field)
        factored_basis = jnp.asarray(factor) * jnp.asarray(basis)
        dtype = jnp.result_type(field.real, factored_basis.real, 1.0)
        scale = jnp.asarray(scale, dtype=dtype)
        row_gain = peak_row_norm(factored_basis, jnp.ones_like(scale), scale, field)
        return cls(
            command_law=command_law,
            is_exact=(bounded and command_law == "affine") if exact is None else exact,
            bounded=bounded,
            pure_phase=pure_phase,
            path_gain=jnp.asarray(path_gain, dtype=dtype),
            row_gain=row_gain,
            scale=scale,
            wavelength_domain_nm=jnp.asarray(wavelength_domain_nm, dtype=dtype),
            center=center,
            probe_radii=jnp.empty((0, 0), dtype=dtype),
            probe_errors=jnp.empty((0, 0), dtype=dtype),
            suggested_radius=jnp.zeros((), dtype=dtype),
            exceedance_upper=jnp.ones((), dtype=dtype),
        )

    def probe(
        self,
        exact: Callable[[Array], Array],
        linear: Callable[[Array], Array],
        *,
        field_norm: ArrayLike,
        tolerance: ArrayLike,
        radii: ArrayLike,
        n_probes: int,
        seed: int,
        weight: ArrayLike | None = None,
    ) -> "LinearRemainder":
        """Measure field residuals and assess the suggested radius on held-out draws.

        Probe directions are drawn in scaled command coordinates and converted
        to physical coefficients with this record's ``scale``.
        An exactly affine law has zero residual at every radius and therefore
        raises at the precision floor.

        Args:
            exact: Map from physical coefficients of shape (m,) to the exact field.
            linear: Map from physical coefficients of shape (m,) to the linear field.
            field_norm: Fixed positive reference norm of the input field.
            tolerance: Allowed relative field error for choosing the suggested radius.
            radii: Positive radii in scaled command coordinates, as a 1D array.
            n_probes: Number of directions in each of the selection and holdout sets.
            seed: JAX seed for selection. The holdout uses seed + 1.
            weight: Optional field-grid weights in [0, 1]. Defaults to unit weights.

        Returns:
            This record with physical probe norms, relative errors, the largest
            passing scaled radius (zero if none), and a 95 percent
            Clopper-Pearson upper bound on the held-out exceedance probability.
            A nonfinite probe radius, probe error or held-out error sets the probe
            status to NONFINITE and returns a radius of zero and an upper bound
            of one.

        Raises:
            ValueError: If the reference norm or probe count is nonpositive, the
                tolerance is negative or not finite, radii are not positive and
                finite, a weight is invalid, weights are all zero, or a residual
                at a measured radius is below the precision floor.
        """
        require_range("field_norm", field_norm, 0, open_low=True)
        require_range("tolerance", tolerance, 0)
        require_range("radii", radii, 0, open_low=True)
        if n_probes <= 0:
            raise ValueError("n_probes must be positive")
        sqrt_weight = 1.0
        if weight is not None:
            require_range("weight", weight, 0, 1)
            sqrt_weight = jnp.sqrt(jnp.asarray(weight))
            if not jnp.any(sqrt_weight):
                raise ValueError("weight must contain a positive value")

        scale = self.scale
        radii = jnp.asarray(radii, dtype=scale.dtype)
        floor = roundoff(field_norm)

        def sample_directions(key):
            normal = jax.random.normal(key, (n_probes, scale.size), dtype=scale.dtype)
            return (normal / jnp.linalg.norm(normal, axis=-1, keepdims=True)) * scale

        def residual(eps):
            return l2_norm(sqrt_weight * (exact(eps) - linear(eps)))

        directions = sample_directions(jax.random.key(seed))
        proposals = directions[:, None, :] * radii[None, :, None]
        residuals = jax.vmap(jax.vmap(residual))(proposals)
        if jnp.any(residuals < floor):
            raise ValueError("probe residual is below the precision floor")
        errors = residuals / field_norm
        passing = jnp.max(errors, axis=0) <= tolerance
        suggested_radius = jnp.max(jnp.where(passing, radii, 0), initial=0)

        holdout = sample_directions(jax.random.key(seed + 1)) * suggested_radius
        holdout_residuals = jax.vmap(residual)(holdout)
        holdout_errors = holdout_residuals / field_norm
        finite_holdout = jnp.isfinite(holdout_errors)
        # A fallback zero radius is used when no measured radius passes.
        if jnp.any(passing) and jnp.any(finite_holdout & (holdout_residuals < floor)):
            raise ValueError("holdout residual is below the precision floor")
        probe_radii = l2_norm(proposals, axis=-1)
        finite = jnp.all(jnp.isfinite(errors)) & jnp.all(jnp.isfinite(probe_radii))
        if jnp.all(finite_holdout) and finite:
            k = int(jnp.count_nonzero(holdout_errors > tolerance))
            upper = 1.0 if k == n_probes else beta.ppf(0.95, k + 1, n_probes - k)
            probe_status = 0
        else:
            suggested_radius = jnp.zeros_like(suggested_radius)
            upper = 1.0
            probe_status = NONFINITE

        return eqx.tree_at(
            lambda r: (
                r.probe_radii,
                r.probe_errors,
                r.suggested_radius,
                r.exceedance_upper,
                r.probe_status,
            ),
            self,
            (
                probe_radii,
                errors,
                suggested_radius,
                jnp.asarray(upper, dtype=scale.dtype),
                jnp.int32(probe_status),
            ),
        )


def bracket_tail(
    p_above_shifted_up: ArrayLike,
    p_above_shifted_down: ArrayLike,
    p_out: ArrayLike,
) -> tuple[Array, Array]:
    """Bound the true probability of exceeding a threshold.

    Args:
        p_above_shifted_up: Linear-model tail at the raised threshold.
        p_above_shifted_down: Linear-model tail at the lowered threshold.
        p_out: Upper bound on the probability outside the linear range.

    Returns:
        Lower and upper bounds on the true tail probability.
    """
    p_out = jnp.asarray(p_out)
    return (
        jnp.maximum(jnp.asarray(p_above_shifted_up) - p_out, 0),
        jnp.minimum(jnp.asarray(p_above_shifted_down) + p_out, 1),
    )


def tail_resolved(p_tail_requested: ArrayLike, p_out: ArrayLike) -> Array:
    """Check that the out-of-range budget is at most a tenth of the tail.

    Args:
        p_tail_requested: Probability of the requested tail.
        p_out: Upper bound on the probability outside the linear range.

    Returns:
        Boolean array indicating where the out-of-range budget is met.
    """
    return jnp.asarray(p_out) <= jnp.asarray(p_tail_requested) / 10
