"""Local expected information on rate and electronic-offset tangents."""

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.precision import like
from jaxtyping import Array


def _weigh(weight, tangent):
    """Multiply a tangent by a weight, with a zero weight discarding its pixel.

    A discarded pixel carries a placeholder tangent that may be NaN or
    infinite, and zero times either is NaN.
    """
    return jnp.where(weight != 0, weight * tangent, 0.0)


class AbstractInformation(eqx.Module):
    """Expected information of one scoring law evaluated at a fixed base.

    Attributes:
        status: Int32 scalar trial word at the base, zero when the operator
            records no bits. Keyword-only, so a subclass may add positional
            fields; a subclass inherits this field rather than redeclaring it.
    """

    status: Array = eqx.field(default=0, converter=jnp.int32, kw_only=True)

    def __check_init__(self):
        """Require an int32 scalar trial word."""
        status = self.status
        if getattr(status, "dtype", None) != jnp.int32 or jnp.shape(status) != ():
            raise ValueError("status must be an int32 scalar trial word")

    def product(self, d_rate, d_offset=None) -> tuple[Array, Array]:
        """Apply the symmetric positive semidefinite information operator.

        Args:
            d_rate: Tangent of the total rate image.
            d_offset: Tangent of the offset image, or None for zero.

        Returns:
            Rate and offset cotangents.

        Raises:
            NotImplementedError: If the operator supplies neither product nor factor.
        """
        return self.factor_transpose(self.factor(d_rate, d_offset))

    def factor(self, d_rate, d_offset=None) -> Array:
        """Apply a square-root factor of the expected information.

        Args:
            d_rate: Tangent of the total rate image.
            d_offset: Tangent of the offset image, or None for zero.

        Returns:
            Factor applied to the joint tangent.

        Raises:
            NotImplementedError: If the information has no factor.
        """
        raise NotImplementedError("this information operator has no factor")

    def factor_transpose(self, vector) -> tuple[Array, Array | None]:
        """Apply the adjoint of the factor.

        Args:
            vector: Cotangent with the shape returned by factor.

        Returns:
            Rate and offset cotangents.

        Raises:
            NotImplementedError: If the information has no factor.
        """
        raise NotImplementedError("this information operator has no factor")


class _CoupledGaussianInformation(AbstractInformation):
    """Gaussian factor with a nonlocal rate-to-moments Jacobian.

    Attributes:
        pushforward: Linear map from a rate tangent to mean and variance tangents.
        active_rate: Input pixels whose rates reach a scored output.
        inverse_sigma: Inverse standard deviation on scored outputs, zero elsewhere.
        variance_weight: Weight of the variance tangent, or None for a mean-only law.
    """

    pushforward: Callable
    active_rate: Array
    inverse_sigma: Array
    variance_weight: Array | None

    def factor(self, d_rate, d_offset=None) -> Array:
        """Mix supported rate tangents before weighting scored outputs.

        Args:
            d_rate: Rate tangent on the input grid.
            d_offset: Optional offset tangent added to the mean.

        Returns:
            The whitened mean tangent, stacked with the weighted variance
            tangent when the law has one.
        """
        # The linearization expects the precision of the widened scoring base.
        rate = like(d_rate, self.inverse_sigma)
        mean, variance = self.pushforward(jnp.where(self.active_rate, rate, 0.0))
        if d_offset is not None:
            mean = mean + d_offset
        mean = _weigh(self.inverse_sigma, mean)
        if self.variance_weight is None:
            return mean
        return jnp.stack((mean, _weigh(self.variance_weight, variance)))

    def factor_transpose(self, vector) -> tuple[Array, Array]:
        """Pull scored directions back to all contributing input pixels.

        Args:
            vector: Direction in the factor's output space.

        Returns:
            The rate and offset cotangents on the input grid.
        """
        zeros = jnp.zeros_like(self.inverse_sigma)
        return jax.linear_transpose(self.factor, zeros, zeros)(like(vector, zeros))


class _DiagonalInformation(AbstractInformation):
    """Independent-pixel information with optional variance derivative.

    Attributes:
        mean_rate: Whitened rate derivative of the mean.
        mean_offset: Whitened offset derivative, where defined.
        variance_rate: Rate derivative of log variance divided by sqrt(2).
        count_law: Static flag for a count law, which has no offset block.
    """

    mean_rate: Array
    mean_offset: Array | None
    variance_rate: Array | None
    count_law: bool = eqx.field(static=True, default=False)

    def factor(self, d_rate, d_offset=None) -> Array:
        """Multiply by the whitened mean and variance derivatives.

        Args:
            d_rate: Tangent of the total rate image.
            d_offset: Tangent of the offset image, or None for zero.

        Returns:
            Mean component, stacked with the variance component when present.

        Raises:
            ValueError: If an offset direction is asked of a count law.
        """
        if self.count_law and d_offset is not None:
            raise ValueError(
                "a count law has no offset direction: its pedestal is fixed "
                "by the binding, so d_offset must be None"
            )
        mean = _weigh(self.mean_rate, d_rate)
        if self.mean_offset is not None and d_offset is not None:
            mean = mean + _weigh(self.mean_offset, d_offset)
        if self.variance_rate is None:
            return mean
        return jnp.stack((mean, _weigh(self.variance_rate, d_rate)))

    def factor_transpose(self, vector) -> tuple[Array, Array | None]:
        """Pull factor cotangents back to rate and offset images.

        Args:
            vector: Cotangent with the shape returned by factor.

        Returns:
            Rate and offset cotangents; the offset cotangent is None for a
            count law.
        """
        mean = vector if self.variance_rate is None else vector[0]
        rate = _weigh(self.mean_rate, mean)
        if self.variance_rate is not None:
            rate = rate + _weigh(self.variance_rate, vector[1])
        if self.count_law:
            return rate, None
        offset = (
            jnp.zeros_like(rate)
            if self.mean_offset is None
            else _weigh(self.mean_offset, mean)
        )
        return rate, offset
