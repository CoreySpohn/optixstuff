"""Local expected information on rate and electronic-offset tangents."""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array


def _weigh(weight, tangent):
    """Multiply a tangent by a weight, with a zero weight discarding its pixel.

    A discarded pixel carries a placeholder tangent that may be NaN or
    infinite, and zero times either is NaN.
    """
    return jnp.where(weight != 0, weight * tangent, 0.0)


class AbstractInformation(eqx.Module):
    """Expected information of one scoring law evaluated at a fixed base."""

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

    def factor_transpose(self, vector) -> tuple[Array, Array]:
        """Apply the adjoint of the factor.

        Args:
            vector: Cotangent with the shape returned by factor.

        Returns:
            Rate and offset cotangents.

        Raises:
            NotImplementedError: If the information has no factor.
        """
        raise NotImplementedError("this information operator has no factor")


class _DiagonalInformation(AbstractInformation):
    """Independent-pixel information with optional variance derivative.

    Attributes:
        mean_rate: Whitened rate derivative of the mean.
        mean_offset: Whitened offset derivative, where defined.
        variance_rate: Rate derivative of log variance divided by sqrt(2).
        status: Trial status with any information-specific domain bits.
    """

    mean_rate: Array
    mean_offset: Array | None
    variance_rate: Array | None
    status: Array

    def factor(self, d_rate, d_offset=None) -> Array:
        """Multiply by the whitened mean and variance derivatives.

        Args:
            d_rate: Tangent of the total rate image.
            d_offset: Tangent of the offset image, or None for zero.

        Returns:
            Mean component, stacked with the variance component when present.
        """
        mean = _weigh(self.mean_rate, d_rate)
        if self.mean_offset is not None and d_offset is not None:
            mean = mean + _weigh(self.mean_offset, d_offset)
        if self.variance_rate is None:
            return mean
        return jnp.stack((mean, _weigh(self.variance_rate, d_rate)))

    def factor_transpose(self, vector) -> tuple[Array, Array]:
        """Pull factor cotangents back to rate and offset images.

        Args:
            vector: Cotangent with the shape returned by factor.

        Returns:
            Rate and offset cotangents.
        """
        mean = vector if self.variance_rate is None else vector[0]
        rate = _weigh(self.mean_rate, mean)
        if self.variance_rate is not None:
            rate = rate + _weigh(self.variance_rate, vector[1])
        offset = (
            jnp.zeros_like(rate)
            if self.mean_offset is None
            else _weigh(self.mean_offset, mean)
        )
        return rate, offset
