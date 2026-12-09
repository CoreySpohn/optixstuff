"""Charge diffusion and inter-pixel capacitance of a detector."""

from math import sqrt

import equinox as eqx
import jax.numpy as jnp
import jax.scipy.special as jsp
import numpy as np
from hwoutils.leaves import as_float_leaf, is_concrete
from jaxtyping import Array


def _optional_float_leaf(value):
    """Convert present sensor parameters to strong floating leaves."""
    return None if value is None else as_float_leaf(value)


class PixelResponse(eqx.Module):
    """Spatial response shared by all bands of a detector.

    Both parameters are fit leaves. A fit parameterizes a non-negative width
    and a non-negative, unit-sum coupling kernel. This is the optixstuff
    scalar-frame form (diffusion in pixels); the detector library that owns the
    charge physics has its own, in micrometres, under another name, and the
    field here is retired when its last consumer moves. Construction checks concrete
    values. A traced kernel is not checked for non-negativity or normalization.
    The absolute tolerance on its sum is twice the tap count times the machine
    epsilon of its dtype.

    Attributes:
        diffusion_sigma_px: Isotropic Gaussian width in detector pixels.
            None disables diffusion.
        ipc_kernel: Optional 3 by 3 correlation taps for inter-pixel coupling.
    """

    diffusion_sigma_px: Array | None = eqx.field(
        default=None, converter=_optional_float_leaf
    )
    ipc_kernel: Array | None = eqx.field(default=None, converter=_optional_float_leaf)

    def __check_init__(self):
        """Validate the geometry and physical range of the sensor parameters.

        Raises:
            ValueError: If the width or taps have the wrong shape, a concrete
                value is nonfinite or negative, or the tap sum differs from one
                by more than the construction tolerance.
        """
        sigma = self.diffusion_sigma_px
        if sigma is not None:
            if sigma.shape != ():
                raise ValueError("diffusion_sigma_px must be a scalar")
            if is_concrete(sigma):
                width = np.asarray(sigma)
                if not np.isfinite(width) or width < 0:
                    raise ValueError(
                        "diffusion_sigma_px must be finite and non-negative"
                    )
        kernel = self.ipc_kernel
        if kernel is not None:
            if kernel.shape != (3, 3):
                raise ValueError("ipc_kernel must have shape (3, 3)")
            if is_concrete(kernel):
                taps = np.asarray(kernel)
                if not np.all(np.isfinite(taps) & (taps >= 0)):
                    raise ValueError("ipc_kernel taps must be finite and non-negative")
                tol = 2 * taps.size * np.finfo(taps.dtype).eps
                if np.any(taps > 1 + tol) or abs(taps.sum() - 1) > tol:
                    raise ValueError("ipc_kernel taps must sum to one")

    def subpixel_kernel(self, oversample: int) -> tuple[Array, Array] | None:
        """Integrate the Gaussian over oversampled cells and normalize each axis.

        Cell centers extend four detector pixels on either side of zero, so
        each factor has length 8 * oversample + 1 even when fitting the width.
        A zero width concentrates all charge in the central cell. The mass
        beyond four pixels is redistributed over the retained cells, which is
        negligible for widths up to about one pixel and widens the response
        correctly only below that range.

        Args:
            oversample: Positive static integer giving cells per detector pixel.

        Returns:
            Identical unit-sum factors (ky, kx), or None for an absent width.

        Raises:
            ValueError: If oversample is not a positive integer.
        """
        if (
            isinstance(oversample, bool)
            or not isinstance(oversample, (int, np.integer))
            or oversample < 1
        ):
            raise ValueError("oversample must be a positive integer")
        sigma = self.diffusion_sigma_px
        if sigma is None:
            return None
        oversample = int(oversample)
        radius = 4 * oversample
        distance = jnp.abs(jnp.arange(-radius, radius + 1, dtype=sigma.dtype))
        # Below this width the first cell boundary is at least 40 sigma away.
        # Above the upper bound all retained cells have equal mass to roundoff.
        width = jnp.clip(
            sigma, 0.5 / (40 * oversample), 8 / sqrt(np.finfo(sigma.dtype).eps)
        )
        scale = (1 / (sqrt(2.0) * oversample)) / width
        low = (distance - 0.5) * scale
        high = (distance + 0.5) * scale
        # Complementary tails retain small off-center masses when erf rounds to one.
        weights = jnp.where(
            low > 1, jsp.erfc(low) - jsp.erfc(high), jsp.erf(high) - jsp.erf(low)
        )
        weights = weights / weights.sum()
        return weights, weights
