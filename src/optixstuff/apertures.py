"""Aperture geometry for pixel totals and reconstructed source intensities.

Circular.weights_on uses absolute (column, row) pixel coordinates. Its
fractions apply to pixel totals. For continuous photometry, performance
curves integrate reconstructed intensities on the same geometric region.
"""

import math
from dataclasses import dataclass
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.leaves import require_range
from hwoutils.precision import promoted_dtype
from jax.typing import ArrayLike

from optixstuff.grids import PixelGrid


@jax.custom_jvp
def _circle_square_weights(rows, cols, radius):
    """Exact disk overlap of unit squares centered at rows and cols.

    Integrate sqrt(radius**2 - x**2) analytically in each quadrant,
    then difference its rectangle primitive at the four square corners.
    The angle is atan2(z, w) with w = sqrt(radius**2 - z**2) supplied by the
    caller where it is known exactly: arcsin(z / radius) loses about
    sqrt(eps) relative near z = radius, where its slope diverges.
    """

    def primitive(x, y):
        a = jnp.minimum(jnp.abs(x), radius)
        b = jnp.minimum(jnp.abs(y), radius)
        w_a = jnp.sqrt(jnp.maximum(radius**2 - a**2, 0.0))
        chord = jnp.sqrt(jnp.maximum(radius**2 - b**2, 0.0))
        clipped = chord < a
        split = jnp.where(clipped, chord, a)
        # At split = chord the complementary leg is b exactly.
        w_split = jnp.where(clipped, b, w_a)

        def integral(z, w):
            return 0.5 * (z * w + radius**2 * jnp.arctan2(z, w))

        return (
            jnp.sign(x)
            * jnp.sign(y)
            * (b * split + integral(a, w_a) - integral(split, w_split))
        )

    fraction = (
        primitive(cols + 0.5, rows + 0.5)
        - primitive(cols - 0.5, rows + 0.5)
        - primitive(cols + 0.5, rows - 0.5)
        + primitive(cols - 0.5, rows - 0.5)
    )
    inner = (jnp.abs(rows) + 0.5) ** 2 + (jnp.abs(cols) + 0.5) ** 2 <= radius**2
    outer = (
        jnp.maximum(jnp.abs(rows) - 0.5, 0) ** 2
        + jnp.maximum(jnp.abs(cols) - 0.5, 0) ** 2
        >= radius**2
    )
    return jnp.where(
        inner,
        jnp.ones_like(fraction),
        jnp.where(outer, jnp.zeros_like(fraction), jnp.clip(fraction, 0, 1)),
    )


@_circle_square_weights.defjvp
def _circle_square_jvp(primals, tangents):
    """Differentiate by the chord crossing each face, including at tangency."""
    rows, cols, radius = primals
    dr, dc, dradius = tangents

    def chord(x, y):
        square = radius**2 - x**2
        half = jnp.where(square > 0, jnp.sqrt(jnp.where(square > 0, square, 1)), 0)
        return jnp.maximum(0, jnp.minimum(y + 0.5, half) - jnp.maximum(y - 0.5, -half))

    area = _circle_square_weights(*primals)
    left, right = chord(cols - 0.5, rows), chord(cols + 0.5, rows)
    bottom, top = chord(rows - 0.5, cols), chord(rows + 0.5, cols)
    # Jointly scaling the four faces and radius scales area quadratically.
    radial = (
        2 * area
        - (cols + 0.5) * right
        + (cols - 0.5) * left
        - (rows + 0.5) * top
        + (rows - 0.5) * bottom
    ) / radius
    return area, (top - bottom) * dr + (right - left) * dc + radial * dradius


class ApertureWeights(eqx.Module):
    """Fraction of each pixel captured by a fixed circular aperture.

    Attributes:
        weights: Unnormalized overlap fractions (Y, X).
        clipped: Scalar flag for a disk extending past an outer pixel face.
    """

    weights: jax.Array
    clipped: jax.Array

    @property
    def sum_w(self) -> jax.Array:
        """Captured area in pixels."""
        return jnp.sum(self.weights)

    @property
    def sum_w2(self) -> jax.Array:
        """Effective pixel count for independent, equal-variance noise."""
        return jnp.sum(self.weights**2)

    def solid_angle_sr(self, grid: PixelGrid, *, wavelength_nm=None) -> jax.Array:
        """Return captured solid angle in steradians on the supplied grid.

        Args:
            grid: Angular grid the weights were computed on.
            wavelength_nm: Wavelength defining lambda/D for a diffraction grid.

        Returns:
            Solid angle of the part inside the grid.
        """
        if grid.shape != self.weights.shape:
            raise ValueError("grid and weights must have the same shape")
        if grid.unit == "lod":
            if wavelength_nm is None:
                raise ValueError("a lod grid requires wavelength_nm for solid angle")
            grid = grid.to_arcsec(wavelength_nm)
        return self.sum_w * grid.cell_area("sr")

    def moments(self, image: ArrayLike, *, variance=None, covariance_action=None):
        """Reduce pixel totals and either independent or correlated noise.

        Args:
            image: Pixel totals (Y, X).
            variance: Independent pixel variances (Y, X).
            covariance_action: For correlated pixels, a callable returning
                the pixel covariance applied to the supplied weights.

        Returns:
            Weighted sum and its variance in squared image units.

        Raises:
            ValueError: If the noise model is missing, ambiguous or misaligned.
        """
        if (variance is None) == (covariance_action is None):
            raise ValueError("supply independent variance or a covariance_action")
        w = self.weights
        image = jnp.asarray(image)
        if image.shape != w.shape:
            raise ValueError("image and weights must have the same shape")
        if variance is not None:
            variance = jnp.asarray(variance)
            if variance.shape != w.shape:
                raise ValueError("variance and weights must have the same shape")
            applied = w * variance
        else:
            applied = covariance_action(w)
            if jnp.shape(applied) != w.shape:
                raise ValueError("covariance_action must preserve the weights shape")
        return jnp.sum(w * image), jnp.sum(w * applied)


@partial(jax.jit, static_argnames=("shape",))
def _disk_coverage(shape, center_xy_px, radius_px):
    """Evaluate all pixel overlaps in one program per image shape."""
    x, y = center_xy_px
    ny, nx = shape
    rows = jnp.arange(ny, dtype=y.dtype)[:, None] - y
    cols = jnp.arange(nx, dtype=x.dtype)[None, :] - x
    clearance = jnp.minimum(jnp.minimum(x, nx - 1 - x), jnp.minimum(y, ny - 1 - y))
    return ApertureWeights(
        _circle_square_weights(rows, cols, radius_px), radius_px > clearance + 0.5
    )


@dataclass(frozen=True)
class Circular:
    """Circle of radius ``radius_lod`` with a named centre convention.

    ``centre="source"`` (default) uses the supplied source position exactly,
    without a peak search: one aperture fixed in angle per band must have a
    centre independent of pixelization. ``centre="peak"`` follows the PSF's
    refined local peak instead.

    Attributes:
        radius_lod: Circle radius in lambda/D units of the Image's frame. Must be
            finite and positive.
        centre: Center convention, ``"source"`` (the supplied source position) or
            ``"peak"`` (the refined local PSF peak).
    """

    radius_lod: float
    centre: str = "source"

    def __post_init__(self):
        """Validate the static rule parameter."""
        require_range("radius_lod", self.radius_lod, 0.0, open_low=True)
        if not isinstance(self.centre, str) or self.centre not in ("source", "peak"):
            raise ValueError('centre must be "source" or "peak"')

    def weights_on(
        self, grid: PixelGrid, center_xy_px: ArrayLike, *, wavelength_nm=None
    ) -> ApertureWeights:
        """Measure exact disk coverage on square pixels without an image.

        Args:
            grid: A lambda/D grid or an arcsec grid carrying a diffraction frame.
            center_xy_px: Absolute (column, row) in pixel-center coordinates.
            wavelength_nm: Wavelength setting the radius on an arcsec grid.
                On a lambda/D grid the radius and pitch share the same unit.

        Returns:
            Fractional weights and a clipping flag, with no edge renormalization.

        Raises:
            ValueError: For nonconformal pixels, missing angular scale, or an
                invalid center. A peak search requires the image-based weights.
        """
        if self.centre != "source":
            raise ValueError("peak centering requires an image")
        if grid.unit not in ("lod", "arcsec") or grid.frame is None:
            raise ValueError("a circle needs a lod or arcsec grid with a frame")
        dtype = promoted_dtype(center_xy_px, wavelength_nm)
        center = jnp.asarray(center_xy_px, dtype=dtype)
        if center.shape != (2,):
            raise ValueError("center_xy_px must have shape (2,)")
        require_range("center_xy_px", center_xy_px)
        if wavelength_nm is not None:
            if jnp.ndim(wavelength_nm) != 0:
                raise ValueError("wavelength_nm must be scalar")
            require_range("wavelength_nm", wavelength_nm, 0.0, open_low=True)
        (a, b), (c, d) = grid.basis
        if not ((a == d and b == -c) or (a == -d and b == c)):
            raise ValueError("a circle requires conformal square pixels")
        radius = self.radius_lod / math.hypot(a, c)
        if grid.unit == "arcsec":
            if wavelength_nm is None:
                raise ValueError("an arcsec grid requires wavelength_nm")
            radius = radius * grid.frame.lod_to_arcsec(wavelength_nm)
        return _disk_coverage(
            grid.shape,
            center,
            jnp.asarray(radius, dtype=dtype),
        )

    def weights(self, psf, source_position, *, oversample=10):
        """Use weights_on for a fixed center or the image for a legacy peak.

        Args:
            psf: Source image on a diffraction grid.
            source_position: Source (x, y) in lambda/D.
            oversample: Sampling factor for the legacy peak search only.

        Returns:
            Native overlap fractions at the image precision.
        """
        from .performance import _aperture_weights

        return _aperture_weights(self, psf, source_position, oversample)


#: The photometric core used when a caller names no rule: a 0.7 lambda/D circle.
DEFAULT_APERTURE_RULE = Circular(0.7)


@dataclass(frozen=True)
class HalfMaximum:
    """Region about the PSF peak by construction, above ``fraction`` of it.

    Only the connected component of the refined source-local peak is used.

    Attributes:
        fraction: Level, as a fraction of the refined local peak, above which the
            region is kept. Strictly between zero and one.
    """

    fraction: float = 0.5

    def __post_init__(self):
        """Validate the static rule parameter."""
        require_range(
            "fraction", self.fraction, 0.0, 1.0, open_low=True, open_high=True
        )

    def weights(self, psf, source_position, *, oversample=10):
        """Fractional native-pixel coverage from the band-limited level set.

        Args:
            psf: Per-pixel source-flux Image the weights are laid on.
            source_position: Source position (x, y) in lambda/D units of the Image's
                frame.
            oversample: Subpixel sampling factor per axis used to refine the peak and
                the level set.

        Returns:
            Fractional native-pixel coverage on the PSF Image's grid, in the dtype
            of its data and on its device.
        """
        from .performance import _aperture_weights

        return _aperture_weights(self, psf, source_position, oversample)


ApertureRule = Circular | HalfMaximum
