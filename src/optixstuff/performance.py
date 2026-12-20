"""Aperture quadrature and immutable, single-axis photometric records.

All inputs are source-flux Images and lambda/D coordinates; no data reader is
required. Host construction prepares geometry and interpolation coefficients.
"""

from __future__ import annotations

import functools
import warnings
from dataclasses import replace
from types import MappingProxyType
from typing import ClassVar

import equinox as eqx
import interpax
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.interpolation import host_knot_coordinates, interp_linear
from hwoutils.leaves import (
    HostGrid,
    as_float_leaf,
    canonical,
    is_concrete,
    is_traced,
)
from hwoutils.map_coordinates import map_coordinates
from hwoutils.numerics import COARSEST
from hwoutils.precision import host_build, like, precision_of
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import root_scalar
from scipy.sparse import csr_array, vstack

from optixstuff.grids import (
    Frame,
    Image,
    Measure,
    PixelGrid,
    footprint_overlap,
    integrate_footprints,
)
from optixstuff.radial import radial_profile

from .apertures import ApertureRule, Circular, HalfMaximum

# Revision 2 integrates source-centered circular leakage on the throughput lattice.
RECORD_ALGORITHM_VERSION = 2
CORE_OVERSAMPLE = 10
PEAK_SEARCH_RADIUS_LOD = 1.0
CORE_WINDOW_LOD = 3.0
PROFILE_STEP_PIX = 0.25
RING_RULE = "aperture_ring_mean"
LEAKAGE_RULES = ("aperture_mean", RING_RULE, "azimuthal_ring_mean")
# Quantities that carry the leakage of the star and so depend on its diameter.
DIAMETER_QUANTITIES = (
    "leakage_fraction",
    "leakage_fraction_variance",
    "leakage_density_lod2",
    "leakage_density_variance_lod2",
    "raw_contrast",
)
# A record at one diameter serves a star within this relative tolerance of it
# (plus the absolute floor): the leakage excess grows as the diameter squared.
_SINGLE_DIAMETER_RTOL = 1e-3  # tol: physical, 0.1% of the profile diameter
_SINGLE_DIAMETER_ATOL = 1e-6  # tol: physical, 1e-6 lambda/D at zero diameter
# Slack, as a fraction of the largest tabulated diameter, on the table's range.
_DIAMETER_RANGE_RTOL = 1e-6  # tol: algorithm, one ppm of the final diameter
_QUINTIC_PAD = 48


def core_window_half_width_pix(pixel_scale_lod: float) -> int:
    """Half-width in pixels of the core-area window for a pixel scale.

    Args:
        pixel_scale_lod: Pixel scale in lambda/D per pixel.

    Returns:
        Half-width in pixels covering ``CORE_WINDOW_LOD`` lambda/D, rounded up.
    """
    return int(np.ceil(CORE_WINDOW_LOD / pixel_scale_lod))


def _band_limited_samples(spectrum, start, n_pix, oversample):
    """Inverse-DFT basis onto the subpixel centers of ``n_pix`` pixels.

    Row ``j`` evaluates the image's trigonometric interpolant at pixel
    coordinate ``start + (j + 0.5) / oversample - 0.5``, the center of
    subpixel ``j`` counted from pixel ``start``.
    """
    size = spectrum.shape[0]
    dtype = jnp.finfo(spectrum.dtype).dtype
    offsets = (jnp.arange(n_pix * oversample, dtype=dtype) + 0.5) / oversample
    coords = jnp.asarray(start, dtype=dtype) + offsets - 0.5
    freqs = jnp.fft.fftfreq(size, dtype=dtype)
    return jnp.exp(2j * jnp.pi * coords[:, None] * freqs[None, :]) / size


@functools.partial(
    jax.jit, static_argnames=("oversample", "half_width_pix", "return_gradient")
)
def core_subpixel_window(
    psf,
    oversample: int = CORE_OVERSAMPLE,
    half_width_pix: int = 12,
    nominal_center=None,
    search_radius_pix=None,
    return_gradient=False,
):
    """The PSF's band-limited interpolant on subpixels about the source peak.

    The window is ``2 * half_width_pix + 1`` pixels on a side (clipped to the
    image) about the brightest pixel, and each pixel is split into
    ``oversample`` x ``oversample`` subpixels. The values are the PSF's
    trigonometric interpolant, a matrix DFT of the whole image evaluated at
    the subpixel centers, in the PSF's units (flux per pixel at that point).
    This is the image :func:`truncation_core` thresholds.

    Args:
        psf: 2-D PSF image.
        oversample: Subpixels per pixel side.
        half_width_pix: Half-width in pixels of the window.
        nominal_center: Optional source (row, column) in original pixels.
        search_radius_pix: Peak-search radius about ``nominal_center``.
        return_gradient: Also return the two spectral derivatives, in
            intensity per original pixel coordinate.

    Returns:
        ``(fine, start_y, start_x)``: the subpixel image, and the row and
        column of the window's first pixel in ``psf``. With
        ``return_gradient=True``, append ``grad_y, grad_x``.
    """
    center = _peak_index(psf, nominal_center, search_radius_pix)
    return _subpixel_window_at(psf, center, oversample, half_width_pix, return_gradient)


def _subpixel_window_at(psf, center, oversample, half_width_pix, return_gradient=False):
    """Evaluate a window about a supplied center without searching for a peak."""
    ny, nx = psf.shape
    n_y = min(2 * half_width_pix + 1, ny)
    n_x = min(2 * half_width_pix + 1, nx)
    center = jnp.asarray(center)
    # An integer centre (a located sample) is already a pixel index.
    row, col = center if center.dtype.kind in "iu" else jnp.rint(center).astype(int)

    start_y = jnp.clip(row - half_width_pix, 0, ny - n_y)
    start_x = jnp.clip(col - half_width_pix, 0, nx - n_x)
    spectrum = jnp.fft.fft2(psf)
    basis_y = _band_limited_samples(spectrum, start_y, n_y, oversample)
    basis_x = _band_limited_samples(spectrum.T, start_x, n_x, oversample)
    fine = jnp.real(basis_y @ spectrum @ basis_x.T)
    if return_gradient:
        dtype = psf.dtype
        grad_y = jnp.real(
            (basis_y * (2j * jnp.pi * jnp.fft.fftfreq(ny, dtype=dtype)))
            @ spectrum
            @ basis_x.T
        )
        grad_x = jnp.real(
            basis_y
            @ spectrum
            @ (basis_x * (2j * jnp.pi * jnp.fft.fftfreq(nx, dtype=dtype))).T
        )
        return fine, start_y, start_x, grad_y, grad_x
    return fine, start_y, start_x


def _peak_index(image, nominal_center=None, search_radius_pix=None, valid=None):
    """Locate the brightest sample within the nominal source's search disk."""
    if nominal_center is None:
        return jnp.unravel_index(jnp.argmax(image), image.shape)
    rows = jnp.arange(image.shape[0])[:, None] - nominal_center[0]
    cols = jnp.arange(image.shape[1])[None, :] - nominal_center[1]
    inside = rows**2 + cols**2 <= search_radius_pix**2
    # Native offsets beyond the image retain the global, in-image core.
    valid = _nominal_in_image(nominal_center, image.shape) if valid is None else valid
    # An integer image has no -inf; its minimum is below every real sample.
    if jnp.issubdtype(image.dtype, jnp.integer):
        floor = jnp.asarray(jnp.iinfo(image.dtype).min, dtype=image.dtype)
    else:
        floor = jnp.asarray(-jnp.inf, dtype=image.dtype)
    candidates = jnp.where(inside | ~valid, image, floor)
    return jnp.unravel_index(jnp.argmax(candidates), image.shape)


def _nominal_in_image(nominal_center, shape):
    """Keep source validity in original image coordinates."""
    return (
        (nominal_center[0] >= 0)
        & (nominal_center[0] < shape[0])
        & (nominal_center[1] >= 0)
        & (nominal_center[1] < shape[1])
    )


def _window_peak(
    fine, start_y, start_x, oversample, nominal_center, search_radius_pix, image_shape
):
    """Peak sample in a window, restricted in global pixel coordinates."""
    center = (
        None
        if nominal_center is None
        else (
            (nominal_center[0] - start_y + 0.5) * oversample - 0.5,
            (nominal_center[1] - start_x + 0.5) * oversample - 0.5,
        )
    )
    row, col = _peak_index(
        fine,
        center,
        search_radius_pix * oversample,
        valid=None
        if nominal_center is None
        else _nominal_in_image(nominal_center, image_shape),
    )
    dtype = fine.dtype
    return jnp.array(
        [
            start_y + (row.astype(dtype) + 0.5) / oversample - 0.5,
            start_x + (col.astype(dtype) + 0.5) / oversample - 0.5,
        ]
    )


def _refine_peak(psf, center, oversample, nominal_center=None, search_radius_pix=None):
    """Refine an interior maximum using derivatives of the same DFT basis.

    Interior Newton steps require a negative-definite Hessian and stay
    within one subpixel of the initial sample. Near the search-disk boundary,
    also optimize along its circumference; flat maxima stay put.
    """
    spectrum = jnp.fft.fft2(psf)
    fy = 2j * jnp.pi * jnp.fft.fftfreq(psf.shape[0], dtype=psf.dtype)
    fx = 2j * jnp.pi * jnp.fft.fftfreq(psf.shape[1], dtype=psf.dtype)

    def evaluate(point):
        modes = (
            jnp.exp(fy * point[0])[:, None]
            * spectrum
            * jnp.exp(fx * point[1])[None, :]
            / psf.size
        )
        value = jnp.real(jnp.sum(modes))
        gy = jnp.real(jnp.sum(modes * fy[:, None]))
        gx = jnp.real(jnp.sum(modes * fx[None, :]))
        yy = jnp.real(jnp.sum(modes * fy[:, None] ** 2))
        xx = jnp.real(jnp.sum(modes * fx[None, :] ** 2))
        yx = jnp.real(jnp.sum(modes * fy[:, None] * fx[None, :]))
        det = yy * xx - yx**2
        safe_det = jnp.where(det > 0, det, jnp.ones_like(det))
        step = jnp.array([xx * gy - yx * gx, yy * gx - yx * gy]) / safe_det
        return (
            value,
            step,
            (yy < 0) & (det > 0),
            jnp.array([gy, gx]),
            jnp.array([[yy, yx], [yx, xx]]),
        )

    def refine(_, point):
        _, step, maximum, _, _ = evaluate(point)
        candidate = point - step
        accept = maximum & jnp.all(jnp.abs(candidate - center) <= 1 / oversample)
        return jnp.where(accept, candidate, point)

    point = jax.lax.fori_loop(0, 3, refine, center)
    if nominal_center is not None:
        nominal = jnp.asarray(nominal_center)
        in_image = jnp.all(nominal >= 0) & jnp.all(nominal < jnp.array(psf.shape))
        distance = jnp.linalg.norm(center - nominal)
        inside = jnp.linalg.norm(point - nominal) <= search_radius_pix
        point = jnp.where(in_image & ~inside, center, point)

        def boundary_peak(point):
            def on_circle(angle):
                return nominal + search_radius_pix * jnp.array(
                    [jnp.sin(angle), jnp.cos(angle)]
                )

            def refine_angle(_, angle):
                candidate = on_circle(angle)
                _, _, _, gradient, hessian = evaluate(candidate)
                radial = candidate - nominal
                tangent = jnp.array([radial[1], -radial[0]])
                first = gradient @ tangent
                second = tangent @ hessian @ tangent - gradient @ radial
                step = first / jnp.where(second < 0, second, jnp.ones_like(second))
                limit = jnp.asarray(0.2, dtype=step.dtype)
                return angle - jnp.where(
                    second < 0, jnp.clip(step, -limit, limit), jnp.zeros_like(step)
                )

            delta = center - nominal
            angle = jnp.arctan2(delta[0], delta[1])
            angle = jax.lax.fori_loop(0, 5, refine_angle, angle)
            candidate = on_circle(angle)
            valid = jnp.all(candidate >= -0.5) & jnp.all(
                candidate <= jnp.asarray(psf.shape, dtype=psf.dtype) - 0.5
            )
            better = evaluate(candidate)[0] > evaluate(point)[0]
            return jnp.where(valid & better, candidate, point)

        point = jax.lax.cond(
            in_image & (distance >= search_radius_pix - 2 / oversample),
            boundary_peak,
            lambda p: p,
            point,
        )
    return point, evaluate(point)[0]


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


def _require_host_photometry(*inputs):
    if not is_concrete(inputs):
        raise TypeError(
            "Photometry preparation requires concrete images and coordinates"
        )


@functools.partial(
    jax.jit, static_argnames=("oversample", "half_width_pix", "return_samples")
)
def circular_aperture(
    psf,
    radius_pix,
    pixel_scale_lod,
    oversample: int = CORE_OVERSAMPLE,
    half_width_pix: int = 12,
    star_psf=None,
    nominal_center=None,
    fixed_center=None,
    star_frame=None,
    return_samples=False,
):
    """Flux and exact area of a circle on the PSF's trigonometric interpolant.

    Each subpixel carries its exact area fraction inside ``radius_pix``.
    Flux is the sum of these weights times the interpolated center intensity,
    divided by ``oversample**2``; area is their sum times the subpixel solid
    angle. The circle is centered on the refined interpolated peak. An optional
    ``nominal_center=(row, column)`` restricts the peak search to a disk of
    radius :data:`PEAK_SEARCH_RADIUS_LOD` in lambda/D about the source.
    Set ``fixed_center=(row, column)`` for photometry at a known centroid
    on any image, without peak search. It takes precedence over
    ``nominal_center``. No flux renormalization or clipping is applied.

    The window must contain the circle plus a margin for locating the peak;
    it is clipped to the image as in :func:`core_subpixel_window`. When
    ``star_psf`` is supplied, its interpolant is measured at the same global
    coordinates through the same weights as the planet. An optional
    ``star_frame=(star_cy,star_cx,off_cy,off_cx,pitch_ratio)`` maps detector
    coordinates to a distinct stellar frame and converts pixel areas.
    Sampling at 0.5 lambda/D per pixel or finer is required for an unaliased
    reconstruction; finite-image periodic boundaries can still affect edges.
    This kernel uses the active JAX precision and supports ``jit`` and
    ``vmap``. Performance curves evaluate it in float64 to avoid cancellation
    in faint stellar sums, without changing the global precision setting.

    Returns:
        ``(planet_flux, area, star_flux)``; ``star_flux`` is zero when omitted.

    Args:
        psf: 2-D PSF image, flux per pixel.
        radius_pix: Circle radius in pixels.
        pixel_scale_lod: Pixel scale in lambda/D per pixel.
        oversample: Subpixels per pixel side.
        half_width_pix: Half-width in pixels of the measurement window.
        star_psf: Optional stellar image measured through the same weights.
        nominal_center: Optional source (row, column) in pixels restricting the
            peak search.
        fixed_center: Optional (row, column) in pixels of the circle center, with
            no peak search.
        star_frame: Optional ``(star_cy, star_cx, off_cy, off_cx, pitch_ratio)``
            mapping detector coordinates to the stellar frame.
        return_samples: Return the subpixel image, circle weights and window
            start instead of the sums, as ``(fine, circle, start_y, start_x)``.
    """
    search_radius = PEAK_SEARCH_RADIUS_LOD / pixel_scale_lod
    if fixed_center is None:
        fine, start_y, start_x = core_subpixel_window(
            psf, oversample, half_width_pix, nominal_center, search_radius
        )
        center = _window_peak(
            fine, start_y, start_x, oversample, nominal_center, search_radius, psf.shape
        )
        refined, _ = _refine_peak(
            psf, center, oversample, nominal_center, search_radius
        )
    else:
        refined = jnp.asarray(fixed_center)
        fine, start_y, start_x = _subpixel_window_at(
            psf, refined, oversample, half_width_pix
        )
    # The refined peak can lie across the search disk from the native peak.
    # Recenter the integration window so its edge cannot clip an interior disk.
    fine, start_y, start_x = _subpixel_window_at(
        psf, refined, oversample, half_width_pix
    )
    rows = (
        start_y
        + (jnp.arange(fine.shape[0], dtype=fine.dtype)[:, None] + 0.5) / oversample
        - 0.5
        - refined[0]
    ) * oversample
    cols = (
        start_x
        + (jnp.arange(fine.shape[1], dtype=fine.dtype)[None, :] + 0.5) / oversample
        - 0.5
        - refined[1]
    ) * oversample
    circle = _circle_square_weights(rows, cols, radius_pix * oversample)
    if return_samples:
        return fine, circle, start_y, start_x
    flux = jnp.sum(circle * fine) / oversample**2
    area = jnp.sum(circle) * (pixel_scale_lod / oversample) ** 2
    star_flux = 0.0
    if star_psf is not None:
        spectrum = jnp.fft.fft2(star_psf)
        if star_frame is None:
            basis_y = _band_limited_samples(
                spectrum, start_y, fine.shape[0] // oversample, oversample
            )
            basis_x = _band_limited_samples(
                spectrum.T, start_x, fine.shape[1] // oversample, oversample
            )
            area_ratio = 1.0
        else:
            star_cy, star_cx, off_cy, off_cx, pitch_ratio = star_frame
            row_coords = (
                star_cy
                + (
                    start_y
                    + (jnp.arange(fine.shape[0]) + 0.5) / oversample
                    - 0.5
                    - off_cy
                )
                * pitch_ratio
            )
            col_coords = (
                star_cx
                + (
                    start_x
                    + (jnp.arange(fine.shape[1]) + 0.5) / oversample
                    - 0.5
                    - off_cx
                )
                * pitch_ratio
            )
            basis_y = (
                jnp.exp(
                    2j
                    * jnp.pi
                    * row_coords[:, None]
                    * jnp.fft.fftfreq(star_psf.shape[0])
                )
                / star_psf.shape[0]
            )
            basis_x = (
                jnp.exp(
                    2j
                    * jnp.pi
                    * col_coords[:, None]
                    * jnp.fft.fftfreq(star_psf.shape[1])
                )
                / star_psf.shape[1]
            )
            area_ratio = pitch_ratio**2
        star_fine = jnp.real(basis_y @ spectrum @ basis_x.T) * area_ratio
        star_flux = jnp.sum(circle * star_fine) / oversample**2
    return flux, area, star_flux


def _level_set_weights(fine, grad_y, grad_x, threshold, oversample):
    """Fraction of each subpixel above the tangent-plane threshold."""
    # Exact area under the local tangent line in a square. The sum of two
    # independent uniforms has a trapezoidal CDF; this also handles an
    # axis-aligned normal without dividing by its vanishing component.
    a = jnp.maximum(jnp.abs(grad_y), jnp.abs(grad_x)) / oversample
    b = jnp.minimum(jnp.abs(grad_y), jnp.abs(grad_x)) / oversample
    z = jnp.abs(fine - threshold)
    safe_a = jnp.where(a > 0, a, jnp.ones_like(a))
    safe_b = jnp.where(b > 0, b, jnp.ones_like(b))
    tail = jnp.where(
        z <= (a - b) / 2,
        0.5 - z / safe_a,
        jnp.maximum((a + b) / 2 - z, 0) ** 2 / (2 * safe_a * safe_b),
    )
    core = jnp.where(fine >= threshold, 1 - tail, tail)
    return jnp.where(a > 0, core, (fine > threshold).astype(fine.dtype))


def _global_truncation(psf, threshold, pixel_scale_lod, oversample):
    """Integrate the whole interpolant in strips with bounded working memory."""
    ny, nx = psf.shape
    spectrum = jnp.fft.fft2(psf)
    fx = jnp.fft.fftfreq(nx)
    # Zero-pad Fourier modes onto the same subpixel centers as the matrix
    # DFT window. Keep the signed Nyquist mode, then take the real part only
    # after both axes have been evaluated, as in core_subpixel_window.
    modes = jnp.mod(jnp.rint(fx * nx).astype(int), nx * oversample)
    phase = jnp.exp(2j * jnp.pi * fx * (0.5 / oversample - 0.5))
    padded = jnp.zeros((ny, nx * oversample), dtype=spectrum.dtype)
    along_x = (
        jnp.fft.ifft(padded.at[:, modes].set(spectrum * phase), axis=1) * oversample
    )
    dx = (
        jnp.fft.ifft(
            padded.at[:, modes].set(spectrum * phase * (2j * jnp.pi * fx)), axis=1
        )
        * oversample
    )
    strip_height = min(4, ny)

    def integrate(index, state):
        total, highest, count = state
        start = index * strip_height
        basis = _band_limited_samples(spectrum, start, strip_height, oversample)
        fine = jnp.real(basis @ along_x)
        gy = jnp.real((basis * (2j * jnp.pi * jnp.fft.fftfreq(ny))) @ along_x)
        gx = jnp.real(basis @ dx)
        weights = _level_set_weights(fine, gy, gx, threshold, oversample)
        inside = start + jnp.arange(strip_height * oversample) / oversample < ny
        weights = jnp.where(inside[:, None], weights, 0.0)
        maximum = jnp.max(jnp.where(inside[:, None], fine, -jnp.inf))
        ties = jnp.sum((fine == maximum) & inside[:, None], dtype=jnp.int32)
        count = jnp.where(
            maximum > highest, ties, jnp.where(maximum == highest, count + ties, count)
        )
        return (
            total + jnp.array([jnp.sum(weights * fine), jnp.sum(weights)]),
            jnp.maximum(highest, maximum),
            count,
        )

    sums, highest, count = jax.lax.fori_loop(
        0,
        (ny + strip_height - 1) // strip_height,
        integrate,
        (
            jnp.zeros(2, dtype=along_x.real.dtype),
            jnp.array(-jnp.inf, dtype=along_x.real.dtype),
            jnp.array(0, dtype=jnp.int32),
        ),
    )
    sums = jnp.where(highest > threshold, sums, jnp.array([highest * count, count]))
    return sums[0] / oversample**2, sums[1] * (pixel_scale_lod / oversample) ** 2


@functools.partial(jax.jit, static_argnames=("oversample", "half_width_pix"))
def _truncation_samples(
    psf, fraction, pixel_scale_lod, oversample, half_width_pix, nominal_center
):
    search_radius = PEAK_SEARCH_RADIUS_LOD / pixel_scale_lod
    fine, start_y, start_x, grad_y, grad_x = core_subpixel_window(
        psf,
        oversample,
        half_width_pix,
        nominal_center,
        search_radius,
        return_gradient=True,
    )
    center = _window_peak(
        fine, start_y, start_x, oversample, nominal_center, search_radius, psf.shape
    )
    _, peak = _refine_peak(psf, center, oversample, nominal_center, search_radius)
    threshold = fraction * peak
    core = _level_set_weights(fine, grad_y, grad_x, threshold, oversample)
    core = jnp.where(
        jnp.any(fine > threshold), core, (fine == jnp.max(fine)).astype(fine.dtype)
    )
    return fine, core, start_y, start_x, threshold


@functools.partial(jax.jit, static_argnames=("oversample", "half_width_pix"))
def truncation_core(
    psf,
    fraction,
    pixel_scale_lod,
    oversample: int = CORE_OVERSAMPLE,
    half_width_pix: int = 12,
    nominal_center=None,
):
    """Throughput and area of the region where a PSF exceeds a fraction of its peak.

    A subpixel's weight is the exact square fraction on the bright side of
    the tangent to the level set at its center. Both the intensity and its
    gradient come from the same trigonometric interpolant (derivatives of
    the DFT basis). Area and throughput use the same weights. This local
    linear boundary approximation is second order in subpixel width.

    The threshold is ``fraction`` times the refined interpolated peak.
    If no subpixel exceeds it, the original ``fine == fine.max()`` safeguard
    selects all tied peak samples across the measurement domain: the local
    window for an in-image source, otherwise the whole image.

    With an in-image ``nominal_center``, the peak search stays within
    :data:`PEAK_SEARCH_RADIUS_LOD` of that position and only the local core
    window contributes. This excludes unrelated leakage elsewhere inside the
    IWA. Without a nominal position, or for a native offset outside the image,
    retain the global peak and integrate the whole image in strips with the
    same interpolant and fractional weights, preserving in-image power.

    An intensity PSF sampled at 0.5 lambda/D per pixel or finer supports
    band-limited reconstruction. The default ten subpixels per side resolve
    the tested Airy boundaries to 0.1%; finite-image interpolation and more
    complicated level sets still require convergence checks.

    The shapes are fixed by the static arguments, so the function is
    ``jit``-compiled once and can be ``vmap``-ped over a stack of PSFs.

    Args:
        psf: 2-D PSF image.
        fraction: Fraction of the peak that bounds the core.
        pixel_scale_lod: Pixel scale in lambda/D per pixel.
        oversample: Subpixels per pixel side.
        half_width_pix: Half-width in pixels of the subpixel window, clipped
            to the image.
        nominal_center: Optional source (row, column) in original pixels.

    Returns:
        ``(throughput, area)``: the core throughput in the PSF's flux units
        and the core area in (lambda/D)^2.
    """
    fine, core, _start_y, _start_x, threshold = _truncation_samples(
        psf,
        fraction,
        pixel_scale_lod,
        oversample,
        half_width_pix,
        nominal_center,
    )
    local = (
        jnp.sum(core * fine) / oversample**2,
        jnp.sum(core) * (pixel_scale_lod / oversample) ** 2,
    )
    in_image = (
        False
        if nominal_center is None
        else _nominal_in_image(nominal_center, psf.shape)
    )
    return jax.lax.cond(
        in_image,
        lambda: local,
        lambda: _global_truncation(psf, threshold, pixel_scale_lod, oversample),
    )


def profile_radii(shape: tuple[int, int], center: tuple[float, float]) -> np.ndarray:
    """Radii, in pixels, at which the core mean intensity profile is tabulated.

    The grid starts on the axis and steps by :data:`PROFILE_STEP_PIX` out to
    the farthest pixel center of an image of ``shape`` measured from
    ``center``, so the whole map is covered.

    Args:
        shape: ``(ny, nx)`` of the stellar intensity map.
        center: ``(row, column)`` of the optical axis as pixel-center indices.

    Returns:
        1-D array of radii in pixels.
    """
    ny, nx = shape
    cy, cx = center
    r_max = max(np.hypot(y - cy, x - cx) for y in (0, ny - 1) for x in (0, nx - 1))
    return np.arange(int(np.floor(r_max / PROFILE_STEP_PIX)) + 1) * PROFILE_STEP_PIX


@eqx.filter_jit
def _quintic_coefficients(image):
    """Prefilter nearest-extended samples into cardinal quintic coefficients.

    Uses the causal/anticausal inverse B-spline filter of P. Thevenaz,
    T. Blu and M. Unser, "Interpolation Revisited", IEEE Transactions on
    Medical Imaging 19(7), 739-758 (2000), doi:10.1109/42.875199.
    The two stable poles factor the degree-5 interpolation system; each
    scan solves one triangular recurrence for every line simultaneously.

    A 48-sample nearest-edge halo makes the finite initialization error
    smaller than float64 roundoff at the image (largest pole magnitude
    0.431, so its tail is below 3e-18). Keep the halo for stencil reads:
    extending coefficients directly would not extend the original samples.
    """
    poles = (-0.4305753470999738, -0.04309628820326465)
    coefficients = jnp.pad(image, _QUINTIC_PAD, mode="edge")
    for axis in (0, 1):
        lines = jnp.moveaxis(coefficients, axis, 0)
        for pole in poles:
            lines = lines * ((1 - pole) * (1 - 1 / pole))

            def causal(previous, sample, pole=pole):
                value = sample + pole * previous
                return value, value

            first = lines[0] / (1 - pole)
            _, forward = jax.lax.scan(causal, first, lines[1:])
            forward = jnp.concatenate([first[None], forward])

            def anticausal(following, sample, pole=pole):
                value = pole * (following - sample)
                return value, value

            last = -pole * forward[-1] / (1 - pole)
            _, backward = jax.lax.scan(anticausal, last, forward[:-1], reverse=True)
            lines = jnp.concatenate([backward, last[None]])
        coefficients = jnp.moveaxis(lines, 0, axis)
    return coefficients


def _quintic_weights(distance):
    """Evaluate the centered degree-5 B-spline on its six-sample support."""
    t = jnp.abs(distance)
    inner = (66 + t**2 * (-60 + t**2 * (30 - 10 * t))) / 120
    middle = ((3 - t) ** 5 - 6 * (2 - t) ** 5) / 120
    outer = jnp.maximum(3 - t, 0) ** 5 / 120
    return jnp.where(t < 1, inner, jnp.where(t < 2, middle, outer))


def _quintic_sample(coefficients, coordinates):
    """Read a prefiltered image with a separable six-by-six stencil."""
    rows, cols = coordinates
    offsets = jnp.arange(-2, 4)
    iy = jnp.floor(rows).astype(jnp.int32)[..., None] + offsets
    ix = jnp.floor(cols).astype(jnp.int32)[..., None] + offsets
    wy = _quintic_weights(rows[..., None] - iy)
    wx = _quintic_weights(cols[..., None] - ix)
    samples = coefficients[
        jnp.clip(iy + _QUINTIC_PAD, 0, coefficients.shape[0] - 1)[..., :, None],
        jnp.clip(ix + _QUINTIC_PAD, 0, coefficients.shape[1] - 1)[..., None, :],
    ]
    return jnp.sum(jnp.sum(samples * wx[..., None, :], axis=-1) * wy, axis=-1)


def azimuthal_mean_profile(
    image, center, radii_pix, n_theta=None, interpolation="keys"
):
    """Azimuthal mean of an image on circles about ``center``.

    Each circle is sampled at ``n_theta`` equally spaced positions along its
    in-image angular arcs with the selected spatial interpolant
    and the samples that fall inside the image are averaged. This is the mean
    intensity at exactly that radius. Averaging the pixels whose centers fall
    in an annulus instead mixes a range of radii, which biases the profile by
    several percent wherever it is curved on the scale of the annulus width.

    Args:
        image: 2-D array.
        center: ``(row, column)`` of the circle centers as pixel-center
            indices.
        radii_pix: 1-D array of circle radii in pixels.
        n_theta: Position angles per circle. Defaults to twice the larger
            image dimension, more than the highest azimuthal harmonic a map
            sampled at or above Nyquist carries at its corner radius.
        interpolation: ``"keys"`` (default, unchanged Keys cubic) or
            ``"quintic"`` (cardinal degree-5 B-spline). Quintic coefficients
            are prefiltered once per image per call, shared by all radii.
            Both extend samples beyond the edge with the nearest pixel and
            average only in-image arcs; tangencies use endpoint values.
            This string and ``n_theta`` must be static under JIT (for example,
            use ``eqx.filter_jit``). Quintic follows P. Thevenaz, T. Blu and
            M. Unser, "Interpolation Revisited", IEEE Transactions on Medical
            Imaging 19(7), 739-758 (2000), doi:10.1109/42.875199; the prefilter
            and evaluation use only JAX and differentiate through the image.

    Returns:
        1-D JAX array, the mean of each circle's in-image samples (0 for a
        circle with none).
    """
    image = jnp.asarray(image, dtype=jnp.result_type(image, 1.0))
    if interpolation not in ("keys", "quintic"):
        raise ValueError("interpolation must be 'keys' or 'quintic'")
    if interpolation == "quintic":
        coefficients = _quintic_coefficients(image)
    ny, nx = image.shape
    if n_theta is None:
        n_theta = 2 * max(ny, nx)
    radii = jnp.asarray(radii_pix, dtype=image.dtype)[:, None]
    safe_radii = jnp.where(radii > 0, radii, 1.0)
    # Circle/edge intersections split the circumference into wholly inside
    # or outside arcs. Sampling arc length cannot miss a short corner arc.
    y_edges = (jnp.array([0, ny - 1]) - center[0]) / safe_radii
    x_edges = (jnp.array([0, nx - 1]) - center[1]) / safe_radii
    # Clipped inverse trig has 0 * inf derivatives outside [-1, 1] and an
    # infinite one at the clip edge. Sanitize the unused branch before
    # evaluation. Outside the open interval the angle is the inverse trig of
    # the clip bound itself (stop_gradient keeps its infinite slope out of the
    # backward pass), so the forward values equal the clipped form bit for bit.
    y_crosses = jnp.abs(y_edges) < 1
    x_crosses = jnp.abs(x_edges) < 1
    y_angles = jnp.where(
        y_crosses,
        jnp.arcsin(jnp.where(y_crosses, y_edges, 0.0)),
        jnp.arcsin(jax.lax.stop_gradient(jnp.sign(y_edges))),
    )
    x_angles = jnp.where(
        x_crosses,
        jnp.arccos(jnp.where(x_crosses, x_edges, 0.0)),
        jnp.arccos(jax.lax.stop_gradient(jnp.sign(x_edges))),
    )
    crossings = jnp.mod(
        jnp.concatenate([y_angles, jnp.pi - y_angles, x_angles, -x_angles], axis=1),
        2 * jnp.pi,
    )
    ends = jnp.broadcast_to(jnp.array([0.0, 2 * jnp.pi]), (radii.shape[0], 2))
    edges = jnp.sort(jnp.concatenate([ends, crossings], axis=1), axis=1)

    def coordinates(theta):
        return center[0] + radii * jnp.sin(theta), center[1] + radii * jnp.cos(theta)

    def in_image(rows, cols, tolerance=0.0):
        return (
            (rows >= -tolerance)
            & (rows <= ny - 1 + tolerance)
            & (cols >= -tolerance)
            & (cols <= nx - 1 + tolerance)
        )

    mid = (edges[:, :-1] + edges[:, 1:]) / 2
    lengths = jnp.where(in_image(*coordinates(mid)), jnp.diff(edges, axis=1), 0.0)
    cumulative = jnp.concatenate(
        [jnp.zeros_like(radii), jnp.cumsum(lengths, axis=1)], axis=1
    )
    total_length = cumulative[:, -1:]
    positions = total_length * ((jnp.arange(n_theta) + 0.5) / n_theta)
    index = (
        jax.vmap(lambda c, t: jnp.searchsorted(c, t, side="right"))(
            cumulative, positions
        )
        - 1
    )
    index = jnp.clip(index, 0, lengths.shape[1] - 1)
    theta = (
        jnp.take_along_axis(edges, index, axis=1)
        + positions
        - jnp.take_along_axis(cumulative, index, axis=1)
    )
    if interpolation == "keys":
        values = map_coordinates(image, coordinates(theta), order=3, mode="nearest")
    else:
        values = _quintic_sample(coefficients, coordinates(theta))
    # A tangent circle has zero arc length but can touch one or more corners.
    rows, cols = coordinates(edges)
    inside = in_image(rows, cols, 8 * jnp.finfo(image.dtype).eps * max(ny, nx))
    if interpolation == "keys":
        endpoints = map_coordinates(image, [rows, cols], order=3, mode="nearest")
    else:
        endpoints = _quintic_sample(coefficients, (rows, cols))
    count = jnp.sum(inside, axis=1)
    tangent_mean = jnp.sum(jnp.where(inside, endpoints, 0.0), axis=1) / jnp.maximum(
        count, 1
    )
    return jnp.where(total_length[:, 0] > 0, jnp.mean(values, axis=1), tangent_mean)


def _validate_photometry_image(image):
    if not isinstance(image, Image) or image.data.ndim != 2:
        raise ValueError("photometry requires a two-dimensional Image")
    if image.grid.unit != "lod" or image.measure == Measure.intensive():
        raise ValueError("photometry requires flux fractions on a lod grid")
    # The retained spectral kernels require positive, axis-aligned square pixels.
    _ = image.grid.step


@jax.jit
def _connected_core(weights, seed_index):
    """Eight-connected positive-weight component containing the source-local peak."""
    support = weights > 0
    seed = jnp.zeros_like(support).at[seed_index[0], seed_index[1]].set(True)

    def grow(state):
        old, _ = state
        padded = jnp.pad(old, 1)
        neighbors = jnp.zeros_like(old)
        for row in range(3):
            for col in range(3):
                neighbors = (
                    neighbors
                    | padded[row : row + old.shape[0], col : col + old.shape[1]]
                )
        new = support & neighbors
        return new, jnp.any(new != old)

    component, _ = jax.lax.while_loop(lambda state: state[1], grow, (seed, True))
    return jnp.where(component, weights, 0)


def _host_float64(data):
    """Return concrete image data as float64 for a host build."""
    return jnp.asarray(  # precision-ok: PREC-3 called only from host_build paths in src
        data, dtype=jnp.float64
    )


def _rule_samples(rule, psf, source_position, oversample=CORE_OVERSAMPLE):
    """Shared quadrature: per-native-pixel samples, weights, window origin, factor."""
    _validate_photometry_image(psf)
    if not isinstance(oversample, int) or oversample < 1:
        raise ValueError("oversample must be a positive integer")
    grid = psf.grid
    pixel = grid.unit_to_pixel(*source_position)
    nominal = (pixel.y, pixel.x)
    data = _host_float64(psf.integrated().data)
    if isinstance(rule, Circular):
        half_width = (
            int(np.ceil((rule.radius_lod + PEAK_SEARCH_RADIUS_LOD) / grid.step)) + 1
        )
        fine, weights, sy, sx = circular_aperture(
            data,
            rule.radius_lod / grid.step,
            grid.step,
            oversample=oversample,
            half_width_pix=half_width,
            nominal_center=nominal,
            fixed_center=None
            if rule.centre == "peak" and bool(_nominal_in_image(nominal, grid.shape))
            else nominal,
            return_samples=True,
        )
    elif isinstance(rule, HalfMaximum):
        half_width = core_window_half_width_pix(grid.step)
        if not bool(_nominal_in_image(nominal, grid.shape)):
            half_width = max(grid.shape)
        fine, weights, sy, sx, _ = _truncation_samples(
            data,
            rule.fraction,
            grid.step,
            oversample,
            half_width,
            nominal,
        )
        center = _window_peak(
            fine,
            sy,
            sx,
            oversample,
            nominal,
            PEAK_SEARCH_RADIUS_LOD / grid.step,
            grid.shape,
        )
        seed = jnp.rint((center - jnp.array([sy, sx]) + 0.5) * oversample - 0.5)
        weights = _connected_core(weights, seed.astype(jnp.int32))
        weights = jnp.where(jnp.max(data) > 0, weights, 0)
    else:
        raise TypeError("rule must be Circular or HalfMaximum")
    return fine, weights, sy, sx, oversample


def _host_source_pixel(grid, source_position):
    """Nominal source (row, column) on the host in binary64, as ``unit_to_pixel``."""
    (a, b), (c, d) = grid.basis
    det = a * d - b * c
    x, y = (float(np.asarray(value, dtype=np.float64)) for value in source_position)
    return (a * y - c * x) / det + grid.center_y, (d * x - b * y) / det + grid.center_x


def _source_window(nominal, shape, half_width):
    """Window of a source-centred disk, decided on host binary64 values.

    Returns:
        ``(start_y, start_x, n_y, n_x)``: the first pixel and the size of the
        window, as Python integers.
    """
    sizes = tuple(min(2 * half_width + 1, n) for n in shape)
    starts = tuple(
        min(max(int(np.rint(centre)) - half_width, 0), n - size)
        for centre, n, size in zip(nominal, shape, sizes, strict=True)
    )
    return (*starts, *sizes)


def _nominal_like(nominal, shape, in_image, dtype):
    """Cast the nominal centre without letting rounding change whether it is in."""
    cast = np.asarray(nominal, dtype=dtype)
    if in_image:
        cast = np.minimum(cast, np.nextafter(np.asarray(shape, dtype=dtype), 0))
    return jnp.asarray(cast)


def _native_coverage(weights, factor, shape, start_y, start_x, dtype):
    """Aggregate subpixel coverage to native fractional pixel weights."""
    ny, nx = weights.shape[0] // factor, weights.shape[1] // factor
    subpixels = PixelGrid.regular(weights.shape, 1, "pixel")
    pixels = PixelGrid.regular((ny, nx), factor, "pixel")
    coverage = Image(weights, subpixels, (), Measure.integral(), "aperture_area")
    collected = integrate_footprints(
        coverage, footprint_overlap(subpixels, pixels, dtype=dtype)
    )
    native = collected.density("grid").data
    return jax.lax.dynamic_update_slice(
        jnp.zeros(shape, dtype=dtype), native, (start_y, start_x)
    )


def _aperture_weights(rule, psf, source_position, oversample):
    """Native exact-coverage weights at the precision of the image.

    Structure (the window, its origin, the half width and whether the nominal
    centre is in the image) is decided on host binary64 values, so it is the
    same for every image dtype. The weights are computed at the dtype of the
    image data on its device and never widen it.
    """
    _require_host_photometry(psf, source_position)
    _validate_photometry_image(psf)
    if not isinstance(oversample, int) or oversample < 1:
        raise ValueError("oversample must be a positive integer")
    if not isinstance(rule, Circular | HalfMaximum):
        raise TypeError("rule must be Circular or HalfMaximum")
    nominal = _host_source_pixel(psf.grid, source_position)
    return _aperture_weights_on(
        rule, psf.integrated().data, psf.grid, nominal, oversample
    )


@functools.partial(jax.jit, static_argnames=("shape", "window", "oversample", "dtype"))
def _source_disk_weights(nominal, start, radius, *, shape, window, oversample, dtype):
    """Native coverage of a disk centred on a source, from one compiled program.

    The window size is static; its origin, the source position and the radius
    are traced, so every source of a grid shares one program instead of
    dispatching each operation eagerly.

    Args:
        nominal: Source (row, column) in native pixels, cast to ``dtype`` on
            the host from binary64.
        start: Window origin (row, column) in native pixels.
        radius: Disk radius in subpixels.
        shape: Native grid shape.
        window: Window size (rows, columns) in native pixels.
        oversample: Subpixel sampling factor per axis.
        dtype: Dtype of the weights.

    Returns:
        Coverage on the native grid, shape ``shape``.
    """
    n_y, n_x = window
    rows = (
        start[0]
        + (jnp.arange(n_y * oversample, dtype=dtype)[:, None] + 0.5) / oversample
        - 0.5
        - jnp.asarray(nominal[0], dtype=dtype)
    ) * oversample
    cols = (
        start[1]
        + (jnp.arange(n_x * oversample, dtype=dtype)[None, :] + 0.5) / oversample
        - 0.5
        - jnp.asarray(nominal[1], dtype=dtype)
    ) * oversample
    circle = _circle_square_weights(rows, cols, jnp.asarray(radius, dtype=dtype))
    return _native_coverage(circle, oversample, shape, start[0], start[1], dtype)


def _aperture_weights_on(rule, data, grid, nominal, oversample):
    """Traceable body of :func:`_aperture_weights`; ``nominal`` is host binary64."""
    dtype = data.dtype
    in_image = 0 <= nominal[0] < grid.shape[0] and 0 <= nominal[1] < grid.shape[1]
    step = jnp.asarray(grid.step, dtype=dtype)
    if isinstance(rule, Circular):
        half_width = (
            int(np.ceil((rule.radius_lod + PEAK_SEARCH_RADIUS_LOD) / grid.step)) + 1
        )
        radius_pix = rule.radius_lod / grid.step
        if rule.centre == "peak" and in_image:
            _, circle, sy, sx = circular_aperture(
                data,
                jnp.asarray(radius_pix, dtype=dtype),
                step,
                oversample=oversample,
                half_width_pix=half_width,
                nominal_center=_nominal_like(nominal, grid.shape, True, dtype),
                return_samples=True,
            )
        else:
            sy, sx, n_y, n_x = _source_window(nominal, grid.shape, half_width)
            return _source_disk_weights(
                np.asarray(nominal, dtype=dtype),
                np.asarray((sy, sx), dtype=np.int32),
                np.asarray(radius_pix * oversample, dtype=dtype),
                shape=grid.shape,
                window=(n_y, n_x),
                oversample=oversample,
                dtype=np.dtype(dtype),
            )
    else:
        half_width = core_window_half_width_pix(grid.step)
        if not in_image:
            half_width = max(grid.shape)
        centre = _nominal_like(nominal, grid.shape, in_image, dtype)
        fine, circle, sy, sx, _ = _truncation_samples(
            data,
            jnp.asarray(rule.fraction, dtype=dtype),
            step,
            oversample,
            half_width,
            centre,
        )
        search = jnp.asarray(PEAK_SEARCH_RADIUS_LOD / grid.step, dtype=dtype)
        peak = _window_peak(fine, sy, sx, oversample, centre, search, grid.shape)
        seed = jnp.rint((peak - jnp.array([sy, sx]) + 0.5) * oversample - 0.5)
        circle = _connected_core(circle, seed.astype(jnp.int32))
        circle = jnp.where(jnp.max(data) > 0, circle, 0)
    return _native_coverage(circle, oversample, grid.shape, sy, sx, dtype)


def _stellar_planes(data, sg, planet_grid, factor):
    """Prepare stellar planes once, keeping native pixels for direct slices."""
    if sg == planet_grid and factor == 1:
        return data
    return jnp.fft.fft2(data, axes=(-2, -1))


def _stellar_samples(plane, sg, planet_grid, sy, sx, shape, factor):
    """Read one prepared stellar plane in the planet's pixel units."""
    if sg == planet_grid and factor == 1:
        return jax.lax.dynamic_slice(plane, (sy, sx), shape)
    spectrum = plane
    dtype = jnp.finfo(spectrum.dtype).dtype
    if sg == planet_grid:
        by = _band_limited_samples(spectrum, sy, shape[0] // factor, factor)
        bx = _band_limited_samples(spectrum.T, sx, shape[1] // factor, factor)
        return jnp.real(by @ spectrum @ bx.T)
    sf, pf = sg.frame, planet_grid.frame
    ratio = (
        planet_grid.step
        * pf.lod_to_arcsec(pf.reference_wavelength_nm)
        / (sg.step * sf.lod_to_arcsec(sf.reference_wavelength_nm))
    )
    rows = (
        sg.center_y
        + (
            jnp.asarray(sy, dtype=dtype)
            + (jnp.arange(shape[0], dtype=dtype) + 0.5) / factor
            - 0.5
            - planet_grid.center_y
        )
        * ratio
    )
    cols = (
        sg.center_x
        + (
            jnp.asarray(sx, dtype=dtype)
            + (jnp.arange(shape[1], dtype=dtype) + 0.5) / factor
            - 0.5
            - planet_grid.center_x
        )
        * ratio
    )
    fy = jnp.fft.fftfreq(sg.shape[0], dtype=dtype)
    fx = jnp.fft.fftfreq(sg.shape[1], dtype=dtype)
    by = jnp.exp(2j * jnp.pi * rows[:, None] * fy) / sg.shape[0]
    bx = jnp.exp(2j * jnp.pi * cols[:, None] * fx) / sg.shape[1]
    inside = (
        (rows[:, None] >= -0.5)
        & (rows[:, None] < sg.shape[0] - 0.5)
        & (cols[None, :] >= -0.5)
        & (cols[None, :] < sg.shape[1] - 0.5)
    )
    return jnp.where(inside, jnp.real(by @ spectrum @ bx.T) * ratio**2, 0)


_ring_disk_coverage = jax.jit(_circle_square_weights)


def _ring_angle_count(radius):
    """Uniform angles with at most one eighth of a subpixel of arc between centers."""
    quarter_arc = np.pi * radius / 2
    return 4 * max(64, int(np.ceil(8 * quarter_arc)))


def _circular_ring_weights(grid, separation, rule, factor):
    """Average exact disk coverage on the common subpixel lattice."""
    shape = tuple(n * factor for n in grid.shape)
    radius = rule.radius_lod / grid.step * factor
    orbit = separation / grid.step * factor
    oy = (grid.center_y + 0.5) * factor
    ox = (grid.center_x + 0.5) * factor
    far_corner = np.hypot(max(oy, shape[0] - oy), max(ox, shape[1] - ox))
    if orbit >= far_corner + radius:
        return csr_array((1, shape[0] * shape[1]))

    count = _ring_angle_count(orbit)
    # A centered lattice has exact reflection symmetry in both axes. Only
    # the coverage is reflected; the stellar intensities can be asymmetric.
    quarter = grid.is_geometric
    angles = count // 4 + 1 if quarter else count
    phi = np.arange(angles) * (2 * np.pi / count)
    cy = oy - 0.5 + orbit * np.sin(phi)
    cx = ox - 0.5 + orbit * np.cos(phi)

    # Only cells within the local disk can contribute at each angle. Clip
    # the window to the planet image, as in circular_aperture.
    width = 2 * int(np.ceil(radius)) + 2
    ny, nx = min(width, shape[0]), min(width, shape[1])
    sy = np.clip(np.floor(cy - radius).astype(int), 0, shape[0] - ny)
    sx = np.clip(np.floor(cx - radius).astype(int), 0, shape[1] - nx)
    rows = np.arange(ny)[:, None]
    cols = np.arange(nx)[None, :]
    total = np.zeros(shape)
    # Bound temporary coverage storage independently of the angular count.
    batch = max(1, min(128, 262144 // (ny * nx)))
    for start in range(0, angles, batch):
        chunk = slice(start, start + batch)
        masks = np.asarray(
            _ring_disk_coverage(
                rows + (sy[chunk] - cy[chunk])[:, None, None],
                cols + (sx[chunk] - cx[chunk])[:, None, None],
                radius,
            )
        )
        for i, mask in enumerate(masks, start):
            y, x = sy[i], sx[i]
            # The two quadrant endpoints each appear twice under reflection.
            if quarter and i in (0, angles - 1):
                mask = mask * 0.5
            total[y : y + ny, x : x + nx] += mask
    if quarter:
        total += total[::-1, :]
        total += total[:, ::-1]

    row = csr_array(total.reshape(1, -1))
    row.data /= count * factor**2
    return row


def _refuse_traced_axis(axis, name):
    if not is_concrete(axis):
        raise TypeError(
            f"{name} must be concrete: a record's axes are static float64 host "
            "grids. Build the record on a concrete axis outside the traced "
            "function and trace its values instead"
        )


def _separation_axis(separation_lod) -> HostGrid:
    """Validate a separation axis on float64 and hold it as a static host grid."""
    _refuse_traced_axis(separation_lod, "separation_lod")
    x = np.array(separation_lod, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("separation_lod must be a nonempty vector")
    if not np.all(np.isfinite(x)) or x[0] < 0 or np.any(np.diff(x) <= 0):
        raise ValueError(
            "separation_lod must contain increasing nonnegative finite values"
        )
    return separation_lod if type(separation_lod) is HostGrid else HostGrid(x)


def _profile_fit(x, values, interpolation):
    """Prepare a PCHIP and the end-segment slopes in the selected space.

    ``x`` is the float64 host axis. NumPy values are fitted in float64; JAX
    values are fitted at their own dtype with host spacings.
    """
    if len(x) == 1:
        return None
    if isinstance(values, jax.Array):
        dtype = values.dtype
        y = values
        if interpolation == "log":
            # The host's 1e-300 floor underflows in float32.
            y = jnp.where(
                y > 0, jnp.maximum(jnp.log10(jnp.where(y > 0, y, 1)), -300), -300
            )
        coefficients = interpax.PchipInterpolator(
            jnp.asarray(x, dtype=dtype), y, check=False
        ).c
        # Difference the host axis before rounding its spacings.
        intervals = jnp.asarray(np.diff(x), dtype=dtype)
        stack = jnp.stack
    else:
        y = np.log10(np.maximum(values, 1e-300)) if interpolation == "log" else values
        coefficients = PchipInterpolator(x, y).c
        intervals = np.diff(x)
        stack = np.stack
    tails = stack(
        (
            y[0],
            y[-1],
            (y[1] - y[0]) / intervals[0],
            (y[-1] - y[-2]) / intervals[-1],
        )
    )
    return coefficients, tails


def _profile_fit_leaves(x, host, leaf, interpolation):
    """Fit one profile and return the fit at the precision of ``leaf``.

    A concrete profile is fitted on ``host`` (its float64 values) and cast
    once; a traced profile is fitted in the trace, and so is a concrete one
    holding a non-finite sample (a NaN marks an unsupported read), which the
    host PCHIP refuses.
    """
    if is_traced(leaf) or not np.all(np.isfinite(host)):
        return _profile_fit(x, leaf, interpolation)
    fit = _profile_fit(x, host, interpolation)
    return None if fit is None else canonical(fit, precision=leaf.dtype)


def _evaluate_profile(x, values, fit, interpolation, q, *, exact_knots):
    """Read one profile at ``q``, already cast like ``values``.

    ``x`` is the float64 host axis, split into working anchors and float64
    residuals so a knot keeps its position in a float32 read.
    """
    if fit is None:
        return jnp.full_like(q, values[0], dtype=values.dtype)
    x, residual, lower, upper, exact = host_knot_coordinates(x, np.dtype(values.dtype))
    c, t = fit
    return _evaluate_fit(
        x,
        residual,
        lower,
        upper,
        exact,
        c,
        t,
        values,
        q,
        interpolation=interpolation,
        exact_knots=exact_knots,
    )


@functools.partial(jax.jit, static_argnames=("interpolation", "exact_knots"))
def _evaluate_fit(
    x, residual, lower, upper, exact, c, t, values, q, *, interpolation, exact_knots
):
    """Evaluate a fitted profile as one program per query shape.

    The knot coordinates are arguments, not constants, so every profile of a
    shape shares the program.
    """
    k = jnp.clip(jnp.searchsorted(lower, q, side="right") - 1, 0, len(x) - 1)
    i = jnp.minimum(k, len(x) - 2)
    at_sample = (q == x[k]) & exact[k]

    def polynomial(dx):
        return ((c[0, i] * dx + c[1, i]) * dx + c[2, i]) * dx + c[3, i]

    value = jnp.where(
        q < lower[0],
        t[0] + ((q - x[0]) - residual[0]) * t[2],
        jnp.where(
            q > upper,
            t[1] + ((q - x[-1]) - residual[-1]) * t[3],
            polynomial((q - x[i]) - residual[i]),
        ),
    )
    if interpolation == "log":
        value = jnp.power(10.0, value)
        if not exact_knots:
            correction = jnp.where(at_sample, values[k] - value, value.dtype.type(0))
            return value + jax.lax.stop_gradient(correction)
    elif not exact_knots:
        # Aperture records historically return the polynomial at a linear endpoint.
        return value
    # The residual cancels the fit's sample tangent at a knot and retains
    # its radial derivative. The measured sample supplies its own tangent.
    anchor = polynomial((x[k] - x[i]) + (residual[k] - residual[i]))
    if interpolation == "log":
        anchor = jnp.power(10.0, anchor)
    at_knot = values[k] + (value - anchor)
    return jnp.where(at_sample, at_knot, value)


def _frame_scale(native, frame):
    """Lambda/D of ``frame`` per native lambda/D, or None for no conversion.

    One lambda/D is ``wavelength / diameter`` in radians, so the scale is
    ``(native wavelength / frame wavelength) * (frame diameter / native
    diameter)``. For one telescope the diameter factor is exactly 1 and is
    skipped, so the scale is the wavelength ratio rounded once.

    Args:
        native: Frame the measurement was made in.
        frame: Frame of the record, or None to keep ``native``.

    Returns:
        The host float scale, or None.
    """
    if frame is None:
        return None
    scale = native.reference_wavelength_nm / frame.reference_wavelength_nm
    if frame.diameter_m != native.diameter_m:
        scale *= frame.diameter_m / native.diameter_m
    return scale


class SampledProfile(eqx.Module):
    """One radial quantity with shape-preserving interpolation in linear or log space.

    Separations are in the supplied lambda/D frame. The data span the first to the
    last sample (:meth:`supported`); ``evaluate`` continues the two end segments
    linearly in the interpolation space beyond them, an interpolant and not data,
    so gate on :meth:`supported` before treating a read as a measurement. A single
    sample is constant. Sample values can depend on a traced parameter such as
    stellar diameter.

    The separation axis is a static float64 host grid; the values and the fit
    are working-precision leaves. Concrete values are fitted in float64 and
    cast once to the values' precision; traced values are fitted in the trace.

    Attributes:
        separation_lod: Increasing sample separations in lambda/D, a static
            float64 ``HostGrid``.
        values: Sample values, one per separation, in ``quantity`` units.
        quantity: Name of the sampled quantity.
        frame: Frame defining lambda/D.
        interpolation: ``"linear"`` or ``"log"`` interpolation space.
    """

    separation_lod: HostGrid = eqx.field(static=True)
    values: jax.Array
    quantity: str = eqx.field(static=True)
    frame: Frame = eqx.field(static=True)
    interpolation: str = eqx.field(static=True)
    _fit: tuple | None

    def __init__(
        self, separation_lod, values, *, quantity, frame, interpolation, _fit=None
    ):
        """Fit the supplied samples in their declared quantity and frame.

        Args:
            separation_lod: Increasing sample separations in lambda/D, concrete.
            values: Sample values, one per separation.
            quantity: Name of the sampled quantity.
            frame: Frame defining lambda/D.
            interpolation: ``"linear"`` or ``"log"`` interpolation space.
            _fit: Precomputed fit carried through ``dataclasses.replace``; leave None.

        Raises:
            TypeError: If the separation axis is traced.
            ValueError: If the axis or the values are malformed.
        """
        if interpolation not in ("linear", "log"):
            raise ValueError("interpolation must be 'linear' or 'log'")
        self.quantity, self.frame, self.interpolation = quantity, frame, interpolation
        self.separation_lod = _separation_axis(separation_lod)
        leaf = as_float_leaf(values)
        if leaf.shape != self.separation_lod.shape:
            raise ValueError(f"{quantity} must have shape {self.separation_lod.shape}")
        host = None if is_traced(leaf) else np.asarray(values, dtype=np.float64)
        self.values = leaf
        # dataclasses.replace passes the previous fit; refit the current samples.
        self._fit = _profile_fit_leaves(
            self.separation_lod.values, host, leaf, interpolation
        )

    @classmethod
    def from_uniform_sky(cls, sky, *, frame=None):
        """Prepare the annular mean of a dimensionless native uniform-sky map.

        With ``frame`` the profile is expressed in that frame's lambda/D: the
        host radii are converted in float64 before the fit, so the measured
        annular means are fitted once, in the target frame, and never refitted
        from a rounded profile.

        Args:
            sky: Dimensionless uniform-sky Image on a native lod grid.
            frame: Frame of the returned profile; the map's own frame when None.

        Returns:
            Profile of the annular mean against separation in lambda/D.
        """
        radii, values, counts = radial_profile(sky)
        populated = np.asarray(counts) > 0
        radii = np.asarray(radii, dtype=np.float64)[populated]
        scale = _frame_scale(sky.grid.frame, frame)
        return cls(
            radii if scale is None else radii * scale,
            np.asarray(values, dtype=np.float64)[populated],
            quantity="uniform_sky_response",
            frame=sky.grid.frame if frame is None else frame,
            interpolation="linear",
        )

    def evaluate(self, separation_lod):
        """Evaluate on an arbitrary scalar or array of separations in this frame.

        Args:
            separation_lod: Separations in lambda/D, scalar or array.

        Returns:
            Interpolated values at the precision of ``values``, shaped like
            ``separation_lod``.
        """
        return _evaluate_profile(
            self.separation_lod.values,
            self.values,
            self._fit,
            self.interpolation,
            like(separation_lod, self.values),
            exact_knots=True,
        )

    def supported(self, separation_lod):
        """Report where the profile holds data: from its first to its last sample.

        The endpoints are inclusive at float32 coordinate resolution.
        Beyond that span ``evaluate`` only continues the end segments.

        Args:
            separation_lod: Separations in lambda/D, scalar or array.

        Returns:
            Boolean array shaped like ``separation_lod``, True inside the samples.
        """
        return _within_samples(self.separation_lod, separation_lod)[1]


def _within_samples(x, separation_lod):
    xp = jnp if isinstance(separation_lod, jax.Array) else np
    # Support is an inclusive decision at the shared coordinate resolution,
    # made against the static host axis. The interpolant still reads at the
    # record's precision.
    q = xp.asarray(separation_lod, dtype=COARSEST)
    low, high = COARSEST(x.values[0]), COARSEST(x.values[-1])
    return q, (q >= low) & (q <= high)


def ring_azimuth_samples(shape, center):
    """Default position angles per ring: ``ceil(2 pi r_max)``.

    A map carries harmonics up to half its circumference in pixels at its corner
    radius, so this many equally spaced angles average every ring without
    aliasing (1131 for a 256 by 256 map).

    Args:
        shape: Map shape (ny, nx).
        center: Optical axis (row, column) in pixels.

    Returns:
        Number of equally spaced position angles per ring.
    """
    return int(np.ceil(2 * np.pi * np.max(profile_radii(shape, center))))


def ring_symmetrized(image, grid=None, n_theta=None):
    """Return ``image`` with every pixel replaced by the mean of its ring.

    This radial projection tabulates a profile at native pixel centers.

    The ring mean at radius r is the mean of the map at ``n_theta`` equally
    spaced angles (in-image arcs only), evaluated at the radii of
    :func:`profile_radii` and linear in r between them. ``n_theta`` defaults to
    :func:`ring_azimuth_samples`.

    This host preparation step builds the map in float64 to retain faint
    stellar leakage and returns it at the precision of ``image``.

    ``grid`` is the pixel grid of the result, for example the PSF grid when it
    differs from the image's: each pixel takes the ring mean at its own angular
    radius, in flux fraction per pixel of ``grid``, and zero beyond the image
    footprint. The default is the image's own grid.

    Args:
        image: Stellar Image to symmetrize.
        grid: Pixel grid of the result; the image's own grid when None.
        n_theta: Number of position angles per ring; ``ring_azimuth_samples`` when
            None.

    Returns:
        Image on ``grid`` with each pixel set to the mean of its ring, in flux
        fraction per pixel of ``grid``, at the precision of ``image``.
    """
    _require_host_photometry(image, grid, n_theta)
    image = image.integrated()
    return host_build(
        _ring_symmetrized_f64,
        image,
        grid,
        n_theta,
        dtype=precision_of(image.data),
        what="ring_symmetrized",
    )


def _ring_symmetrized_f64(image, grid=None, n_theta=None):
    """Float64 body of :func:`ring_symmetrized` on an integrated image.

    Run it inside a host build: it leaves float64 data on the default device.
    """
    sg = image.grid
    grid = sg if grid is None else grid
    center = (sg.center_y, sg.center_x)
    radii = profile_radii(sg.shape, center)
    if n_theta is None:
        n_theta = ring_azimuth_samples(sg.shape, center)
    sf, pf = sg.frame, grid.frame
    # Image pixels per pixel of the target grid, along a radius.
    ratio = (grid.step * pf.lod_to_arcsec(pf.reference_wavelength_nm)) / (
        sg.step * sf.lod_to_arcsec(sf.reference_wavelength_nm)
    )
    data = _host_float64(image.data)
    profile = azimuthal_mean_profile(data, center, jnp.asarray(radii), n_theta)
    rows, cols = jnp.indices(grid.shape)
    stellar_radius = jnp.hypot(rows - grid.center_y, cols - grid.center_x) * ratio
    symmetric = interp_linear(stellar_radius, jnp.asarray(radii), profile)
    symmetric = jnp.where(stellar_radius <= radii[-1], symmetric, 0.0) * ratio**2
    return replace(image, data=symmetric, grid=grid)


def _require(ok, value, message):
    """Return ``value`` when ``ok`` holds everywhere, else raise ``message``.

    Concrete inputs raise ``ValueError``; traced inputs raise at run time
    through ``equinox.error_if``, so the check survives ``jit`` and ``vmap``.
    """
    if is_traced(ok) or is_traced(value):
        return eqx.error_if(jnp.asarray(value), ~jnp.all(ok), message)
    if not np.all(np.asarray(ok)):
        raise ValueError(message)
    return value


def _diameter_spline_basis(diameters):
    """Cubic-spline basis of a diameter axis: coefficients for each unit sample.

    Returns an array of shape ``(K - 1, 4, K)``: the polynomial coefficients,
    highest power first, of the not-a-knot spline through the ``k``-th unit
    sample, on each of the ``K - 1`` intervals. A spline is linear in its
    samples, so the weights of a read at one diameter are these polynomials
    evaluated there, and a read is a weighted sum of the K samples.
    """
    x = np.asarray(diameters, dtype=np.float64)
    if len(x) == 1:
        return None
    return np.ascontiguousarray(CubicSpline(x, np.eye(len(x))).c.transpose(1, 0, 2))


@jax.jit
def _combine_diameter_rows(per_row, knots, query, d, anchor, residual, basis):
    """Interpolate per-diameter profile reads to the query diameter, one program.

    ``per_row`` holds the profile reads with diameter last.
    ``knots`` and ``query`` are the diameter axis and the query
    diameter, and ``d`` is the query broadcast with the separations.
    """
    n_rows = per_row.shape[-1]
    query = jnp.broadcast_to(query, d.shape)
    k = jnp.clip(jnp.searchsorted(knots, query, side="right") - 1, 0, n_rows - 1)
    at_knot = query == knots[k]
    measured = jnp.take_along_axis(per_row, k[..., None], axis=-1)[..., 0]
    interval = jnp.minimum(k, n_rows - 2)
    weights = _diameter_weights(anchor, residual, basis, d, interval)
    tiny = np.finfo(per_row.dtype).tiny
    # At the floor, differentiating log twice can form 0 * (1 / tiny**2).
    # Expand around the current sample so AD divides by the sample once
    # per tangent, and the log1p correction is exactly zero in value.
    samples = jnp.maximum(per_row, tiny)
    base = jax.lax.stop_gradient(samples)
    # Below the floor the correction is constant. Dividing its cotangent
    # by tiny can overflow before maximum masks it in reverse mode.
    denominator = jnp.where(per_row < tiny, 1, base)
    logs = jnp.log(base) + jnp.log1p((samples - base) / denominator)
    # The weights sum to one. Center the log values on an adjacent row
    # so error in that sum does not multiply the common log level.
    reference = jnp.take_along_axis(logs, k[..., None], axis=-1)
    centered = logs - reference
    all_zero = jnp.all(per_row <= 0, axis=-1)

    def spline(w):
        log_value = reference[..., 0] + jnp.sum(w * centered, axis=-1)
        return jnp.where(all_zero, 0, jnp.exp(log_value))

    interpolated = spline(weights)
    # Anchor at the actual query even when only its float32 value matches.
    # Freeze just the diameter weights so pure radial derivatives cancel
    # in the difference but the diameter slope still varies with radius.
    anchor = spline(jax.lax.stop_gradient(weights))
    measured = measured + (interpolated - anchor)
    return jnp.where(at_knot, measured, interpolated)


def _diameter_weights(anchor, residual, basis, diameter, interval):
    """Spline weights of the K tabulated diameters at ``diameter``, shape (..., K).

    ``anchor`` and ``residual`` are the host diameter axis read as working
    anchors and float64 residuals; ``basis`` and ``diameter`` share the record's
    precision.
    """
    dx = ((diameter - anchor[interval]) - residual[interval])[..., None]
    c = basis[interval]
    return ((c[..., 0, :] * dx + c[..., 1, :]) * dx + c[..., 2, :]) * dx + c[..., 3, :]


class PerformanceCurves(eqx.Module):
    """Frozen photometry on one separation axis; all fractions are absolute.

    Attributes:
        separation_lod: Nonnegative increasing sample offsets in lambda/D, shape
            (S,).
        frame: Wavelength and circumscribed/inscribed diameter defining
            lambda/D.
        rule: The static, hashable aperture rule.
        throughput: Weighted fraction of unocculted planet flux, tau, shape (S,).
        throughput_variance: Planet flux fraction, shape (S,); equal to the mean
            field for records built by ``performance_curves``.
        core_area_lod2: Pixel area times the sum of weights, A, in (lambda/D)^2,
            shape (S,).
        core_area_variance_lod2: Area in (lambda/D)^2, shape (S,); equal to the
            mean field for records built by ``performance_curves``.
        leakage_fraction: Stellar per-pixel fractions integrated with the
            weights, shape (K, S): one profile per stellar diameter.
        leakage_fraction_variance: Stellar fractions, shape (K, S); equal to the
            mean field for records built by ``performance_curves``.
        leakage_density_lod2: ``leakage_fraction / core_area_lod2`` in
            1 / (lambda/D)^2 for aperture_mean and aperture_ring_mean; the radial
            azimuthal point-sample mean per unit area for azimuthal_ring_mean.
            These differ in general. Shape (K, S).
        leakage_density_variance_lod2: Leakage per area, shape (K, S); equal to
            the mean field for records built by ``performance_curves``.
        raw_contrast: ``leakage_density_lod2 * A / tau``, dimensionless, with 1e20
            when tau <= 0. Shape (K, S).
        iwa_lod: First half-maximum-throughput crossing of PCHIP, in lambda/D; if
            no crossing exists, the first positive-throughput separation (NaN for
            an all-zero curve).
        data_extent_lod: Minimum array half-width in lambda/D, not an outer
            working angle.
        leakage_rule: The rule that produced the leakage fields (see below).
        stellar_diameters_lod: The K stellar diameters, in lambda/D of ``frame``,
            increasing, that the leakage fields are tabulated at, or None for one
            profile of unknown diameter. Between the K diameters the leakage
            is interpolated; the accuracy there is limited by the spacing of the
            table (see the architecture page), not by the read. A record of
            None is read for any star without a check.
        uniform_sky: Annular mean of the coronagraph's dimensionless uniform-sky
            transmission map against separation in lambda/D of ``frame``.
            Consumers read it for extended sources such as local zodi and
            exozodi. None when the record carries no profile.
        interpolation: Immutable quantity-to-space mapping. PCHIP within the
            sampled interval and linear end-segment tails in that same space.
            The tails only continue the interpolant; the record holds data where
            :meth:`supported` is True. Log interpolation uses a positive floor
            for zeros. A read at a tabulated diameter returns that row's
            separation profile, including exact zeros at its measured knots.

    Throughput and core area are functions of separation. The leakage fields
    and ``raw_contrast`` are functions of separation and of the stellar
    diameter: ``evaluate`` reads them at a diameter, interpolating the K
    profiles with a cubic spline of the logarithm on the measured diameter
    axis. A record of K > 1 diameters
    requires the diameter at every leakage read and raises outside the
    tabulated range; reading it at zero diameter is an explicit choice, not a
    default. A record of one profile serves a star within ``1e-3`` of the
    profile's diameter (relative, with an absolute floor of ``1e-6``) and
    raises for any other. Range checks, measured-row matches and interval
    selection use float32 coordinate resolution. The spline uses the original
    query in the working precision. A profile of unknown diameter (None) serves
    any star and the caller vouches for it.

    At one diameter every field is a function of separation only. For a stellar
    map that is not rotationally symmetric (a 2D product) the leakage is therefore
    a reduction over position angle, not the leakage at a planet's own position
    angle. The rules, by ``leakage_rule``:

    - ``aperture_mean``: the exact-coverage aperture of ``rule`` read at (s, 0),
      the +x axis. It is the same number at every angle for a rotationally
      symmetric map; for a 2D map it is a single cut. The leakage of a
      non-axisymmetric coronagraph can vary with azimuth at fixed separation (a
      vortex at a few lambda/D varies fourfold around the star), so a curve read
      at the +x cut can differ from the leakage at another position angle by
      that factor; use ``coronagraphoto.aperture_rates`` for an off-cut position.
    - ``aperture_ring_mean``: the same aperture averaged over position angle,
      (1 / 2 pi) times the integral over phi of the aperture sum centred at
      (s cos phi, s sin phi). For a source-centered circle, each center uses
      the exact subpixel disk coverage and the original stellar map's
      band-limited samples. At zero separation a single aperture is exact.
      Only rings inside the data extent sample the star alone (zero extension outside).
      PSF-defined apertures use native coverage on the projected ring map.
    - ``azimuthal_ring_mean`` (deprecated): the point-sample ring mean times the
      aperture area; it ignores the aperture extent and agrees with
      ``aperture_ring_mean`` only as the aperture shrinks to a point.

    Circular and HalfMaximum describe an idealized aperture in the limit of
    infinitely fine detector pixels; detector pixelization is not modelled here.
    Their indicator function equals its square, so all variance moments equal
    the corresponding means.

    The separation and diameter axes are static float64 host grids, and
    ``iwa_lod`` and ``data_extent_lod`` static floats. The tables, their fits
    and the diameter basis are working-precision JAX leaves: the constructor
    validates and fits the tables in float64 on the host and casts the result
    once to the active precision. ``evaluate`` casts its queries like the
    tables and supports jit, vmap and grad.
    """

    separation_lod: HostGrid = eqx.field(static=True)
    frame: Frame = eqx.field(static=True)
    rule: ApertureRule = eqx.field(static=True)
    throughput: jax.Array
    throughput_variance: jax.Array
    core_area_lod2: jax.Array
    core_area_variance_lod2: jax.Array
    leakage_fraction: jax.Array
    leakage_fraction_variance: jax.Array
    leakage_density_lod2: jax.Array
    leakage_density_variance_lod2: jax.Array
    raw_contrast: jax.Array
    iwa_lod: float = eqx.field(static=True)
    data_extent_lod: float = eqx.field(static=True)
    leakage_rule: str = eqx.field(static=True)
    stellar_diameters_lod: HostGrid | None = eqx.field(static=True)
    _diameter_basis: jax.Array | None
    _fits: dict
    uniform_sky: SampledProfile | None = None

    interpolation: ClassVar = MappingProxyType(
        {
            "throughput": "linear",
            "throughput_variance": "linear",
            "core_area_lod2": "linear",
            "core_area_variance_lod2": "linear",
            "leakage_fraction": "log",
            "leakage_fraction_variance": "log",
            "leakage_density_lod2": "log",
            "leakage_density_variance_lod2": "log",
            "raw_contrast": "log",
        }
    )

    def __init__(
        self,
        separation_lod,
        frame,
        rule,
        throughput,
        core_area_lod2,
        leakage_fraction,
        leakage_density_lod2,
        raw_contrast,
        iwa_lod,
        data_extent_lod,
        leakage_rule="aperture_mean",
        stellar_diameters_lod=None,
        *,
        throughput_variance,
        core_area_variance_lod2,
        leakage_fraction_variance,
        leakage_density_variance_lod2,
        uniform_sky: SampledProfile | None = None,
        _diameter_basis=None,
        _fits=None,
    ):
        """Validate measured arrays and prepare one set of PCHIP coefficients.

        Args:
            separation_lod: Nonnegative increasing separations in lambda/D, shape
                (S,), concrete.
            frame: Frame defining lambda/D.
            rule: Aperture rule, Circular or HalfMaximum.
            throughput: Planet flux fraction in the aperture, shape (S,).
            core_area_lod2: Aperture area in lambda/D squared, shape (S,).
            leakage_fraction: Stellar flux fraction in the aperture, shape (K, S),
                or (S,) for one profile.
            leakage_density_lod2: Leakage per unit area in 1 / (lambda/D)^2, shape
                (K, S) or (S,).
            raw_contrast: Dimensionless raw contrast, shape (K, S) or (S,).
            iwa_lod: Inner working angle in lambda/D.
            data_extent_lod: Minimum array half-width in lambda/D.
            leakage_rule: One of ``LEAKAGE_RULES``.
            stellar_diameters_lod: The diameters in lambda/D of ``frame`` the leakage
                rows are tabulated at: concrete, increasing, nonnegative, one
                per row. A scalar is one profile of that diameter; None is one
                profile of unknown diameter.
            throughput_variance: Planet flux fraction with squared weights, shape (S,).
            core_area_variance_lod2: Area with squared weights in lambda/D squared,
                shape (S,).
            leakage_fraction_variance: Stellar flux fraction with squared weights,
                shape (K, S) or (S,).
            leakage_density_variance_lod2: Variance leakage per variance area, shape
                (K, S) or (S,).
            uniform_sky: Optional annular mean sky transmission in ``frame``.
            _diameter_basis: Carried through ``dataclasses.replace``; leave None.
            _fits: Precomputed fits carried through ``dataclasses.replace``; leave
                None.

        Raises:
            TypeError: If an axis is traced or an argument has the wrong type.
            ValueError: If an axis or a table is malformed.
        """
        if not isinstance(rule, (Circular, HalfMaximum)):
            raise TypeError("rule must be Circular or HalfMaximum")
        if leakage_rule not in LEAKAGE_RULES:
            raise ValueError(f"unknown leakage_rule; expected one of {LEAKAGE_RULES}")
        if uniform_sky is not None:
            if not isinstance(uniform_sky, SampledProfile):
                raise TypeError("uniform_sky must be a SampledProfile")
            if uniform_sky.frame != frame:
                raise ValueError("uniform_sky must be in the record's lambda/D frame")
        self.uniform_sky = uniform_sky
        self.separation_lod = _separation_axis(separation_lod)
        x = self.separation_lod.values
        self.frame, self.rule = frame, rule
        self.iwa_lod, self.data_extent_lod = float(iwa_lod), float(data_extent_lod)
        self.leakage_rule = leakage_rule
        if stellar_diameters_lod is None:
            diameters = None
        else:
            _refuse_traced_axis(stellar_diameters_lod, "stellar_diameters_lod")
            diameters = np.atleast_1d(np.array(stellar_diameters_lod, dtype=np.float64))
            if diameters.ndim != 1:
                raise ValueError("stellar_diameters_lod must be a scalar or a vector")
            with np.errstate(over="ignore"):
                knots = diameters.astype(COARSEST)
            if (
                not diameters.size
                or diameters[0] < 0
                or not np.all(np.isfinite(knots))
                or np.any(knots[1:] <= knots[:-1])
            ):
                raise ValueError(
                    "stellar_diameters_lod must be nonnegative, finite and "
                    "increasing at float32 coordinate resolution"
                )
        n_diameters = 1 if diameters is None else len(diameters)
        self.stellar_diameters_lod = None if diameters is None else HostGrid(diameters)
        values = dict(
            throughput=throughput,
            throughput_variance=throughput_variance,
            core_area_lod2=core_area_lod2,
            core_area_variance_lod2=core_area_variance_lod2,
            leakage_fraction=leakage_fraction,
            leakage_fraction_variance=leakage_fraction_variance,
            leakage_density_lod2=leakage_density_lod2,
            leakage_density_variance_lod2=leakage_density_variance_lod2,
            raw_contrast=raw_contrast,
        )
        # The tables are validated and fitted in float64 on the host, then
        # cast once. Replacements can change any measured array, invalidating
        # its former fit.
        tables, fits = {}, {}
        for name, value in values.items():
            a = np.array(value, dtype=np.float64)
            by_diameter = name in DIAMETER_QUANTITIES
            if by_diameter and a.ndim == 1:
                a = a[None]
            shape = (n_diameters, *x.shape) if by_diameter else x.shape
            if a.shape != shape or not np.all(np.isfinite(a)):
                raise ValueError(f"{name} must be finite and have shape {shape}")
            tables[name] = a
            space = self.interpolation[name]
            if not by_diameter:
                fits[name] = _profile_fit(x, a, space)
            else:
                row_fits = tuple(_profile_fit(x, row, space) for row in a)
                # Stack coefficients and tails separately. Constant profiles
                # have no fit leaves, so their mapped fit remains None.
                fits[name] = (
                    row_fits
                    if n_diameters == 1
                    else jax.tree.map(lambda *parts: np.stack(parts), *row_fits)
                )
        basis = (
            None
            if diameters is None or n_diameters == 1
            else _diameter_spline_basis(diameters)
        )
        tables = {name: as_float_leaf(a) for name, a in tables.items()}
        for name, table in tables.items():
            setattr(self, name, table)
        dtype = self.throughput.dtype
        self._fits = canonical(fits, precision=dtype)
        self._diameter_basis = (
            None if basis is None else canonical(basis, precision=dtype)
        )

    def evaluate(self, name, separation_lod, stellar_diameter_lod=None):
        """Evaluate one named quantity using its declared interpolation space.

        Args:
            name: Quantity name, a key of ``interpolation``.
            separation_lod: Separations in lambda/D, scalar or array.
            stellar_diameter_lod: Stellar diameter in lambda/D of this record's
                frame, scalar or broadcastable with ``separation_lod``; may be
                traced. Required for the leakage quantities of a record
                tabulated at several diameters, optional for one profile, and
                not accepted for throughput and core area. A diameter outside
                the table (or, for one profile, away from its diameter) raises.

        Returns:
            Interpolated values, shaped like ``separation_lod`` (broadcast with
            the diameter). Outside the samples these are end-segment
            continuations, not data: read them only where :meth:`supported` is
            True.
        """
        if name not in self.interpolation:
            raise ValueError(f"quantity {name!r} is not present in this record")
        if name in DIAMETER_QUANTITIES:
            return self._evaluate_by_diameter(
                name, separation_lod, stellar_diameter_lod
            )
        if stellar_diameter_lod is not None:
            raise ValueError(f"{name} does not depend on the stellar diameter")
        table = getattr(self, name)
        return _evaluate_profile(
            self.separation_lod.values,
            table,
            self._fits[name],
            self.interpolation[name],
            like(separation_lod, table),
            exact_knots=False,
        )

    def _evaluate_by_diameter(self, name, separation_lod, stellar_diameter_lod):
        """Read a leakage quantity at a separation and a stellar diameter."""
        rows = getattr(self, name)
        fits = self._fits[name]
        diameters = self.stellar_diameters_lod
        n_rows = rows.shape[0]

        def profile(row, fit, q):
            return _evaluate_profile(
                self.separation_lod.values,
                row,
                fit,
                self.interpolation[name],
                q,
                exact_knots=False,
            )

        if stellar_diameter_lod is None or diameters is None:
            if n_rows == 1:
                return profile(rows[0], fits[0], like(separation_lod, rows))
            raise ValueError(
                f"{name} of a record tabulated over diameter needs stellar_diameter_lod"
            )
        knots = jnp.asarray(diameters.values, dtype=COARSEST)
        query = jnp.asarray(stellar_diameter_lod, dtype=COARSEST)
        distance = jnp.maximum(knots[0] - query, query - knots[-1])
        if n_rows == 1:
            return _require(
                distance - _SINGLE_DIAMETER_ATOL <= _SINGLE_DIAMETER_RTOL * knots[0],
                profile(rows[0], fits[0], like(separation_lod, rows)),
                "this record holds one profile, at one stellar diameter; a star "
                "of a different diameter needs a record tabulated over diameter",
            )
        q, d = jnp.broadcast_arrays(
            like(separation_lod, rows), like(stellar_diameter_lod, rows)
        )
        d = _require(
            distance <= _DIAMETER_RANGE_RTOL * knots[-1],
            d,
            "the stellar diameter is outside the tabulated range of the record",
        )
        anchor, residual, *_ = host_knot_coordinates(
            diameters.values, np.dtype(d.dtype)
        )
        per_row = jax.vmap(profile, in_axes=(0, 0, None), out_axes=-1)(rows, fits, q)
        return _combine_diameter_rows(
            per_row,
            knots,
            query,
            d,
            anchor,
            residual,
            self._diameter_basis,
        )

    def supported(self, separation_lod):
        """Report where the record holds data for this record's aperture rule.

        True where the separation lies from the first to the last sample and the
        aperture fits inside ``data_extent_lod`` at the shared float32
        coordinate resolution. A ``HalfMaximum`` rule has no fixed radius, so only
        the separation is tested against the extent. The array extent alone is
        not enough: the samples can end inside it, and past the last sample
        ``evaluate`` only continues the end segment.

        Args:
            separation_lod: Separations in lambda/D, scalar or array.

        Returns:
            Boolean array shaped like ``separation_lod``.
        """
        q, inside = _within_samples(self.separation_lod, separation_lod)
        radius = getattr(self.rule, "radius_lod", 0.0)
        return inside & (q <= COARSEST(self.data_extent_lod - radius))


def _iwa(separation, throughput):
    positive = throughput > 0
    if not np.any(positive):
        return np.nan
    if len(separation) == 1:
        return float(separation[0])
    half = np.max(throughput) / 2
    f = PchipInterpolator(separation, throughput)
    for left, right, yl, yr in zip(
        separation[:-1], separation[1:], throughput[:-1], throughput[1:], strict=True
    ):
        if yl == half:
            return float(left)
        if (yl - half) * (yr - half) < 0:
            return root_scalar(lambda s: f(s) - half, bracket=(left, right)).root
    return float(separation[np.argmax(positive)])


def performance_curves(
    offaxis,
    stellar,
    rule,
    *,
    separations_lod=None,
    source_positions_lod=None,
    leakage_rule="aperture_mean",
    stellar_diameter_lod=None,
    stellar_diameters_lod=None,
    uniform_sky: SampledProfile | Image | None = None,
    frame: Frame | None = None,
) -> PerformanceCurves:
    """Tabulate one aperture rule on one axis.

    This host tabulation measures aperture flux and stellar leakage in float64.

    Minimal protocol: ``offaxis(separation_lod: float) -> Image`` on the +x
    axis. Supply ``separations_lod`` or an object attribute of that name.
    The callable is evaluated on the explicit separation axis. Explicit
    separations synthesize PSFs at (s, 0). The returned images must share one
    positive axis-aligned square lod grid, carrying per-pixel source fractions.
    Stellar is a stellar-flux Image, potentially on a distinct grid
    and frame; its samples are mapped through the frames' angular scales.
    Geometric rules integrate both images on the same subpixel region.
    Stellar samples outside the stellar footprint are zero.
    Circular's ``centre`` chooses the supplied source position (default) or
    its refined local peak; every field, including IWA, uses that same rule.

    ``stellar_diameter_lod`` records the diameter of the one stellar map supplied;
    it does not broaden or reevaluate that map, and the record then serves only
    a star of that diameter. To tabulate the leakage over stellar diameter, give
    ``stellar`` a leading diameter axis, one map per entry of
    ``stellar_diameters_lod``; the record then holds one leakage profile per
    diameter and reads any diameter between them. Geometric rules resolve
    coverage at CORE_OVERSAMPLE subpixels per side.

    ``leakage_rule`` is ``aperture_mean`` (the +x aperture), ``aperture_ring_mean``
    (that aperture averaged over position angle) or the
    deprecated ``azimuthal_ring_mean``; see :class:`PerformanceCurves`.

    ``frame`` expresses the record in another lambda/D, such as a band centre
    for images sampled at a reference wavelength. The measurement stays in the
    off-axis images' lambda/D (``separations_lod`` and ``source_positions_lod``
    are given there), the rule is stated in ``frame`` (a Circular radius is
    measured at ``radius_lod / s``, with ``s`` the lambda/D of ``frame`` per
    lambda/D of the images), and the host float64 tables are converted before
    the record is fitted: lengths times ``s``, areas times its square,
    densities divided by it. The tables are therefore cast once, in the target
    frame.

    Args:
        offaxis: Function of a separation in lambda/D returning the off-axis source
            Image on the +x axis.
        stellar: Stellar-flux Image, possibly on a distinct grid and frame; with
            ``stellar_diameters_lod`` its data are ``(K, ny, nx)``, one map per
            diameter.
        rule: Aperture rule, Circular or HalfMaximum.
        separations_lod: Increasing nonnegative separations in lambda/D, required.
        source_positions_lod: Optional (x, y) source position in lambda/D for each
            separation; ``(s, 0)`` by default.
        leakage_rule: ``"aperture_mean"``, ``"aperture_ring_mean"`` or the
            deprecated ``"azimuthal_ring_mean"``.
        stellar_diameter_lod: Optional diameter in lambda/D of the one stellar
            map supplied, recorded for the check on later reads.
        stellar_diameters_lod: Increasing diameters in lambda/D of the stellar
            Image's frame, one per map of a diameter-axis ``stellar``; excludes
            ``stellar_diameter_lod``.
        uniform_sky: Optional dimensionless uniform-sky Image in the off-axis
            Image's lambda/D frame, or annular mean profile in the record's
            frame.
        frame: Frame the record is expressed in; the off-axis Images' frame
            when None.

    Returns:
        The photometric record on the separation axis.
    """
    if leakage_rule == "azimuthal_ring_mean":
        warnings.warn(
            "leakage_rule 'azimuthal_ring_mean' is deprecated: it multiplies a "
            "point-sample ring mean by the aperture area and ignores the aperture "
            "extent; use 'aperture_ring_mean'",
            DeprecationWarning,
            stacklevel=2,
        )
    return _performance_curves(
        offaxis,
        stellar,
        rule,
        separations_lod=separations_lod,
        source_positions_lod=source_positions_lod,
        leakage_rule=leakage_rule,
        stellar_diameter_lod=stellar_diameter_lod,
        stellar_diameters_lod=stellar_diameters_lod,
        uniform_sky=uniform_sky,
        frame=frame,
    )


def _performance_curves(
    offaxis,
    stellar,
    rule,
    *,
    separations_lod=None,
    source_positions_lod=None,
    leakage_rule="aperture_mean",
    stellar_diameter_lod=None,
    stellar_diameters_lod=None,
    uniform_sky: SampledProfile | Image | None = None,
    frame=None,
    oversample=CORE_OVERSAMPLE,
):

    if not isinstance(rule, (Circular, HalfMaximum)):
        raise TypeError("rule must be Circular or HalfMaximum")
    if stellar_diameters_lod is None:
        stellars = [stellar]
    else:
        if stellar_diameter_lod is not None:
            raise ValueError(
                "give stellar_diameter_lod or stellar_diameters_lod, not both"
            )
        diameters = np.asarray(stellar_diameters_lod, dtype=float)
        if (
            diameters.ndim != 1
            or stellar.data.ndim != 3
            or stellar.data.shape[0] != len(diameters)
        ):
            raise ValueError(
                "stellar must hold one map per entry of stellar_diameters_lod, "
                "shape (K, ny, nx)"
            )
        stellars = [
            replace(stellar, data=stellar.data[k], leading_axes=())
            for k in range(len(diameters))
        ]
    for image in stellars:
        _validate_photometry_image(image)
    stellars = [image.integrated() for image in stellars]
    if leakage_rule not in LEAKAGE_RULES:
        raise ValueError(f"unknown leakage_rule; expected one of {LEAKAGE_RULES}")
    if separations_lod is None:
        raise ValueError("separations_lod is required for a callable source")
    separations = np.asarray(separations_lod, dtype=float)
    if (
        separations.ndim != 1
        or len(separations) < 1
        or np.any(np.diff(separations) <= 0)
        or np.any(separations < 0)
        or not np.all(np.isfinite(separations))
    ):
        raise ValueError(
            "separations_lod must contain increasing nonnegative finite values"
        )
    images = [offaxis(float(s)) for s in separations]
    locations = (
        [(float(s), 0.0) for s in separations]
        if source_positions_lod is None
        else source_positions_lod
    )
    if not images:
        raise ValueError("no off-axis source positions lie inside the image")
    grid = images[0].grid
    sf, pf = stellars[0].grid.frame, grid.frame
    # Stellar lambda/D of the supplied maps per lambda/D of the planet's frame.
    angular_ratio = pf.lod_to_arcsec(pf.reference_wavelength_nm) / sf.lod_to_arcsec(
        sf.reference_wavelength_nm
    )
    _require_host_photometry(images, stellars, locations)
    scale = _frame_scale(pf, frame)
    record_rule = rule
    if scale is not None and isinstance(rule, Circular):
        # The rule is stated in the record's lambda/D; measure it natively.
        rule = replace(rule, radius_lod=rule.radius_lod / scale)

    def tabulate(images, stellars, locations):
        tau, area = [], []
        leakage = np.empty((len(stellars), len(separations)))
        circular_ring = (
            leakage_rule == RING_RULE
            and isinstance(rule, Circular)
            and rule.centre == "source"
        )
        sg = stellars[0].grid
        planes = None

        def flux(plane, sy, sx, weights, factor):
            star = _stellar_samples(plane, sg, grid, sy, sx, weights.shape, factor)
            return jnp.sum(star * weights) / factor**2

        column_flux = jax.vmap(flux, in_axes=(0, None, None, None, None))
        ring_columns = []
        ring_weights = []
        symmetric = (
            [_ring_symmetrized_f64(image, grid).data for image in stellars]
            if leakage_rule == RING_RULE and not circular_ring
            else None
        )
        for column, (psf, position) in enumerate(zip(images, locations, strict=True)):
            if psf.grid != grid:
                raise ValueError("off-axis Images must share one grid")
            fine, weights, sy, sx, factor = _rule_samples(
                rule, psf, position, oversample
            )
            tau.append(float(jnp.sum(fine * weights) / factor**2))
            area.append(float(jnp.sum(weights)) * grid.pixel_area / factor**2)
            if circular_ring and separations[column] > 0:
                ring_columns.append(column)
                ring_weights.append(
                    _circular_ring_weights(grid, separations[column], rule, factor)
                )
            elif symmetric is None:
                # Positive-radius circular rings use the full-map read below.
                # Prepare the stack only when an aperture needs it.
                if planes is None:
                    planes = _stellar_planes(
                        jnp.stack([like(image.data, fine) for image in stellars]),
                        sg,
                        grid,
                        factor,
                    )
                leakage[:, column] = np.asarray(
                    column_flux(planes, sy, sx, weights, factor)
                )
            else:
                # Native exact-coverage weights on the symmetrized map; the
                # band-limited samples ripple on its ring edges.
                native = _native_coverage(
                    weights, factor, grid.shape, sy, sx, weights.dtype
                )
                for row, ring in zip(leakage, symmetric, strict=True):
                    row[column] = float(jnp.sum(native * ring))
        tau, area = np.asarray(tau), np.asarray(area)
        if ring_weights:
            # Sample each original stellar plane once for all angular sums.
            coverage = vstack(ring_weights, format="csr")
            shape = tuple(n * oversample for n in grid.shape)
            for k, image in enumerate(stellars):
                plane = (
                    planes[k]
                    if planes is not None
                    else _stellar_planes(like(image.data, fine), sg, grid, oversample)
                )
                star = _stellar_samples(plane, sg, grid, 0, 0, shape, oversample)
                leakage[k, ring_columns] = coverage @ np.asarray(star).ravel()
        density = np.divide(leakage, area, out=np.zeros_like(leakage), where=area > 0)
        if leakage_rule == "azimuthal_ring_mean":
            density = np.stack(
                [
                    np.asarray(
                        azimuthal_mean_profile(
                            _host_float64(image.data),
                            (image.grid.center_y, image.grid.center_x),
                            jnp.asarray(separations * angular_ratio / image.grid.step),
                        )
                    )
                    / image.grid.pixel_area
                    * angular_ratio**2
                    for image in stellars
                ]
            )
        return tau, area, leakage, density

    # The record is a host float64 table; readers cast it to their precision.
    tau, area, leakage, density = host_build(
        tabulate,
        images,
        stellars,
        locations,
        what="performance_curves",
    )
    contrast = np.divide(
        density * area,
        tau,
        out=np.full_like(density, 1e20),
        where=np.broadcast_to(tau > 0, density.shape),
    )
    if stellar_diameters_lod is None:
        diameters = (
            None
            if stellar_diameter_lod is None
            else np.asarray([stellar_diameter_lod], dtype=float) / angular_ratio
        )
    else:
        # The record's axis is in lambda/D of its own (planet) frame.
        diameters = np.asarray(stellar_diameters_lod, dtype=float) / angular_ratio
    if isinstance(uniform_sky, Image):
        uniform_sky = SampledProfile.from_uniform_sky(uniform_sky, frame=frame)
    iwa, extent = _iwa(separations, tau), min(grid.shape) * grid.step / 2
    if scale is not None:
        # Convert the host float64 tables, so the record is cast once.
        area_scale = scale**2
        separations, iwa, extent = separations * scale, iwa * scale, extent * scale
        diameters = None if diameters is None else diameters * scale
        area, density = area * area_scale, density / area_scale
    return PerformanceCurves(
        separations,
        grid.frame if frame is None else frame,
        record_rule,
        tau,
        area,
        leakage,
        density,
        contrast,
        iwa,
        extent,
        leakage_rule,
        diameters,
        throughput_variance=tau,
        core_area_variance_lod2=area,
        leakage_fraction_variance=leakage,
        leakage_density_variance_lod2=density,
        uniform_sky=uniform_sky,
    )
