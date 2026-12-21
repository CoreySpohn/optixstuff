"""The coronagraph slot and its image products on explicit shared grids."""

import abc
import math
from dataclasses import replace
from inspect import signature
from itertools import pairwise
from typing import ClassVar, Literal, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from equinox import AbstractVar
from hwoutils.leaves import is_traced
from hwoutils.numerics import COARSEST
from hwoutils.provenance import build_stamps, check_stamps
from jax.typing import ArrayLike

from optixstuff.grids import (
    Frame,
    Image,
    Measure,
    PixelGrid,
    _check_shift,
    _checked_wavelength,
    _footprint_integral,
    _reads_footprint,
    _resample,
    _shift_xy,
    _traced_geometry,
    footprint_overlap,
    integrate_footprints,
    require_grid_for_shift,
)
from optixstuff.pupil import check_pupil_matches_frame
from optixstuff.spectral import (
    Band,
    Quadrature,
    same_wavelength,
    spectral_breaks,
    within_band,
)

# Under-blur grows with the difference of squared fractional widths. For a 10%
# product, a 12.5% band has about 0.19 of the under-blur of a 20% band.
WIDE_BAND_FACTOR = 1.25

# Fractional widths use a relative slack of four float64 eps to allow
# rounding in the host width calculation at its limit.
BAND_COMPARE_RTOL = 4 * float(np.finfo(np.float64).eps)


def _within(value, limit):
    """Whether ``value <= limit`` up to ``BAND_COMPARE_RTOL`` of the limit."""
    return value <= limit + BAND_COMPARE_RTOL * abs(limit)


def on_grid(
    image: Image, grid: PixelGrid, *, shift_xy_px=None, shift_pix=None
) -> Image:
    """Put a native product on a requested grid.

    Resample using the product's frame; reconcile different lod frames via sky.

    Measured cell integrals with piecewise-constant reconstruction collect by
    footprint. A point density is read as the integral of its declared
    reconstruction over each pixel's footprint, at every pitch including the
    native one, and returns a cell integral in the area the density is per
    (grid units squared of the native grid, or steradians). For nearest,
    linear, cubic and cubic_spline this read is axis-aligned only and raises
    NotImplementedError for a rotated or sheared target; ``resample`` still
    samples a density at the centers of a rotated grid. The nearest, linear
    and cubic reads integrate the zero-extended kernel sum and are not clipped
    to the table: a grid that covers the table collects the table sum, and
    pixels within the kernel's reach beyond the table receive light (a linear
    read at the native pitch puts up to 1/8 of an edge sample in the next
    pixel out); ``coverage`` supports none of those pixels. The cubic_spline
    and band-limited reads are restricted to the table footprint. A
    band-limited density becomes cell integrals and takes the box integral of
    ``resample``, which is the same footprint integral. An intensive map, such
    as a transmission, is not integrated: ``resample`` samples its declared
    reconstruction at the pixel centers.

    Args:
        image: Native product Image.
        grid: Requested PixelGrid.
        shift_xy_px: Optional displacement of the finished image, shape (2,),
            (columns, rows) in pixels of ``grid``; may be traced, as in
            ``resample``. None is the unshifted read. A measured
            piecewise-constant cell integral collects the covered fraction of
            each cell on the displaced pixels (axis-aligned maps).
        shift_pix: Legacy spelling of shift_xy_px.

    Returns:
        The product on ``grid``.
    """
    source = image.grid
    target = grid
    shift = _check_shift(_shift_xy(shift_xy_px, shift_pix))
    measured_cells = (
        image.measure == Measure.integral() and image.reconstruction == "nearest"
    )
    if (
        measured_cells
        and shift is None
        and not _traced_geometry(source, target)
        and source == target
    ):
        return image
    footprint = _reads_footprint(image.measure, image.reconstruction)
    if image.measure != Measure.intensive() and not footprint:
        image = image.integrated()
    if source.unit != target.unit or (
        source.unit == "lod" and source.frame != target.frame
    ):
        if source.unit == "lod":
            source = source.to_arcsec(source.frame.reference_wavelength_nm)
        if target.unit == "lod":
            target = target.to_arcsec(target.frame.reference_wavelength_nm)
    if footprint:
        return replace(_footprint_integral(image, source, target, shift), grid=grid)
    native = replace(image, grid=source)
    if measured_cells:
        sampled = integrate_footprints(
            native,
            footprint_overlap(
                source,
                target,
                dtype=jnp.result_type(native.data.real, 1.0),
                shift_xy_px=shift,
            ),
        )
    else:
        sampled = _resample(native, target, None, 2, shift)
    return replace(sampled, grid=grid)


class ProductGrids(NamedTuple):
    """Native grids for source PSFs, stellar maps and sky maps at one wavelength.

    Attributes:
        source_grid: Native grid of the source PSFs.
        stellar_grid: Native grid of the stellar maps.
        sky_grid: Native grid of the uniform sky map.
    """

    source_grid: PixelGrid
    stellar_grid: PixelGrid
    sky_grid: PixelGrid


class SourcePSFs(NamedTuple):
    """Point-source flux fractions and one admission decision per source.

    valid is False for a source outside the implementor's source domain (the
    positions its data tabulate or its optical model supports), and only then.
    The image of such a source is finite and exactly zero: the light beyond
    the data is not modeled, so it contributes nothing, and it is flagged for
    that source alone. The stamp of the native grid is not the source domain.

    Attributes:
        image: Flux fractions of the sources, with one leading axis over sources.
        valid: Boolean per source, False where the source is outside the source
            domain.
    """

    image: Image
    valid: jax.Array


class SceneRender(NamedTuple):
    """Scene flux on the output grid and support for all illuminated positions.

    image is always finite. valid is False only when lit flux lies outside
    the union of the operators' domains, and that flux contributes zero.

    Attributes:
        image: Scene flux on the output grid.
        valid: Boolean support flag, False only where lit flux lies outside the
            union of the operators' domains.
    """

    image: Image
    valid: jax.Array


class AbstractCoronagraph(eqx.Module):
    """The coronagraph slot: a declared frame and calibrated wavelength interval.

    The slot carries the image capability only (see AbstractImagingCoronagraph).
    Summary curves are a characterization record, PerformanceCurves, read with
    PerformanceCurves.evaluate; no simulation reads them from the slot.
    Separations use the native lambda/D frame. A flat band average already
    includes the chromatic blur across its product band (Stark and Krist 2019,
    "Standardized Coronagraph Parameters for Input into Yield Calculations").

    Attributes:
        frame: Definition of lambda/D for the coronagraph's native coordinates.
        bandpass: Calibrated wavelength interval in nm, or None for unknown
            coverage.
        band_averaged: True for a band-averaged product scaled once per observing
            band at its center, False for a single-wavelength response scaled
            at each node.
        consumes_telescope_surface: Class-level flag, True for a product that
            takes its wavefront from ``Telescope.surface``. An observatory
            whose telescope holds a surface refuses any other product.
    """

    frame: AbstractVar[Frame]
    bandpass: AbstractVar[Band | None]
    band_averaged: AbstractVar[bool]

    consumes_telescope_surface: ClassVar[bool] = False

    @property
    def pupil_id(self) -> str | None:
        """Identifier of the pupil prescription the product was computed for.

        None, the default, is unknown. A product that declares its prescription
        overrides this property.
        """
        return None

    def for_telescope(self, telescope) -> "AbstractCoronagraph":
        """Bind this product to a telescope, refusing a pupil it cannot serve.

        The lambda/D frame of the product must match the diameter of the
        telescope pupil, and two known, different pupil identifiers refuse the
        pairing. The default does host checks only and returns ``self``, so a
        calibrated product serves its baseline unchanged. A subclass that
        rebinds its structure to the telescope returns the bound product and
        returns ``self`` when nothing changed.

        Args:
            telescope: The ``Telescope`` that supplies the pupil.

        Returns:
            The product bound to the telescope.

        Raises:
            ValueError: If the frame diameter differs from the pupil diameter.
            hwoutils.provenance.StampMismatchError: If both pupil identifiers are
                known and differ.
        """
        check_pupil_matches_frame(
            telescope.pupil, self.frame, source=type(self).__name__
        )
        check_stamps(
            build_stamps(pupil_id=self.pupil_id),
            build_stamps(pupil_id=telescope.pupil.pupil_id),
            what="pupil prescription",
        )
        return self

    def scale_wavelength_nm(self, wavelength_nm, band_center_nm):
        """Select the observing band center for a band average or the node otherwise.

        Args:
            wavelength_nm: Node wavelength in nm.
            band_center_nm: Center of the exposure's observing band in nm.

        Returns:
            The wavelength setting the angular scale of the native lambda/D grid.
        """
        return band_center_nm if self.band_averaged else wavelength_nm

    def check_bands(self, bands, *, allow_wide_bands=False) -> None:
        """Check that the product supplies enough chromatic blur in each band.

        Args:
            bands: Concrete observing bands.
            allow_wide_bands: Accept a wider observing band with the product's blur.

        Raises:
            ValueError: An observing band's fractional width exceeds the allowed
                multiple of the band-averaged product's fractional width.
        """
        product = self.bandpass
        if not self.band_averaged or product is None or allow_wide_bands:
            return
        product_width = (
            0.0
            if same_wavelength(product.low_nm, product.high_nm)
            else product.width_nm / product.center_nm
        )
        for band in bands:
            width = band.width_nm / band.center_nm
            if _within(width, WIDE_BAND_FACTOR * product_width):
                continue
            message = (
                f"Observing band {band.low_nm:.12g}-{band.high_nm:.12g} nm has "
                f"fractional width {width:.12g}. The band-averaged product's "
                f"fractional width is {product_width:.12g}. "
            )
            if product_width == 0:
                raise ValueError(message + "No positive-width tile fits this product.")

            # Equal log spans have equal fractional widths. Check the actual tile
            # edges too, since a rounded edge can put a tile just over the limit.
            n = max(
                1,
                math.floor(
                    math.log1p(band.width_nm / band.low_nm)
                    / math.log1p(product.width_nm / product.low_nm)
                ),
            )
            tiles = band.split(n, "log")
            while not all(
                _within(t.width_nm / t.center_nm, product_width) for t in tiles
            ):
                n += 1
                tiles = band.split(n, "log")
            intervals = ", ".join(f"{t.low_nm:.12g}-{t.high_nm:.12g} nm" for t in tiles)
            raise ValueError(message + f"Split into these tiles: {intervals}.")

    def spectral_breaks_nm(self) -> np.ndarray:
        """Return the edges of the calibrated interval, when declared.

        Returns:
            The two edges of the bandpass in nm, or an empty array when no bandpass is
            declared.
        """
        band = self.bandpass
        return np.empty(0) if band is None else np.array([band.low_nm, band.high_nm])

    def coronagraph_at(self, wavelength_nm):
        """Select the performance model at a concrete wavelength.

        Args:
            wavelength_nm: Wavelength in nm.

        Returns:
            The coronagraph model for that wavelength; here, the instance itself.
        """
        return self


class AbstractImagingCoronagraph(AbstractCoronagraph):
    """Point-source, stellar and uniform extended-illumination image products.

    Every product renders only what the coronagraph data hold. A source outside
    the source domain gives SourcePSFs.valid False with a finite all-zero image,
    never NaN and never an extrapolated or reflected one. Reads are
    gradient-safe, so a zero beyond the domain has an exact zero gradient.
    """

    @abc.abstractmethod
    def at_wavelength(self, wavelength_nm) -> ProductGrids:
        """Return the native product grids without rendering images.

        Args:
            wavelength_nm: Wavelength in nm.

        Returns:
            The native grids for the source PSFs, stellar maps and sky map.
        """

    def on_axis_psf(self, wavelength_nm, grid: PixelGrid) -> Image:
        """Point-star cell-integrated stellar flux fraction on grid, shape (ny,nx).

        Args:
            wavelength_nm: Wavelength in nm.
            grid: Grid the Image is returned on.

        Returns:
            Stellar flux fraction per cell for a point star on axis.
        """
        diameter = jnp.result_type(wavelength_nm, 1.0).type(0)
        return self.stellar_map(wavelength_nm, diameter, grid=grid)

    def off_axis_psf(self, wavelength_nm, separation_lod, grid: PixelGrid) -> Image:
        """Cell-integrated stellar flux fractions on grid for a source along +x.

        A separation outside the source domain gives zeros, not NaN.

        Args:
            wavelength_nm: Wavelength in nm.
            separation_lod: Source separation along +x in lambda/D.
            grid: Grid the Image is returned on.

        Returns:
            Flux fraction per cell for the off-axis source.
        """
        x = jnp.atleast_1d(separation_lod)
        result = self.source_psfs(wavelength_nm, x, jnp.zeros_like(x), grid=grid)
        data = result.image.data[0]
        return replace(
            result.image,
            data=jnp.where(result.valid[0], data, data.dtype.type(0)),
            leading_axes=(),
        )

    @abc.abstractmethod
    def stellar_map(
        self,
        wavelength_nm,
        stellar_diameter_lod,
        *,
        grid: PixelGrid | None = None,
        shift_xy_px=None,
        shift_pix=None,
    ) -> Image:
        """Finite-star flux fractions; table grid=None retains native samples.

        Args:
            wavelength_nm: Wavelength in nm.
            stellar_diameter_lod: Angular diameter of the star in lambda/D.
            grid: Grid the Image is returned on; None keeps the native samples
                (table implementations).
            shift_xy_px: Optional displacement of the rendered image on ``grid``, shape
                (2,), (columns, rows) in pixels of ``grid``; may be traced. None is
                the unshifted render, number for number. It needs ``grid``, is
                independent of the source offsets and of the grid orientation, and
                is passed by a caller only when set, so an implementation without
                the keyword raises TypeError once an offset exists.
            shift_pix: Legacy spelling of shift_xy_px.

        Returns:
            Stellar flux fraction per cell.
        """

    @abc.abstractmethod
    def source_psfs(
        self,
        wavelength_nm,
        x_lod,
        y_lod,
        *,
        grid: PixelGrid | None = None,
        shift_xy_px=None,
        shift_pix=None,
    ) -> SourcePSFs:
        """Source fractions; table grid=None retains native samples and metadata.

        Products with a wavelength-limited source domain can use
        :meth:`Band.contains_wavelength` for the mask and keep the wavelength's
        working precision for physical scaling.

        Args:
            wavelength_nm: Wavelength in nm.
            x_lod: Source x positions in lambda/D.
            y_lod: Source y positions in lambda/D.
            grid: Grid the Image is returned on; None keeps the native samples
                (table implementations).
            shift_xy_px: Optional displacement of the rendered image on ``grid``
                in pixels, as for ``stellar_map``.
            shift_pix: Legacy spelling of shift_xy_px.

        Returns:
            Flux fraction per cell for each source and the per-source admission mask.
        """

    def source_psfs_on(
        self,
        grid: PixelGrid | None,
        wavelength_nm: ArrayLike,
        offsets_xy_arcsec: ArrayLike,
        *,
        frame: Literal["detector", "sky"] = "detector",
        band_center_nm: ArrayLike | None = None,
        shift_xy_px: ArrayLike | None = None,
    ) -> SourcePSFs:
        """Render source fractions on science pixels or query native samples.

        Args:
            grid: Science grid in arcsec or lambda/D at wavelength_nm. None
                requests unshifted native samples in detector axes.
            wavelength_nm: Node wavelength in nm. For band-center support
                queries pass the band center as the node.
            offsets_xy_arcsec: (S, 2) angular offsets in arcsec.
            frame: "detector" for product axes aligned with the detector or
                "sky" for east and north on an oriented science grid.
            band_center_nm: Observing band center, defaulting to the node.
            shift_xy_px: Image displacement toward larger (column, row) indices.

        Returns:
            Images (S, Y, X) and validity (S,). Invalid sources give zeros.

        Raises:
            ValueError: For inconsistent frames, offsets or native shifts.
        """
        if frame not in ("detector", "sky"):
            raise ValueError("frame must be detector or sky")
        offsets = jnp.asarray(offsets_xy_arcsec)
        if offsets.ndim != 2 or offsets.shape[1] != 2 or jnp.iscomplexobj(offsets):
            raise ValueError("offsets_xy_arcsec must be real with shape (S, 2)")
        require_grid_for_shift(grid, shift_xy_px)
        if grid is not None and grid.unit not in ("arcsec", "lod"):
            raise ValueError("science grid must be in arcsec or lod")
        if frame == "sky" and (grid is None or grid.orientation is None):
            raise ValueError("sky offsets require an oriented science grid")
        if band_center_nm is None:
            band_center_nm = wavelength_nm
        if jnp.ndim(wavelength_nm) or jnp.ndim(band_center_nm):
            raise ValueError("wavelength_nm and band_center_nm must be scalar")
        _checked_wavelength(wavelength_nm)
        _checked_wavelength(band_center_nm)
        native = self.at_wavelength(wavelength_nm).source_grid
        scale_nm = self.scale_wavelength_nm(wavelength_nm, band_center_nm)
        scale = native.frame.lod_to_arcsec(scale_nm)
        x, y = offsets.T
        orientation = native.orientation
        if frame == "sky":
            # Unoriented products share the science axes. Otherwise transport
            # the incident light into product axes and the image back out.
            x, y = (native.orientation or grid.orientation).sky_to_detector(x, y)
            if native.orientation is not None:
                orientation = grid.orientation
        target = None
        if grid is not None:
            angular = grid.to_arcsec(wavelength_nm) if grid.unit == "lod" else grid
            target = replace(
                angular.to_lod(scale_nm, native.frame), orientation=orientation
            )
        kwargs = {}
        if shift_xy_px is not None:
            # Existing optical adapters still declare shift_pix.
            parameters = signature(self.source_psfs).parameters
            name = "shift_xy_px" if "shift_xy_px" in parameters else "shift_pix"
            kwargs[name] = _check_shift(shift_xy_px)
        result = self.source_psfs(
            wavelength_nm, x / scale, y / scale, grid=target, **kwargs
        )
        if grid is None:
            return result
        return SourcePSFs(replace(result.image, grid=grid), result.valid)

    @abc.abstractmethod
    def uniform_sky_map(
        self, wavelength_nm, *, grid: PixelGrid, shift_xy_px=None, shift_pix=None
    ) -> Image:
        """Dimensionless, intensive transmission sampled on the requested grid.

        Args:
            wavelength_nm: Wavelength in nm.
            grid: Grid the Image is sampled on.
            shift_xy_px: Optional (columns, rows) displacement on ``grid`` in
                pixels, as for ``stellar_map``; the transmission pattern moves
                with the star and the sources.
            shift_pix: Legacy spelling of shift_xy_px.

        Returns:
            Dimensionless, intensive transmission for uniform illumination.
        """


class AbstractSceneCoronagraph(AbstractImagingCoronagraph):
    """Imaging model with a calibrated extended-scene redistribution operator.

    Attributes:
        scene_operator_achromatic: True when ``render_scene`` never reads its
            wavelength, so the operator is one fixed linear map at every
            wavelength. A caller may then sum the scenes of several wavelengths
            before one render. False for an operator that does not declare it,
            which is always correct and only slower for such a caller. A class
            attribute; a model whose answer depends on its construction
            overrides it with a property. A subclass that overrides
            ``render_scene`` without setting the attribute in its own body is
            reset to False, so the declaration of a parent never describes a
            new operator.
    """

    scene_operator_achromatic: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs):
        """Reset the declaration on a class that defines its own operator.

        Args:
            **kwargs: Passed to the parent hook (class keywords of the metaclass).
        """
        super().__init_subclass__(**kwargs)
        if "render_scene" in vars(cls) and "scene_operator_achromatic" not in vars(cls):
            cls.scene_operator_achromatic = False

    @property
    @abc.abstractmethod
    def scene_grid(self) -> PixelGrid:
        """The grid of source cells ``render_scene`` reads, in lambda/D.

        A scene on another grid is resampled onto this one, so a caller that
        builds cell integrals here passes every source the operator models. It
        may reach beyond the stored PSF grid (``ProductGrids.source_grid``) when
        the source domain does.
        """

    @abc.abstractmethod
    def render_scene(
        self,
        scene: Image,
        wavelength_nm,
        *,
        grid: PixelGrid,
        shift_xy_px=None,
        shift_pix=None,
    ) -> SceneRender:
        """Redistribute per-pixel flux; only illuminated sources require support.

        The map is linear in the flux: ``render(a + b)`` equals ``render(a)``
        plus ``render(b)``, and a scalar multiple of the scene scales the
        result. A band-averaged product whose operator ignores the wavelength
        lets a caller sum the scenes of several wavelengths before one render;
        ``scene_operator_achromatic`` declares that it does. An operator that
        clips, saturates or normalizes by the total flux must not declare that
        product band averaged.

        Args:
            scene: Per-pixel flux Image of the scene.
            wavelength_nm: Wavelength in nm.
            grid: Output grid.
            shift_xy_px: Optional (columns, rows) displacement on ``grid`` in
                pixels, as for ``stellar_map``. An implementation that cannot
                honor it (the disk operators) raises NotImplementedError.
            shift_pix: Legacy spelling of shift_xy_px.

        Returns:
            The redistributed flux on ``grid`` and its support flag.
        """


class AbstractTableCoronagraph(AbstractImagingCoronagraph):
    """Native Image tables resampled once through optixstuff.grids.resample.

    For stellar_map and source_psfs, grid=None returns the native samples and
    their product grid without integration. An explicit grid requests pixel
    integrals, even at native pitch. This distinction preserves the native
    reconstruction needed for aperture measurements and avoids integrating
    twice when a consumer subsequently samples onto detector pixels.

    Tables with a separate stellar grid declare it in at_wavelength.

    Attributes:
        sky_trans: Dimensionless, intensive transmission Image for uniform
            illumination, on its own native grid.
        grid: Native PixelGrid of the source PSFs and stellar maps.
    """

    sky_trans: AbstractVar[Image]
    grid: AbstractVar[PixelGrid]

    @property
    def frame(self):
        """Performance and source coordinates use the native off-axis frame."""
        return self.grid.frame

    def at_wavelength(self, wavelength_nm):
        """Tables with separate stellar sampling override the stellar grid.

        Args:
            wavelength_nm: Wavelength in nm; ignored by monochromatic tables.

        Returns:
            The native grids for the source PSFs, stellar maps and sky map.
        """
        return ProductGrids(self.grid, self.grid, self.sky_trans.grid)

    @property
    def psf_shape(self):
        """Native image shape (ny,nx)."""
        return self.grid.shape

    @abc.abstractmethod
    def _native_stellar_map(self, stellar_diameter_lod) -> Image:
        """Supply native stellar samples with their stellar product grid."""

    @abc.abstractmethod
    def _native_source_psfs(self, x_lod, y_lod) -> SourcePSFs:
        """Supply native PSFs with their source admission mask."""

    def stellar_map(
        self,
        wavelength_nm,
        stellar_diameter_lod,
        *,
        grid=None,
        shift_xy_px=None,
        shift_pix=None,
    ):
        """Per-pixel stellar fraction on grid, using the stellar product's frame.

        Args:
            wavelength_nm: Wavelength in nm; ignored by monochromatic tables.
            stellar_diameter_lod: Angular diameter of the star in lambda/D.
            grid: Grid the Image is returned on; None keeps the native samples.
            shift_xy_px: Optional (columns, rows) displacement on ``grid`` in pixels.
            shift_pix: Legacy spelling of shift_xy_px.

        Returns:
            Stellar flux fraction per pixel.
        """
        image = self._native_stellar_map(stellar_diameter_lod)
        shift_xy_px = _shift_xy(shift_xy_px, shift_pix)
        require_grid_for_shift(grid, shift_xy_px)
        return image if grid is None else on_grid(image, grid, shift_xy_px=shift_xy_px)

    def source_psfs(
        self,
        wavelength_nm,
        x_lod,
        y_lod,
        *,
        grid=None,
        shift_xy_px=None,
        shift_pix=None,
    ):
        """Per-pixel source fractions on grid; x indexes columns, y indexes rows.

        Args:
            wavelength_nm: Wavelength in nm; ignored by monochromatic tables.
            x_lod: Source x positions in lambda/D.
            y_lod: Source y positions in lambda/D.
            grid: Grid the Image is returned on; None keeps the native samples.
            shift_xy_px: Optional (columns, rows) displacement on ``grid`` in pixels.
            shift_pix: Legacy spelling of shift_xy_px.

        Returns:
            Flux fraction per pixel for each source and the per-source admission mask.
        """
        result = self._native_source_psfs(x_lod, y_lod)
        shift_xy_px = _shift_xy(shift_xy_px, shift_pix)
        require_grid_for_shift(grid, shift_xy_px)
        if grid is None:
            return result
        return SourcePSFs(
            on_grid(result.image, grid, shift_xy_px=shift_xy_px), result.valid
        )

    def uniform_sky_map(self, wavelength_nm, *, grid, shift_xy_px=None, shift_pix=None):
        """Sample dimensionless transmission without multiplying by pixel area.

        The transmission is read at the pixel centers, not averaged over each
        pixel. Against the pixel mean, the center sample differs by at most
        about 0.5 percent in an aperture of radius 0.7 lambda/D on the public
        coronagraph packages tested, and by much more in single pixels on a
        steep occulter edge or a hard field stop.

        Args:
            wavelength_nm: Wavelength in nm; ignored by monochromatic tables.
            grid: Grid the Image is sampled on.
            shift_xy_px: Optional (columns, rows) displacement on ``grid`` in pixels.
            shift_pix: Legacy spelling of shift_xy_px.

        Returns:
            Dimensionless transmission on ``grid``.
        """
        return on_grid(
            self.sky_trans, grid, shift_xy_px=_shift_xy(shift_xy_px, shift_pix)
        )


class BandRoute(eqx.Module):
    """Original child indices in declaration order, with safe indices on a miss.

    Attributes:
        representative: Band-center or whole-band owners (B,).
        child: Node owners (B, Q), including inactive real nodes.
        covered: Validity (B, Q). A traced miss selects zero and sets False.
        candidates: Distinct possible node owners in declaration order.
    """

    representative: jax.Array
    child: jax.Array
    covered: jax.Array
    candidates: tuple[int, ...] = eqx.field(static=True)

    def runs(self, quadrature: Quadrature) -> tuple:
        """Group consecutive equal owners of real nodes on the host.

        Args:
            quadrature: Rule supplying the real prefix lengths.

        Returns:
            One tuple of (child index, start, stop) triples per band. Stops
            are exclusive and a child may appear in more than one run.
        """
        if is_traced(self.child):
            raise TypeError("runs requires concrete child indices")
        if self.child.shape != quadrature.nodes_nm.shape:
            raise ValueError("route and quadrature shapes differ")
        result = []
        for row, count in zip(
            np.asarray(self.child), quadrature.real_counts, strict=True
        ):
            breaks = np.flatnonzero(np.diff(row[:count])) + 1
            edges = [0, *breaks.tolist(), count]
            result.append(tuple((int(row[a]), a, b) for a, b in pairwise(edges)))
        return tuple(result)


class MultiBandCoronagraph(AbstractCoronagraph):
    """Dispatch by declared bandpass, in input order at shared wavelengths.

    Band-averaged products are dispatched once per observing band to a child
    covering both edges. Single-wavelength products are dispatched per node.
    The reference band's child supplies the frame.

    Attributes:
        coronagraphs: Coronagraph models, one per band, in dispatch order.
        reference_wavelength_nm: Wavelength in nm whose model supplies ``frame``.
    """

    coronagraphs: tuple
    reference_wavelength_nm: float = eqx.field(static=True)

    def __init__(self, coronagraphs, *, reference_wavelength_nm=None):
        """Store one model per band, selecting the first as reference by default.

        Args:
            coronagraphs: Models that each declare a bandpass.
            reference_wavelength_nm: Reference wavelength in nm; the center of the
                first model's bandpass when None.
        """
        self.coronagraphs = tuple(coronagraphs)
        if not self.coronagraphs:
            raise ValueError("Need one or more coronagraph models")
        if len({model.band_averaged for model in self.coronagraphs}) > 1:
            children = []
            for model in self.coronagraphs:
                band = model.bandpass
                interval = (
                    "None" if band is None else f"{band.low_nm:g}-{band.high_nm:g} nm"
                )
                children.append(
                    f"{type(model).__name__} (bandpass={interval}, "
                    f"band_averaged={model.band_averaged})"
                )
            raise ValueError(
                "Cannot mix band-averaged and single-wavelength "
                f"coronagraph children: {', '.join(children)}"
            )
        if any(model.bandpass is None for model in self.coronagraphs):
            raise ValueError("Each dispatched coronagraph must declare its bandpass")
        self.reference_wavelength_nm = float(
            self.coronagraphs[0].bandpass.center_nm
            if reference_wavelength_nm is None
            else reference_wavelength_nm
        )

    def covering(self, wavelength_nm: ArrayLike, *, xp=jnp):
        """Find all matching children before first-match selection.

        Args:
            wavelength_nm: Scalar or array in nm.
            xp: NumPy for host selection or jax.numpy for traced selection.

        Returns:
            Boolean array with a trailing child axis in declaration order.
        """
        edges = np.array(
            [(m.bandpass.low_nm, m.bandpass.high_nm) for m in self.coronagraphs]
        )
        return within_band(
            xp.asarray(wavelength_nm)[..., None], edges[:, 0], edges[:, 1], xp=xp
        )

    def _point_index(self, wavelength_nm):
        """Select the first covering child for a concrete wavelength."""
        matches = self.covering(wavelength_nm, xp=np)
        if not matches.any():
            raise ValueError(f"No coronagraph bandpass covers {wavelength_nm} nm")
        return int(matches.argmax())

    def coronagraph_at(self, wavelength_nm):
        """Use covering to select a model at a concrete wavelength.

        Args:
            wavelength_nm: Wavelength in nm or None for the reference.

        Returns:
            The first child selected by covering.
        """
        wave = (
            self.reference_wavelength_nm
            if wavelength_nm is None
            else float(wavelength_nm)
        )
        return self.coronagraphs[self._point_index(wave)]

    @property
    def band_averaged(self):
        """Whether all children hold band-averaged products."""
        return self.coronagraphs[0].band_averaged

    def coronagraph_for_band(self, band):
        """Return the representative child selected by route for one band.

        Args:
            band: Concrete observing band.

        Returns:
            Whole-band owner or the model at the rounded midpoint.
        """
        return self.coronagraphs[self._representative(band)]

    def _representative(self, band):
        """Select a whole-band owner or the midpoint of the rounded edges."""
        edges = np.asarray((band.low_nm, band.high_nm), dtype=COARSEST)
        if not self.band_averaged:
            return self._point_index(edges.mean(dtype=np.float64))
        matches = self.covering(edges, xp=np).all(axis=0)
        if matches.any():
            return int(matches.argmax())
        message = (
            f"No coronagraph bandpass covers the observing band "
            f"{band.low_nm:.12g}-{band.high_nm:.12g} nm"
        )
        boundaries = sorted(
            {
                edge
                for model in self.coronagraphs
                for edge in (model.bandpass.low_nm, model.bandpass.high_nm)
                if band.low_nm < edge < band.high_nm
            }
        )
        if boundaries:
            edges = ", ".join(f"{edge:.12g} nm" for edge in boundaries)
            message += f", split the observing band at {edges}"
        raise ValueError(message)

    def route(self, quadrature: Quadrature) -> BandRoute:
        """Dispatch whole band averages or individual monochromatic nodes.

        Args:
            quadrature: Observing bands and padded spectral nodes.

        Returns:
            First covering child per read. Traced monochromatic nodes keep
            every child as a candidate. Padding repeats the first real read.

        Raises:
            ValueError: A representative or concrete node has no owner.
        """
        representative = np.array(
            [self._representative(b) for b in quadrature.bands], dtype=np.int32
        )
        nodes = quadrature.nodes_nm
        traced = is_traced(nodes) and not self.band_averaged
        if self.band_averaged:
            child = np.broadcast_to(representative[:, None], nodes.shape)
            covered = np.ones(nodes.shape, dtype=bool)
        else:
            xp = jnp if traced else np
            waves = xp.take_along_axis(xp.asarray(nodes), quadrature.slots(), axis=1)
            matches = self.covering(waves, xp=xp)
            covered = matches.any(axis=-1)
            if not traced and not covered.all():
                raise ValueError(
                    f"No coronagraph bandpass covers {waves[~covered][0]} nm"
                )
            child = matches.argmax(axis=-1).astype(xp.int32)
        candidates = (
            tuple(range(len(self.coronagraphs)))
            if traced
            else tuple(np.unique(child).tolist())
        )
        return BandRoute(
            jnp.asarray(representative),
            jnp.asarray(child),
            jnp.asarray(covered),
            candidates,
        )

    def check_bands(self, bands, *, allow_wide_bands=False) -> None:
        """Require each observing band to fit one child's band average.

        Args:
            bands: Concrete observing bands.
            allow_wide_bands: Forward the width opt-in to the covering child.
                The child must still cover both edges.
        """
        if self.band_averaged:
            for band in bands:
                self.coronagraph_for_band(band).check_bands(
                    (band,), allow_wide_bands=allow_wide_bands
                )

    @property
    def bandpass(self):
        """Span all declared band edges."""
        return Band(
            min(model.bandpass.low_nm for model in self.coronagraphs),
            max(model.bandpass.high_nm for model in self.coronagraphs),
        )

    def spectral_breaks_nm(self) -> np.ndarray:
        """Union the child model breaks and every dispatch interval edge.

        Returns:
            Sorted union of the models' breaks and the bandpass edges, in nm.
        """
        edges = [
            (model.bandpass.low_nm, model.bandpass.high_nm)
            for model in self.coronagraphs
        ]
        return np.union1d(edges, spectral_breaks(*self.coronagraphs))

    @property
    def frame(self):
        """Native frame for the reference performance record."""
        return self.coronagraph_at(None).frame

    def for_telescope(self, telescope) -> "MultiBandCoronagraph":
        """Bind every child to a telescope, keeping the dispatch layout.

        Args:
            telescope: The ``Telescope`` that supplies the pupil.

        Returns:
            ``self`` when every child returned itself, else a new product holding
            the bound children and the same reference wavelength.
        """
        bound = tuple(model.for_telescope(telescope) for model in self.coronagraphs)
        if all(new is old for new, old in zip(bound, self.coronagraphs, strict=True)):
            return self
        return MultiBandCoronagraph(
            bound, reference_wavelength_nm=self.reference_wavelength_nm
        )
