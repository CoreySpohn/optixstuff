"""Disperser hardware descriptors for integral field spectrographs.

optixstuff owns the descriptor: the interface plus a cheap closed-form
scalar/ETC face. The heavy render logic (building the forward operator) lives
in coronachrome. This mirrors the coronagraph split, so analytic and yield
tools can read IFS hardware info without importing the render engine.
"""

import abc

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf
from jax import Array

from optixstuff.optical_elements import AbstractOpticalElement, ConstantThroughput


class AbstractDisperser(eqx.Module):
    """Interface for a dispersing IFS element (lenslet array, slicer, MSA).

    Only the scalar/ETC face is defined here. Render geometry lives in
    coronachrome and dispatches on the concrete descriptor type.
    """

    @abc.abstractmethod
    def spectral_breaks_nm(self) -> np.ndarray:
        """Return the host wavelength breaks [nm] for this model.

        Returns:
            Break wavelengths in nm as a 1D array; empty when the model declares none.
        """

    @abc.abstractmethod
    def throughput(self, wavelength_nm):
        """Disperser optical throughput in [0, 1] at the given wavelength.

        Args:
            wavelength_nm: Wavelength in nm.
        """


class LensletDisperser(AbstractDisperser):
    """Lenslet-array IFS disperser (CRISPY heritage).

    Config only. The render geometry (IR build) is performed by coronachrome,
    which reads these fields. Scalar/ETC methods derive from
    ``dispersion_coeffs`` + ``pix_per_reselt`` so the dispersion model is the
    single source of truth.

    ``psflet_params[0]`` is the PSFlet core width in detector pixels (Gaussian
    ``sigma`` or Moffat ``alpha``); any trailing entries are dimensionless shape
    parameters (e.g. Moffat ``beta``). ``psflet_ref_nm`` is the wavelength at
    which that core width is specified: a diffraction-limited spot scales as
    ``lambda f / D``, so at fixed pixel scale coronachrome scales the core width
    by ``lambda / psflet_ref_nm`` per wavelength (the shape parameters do not
    scale).

    ``sky_pitch_arcsec`` is the lenslet pitch projected on sky, a plain angle
    in arcseconds (the focal-plane cube a render layer consumes lives on a
    fixed angular grid, so no reference wavelength is involved). It makes the
    spatial sampling an instrument property: the render layer derives
    focal-plane pixels per lenslet as the ratio of this pitch to the cube's
    angular plate scale instead of taking a free knob. ``None`` means
    unspecified.

    ``psflet_pack_path`` is a reference to a frozen PSFlet template pack file
    (used with ``psflet_kind="template"``), the way ``throughput_element``
    carries the blaze curve: config only, the render layer loads it.

    Attributes:
        pitch_m: Lenslet pitch in meters.
        pixsize_m: Detector pixel size in meters.
        angle_rad: Rotation of the lenslet layout relative to the detector, in
            radians.
        lam_ref_nm: Reference wavelength in nm of the dispersion polynomial.
        pix_per_reselt: Detector pixels per spectral resolution element.
        dispersion_coeffs: Descending polynomial coefficients giving the detector
            offset in pixels as a function of ``ln(lambda / lam_ref_nm)``.
        psflet_params: PSFlet core width in detector pixels, then any dimensionless
            shape parameters.
        psflet_ref_nm: Wavelength in nm at which the core width is specified.
        grid_kind: Lenslet lattice. Only ``"square"`` can be rendered.
        n_lenslets: Number of lenslets along each side of the array.
        psflet_kind: Kind of PSFlet model, for example ``"template"``.
        detector_shape: Detector pixel shape (ny, nx).
        throughput_element: Optical element giving the disperser throughput.
        sky_pitch_arcsec: Lenslet pitch projected on the sky in arcsec, or None.
        psflet_pack_path: Path to a frozen PSFlet template pack, or None.
    """

    pitch_m: Array = eqx.field(converter=as_float_leaf)
    pixsize_m: Array = eqx.field(converter=as_float_leaf)
    angle_rad: Array = eqx.field(converter=as_float_leaf)
    lam_ref_nm: Array = eqx.field(converter=as_float_leaf)
    pix_per_reselt: Array = eqx.field(converter=as_float_leaf)
    dispersion_coeffs: Array = eqx.field(converter=as_float_leaf)
    psflet_params: Array = eqx.field(converter=as_float_leaf)
    psflet_ref_nm: Array = eqx.field(converter=as_float_leaf)
    grid_kind: str = eqx.field(static=True)
    n_lenslets: int = eqx.field(static=True)
    psflet_kind: str = eqx.field(static=True)
    detector_shape: tuple[int, int] = eqx.field(static=True)
    throughput_element: AbstractOpticalElement = ConstantThroughput(1.0)
    sky_pitch_arcsec: float | None = eqx.field(static=True, default=None)
    psflet_pack_path: str | None = eqx.field(static=True, default=None)

    def spectral_breaks_nm(self) -> np.ndarray:
        """The smooth dispersion law adds no breaks to the throughput.

        Returns:
            Break wavelengths in nm of the throughput element.
        """
        return self.throughput_element.spectral_breaks_nm()

    def dispersion_px(self, wavelength_nm):
        """Spectral-axis detector offset [px] for the wavelength(s).

        Args:
            wavelength_nm: Wavelength in nm.

        Returns:
            Spectral-axis detector offset in pixels.
        """
        wavelength_nm = jnp.asarray(wavelength_nm)
        u = jnp.log(wavelength_nm / self.lam_ref_nm)
        return jnp.polyval(self.dispersion_coeffs, u)

    def throughput(self, wavelength_nm):
        """Disperser optical throughput in [0, 1], shaped like wavelength_nm.

        Delegates to the composed throughput element (ConstantThroughput by
        default; TransmissiveElement holding a Transmission for a tabulated
        blaze curve) and broadcasts to the wavelength shape so the output
        shape is canonical regardless of the backing element.

        Args:
            wavelength_nm: Wavelength in nm.

        Returns:
            Throughput in [0, 1], shaped like ``wavelength_nm``.
        """
        w = jnp.asarray(wavelength_nm)
        return self.throughput_element.get_throughput(w) * jnp.ones_like(
            w, dtype=jnp.result_type(w, 1.0)
        )
