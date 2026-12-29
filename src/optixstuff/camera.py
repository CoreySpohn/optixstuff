"""A spectrograph carries the focal field to a density on the detector.

``AbstractCamera`` is what stands between an optic and a detector when a spectrograph
is in the way: lenslets, slicers or a prism without a slit. An imaging camera needs
none, because there the optics put their light on the detector themselves.

Every camera keeps to these conventions:

- Each source supplies its complex field at one wavelength. The detector integrates
  the outgoing density over pixels.
- **An arcsec on the detector is a unit of length and no place on the sky.** The camera
  says how long it is there, and the pixel scale of the detector follows from that.
- The transmission of mirrors, prisms and lenses belongs to the gain of the instrument.
  A camera loses light that misses its entrance or its detector, and what one entrance
  passes less than another, such as a lenslet of an uneven array.
- Paths from the same point can interfere. Add them before squaring. Different
  points, wavelengths and independent polarizations add in power.
"""

from abc import abstractmethod
from math import ceil

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float64, is_concrete, refuse_if
from hwoutils.numerics import same
from jaxtyping import Array, ArrayLike

from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule, FocalField, Image
from optixstuff.spectral import Band, SpectralBreaks

__all__ = ["AbstractCamera", "IndependentSpots", "mark_spots", "require_on_detector"]


class AbstractCamera(eqx.Module):
    """One optical train from the focal plane to the detector.

    An implementation writes ``cells``, ``largest_gap_nm``, ``check_detector`` and
    ``disperse``. ``optixstuff.testing_camera.check_camera`` compares them with this
    contract.
    """

    @abstractmethod
    def cells(self) -> PixelGrid:
        """Return the samples at which this camera wants light.

        They cover all light that it can take in, on an upright grid in arcsec whose
        origin is the optical axis, and a margin for what reads between the samples.
        """

    @abstractmethod
    def largest_gap_nm(self, nm: ArrayLike) -> Array:
        """Return the largest gap between two nodes that still gives a smooth spectrum.

        A frame is a sum of images, one per node. With wider gaps a flat spectrum
        becomes a string of beads, whose total is right, so nothing else shows it.

        Args:
            nm: Wavelengths in nm, of any shape.

        Returns:
            The gap in nm at each of them.
        """

    @abstractmethod
    def check_detector(self, grid: PixelGrid) -> None:
        """Refuse a detector that does not fit, because a frame would not show it.

        Pixels of another size than the camera was designed for stretch every spectrum,
        and light beside the detector is lost without a mark. An observatory calls this
        for each of its cameras.

        Args:
            grid: All pixels of the detector in arcsec, and not the part that is read.

        Raises:
            ValueError: If the pixels have another size, or if a spectrum of the band
                ends beyond them. The message says by how much.
        """

    @abstractmethod
    def disperse(self, field: FocalField, nm: ArrayLike, grid: PixelGrid) -> Image:
        """Return the detector density due to one source at one wavelength.

        This defines a frame node by node. A camera may later offer the sum over a
        band from fields at fewer wavelengths, tested against this.

        Args:
            field: Complex copies on ``cells()``. Each copy illuminates the
                whole entrance. Add the amplitudes from its different paths
                before taking the square. Sum those squares with its weights.
                Carry each status bit to every sample that the marked light
                reaches.
            nm: Wavelength in nm, a possibly traced scalar.
            grid: Detector samples in arcsec.

        Returns:
            A density per square arcsec on ``grid`` with a cutoff. A sample where
            the weighted sum of squares is negative carries ``PIXEL_UNKNOWN``. The
            caller sums over sources and wavelengths and the detector gathers
            pixels.
        """

    def rule(self, band: Band, *models: SpectralBreaks, order: int = 4) -> BandRule:
        """Return a rule for a band with nodes as close as this camera needs them.

        Args:
            band: The band.
            *models: Models whose ``spectral_breaks_nm()`` are breaks of the rule.
            order: Nodes in each of its pieces.

        Returns:
            A checked rule of equal-ratio pieces plus the models' breaks.
            Breaks can change which gaps are widest, so the resulting
            number of pieces need not be minimal.
        """
        low, pieces, best = 0, 1, None
        while True:
            edges = np.geomspace(band.low_nm, band.high_nm, pieces + 1)[1:-1]
            rule = BandRule.from_band(band, *models, order=order, breaks_nm=edges)
            excess = self._excess(rule).max()
            if excess <= 1:
                high, best = pieces, rule
            else:
                low = pieces
            if best is None:
                pieces = max(low + 1, ceil(low * excess))
            elif high == low + 1:
                return best
            else:
                pieces = (low + high) // 2

    def check_rule(
        self, rule: BandRule, *, values: Array | None = None
    ) -> Array | None:
        """Refuse a rule whose nodes are too far apart for this camera.

        Args:
            rule: Wavelength rule of an instrument.
            values: Optional array to carry the check when the camera is traced.
                Use the returned array in the calculation.

        Returns:
            The checked values or None for a host check.

        Raises:
            ValueError: If a gap is wider than ``largest_gap_nm``. The message says
                where.
        """
        excess = self._excess(rule)
        if not is_concrete(excess):
            if values is None:
                raise ValueError("pass values to check_rule when fitting a camera")
            return refuse_if(
                ~((excess >= 0) & (excess <= 1)),
                values,
                "spectral gaps would produce beads. Use camera.rule(band)",
            )
        if excess.max() > 1:
            at, stops = int(np.argmax(excess)), _stops(rule)
            raise ValueError(
                f"the rule has no node between {stops[at]:.6g} and {stops[at + 1]:.6g} "
                f"nm, {excess[at]:.3g} times the gap that this camera allows, and the "
                "spectrum would be a string of beads: take the rule from "
                "camera.rule(band)"
            )

        return values

    def _excess(self, rule) -> np.ndarray | Array:
        """Return each gap of a rule, the edges included, over the largest allowed."""
        stops = _stops(rule)
        with jax.ensure_compile_time_eval():
            allowed = self.largest_gap_nm((stops[1:] + stops[:-1]) / 2)
        if not is_concrete(allowed):
            allowed = refuse_if(
                ~jnp.isfinite(allowed) | (allowed <= 0), allowed, "invalid spectral gap"
            )
            return np.diff(stops) / allowed
        allowed = np.asarray(allowed)
        if not np.all(np.isfinite(allowed) & (allowed > 0)):
            raise ValueError(
                "this camera allows no positive and finite gap between nodes: its "
                "dispersion has to be finite and must not stop within the band"
            )
        return np.diff(stops) / allowed

    def accept(self, light, nm, grid: PixelGrid, band: Band, cycles: float):
        """Return the finite light and the wavelength, or refuse what does not fit.

        ``light`` is a ``FocalField`` or a density on ``cells()``. ``cycles`` is the
        highest frequency, in cycles per sample, that this camera reads in it. The
        cutoff of a field is that of its intensity, and its amplitudes reach half of
        it. Go on with the wavelength that this returns: a check whose result is not
        used is compiled away.
        """
        cells = self.cells()
        field = isinstance(light, FocalField)
        if not field and (light.measure != "density" or light.cutoff is None):
            raise ValueError("expected a field, or a density with a declared cutoff")
        if light.grid != cells:
            raise ValueError("light must be sampled on camera.cells()")
        if grid.unit != "arcsec":
            raise ValueError("the samples on the detector need a grid in arcsec")
        found = light.cutoff * cells.step / (2 if field else 1)
        if found > cycles and not same(found, cycles):
            raise ValueError(
                f"the light has {found:.3g} cycles per sample and this camera reads up "
                f"to {cycles:.3g}: it needs finer samples"
            )
        nm = as_float64(nm)
        inside = (nm >= band.low_nm) & (nm <= band.high_nm)
        nm = eqx.error_if(nm, ~inside, "a wavelength lies outside the camera's band")
        return jnp.where(jnp.isfinite(light.data), light.data, 0.0), nm

    _accept = accept


class IndependentSpots(AbstractCamera):
    """A camera that reads the brightness on its entrance and not the phase.

    Each entrance, such as a lenslet, sends a spot of one shape whatever the wave in it
    looks like. The first step is then the square at every entrance sample, and the sum
    over sources may be taken before the camera. An implementation writes
    ``disperse_density``. ``disperse`` follows from it and cannot be overridden, so
    that the two agree. A camera in which the phase matters derives from
    ``AbstractCamera``.
    """

    def __init_subclass__(cls, **kwargs):
        """Refuse a second ``disperse``: a sum over sources would not see it."""
        super().__init_subclass__(**kwargs)
        if "disperse" in vars(cls):
            raise TypeError(
                f"{cls.__name__} overrides disperse: write disperse_density, or derive "
                "from AbstractCamera if the phase matters"
            )

    def disperse(self, field: FocalField, nm: ArrayLike, grid: PixelGrid) -> Image:
        """Return the spots of the brightness of a field."""
        if not isinstance(field, FocalField):
            raise TypeError("disperse needs a FocalField of complex amplitudes")
        return self.disperse_density(field.intensity(), nm, grid)

    @abstractmethod
    def disperse_density(self, light: Image, nm: ArrayLike, grid: PixelGrid) -> Image:
        """Return the detector density due to a density on the entrance.

        Args:
            light: Light per square arcsec on ``cells()`` at one wavelength, with a
                cutoff, summed over any number of sources. The axes left of (y, x)
                are kept.
            nm: Wavelength in nm, a possibly traced scalar.
            grid: Detector samples in arcsec.

        Returns:
            A density per square arcsec on ``grid`` with a cutoff. Each status bit
            reaches every sample that the marked light reaches.
        """


def _stops(rule) -> np.ndarray:
    """Return the nodes of a rule with the edges of its band."""
    return np.array([rule.band.low_nm, *rule.nodes_nm, rule.band.high_nm])


def require_on_detector(
    x_arcsec: ArrayLike, y_arcsec: ArrayLike, reach_arcsec: float, grid: PixelGrid
) -> None:
    """Refuse a detector that does not hold every spot in full.

    Args:
        x_arcsec: Places of the spots of each entrance along x, shape (..., S).
        y_arcsec: Places along y, same shape.
        reach_arcsec: Half the width of a spot.
        grid: All pixels of the detector.
    """
    (ny, nx), reach = grid.shape, reach_arcsec / grid.step
    x, y = map(np.asarray, grid.unit_to_pixel(x_arcsec, y_arcsec))
    beyond = [
        reach - 0.5 - x,
        x + reach + 0.5 - nx,
        reach - 0.5 - y,
        y + reach + 0.5 - ny,
    ]
    beyond = np.max(beyond, axis=0).reshape(-1, x.shape[-1]).max(axis=0)
    if np.any(beyond > 0):
        raise ValueError(
            f"the spectra of {np.sum(beyond > 0)} of {beyond.size} entrances end "
            f"beyond the detector, by up to {beyond.max():.3g} pixels, and that light "
            "would be lost without a mark: take a larger detector or fewer entrances, "
            "or move the spectra"
        )


def mark_spots(
    words: ArrayLike,
    x_arcsec: ArrayLike,
    y_arcsec: ArrayLike,
    reach_arcsec: float,
    grid: PixelGrid,
) -> Array:
    """Return the marks of a detector on which marked spots fall.

    Every sample within ``reach_arcsec`` of a spot along both axes gets its word, and so
    do some that are up to four thirds of that and four samples away. A sample gets the
    bits of all spots that reach it.

    Args:
        words: Status words of the spots, shape (..., S).
        x_arcsec: Places of the spots on the detector along x, shape (S,).
        y_arcsec: Places along y, shape (S,).
        reach_arcsec: Half the width of a spot. Not traced.
        grid: Upright samples of the detector.

    Returns:
        Words of shape ``(..., *grid.shape)``.
    """
    words = jnp.asarray(words)
    lead, (ny, nx) = words.shape[:-1], grid.shape
    x, y = grid.unit_to_pixel(jnp.asarray(x_arcsec), jnp.asarray(y_arcsec))
    # The marks spread on blocks of samples, which is a tenth of the work.
    reach = ceil(reach_arcsec / grid.step)
    block = ceil(reach / 3)
    half = ceil(reach / block)
    wide = tuple(ceil(size / block) + 2 * half for size in (ny, nx))
    row, column = (
        jnp.round(at).astype(jnp.int32) // block + half
        for at in jnp.broadcast_arrays(y, x)
    )
    inside = (row >= 0) & (row < wide[0]) & (column >= 0) & (column < wide[1])

    def add(state):
        # The largest word of each block, and then the bits that it lacks.
        marks, left = state
        largest = jnp.zeros_like(marks).at[..., row, column].max(left)
        marks = marks | largest
        return marks, left & ~marks[..., row, column]

    # Unsigned, or the highest bit would lose against no mark at all.
    left = jnp.where(inside, words, 0).astype(jnp.uint32)
    marks = jnp.zeros((*lead, *wide), jnp.uint32)
    marks, _ = jax.lax.while_loop(lambda s: jnp.any(s[1] != 0), add, (marks, left))
    marks, ones = marks.astype(jnp.int32), (1,) * len(lead)
    for window in ((2 * half + 1, 1), (1, 2 * half + 1)):
        marks = jax.lax.reduce_window(
            marks,
            jnp.int32(0),
            jax.lax.bitwise_or,
            (*ones, *window),
            (*ones, 1, 1),
            "VALID",
        )
    marks = jnp.repeat(jnp.repeat(marks, block, axis=-2), block, axis=-1)
    return marks[..., :ny, :nx]
