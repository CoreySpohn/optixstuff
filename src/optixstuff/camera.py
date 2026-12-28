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
from itertools import count
from math import ceil

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float64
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

        Args:
            field: Complex copies on ``cells()``. Each copy illuminates the
                whole entrance. Add the amplitudes from its different paths
                before taking the square. Sum those squares with its weights.
                Carry each status bit to every sample that the marked light
                reaches.
            nm: Wavelength in nm, a possibly traced scalar.
            grid: Detector samples in arcsec.

        Returns:
            A density per square arcsec on ``grid`` with a cutoff. The caller
            sums over sources and wavelengths and the detector gathers pixels.
        """

    def rule(self, band: Band, *models: SpectralBreaks, order: int = 4) -> BandRule:
        """Return a rule for a band with nodes as close as this camera needs them.

        Args:
            band: The band.
            *models: Models whose ``spectral_breaks_nm()`` are breaks of the rule.
            order: Nodes in each of its pieces.

        Returns:
            The rule with the fewest pieces of equal ratio that ``check_rule`` accepts.
        """
        for pieces in count(1):
            edges = np.geomspace(band.low_nm, band.high_nm, pieces + 1)[1:-1]
            rule = BandRule.from_band(band, *models, order=order, breaks_nm=edges)
            if self._excess(rule).max() <= 1:
                return rule

    def check_rule(self, rule: BandRule) -> None:
        """Refuse a rule whose nodes are too far apart for this camera.

        Args:
            rule: Wavelength rule of an instrument.

        Raises:
            ValueError: If a gap is wider than ``largest_gap_nm``. The message says
                where.
        """
        excess = self._excess(rule)
        if excess.max() > 1:
            at, stops = int(np.argmax(excess)), _stops(rule)
            raise ValueError(
                f"the rule has no node between {stops[at]:.6g} and {stops[at + 1]:.6g} "
                f"nm, {excess[at]:.3g} times the gap that this camera allows, and the "
                "spectrum would be a string of beads: take the rule from "
                "camera.rule(band)"
            )

    def _excess(self, rule) -> np.ndarray:
        """Return each gap of a rule, the edges included, over the largest allowed."""
        stops = _stops(rule)
        with jax.ensure_compile_time_eval():
            allowed = np.asarray(self.largest_gap_nm((stops[1:] + stops[:-1]) / 2))
        if not np.all(np.isfinite(allowed) & (allowed > 0)):
            raise ValueError(
                "this camera allows no positive and finite gap between nodes: its "
                "dispersion has to be finite and must not stop within the band"
            )
        return np.diff(stops) / allowed


class IndependentSpots(AbstractCamera):
    """Lenslets with a fixed spot shape, insensitive to phase within each lenslet.

    In this approximation the first operation is a square at every entrance
    sample. A sum over independent sources can therefore share one spread.
    """

    def disperse(self, field: FocalField, nm: ArrayLike, grid: PixelGrid) -> Image:
        """Square independent waves and spread the collected light once."""
        if not isinstance(field, FocalField):
            raise TypeError("disperse needs a FocalField of complex amplitudes")
        return self._spots(field.intensity(), nm, grid)

    def sum_fields(self, draw, nm: ArrayLike, grid: PixelGrid):
        """Spread a sum of independent waves, keeping the caller's bookkeeping.

        ``draw(power)`` applies power to each FocalField and returns their
        weighted sum and any auxiliary result. For diffuse sources it can
        evaluate that same sum directly with the optic's lattice integrals.
        """
        light, extra = draw(FocalField.intensity)
        return self._spots(light, nm, grid), extra

    @abstractmethod
    def _spots(self, light: Image, nm: ArrayLike, grid: PixelGrid) -> Image:
        """Spread a density after the incoherent sum."""

    def _accept(self, light: Image, nm, grid: PixelGrid, band: Band, cycles: float):
        """Return the finite light and the wavelength, or refuse what does not fit.

        Go on with the wavelength that this returns: a check whose result is not used
        is compiled away.
        """
        cells = self.cells()
        if light.measure != "density" or light.cutoff is None:
            raise ValueError("expected a density with a declared cutoff")
        if light.grid != cells:
            raise ValueError("light must be sampled on camera.cells()")
        if grid.unit != "arcsec":
            raise ValueError("the samples on the detector need a grid in arcsec")
        found = light.cutoff * cells.step
        if found > cycles and not same(found, cycles):
            raise ValueError(
                f"the light has {found:.3g} cycles per sample and this camera reads up "
                f"to {cycles:.3g}: it needs finer samples"
            )
        nm = as_float64(nm)
        inside = (nm >= band.low_nm) & (nm <= band.high_nm)
        nm = eqx.error_if(nm, ~inside, "a wavelength lies outside the camera's band")
        return jnp.where(jnp.isfinite(light.data), light.data, 0.0), nm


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
