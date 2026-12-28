"""A test that every camera passes.

``check_camera`` compares an implementation of ``AbstractCamera`` with its contract.
"""

from collections.abc import Callable
from dataclasses import replace
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import two_pi
from hwoutils.status import PIXEL_UNKNOWN, SOURCE_LEFT_OUT, is_unknown
from jaxtyping import ArrayLike

from optixstuff.camera import AbstractCamera
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule, FocalField, Image
from optixstuff.spectral import Band
from optixstuff.testing_optics import (
    _check_slope,
    _require,
    _require_close,
    _require_refusal,
    _require_same,
)

__all__ = ["check_camera"]

# Identities relative to the largest value, the largest ripple of a flat spectrum on
# the rule of the camera, and the tolerance of a derivative.
_RTOL = 1e-9  # tol: algorithm, rounding of a few sums in 64 bits
_BEADS = 5e-3  # tol: algorithm, ripple over the largest value
_SLOPE_RTOL = 1e-6  # tol: algorithm, central difference in 64 bits


@eqx.filter_jit
def _disperse(camera, light, nm, grid) -> Image:
    return camera.disperse(light, nm, grid)


def _values(camera, light, nm, grid):
    return _disperse(camera, light, nm, grid).data


def _blob(cells, at, width) -> FocalField:
    """Return a round Gaussian that holds one photon, as an optic would sample it."""
    x, y = cells.coordinates()
    away = ((x - at[0]) ** 2 + (y - at[1]) ** 2) / width**2
    amplitude = jnp.exp(-away / 4 + 0j) / (jnp.sqrt(two_pi) * width)
    return FocalField(amplitude[None], [1.0], 0, cells, 0.683 / width)


def check_camera(
    camera: AbstractCamera,
    grid: PixelGrid,
    band: Band,
    *,
    detector: PixelGrid,
    source_arcsec: ArrayLike,
    width_arcsec: float,
    trace: Callable[[float], ArrayLike],
    step_arcsec: ArrayLike,
    moved_arcsec: ArrayLike,
    refused_nm: float,
    reading_rtol: float = 1e-3,
) -> None:
    """Check a camera against the contract of ``AbstractCamera``.

    The source is a round Gaussian in the focal plane. Choose it wide enough for the
    samples of the camera, several entrances across, and far from their edge. ``grid``
    has to hold all of its light at every wavelength of the band.

    It does not see whether the spots have the right width or wings, nor light that
    comes from beyond the entrances. Test those with the camera.

    Args:
        camera: The camera.
        grid: Samples on the detector in arcsec, fine enough for the spots.
        band: Wavelengths to try.
        detector: Pixels of a detector that fits the camera.
        source_arcsec: Position (x, y) of the source on the focal plane.
        width_arcsec: Its standard deviation.
        trace: Where a wavelength in nm of this source falls on the detector, (x, y) in
            arcsec, from the wavelength solution and not from an image.
        step_arcsec: The way (x, y) from one entrance to another.
        moved_arcsec: The way (x, y) of the light on the detector that follows.
        refused_nm: A wavelength that the camera cannot disperse.
        reading_rtol: Tolerance of what depends on reading between the samples: the
            light in the frame, its place in units of the width, and a step.

    Raises:
        AssertionError: If the camera breaks the contract. The message says how.
    """
    cells = camera.cells()
    source, step, moved = (
        np.asarray(at, float) for at in (source_arcsec, step_arcsec, moved_arcsec)
    )
    light = _blob(cells, source, width_arcsec)
    tries = jnp.linspace(band.low_nm, band.high_nm, 3)
    x, y = grid.regular_axes()
    aside = replace(
        grid,
        center_x=grid.center_x - moved[0] / grid.step,
        center_y=grid.center_y - moved[1] / grid.step,
    )
    for nm in tries:
        image = _disperse(camera, light, nm, grid)
        _require(image.measure == "density", "disperse must return a density")
        _require(image.cutoff is not None, "the image must state its cutoff")
        _require(image.axes == () and image.grid == grid, "disperse changed the axes")
        _require(not np.any(image.status), "light without marks came out with marks")
        values = np.asarray(image.data) * grid.pixel_area
        total = values.sum()
        message = f"{total} of the light at {nm} nm arrives, and all of it should"
        _require(abs(total - 1) <= reading_rtol, message)
        found = np.array([values.sum(0) @ x, values.sum(1) @ y]) / total
        due = np.asarray(trace(float(nm)), float)
        message = f"light of {nm} nm falls at {found} arcsec, and its trace is at {due}"
        off = np.max(np.abs(found - due)) / width_arcsec
        _require(off <= reading_rtol, message)
        _require_same(
            replace(
                _disperse(camera, _blob(cells, source + step, width_arcsec), nm, aside),
                grid=grid,
            ),
            image,
            reading_rtol,
            "a step from one entrance to another does not move the light as it should",
        )
    _check_sums(camera, light, grid, tries)
    _check_rule(camera, light, grid, band)
    _check_marks(camera, light, grid, source, tries[1])
    _check_slopes(camera, light, grid, tries[1])
    _check_refusals(camera, light, grid, tries[1], refused_nm)
    camera.check_detector(detector)
    try:
        camera.check_detector(
            replace(detector, center_x=detector.center_x - max(detector.shape))
        )
    except ValueError:
        return
    raise AssertionError("check_detector must refuse a detector beside the light")


def _check_sums(camera, light, grid, tries) -> None:
    """Independent intensities add with signed weights, also in a wavelength map.

    Where the sum is negative by more than the light beyond the reach of a mark, the
    sample carries ``PIXEL_UNKNOWN``.
    """
    nm = tries[1]
    one = _disperse(camera, light, nm, grid)
    flipped = replace(light, data=1j * light.data[:, ::-1])
    other = _disperse(camera, flipped, nm, grid)
    pair = replace(
        light,
        data=jnp.concatenate([light.data, flipped.data]),
        weights=jnp.array([1.0, -2.0]),
    )
    both = _disperse(camera, pair, nm, grid)
    expected = np.asarray(one.data - 2 * other.data)
    peak = np.max(np.abs(expected))
    message = "disperse is not linear in the weights"
    _require_close(both.data, expected, _RTOL * peak, message)
    negative = expected < -1e-4 * peak
    marked = np.asarray(both.status)[negative] & PIXEL_UNKNOWN
    message = "a negative sum of squares has no mark PIXEL_UNKNOWN"
    _require(np.any(negative) and np.all(marked != 0), message)
    _require_same(
        camera.disperse(light, nm, grid), one, _RTOL, "disperse changes when compiled"
    )
    weights = jnp.linspace(1.0, 2.0, len(tries))
    images = jax.vmap(lambda nm: _disperse(camera, light, nm, grid))(tries)
    images = replace(images, axes=("node",))
    loop = sum(
        weight * _disperse(camera, light, nm, grid).data
        for nm, weight in zip(tries, weights, strict=True)
    )
    _require_same(
        images.weigh("node", weights),
        replace(one, data=loop),
        _RTOL,
        "a map over wavelengths is not the loop",
    )


def _flat(camera, light, grid, rule) -> np.ndarray:
    """Return the frame of a source with a flat spectrum."""

    @eqx.filter_jit
    def total(camera, nodes, weights):
        def add(total, node):
            image = camera.disperse(light, node[0], grid)
            return total + node[1] * image.data, None

        return jax.lax.scan(add, jnp.zeros(grid.shape), (nodes, weights))[0]

    return np.asarray(total(camera, jnp.array(rule.nodes_nm), rule.weights_nm))


def _check_rule(camera, light, grid, band) -> None:
    """The rule of the camera gives a smooth spectrum, and a wide one is refused."""
    rule = camera.rule(band)
    camera.check_rule(rule)
    edges = np.geomspace(band.low_nm, band.high_nm, rule.nodes_nm.size + 1)[1:-1]
    fine = BandRule.from_band(band, order=4, breaks_nm=edges)
    frames = [_flat(camera, light, grid, each) for each in (rule, fine)]
    message = "a flat spectrum has beads on the rule that the camera asks for"
    _require_close(*frames, _BEADS * np.max(frames[1]), message)
    try:
        camera.check_rule(BandRule.from_band(band, order=1))
    except ValueError:
        return
    raise AssertionError("check_rule must refuse one node for the whole band")


def _check_marks(camera, light, grid, source, nm) -> None:
    """The mark of a sample covers its light, and a value that is not finite is none."""
    cells = light.grid
    x, y = cells.coordinates()
    apart = jnp.hypot(x - source[0], y - source[1])
    at = np.unravel_index(int(jnp.argmin(apart)), cells.shape)
    sample = (0, *at)
    lone = replace(light, data=jnp.zeros_like(light.data).at[sample].set(1.0))
    reached = np.abs(np.asarray(_disperse(camera, lone, nm, grid).data))
    for word in (PIXEL_UNKNOWN, SOURCE_LEFT_OUT):
        marked = replace(light, status=light.status.at[at].set(word))
        image = _disperse(camera, marked, nm, grid)
        _require(
            np.all((np.asarray(image.status) & ~word) == 0),
            "a mark changes its meaning on the way",
        )
        clear = np.asarray(image.status) == 0
        _require(np.any(clear), "one marked sample marks the whole detector")
        message = "light of a marked sample falls where there is no mark"
        _require(np.max(reached[clear]) <= 1e-4 * np.max(reached), message)
    bad = replace(light, data=light.data.at[sample].set(jnp.nan))
    image = _disperse(camera, bad, nm, grid)
    dark = replace(light, data=light.data.at[sample].set(0.0))
    _require_close(
        image.data,
        _disperse(camera, dark, nm, grid).data,
        1e-12 * float(jnp.max(jnp.abs(image.data))),
        "a value that is not finite must count as no light",
    )
    _require(np.any(is_unknown(image.status)), "a value that is not finite has no mark")


def _check_slopes(camera, light, grid, nm) -> None:
    """The slopes in the light and the wavelength, forward and reverse."""

    def disperse(at):
        lit = replace(light, data=at["light"] + 0j)
        return _disperse(camera, lit, at["wavelength"], grid).data

    start = {"light": light.data.real, "wavelength": jnp.asarray(nm)}
    along = {"light": light.data.real, "wavelength": start["wavelength"] / 100}
    _check_slope(disperse, start, along, _SLOPE_RTOL, _RTOL, "disperse")


def _check_refusals(camera, light, grid, nm, refused_nm) -> None:
    """Light of another kind, on another grid or of another band raises an error."""
    other = replace(light.grid, center_x=light.grid.center_x + 1)
    wrong = {
        "light on another grid": (replace(light, grid=other), nm),
        "light finer than its samples": (
            replace(light, cutoff=1.01 / light.grid.step),
            nm,
        ),
        "a wavelength outside its band": (light, refused_nm),
    }
    for name, (light, nm) in wrong.items():
        call = partial(_values, camera, light, jnp.asarray(nm), grid)
        _require_refusal(name, "disperse", call)
