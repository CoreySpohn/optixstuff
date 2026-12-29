"""The camera contract, a toy that keeps it, and wrong cameras that must not pass."""

from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.status import BLUR_LEFT_OUT, PIXEL_UNKNOWN, SOURCE_LEFT_OUT

from optixstuff.camera import mark_spots
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule, FocalField, Image
from optixstuff.spectral import Band
from optixstuff.testing_camera import check_camera
from optixstuff.toy_optics import ToySpectrograph

pytestmark = pytest.mark.float64_only(reason="sampled light is stored in 64 bits")
BAND = Band(600.0, 700.0)
TOY = ToySpectrograph(BAND, 24, 0.01, 1.7, 0.5, 0.004)
GRID = PixelGrid.regular((190, 230), 0.0022, "arcsec")
SOURCE = np.array([0.012, -0.007])


def check(camera, **changes):
    """Run the shared test with the numbers of the toy, less what ``changes`` say."""
    given = dict(
        detector=PixelGrid.regular((200, 240), 0.0022, "arcsec"),
        source_arcsec=SOURCE,
        width_arcsec=0.018,
        trace=lambda nm: 1.7 * SOURCE + [0.5 * np.log(nm / BAND.center_nm), 0],
        step_arcsec=(0.02, -0.01),
        moved_arcsec=(0.034, -0.017),
        refused_nm=701.0,
        reading_rtol=1e-5,
    )
    check_camera(camera, GRID, BAND, **given | changes)


@vv.case("camera-contract", "code-verification")
def test_the_toy_keeps_the_contract():
    """Fails if the toy or the shared test disagree on any point of the contract."""
    check(TOY)


class Halved(ToySpectrograph):
    """Loses half of the light and does not say so."""

    def disperse_density(self, light, nm, grid):
        image = super().disperse_density(light, nm, grid)
        return replace(image, data=image.data / 2)


class Backwards(ToySpectrograph):
    """Disperses the wrong way, which no sum of the light shows."""

    def disperse_density(self, light, nm, grid):
        turned = eqx.tree_at(lambda c: c.dispersion_arcsec, self, -0.5)
        return ToySpectrograph.disperse_density(turned, light, nm, grid)


class Enlarged(ToySpectrograph):
    """Spreads the lenslets by another factor about the place of the source."""

    def disperse_density(self, light, nm, grid):
        wide = replace(self, magnification=1.8)
        moved = replace(
            grid,
            center_x=grid.center_x - 0.1 * SOURCE[0] / grid.step,
            center_y=grid.center_y - 0.1 * SOURCE[1] / grid.step,
        )
        image = ToySpectrograph.disperse_density(wide, light, nm, moved)
        return replace(image, grid=grid)


class Unmarked(ToySpectrograph):
    """Forgets the marks of the light."""

    def disperse_density(self, light, nm, grid):
        light = replace(light, status=jnp.zeros_like(light.status))
        return super().disperse_density(light, nm, grid)


class Careless(ToySpectrograph):
    """Lets a spectrum be a string of beads, of 2 percent of its height."""

    def largest_gap_nm(self, nm):
        return 2.5 * super().largest_gap_nm(nm)


class Stuck(ToySpectrograph):
    """Has no derivative in the wavelength."""

    def disperse_density(self, light, nm, grid):
        return super().disperse_density(light, jax.lax.stop_gradient(nm), grid)


class Blind(ToySpectrograph):
    """Takes any detector."""

    def check_detector(self, grid):
        """Look at nothing."""


@vv.case("camera-contract", "code-verification")
@pytest.mark.parametrize(
    ("kind", "words"),
    [
        (Halved, "of the light"),
        (Backwards, "its trace"),
        (Enlarged, "step from one entrance"),
        (Unmarked, "no mark|has no mark"),
        (Careless, "beads"),
        (Stuck, "slope of disperse"),
        (Blind, "beside the light"),
    ],
)
def test_a_wrong_camera_does_not_pass(kind, words):
    """Fails if the shared test accepts one of seven wrong cameras."""
    wrong = kind(*(getattr(TOY, name) for name in TOY.__dataclass_fields__))
    with pytest.raises(AssertionError, match=words):
        check(wrong)


def test_brightness_cannot_stand_in_for_a_wave():
    """A measured density leaves the phase undetermined even for one source.

    A camera of independent spots has one entrance for brightness, and a second
    ``disperse`` that the sum over sources would not see is refused.
    """
    cells = TOY.cells()
    density = jnp.ones(cells.shape)
    image = Image(density, 0, cells, (), "density", 1.0)
    with pytest.raises(TypeError, match="complex"):
        TOY.disperse(image, BAND.center_nm, GRID)
    with pytest.raises(TypeError, match="write disperse_density"):

        class Twice(ToySpectrograph):
            """Writes disperse a second time."""

            def disperse(self, field, nm, grid):
                return super().disperse(field, nm, grid)

    with pytest.raises(TypeError, match="complex"):
        FocalField(density[None], [1.0], 0, cells, 1.0)
    with pytest.raises(ValueError, match="one weight"):
        FocalField(density[None] + 0j, [1.0, 2.0], 0, cells, 1.0)


def test_a_rule_with_gaps_is_refused_with_its_place():
    """Fails if a gap in the middle of a rule passes, or if an edge is not looked at."""
    good = TOY.rule(BAND)

    @eqx.filter_jit
    def checked(camera):
        return camera.check_rule(good, values=jnp.ones(1))

    np.testing.assert_array_equal(checked(TOY), [1.0])
    faster = eqx.tree_at(lambda c: c.dispersion_arcsec, TOY, jnp.asarray(2.0))
    with pytest.raises(eqx.EquinoxRuntimeError, match="beads"):
        checked(faster).block_until_ready()

    nodes, weights = good.nodes_nm, good.weights_nm.copy()
    wide = int(np.argmax(np.diff(nodes)))
    keep = np.delete(np.arange(nodes.size), wide + 1)
    weights[wide] += weights[wide + 1]
    with pytest.raises(ValueError, match=f"between {nodes[wide]:.6g} "):
        TOY.check_rule(BandRule(nodes[keep], weights[keep], BAND))
    edge = BandRule(
        nodes[4:], good.weights_nm[4:] * 100 / good.weights_nm[4:].sum(), BAND
    )
    with pytest.raises(ValueError, match="between 600 "):
        TOY.check_rule(edge)


def test_a_dispersion_that_stops_or_is_not_a_number_is_refused():
    """Fails if one node passes for a camera without a gap, or if a rule never ends."""
    for wrong in (0.0, np.nan):
        still = eqx.tree_at(lambda c: c.dispersion_arcsec, TOY, jnp.array(wrong))
        with pytest.raises(ValueError, match="must not stop"):
            still.check_rule(BandRule.from_band(BAND, order=1))
        with pytest.raises(ValueError, match="must not stop"):
            still.rule(BAND)


def test_a_detector_that_cuts_spectra_is_refused():
    """Fails if a spot that is cut by an edge passes, or if the count is wrong.

    The spots of the outer lenslets reach to -0.257 arcsec in the blue and to 0.254 in
    the red. A detector with 50 columns of 0.01 arcsec ends at 0.25 on both sides.
    """
    TOY.check_detector(PixelGrid.regular((44, 52), 0.01, "arcsec"))
    with pytest.raises(ValueError, match=r"of 48 of 576 entrances .* 0\.706 pixels"):
        TOY.check_detector(PixelGrid.regular((44, 50), 0.01, "arcsec"))


def test_marks_reach_the_samples_of_a_spot():
    """Fails if a spot off the edge wraps around, or if one reason hides another.

    Three spots with three reasons fall within one sample of each other.
    """
    grid = PixelGrid.regular((40, 50), 0.1, "arcsec")
    x, y = grid.coordinates()
    at = np.array([[-2.7, 0.3], [1.0, 1.0], [1.05, 1.0], [1.05, 1.05], [9.0, 0.0]])
    three = SOURCE_LEFT_OUT, BLUR_LEFT_OUT, -(2**31)
    words = jnp.array([[PIXEL_UNKNOWN] * 5, [0, *three, 0]])
    for reach in (0.1, 0.4, 0.65, 1.0):
        marks = np.asarray(mark_spots(words, *at.T, reach, grid))
        for spots, mark in zip(words, marks, strict=True):
            due = np.zeros(grid.shape, dtype=np.int32)
            near = np.zeros(grid.shape, dtype=bool)
            for (cx, cy), word in zip(at, np.asarray(spots), strict=True):
                away = np.maximum(abs(x - cx), abs(y - cy))
                due[away <= reach + 1e-9] |= word
                near |= (away <= reach * 4 / 3 + 0.4) & (word != 0)
            assert np.all((mark & due) == due)
            assert not np.any(mark[~near])
