"""The optics contract, a toy that keeps it, and wrong optics that must not pass."""

from dataclasses import replace
from types import SimpleNamespace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import rad2arcsec
from hwoutils.conversions import lambda_d_to_arcsec
from jax.test_util import check_grads
from scipy.special import j1

from optixstuff.grids import PixelGrid
from optixstuff.light import (
    PIXEL_UNKNOWN,
    SOURCE_LEFT_OUT,
    SOURCE_UNKNOWN,
    BandRule,
    Image,
    Lattice,
    Pose,
    Wavefront,
)
from optixstuff.optics import AbstractOptics, Support
from optixstuff.spectral import Band
from optixstuff.testing_optics import _check_slope, check_optics
from optixstuff.toy_optics import ToyCoronagraph

BAND = Band(500.0, 560.0)
LOD = float(lambda_d_to_arcsec(1.0, BAND.low_nm, 6.0))
"""Lambda/D in arcsec at the blue edge."""
RULE = BandRule.from_band(BAND, order=2)
GRID = PixelGrid.regular((17, 17), 0.5 * LOD, "arcsec")
OFFSET = np.array([3.32, -1.38]) * LOD
TOY = ToyCoronagraph(BAND, 6.0, 12 * LOD, order=36)
OWN_NM = (3.0, -4.0, 5.0)
"""What an aberrated toy holds by itself: a wavefront has to add to it."""
POSE = Pose(np.array([0.5, -0.3]) * LOD)
WAVEFRONT = Wavefront(TOY.MODES, [8.0, -5.0, 12.0], [[3.0], [1.0], [4.0]])


def closed_form(toy, offset, nm, x, y):
    """The Airy pattern of the stop, times the square of the mask at the source."""
    lod = float(lambda_d_to_arcsec(1.0, nm, toy.diameter_m))
    stop = float(toy.stop)
    r = np.pi * stop * np.hypot(x - offset[0], y - offset[1]) / lod
    ring = np.where(r == 0, 1.0, 2 * j1(r) / np.where(r == 0, 1.0, r))
    peak = np.pi / 4 * stop**4 / lod**2
    return mask(toy, offset[0]) ** 2 * peak * ring**2


def mask(toy, x):
    return (1 - np.cos(2 * np.pi * x / float(toy.period_arcsec))) / 2


def check(optics, **changes):
    """Run the shared test with what the toy accepts, less what ``changes`` say."""
    reach = TOY.reach_arcsec
    arguments = dict(
        offset_arcsec=OFFSET,
        edge_arcsec=[reach * (1e-12 - 1), 0.0],
        beyond_arcsec=[4 * LOD, reach * 1.001],
        refused_nm=561.0,
        throughput=0.8**2 * mask(TOY, OFFSET[0]) ** 2,
        diameter_arcsec=0.2 * LOD,
        wavefront=WAVEFRONT,
        pose=POSE,
        tilt=("tip", [4e-9 / 6.0 * rad2arcsec, 0.0]),
        spilled=0.15,
    )
    check_optics(optics, GRID, RULE, **{**arguments, **changes})


@vv.case("image-registration", "code-verification")
def test_the_toy_has_its_closed_form():
    """Fails if the sum over the stop, the mask, its center or the scale is wrong.

    The grid is off center and wider than the reach, and carries a pose.
    """
    grid = PixelGrid.regular((30, 34), 0.5 * LOD, "arcsec", center=(15.2, 16.4))
    x, y = map(np.asarray, grid.coordinates())
    x, y = x - 0.5 * LOD, y + 0.3 * LOD
    far = np.maximum(abs(x), abs(y)) > TOY.reach_arcsec
    assert 0 < far.sum() < far.size / 2
    for offset in (OFFSET, np.array([-6.8, 6.8]) * LOD):
        image = TOY.columns(offset, None, RULE.nodes_nm, grid, None, POSE)
        marks = np.broadcast_to(np.where(far, PIXEL_UNKNOWN, 0), image.status.shape)
        np.testing.assert_array_equal(image.status, marks)
        for values, nm in zip(image.data, np.asarray(RULE.nodes_nm), strict=True):
            expected = closed_form(TOY, offset, nm, x, y)
            error = np.abs(values - expected)[~far]
            assert error.max() < 1e-12 * expected.max()


def test_a_tip_of_the_toy_is_a_change_of_pointing():
    """Fails if a mode has the wrong sign or unit, or acts behind the mask.

    Or if the phase of the field has the wrong sign, which no image shows.
    """
    nm = 7.0
    moved = OFFSET + np.array([4 * nm * 1e-9 / 6.0 * rad2arcsec, 0.0])
    tip = Wavefront(TOY.MODES, [nm, 0.0, 0.0])
    image = TOY.columns(OFFSET, None, RULE.nodes_nm, GRID, tip)
    expected = TOY.columns(moved, None, RULE.nodes_nm, GRID)
    np.testing.assert_allclose(
        image.data, expected.data, rtol=0, atol=1e-12 * expected.data.max()
    )
    # The mask darkens the stop for a source on the axis. A defocus of d nm adds
    # -8 sqrt(3) pi i c^2 d / nm at every point of it, with the copies c diameters
    # apart, and the field at the center of the image is the integral over the stop.
    focus = Wavefront(("defocus",), [1.0])
    center = TOY.focal_field(np.zeros(2), None, 530.0, GRID, focus).data[0, 8, 8]
    assert center.imag < 0 and abs(center.real) < 0.1 * abs(center.imag)


def test_the_sky_of_the_toy_is_the_integral_of_its_sources():
    """Fails if the closed form of the sky is wrong by 0.5 percent of its mean.

    The sum runs over sources to 60 lambda/D. An Airy pattern of this stop has about
    0.4 percent of its light beyond that.
    """
    nodes = RULE.nodes_nm[:1]
    axis = np.arange(-80, 81) * 0.75 * LOD
    x, y = np.meshgrid(axis, axis)
    grid = PixelGrid.regular((1, 5), 1.5 * LOD, "arcsec")
    sky = TOY.uniform(jnp.ones(1), nodes, grid).data[0]
    mean = 3 / 8 * float(TOY.stop) ** 2 * np.radians(1 / 3600) ** 2
    for value, at in zip(sky, grid.regular_axes().x, strict=True):
        images = closed_form(TOY, (x, y), float(nodes[0]), at, 0.0)
        total = images.sum() * np.radians(0.75 * LOD / 3600) ** 2
        np.testing.assert_allclose(value, total, rtol=0, atol=0.005 * mean)


@vv.case("image-registration", "code-verification")
@pytest.mark.medium(reason="several hundred images, and apply six times")
def test_the_toy_passes_the_shared_test():
    """Fails if the shared test asks for something that the contract does not say."""
    check(replace(TOY, wavefront_nm=OWN_NM))


@pytest.mark.parametrize("offset", [(np.nan, 0.0), (0.0, 1.001 * TOY.reach_arcsec)])
def test_a_field_is_refused_where_an_image_is_marked(offset):
    """Fails if a source that has no place, or lies beyond the reach, gives a field."""
    image = TOY.columns(np.array(offset), None, RULE.nodes_nm, GRID)
    assert np.any(np.asarray(image.status) & SOURCE_UNKNOWN)
    with pytest.raises(RuntimeError, match="lies too far out"):
        TOY.fields(np.array(offset), None, RULE.nodes_nm, GRID)


def test_the_toy_adds_a_wavefront_to_its_own():
    """Fails if the coefficients of the optic are lost, or added in another order."""
    own = replace(TOY, wavefront_nm=OWN_NM)
    more = Wavefront(("astigmatism", "tip"), [2.0, 1.0])
    image = own.columns(OFFSET, None, RULE.nodes_nm, GRID, more)
    whole = Wavefront(TOY.MODES, [4.0, -4.0, 7.0])
    expected = TOY.columns(OFFSET, None, RULE.nodes_nm, GRID, whole)
    np.testing.assert_allclose(image.data, expected.data, rtol=0, atol=1e-9)
    with pytest.raises(ValueError, match="one number for each"):
        replace(TOY, wavefront_nm=[1.0])


def test_light_on_another_lattice_is_summed_at_its_points():
    """Fails if apply changes the lattice or counts the middle chord twice."""
    toy = replace(TOY, order=35, wavefront_nm=OWN_NM)
    points = PixelGrid.regular((1, 2), 0.3 * LOD, "arcsec", center=(-9.0, 4.0))
    other = Lattice(points, 1 / LOD, points=None)
    x, y = (np.asarray(axis)[0] for axis in points.coordinates())
    light = np.array([[[2.0, 0.5]], [[1.0, 3.0]]])
    image = toy.apply(light, RULE.nodes_nm, GRID, None, POSE, other)
    parts = [
        toy.columns([x[i], y[i]], None, RULE.nodes_nm, GRID, None, POSE).data
        for i in (0, 1)
    ]
    expected = np.einsum("qyi,iqab->ab", light, np.stack(parts))
    np.testing.assert_allclose(image.data, expected, rtol=1e-12)
    with pytest.raises(ValueError, match="one value per node and point"):
        toy.apply(light, RULE.nodes_nm, GRID)


def few_points(optic, grid):
    """A lattice of 81 points, so that a sum of columns over it is cheap."""
    points = PixelGrid.regular((9, 9), 0.45 * LOD, "arcsec")
    return Lattice(points, 1 / LOD, points=None)


class Delivered(AbstractOptics):
    """One image for the whole band, known at the nodes of one rule, and no options."""

    source: ToyCoronagraph
    nodes_nm: jax.Array = eqx.field(converter=jnp.asarray)
    support: Support
    diameter_m: None = None

    def columns(self, offset_arcsec, diameter_arcsec, nodes_nm, grid, *options):
        if any(option is not None for option in (diameter_arcsec, *options)):
            raise ValueError("this optic has no response to that")
        stored = jnp.any(jnp.asarray(nodes_nm)[:, None] == self.nodes_nm, axis=1)
        offset = eqx.error_if(offset_arcsec, ~stored, "not a node of the maps")
        image = self.source.columns(offset, None, self.nodes_nm[:1], grid)
        placed = jnp.all(jnp.abs(offset) <= self.source.reach_arcsec)
        lost = self.mark_source(placed, offset, None, grid)
        return Image(image.data[0], lost, grid, (), "density", image.cutoff)

    lattice = few_points

    def coarse(self, rule, n):
        return rule.subset(n)


@pytest.mark.medium(reason="several hundred images, and apply six times")
def test_an_optic_with_fixed_nodes_and_no_options_passes():
    """Fails if the shared test needs a node axis or an option.

    It uses the ``apply`` and ``uniform`` of the base class.
    """
    rule = BandRule.from_band(BAND, order=3)
    optics = Delivered(TOY, rule.nodes_nm, TOY.support)
    check_optics(
        optics,
        GRID,
        rule,
        offset_arcsec=OFFSET,
        edge_arcsec=[TOY.reach_arcsec * (1e-12 - 1), 0.0],
        beyond_arcsec=[4 * LOD, TOY.reach_arcsec * 1.001],
        refused_nm=530.1,
        throughput=0.8**2 * mask(TOY, OFFSET[0]) ** 2,
        spilled=0.15,
    )


def test_the_base_apply_streams_over_the_points():
    """Fails if the memory of the base ``apply``, or of its gradient, grows with them.

    Sixteen times the points may add what the map of light itself takes.
    """
    optics = ToyCoronagraph(BAND, 6.0, 12 * LOD, order=36)
    own = optics.lattice(GRID)

    def temporary(split, function):
        other = replace(own, grid=own.grid.refined(split))
        light = jnp.ones((2, *other.grid.shape))
        compiled = jax.jit(lambda *args: function(other, *args)).lower(light, POSE)
        return compiled.compile().memory_analysis().temp_size_in_bytes, light.nbytes

    def total(other, light, pose):
        args = light, RULE.nodes_nm, GRID, None, pose, other
        return AbstractOptics.apply(optics, *args).data.sum()

    for function in (total, jax.grad(total, argnums=(1, 2))):
        (small, few), (large, many) = (temporary(n, function) for n in (1, 4))
        assert large - small < 4 * (many - few)
        assert many > 10 * few


def test_a_map_over_nodes_gives_the_images_before_their_sum():
    """Fails if the recipe for a detector that depends on wavelength loses a node.

    The nodes are named before they are summed, for ``apply`` and for ``uniform``.
    """
    rng = np.random.default_rng(0)
    share = rng.uniform(size=2)
    rest = GRID, WAVEFRONT, POSE
    for method, light in (
        (TOY.apply, rng.uniform(size=(2, *TOY.lattice(GRID).grid.shape))),
        (TOY.uniform, rng.uniform(size=2)),
    ):

        def one(node):
            return method(node[0][None], node[1][None], *rest)  # noqa: B023

        images = jax.lax.map(one, (jnp.asarray(light), RULE.nodes_nm))
        summed = replace(images, axes=("node",)).weigh("node", share)
        weighted = (light.T * share).T
        whole = method(weighted, RULE.nodes_nm, *rest)
        np.testing.assert_allclose(summed.data, whole.data, rtol=1e-12)


class Single(ToyCoronagraph):
    """A toy whose densities have 32 bits."""

    def _density(self, *args):
        return super()._density(*args).astype(jnp.float32).astype(jnp.float64)


@pytest.mark.medium(reason="several hundred images, and apply several times")
def test_a_calculation_in_32_bits_passes_at_its_tolerance():
    """Fails if one small step of the differences, in the noise, decides."""
    single = Single(BAND, 6.0, 12 * LOD, order=36)
    check(single, rtol=1e-6, slope_rtol=1e-4, band_rtol=1e-5)


def test_mark_source_follows_the_pose_and_the_diameter():
    """Fails if the unknown disk stays behind, forgets the star's radius, or is empty.

    A position that is not finite has to leave the whole image unknown.
    """
    grid = PixelGrid.regular((1, 9), 1.0, "arcsec")
    optics = Delivered(TOY, RULE.nodes_nm, Support(1.0, "none"))

    def unknown(*args, at=(1.0, 0.0), placed=False):
        words = optics.mark_source(placed, jnp.array(at), *args)
        assert words.dtype == jnp.int32
        assert np.all((words & SOURCE_LEFT_OUT != 0) == (not placed))
        return np.flatnonzero(words[0] & SOURCE_UNKNOWN) - 4

    assert unknown(None, grid).tolist() == [0, 1, 2]
    assert unknown(None, grid, Pose([2.0, 0.0])).tolist() == [2, 3, 4]
    assert unknown(2.0, grid).tolist() == [-1, 0, 1, 2, 3]
    for nowhere in (np.nan, np.inf):
        assert unknown(None, grid, at=(nowhere, 0.0)).size == 9
    assert unknown(None, grid, placed=True).size == 0


def test_a_support_that_estimates_nothing_is_refused_or_infinite():
    """Fails if a bad estimate passes as a small one, also when it is traced."""
    for bad in (-1.0, np.inf, np.nan, [1.0, 2.0]):
        with pytest.raises(ValueError, match="must be"):
            Support(bad, "a test")
    with pytest.raises(ValueError, match="basis"):
        Support(1.0, " ")

    @jax.jit
    def traced(radius):
        return Support(radius, "x").radius_arcsec

    assert traced(1.0) == 1.0
    assert traced(-1.0) == traced(np.nan) == np.inf


def test_the_toy_can_be_designed():
    """Fails if the mask or the stop cannot be differentiated through every method.

    The sky has to follow the stop, because nothing is stored.
    """

    def reads(period, stop):
        toy = ToyCoronagraph(BAND, 6.0, period * LOD, stop, order=36)
        light = jnp.ones(2)
        return (
            toy.columns(OFFSET, None, RULE.nodes_nm, GRID).data[:, 8, 12:] * LOD**2,
            toy.uniform(light, RULE.nodes_nm, GRID).data[0] * 1e11,
        )

    check_grads(reads, (12.0, 0.8), order=1, modes=("fwd", "rev"), atol=1e-6, rtol=1e-6)


# Wrong optics. Each breaks one sentence of the contract.


class Bare(ToyCoronagraph):
    """A toy that takes a pose and no other option, so that a check costs less."""

    def _accept(self, nodes_nm, grid, wavefront):
        if wavefront is not None:
            raise ValueError("this optic has no modes")
        return super()._accept(nodes_nm, grid, wavefront)

    def columns(self, offset, diameter, *rest):
        if diameter is not None:
            raise ValueError("this optic has no star")
        return super().columns(offset, diameter, *rest)


class SwappedCells(Bare):
    def apply(self, light, *rest):
        return super().apply(jnp.swapaxes(light, 1, 2), *rest)


class ClipsLight(Bare):
    def apply(self, light, *rest):
        return super().apply(jnp.maximum(light, 0.0), *rest)


class SkyPerSquareArcsec(Bare):
    def uniform(self, light, nodes_nm, grid, *rest):
        ratio = grid.cell_area("grid") / grid.cell_area("sr")
        return super().uniform(jnp.asarray(light) * ratio, nodes_nm, grid, *rest)


class ToyColumns(ToyCoronagraph):
    """A toy whose columns are changed, with the base ``apply`` and ``uniform``."""

    apply = AbstractOptics.apply
    uniform = AbstractOptics.uniform
    lattice = few_points

    def change(self, image):
        return image

    def columns(self, offset, *rest):
        return self.change(super().columns(offset, *rest))


class Flipped(ToyColumns):
    def change(self, image):
        return replace(image, data=image.data[..., ::-1, :])


class PerLod(ToyColumns):
    def change(self, image):
        return replace(image, data=image.data * LOD**2)


class ReversedNodes(ToyColumns):
    def change(self, image):
        return replace(image, data=image.data[::-1])


class MakesLight(ToyColumns):
    """Makes less light than the share of the image that may miss the grid."""

    def change(self, image):
        return replace(image, data=1.15 * image.data)


class LowCutoff(ToyColumns):
    def change(self, image):
        return replace(image, cutoff=0.55 * image.cutoff)


class NoMark(ToyColumns):
    def change(self, image):
        return replace(image, status=image.status * 0)


class PoseMovesSource(ToyColumns):
    def columns(self, offset, diameter, nodes_nm, grid, wavefront=None, pose=None):
        if pose is not None:
            offset, pose = offset + pose.shift_arcsec, None
        return super().columns(offset, diameter, nodes_nm, grid, wavefront, pose)


class PoseBackwards(ToyColumns):
    def columns(self, offset, diameter, nodes_nm, grid, wavefront=None, pose=None):
        pose = pose if pose is None else Pose(-pose.shift_arcsec)
        return super().columns(offset, diameter, nodes_nm, grid, wavefront, pose)


class FromArrayCenter(ToyColumns):
    def columns(self, offset, diameter, nodes_nm, grid, *rest):
        centered = PixelGrid.regular(grid.shape, grid.step, "arcsec")
        image = super().columns(offset, diameter, nodes_nm, centered, *rest)
        return replace(image, grid=grid)


class DiameterAsRadius(ToyColumns):
    def columns(self, offset, diameter, *rest):
        diameter = diameter if diameter is None else 2 * diameter
        return super().columns(offset, diameter, *rest)


class ForgetsItsOwn(ToyColumns):
    def columns(self, offset, diameter, nodes_nm, grid, wavefront=None, pose=None):
        if wavefront is not None:
            wavefront = wavefront + Wavefront(self.MODES, -self.wavefront_nm)
        return super().columns(offset, diameter, nodes_nm, grid, wavefront, pose)


class ZeroIsNoSize(ToyColumns):
    def columns(self, offset, diameter, *rest):
        image = super().columns(offset, diameter, *rest)
        extra = 1.0 if diameter is None else jnp.where(diameter == 0, 2.0, 1.0)
        return replace(image, data=image.data * extra)


class NoSpread(ToyColumns):
    def columns(self, offset, diameter, nodes_nm, grid, wavefront=None, pose=None):
        if wavefront is not None:
            wavefront = Wavefront(wavefront.names, wavefront.mean_nm)
        return super().columns(offset, diameter, nodes_nm, grid, wavefront, pose)


class AnyMode(ToyColumns):
    def columns(self, offset, diameter, nodes_nm, grid, wavefront=None, pose=None):
        if wavefront is not None:
            known = [i for i, n in enumerate(wavefront.names) if n in self.MODES]
            names = tuple(wavefront.names[i] for i in known)
            mean, spread = wavefront.mean_nm, wavefront.spread_nm
            spread = spread if spread is None else spread[np.array(known)]
            wavefront = Wavefront(names, mean[np.array(known)], spread)
        return super().columns(offset, diameter, nodes_nm, grid, wavefront, pose)


class FrozenPosition(ToyColumns):
    def columns(self, offset, *rest):
        return super().columns(jax.lax.stop_gradient(offset), *rest)


class EdgeCopy(ToyColumns):
    """The image at the edge of the data, with the right marks."""

    def columns(self, offset, *rest):
        reach = self.reach_arcsec
        image = super().columns(jnp.clip(offset, -reach, reach), *rest)
        marks = super().columns(offset, *rest).status
        return replace(image, status=marks)


class FixedOperator(Bare):
    def apply(self, light, nodes_nm, grid, wavefront=None, pose=None, lattice=None):
        pose = jax.lax.stop_gradient(pose)
        return super().apply(light, nodes_nm, grid, wavefront, pose, lattice)


class PointsNextToThose(Bare):
    def apply(self, light, nodes_nm, grid, wavefront=None, pose=None, lattice=None):
        if lattice is not None:
            points = replace(lattice.grid, center_x=lattice.grid.center_x + 1)
            lattice = replace(lattice, grid=points)
        return super().apply(light, nodes_nm, grid, wavefront, pose, lattice)


class TakesAnyLattice(Bare):
    def accept_lattice(self, grid, lattice=None):
        return self.lattice(grid) if lattice is None else lattice


class ApplyCutoff(Bare):
    def apply(self, *args):
        image = super().apply(*args)
        return replace(image, cutoff=0.9 * image.cutoff)


class SkyTotals(Bare):
    def uniform(self, *args):
        return replace(super().uniform(*args), measure="total", cutoff=None)


class GuardsMarksOnly(ToyColumns):
    def columns(self, offset, diameter, nodes_nm, *rest):
        nodes = jnp.clip(nodes_nm, self.band.low_nm, self.band.high_nm)
        image = super().columns(offset, diameter, nodes, *rest)
        status = eqx.error_if(image.status, nodes != nodes_nm, "outside the band")
        return replace(image, status=status)


class TooManyMarks(ToyColumns):
    def columns(self, offset, *rest):
        image = super().columns(offset, *rest)
        lost = jnp.any(image.status != 0)
        return replace(image, status=jnp.where(lost, image.status | SOURCE_UNKNOWN, 0))


class WrongSign(ToyColumns):
    def columns(self, offset, diameter, nodes_nm, grid, wavefront=None, pose=None):
        if wavefront is not None:
            wavefront = eqx.tree_at(
                lambda w: w.mean_nm, wavefront, replace_fn=jnp.negative
            )
        return super().columns(offset, diameter, nodes_nm, grid, wavefront, pose)


@vv.case("image-registration", "code-verification")
@pytest.mark.medium(reason="each wrong optic compiles its own images")
@pytest.mark.parametrize(
    ("wrong", "message"),
    [
        (SwappedCells, "apply is not the sum"),
        (ClipsLight, "not linear"),
        (ApplyCutoff, "apply is not the sum of columns: cutoff"),
        (PointsNextToThose, "on the points of the lattice that it is given"),
        (TakesAnyLattice, "refuse a lattice with a lower cutoff"),
        (SkyPerSquareArcsec, "uniform is not apply"),
        (Flipped, "has its peak at"),
        (PerLod, "of the light"),
        (MakesLight, "of the light"),
        (ReversedNodes, "depends on the other nodes"),
        (LowCutoff, "above its cutoff"),
        (NoMark, "marks of mark_source"),
        (PoseMovesSource, "a pose must move the image"),
        (PoseBackwards, "a pose must move the image"),
        (FromArrayCenter, "part of the grid"),
        (DiameterAsRadius, "a star is not the average"),
        (ZeroIsNoSize, "a star of diameter zero"),
        (ForgetsItsOwn, "does not leave the optic's own"),
        (NoSpread, "a spread is not the average"),
        (AnyMode, "must refuse a mode"),
        (FrozenPosition, "slope of columns in .*position"),
        (EdgeCopy, "must give no light"),
        (FixedOperator, "slope of apply in pose"),
        (SkyTotals, "uniform is not apply of ones: measure"),
        (GuardsMarksOnly, "must refuse a node"),
        (TooManyMarks, "marks of mark_source"),
        (WrongSign, "does not act like a source"),
    ],
)
def test_a_wrong_optic_fails(wrong, message):
    """Fails if the shared test passes one of these, or stops for another reason."""
    optics = wrong(BAND, 6.0, 12 * LOD, order=36, wavefront_nm=OWN_NM)
    bare = dict(wavefront=None, diameter_arcsec=None, tilt=None)
    with pytest.raises(AssertionError, match=message):
        check(optics, **(bare if issubclass(wrong, Bare) else {}))


def test_the_open_share_is_that_of_the_entrance_pupil():
    """Fails if a pupil with a hole is taken for a full disk, or a disk for a square."""

    class Pierced(Delivered):
        diameter_m: float = eqx.field(static=True, default=6.0)
        entrance: object = None

    grid = PixelGrid.pupil(400)
    r = jnp.hypot(*grid.coordinates())
    pupil = SimpleNamespace(data=((r < 0.5) & (r > 0.1)).astype(complex), grid=grid)
    optic = Pierced(TOY, jnp.zeros(1), None, entrance=pupil)
    np.testing.assert_allclose(optic.open_share, 1 - 0.2**2, rtol=2e-3)
    np.testing.assert_allclose(optic.open_area_m2(), np.pi * (3**2 - 0.6**2), rtol=2e-3)
    assert Delivered(TOY, jnp.zeros(1), None).open_share is None
    assert TOY.open_share == 1.0

    class Stated(Delivered):
        diameter_m: float = eqx.field(static=True, default=6.0)
        open_share: float = eqx.field(static=True, default=0.8)

    # A table knows its open share without a drawn pupil.
    stated = Stated(TOY, jnp.zeros(1), None).open_area_m2()
    np.testing.assert_allclose(stated, 0.8 * np.pi * 9)


def test_a_reverse_slope_that_is_not_the_transpose_fails():
    """Fails if a slope that a fit follows may be one percent off the true one."""

    def doubled(at):
        return jax.custom_derivatives.linear_call(
            lambda _, x: 2 * x, lambda _, y: 2.02 * y, None, at["x"]
        )

    start = {"x": jnp.ones(3)}
    with pytest.raises(AssertionError, match="not the transpose"):
        _check_slope(doubled, start, start, 1e-6, 1e-10, "apply")


def test_constant_optic_has_zero_slope():
    """An exact zero difference agrees with a zero tangent."""
    _check_slope(
        lambda _: jnp.ones(3),
        {"x": jnp.zeros(1)},
        {"x": jnp.ones(1)},
        1e-3,
        1e-6,
        "apply",
    )
