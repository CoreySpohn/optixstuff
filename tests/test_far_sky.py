"""The sky beyond the points of an optic: its mean, its doubt, and its image."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import arcsec2rad
from hwoutils.conversions import lambda_d_to_arcsec
from scipy.integrate import dblquad

from optixstuff.far_sky import FarSky
from optixstuff.grids import PixelGrid
from optixstuff.light import Lattice
from optixstuff.spectral import Band
from optixstuff.toy_optics import ToyCoronagraph

pytestmark = pytest.mark.float64_only(reason="small shares of the light of a sky")
NM, D = 500.0, 6.0
LOD = float(lambda_d_to_arcsec(1.0, NM, D))


def points(room_lod, turn=0.0):
    """Points a quarter of a lambda/D apart, with this much room."""
    count = 2 * (round(4 * room_lod) + Lattice.margin) + 1
    c, s = LOD / 4 * np.cos(turn), LOD / 4 * np.sin(turn)
    middle = (count - 1) / 2
    grid = PixelGrid((count, count), middle, middle, ((c, -s), (s, c)), "arcsec")
    return Lattice(grid, 1 / LOD)


def test_the_mean_is_the_integral_over_the_sky_beyond():
    """Fails if a part of the sky is missing or counts twice.

    The integral is over everything outside a square of 7 lambda/D, seen from its middle
    and from a place 2 lambda/D before a side.
    """
    grid = PixelGrid.regular((1, 6), 2.0 * LOD, "arcsec")
    far = FarSky(points(7.0), LOD)
    x, y = (axis / LOD for axis in far.places())

    def sky(x, y):
        return 1 / (1 + (x - 1) ** 2 + 4 * y**2)

    mean, doubt = far.seen_from(grid, [np.ones(x.size), sky(x, y)])
    np.testing.assert_allclose(mean[0], 1.0, rtol=1e-13)
    np.testing.assert_allclose(doubt[0], 0.0, atol=1e-13)
    # A mask that blocks every far point leaves no contribution or uncertainty.
    blocked = far.seen_from(grid, [np.ones(x.size), sky(x, y)], passes=0.0)
    np.testing.assert_array_equal(np.asarray(blocked), 0.0)
    end = np.inf
    parts = [(7, end, -end, end), (-end, -7, -end, end)]
    parts += [(-7, 7, 7, end), (-7, 7, -end, -7)]
    for i, place in enumerate(np.asarray(grid.coordinates().x[0]) / LOD):

        def weight(y, x, place=place):
            return ((x - place) ** 2 + y**2 + 1) ** -1.5

        both = [
            sum(dblquad(f, *part, epsrel=1e-6)[0] for part in parts)
            for f in (lambda y, x: weight(y, x) * sky(x, y), weight)
        ]
        # tol: algorithm, flat shells that end at 320 lambda/D
        np.testing.assert_allclose(mean[1, 0, i], both[0] / both[1], rtol=0.02)


def test_the_mean_turns_with_the_points():
    """Fails if the sky is asked for at places that are not where the points end."""
    found = []
    for angle in (0.0, 0.4):
        turn = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        far = FarSky(points(6.0, angle), LOD)
        x, y = turn.T @ far.places() / LOD
        grid = PixelGrid((5, 7), 3.0, 2.0, tuple(map(tuple, LOD * turn)), "arcsec")
        found.append(far.seen_from(grid, [1 / (9 + x**2 + 3 * y**2)]))
    np.testing.assert_allclose(found[1], found[0], rtol=1e-12)
    # A displaced image sees the sky from another place.
    far = FarSky(points(6.0), LOD)
    x, y = (axis / LOD for axis in far.places())
    sky = [1 / (9 + (x - 2) ** 2 + 3 * y**2)]
    grid = PixelGrid.regular((5, 7), LOD, "arcsec")
    moved = PixelGrid((5, 7), 3.0 + 0.5, 2.0, grid.basis, "arcsec")
    one = far.seen_from(grid, sky, shift_arcsec=(0.5 * LOD, 0.0))[0]
    np.testing.assert_allclose(one, far.seen_from(moved, sky)[0], rtol=1e-12)


SKIES = {
    "even": lambda x, y: np.ones_like(x),
    "square": lambda x, y: 1 / (1 + x**2 + y**2),
    "inclined": lambda x, y: (1 + (2 * x) ** 2 + y**2) ** -1.17,
    "belt": lambda x, y: 0.02 + np.exp(-((np.hypot(x, y) - 14) ** 2) / 2),
    "wide belt": lambda x, y: 0.02 + np.exp(-((np.hypot(x, y) - 25) ** 2) / 32),
    "clump": lambda x, y: 0.02 + np.exp(-((x - 13) ** 2 + y**2) / 2),
}


@pytest.mark.medium(reason="an image from up to 75 thousand points")
@pytest.mark.parametrize("period, stop", [(8.0, 0.6), (12.0, 0.8)])
@pytest.mark.parametrize("width", [3.0, 6.4, 40.0])
def test_the_image_of_a_smooth_sky_is_whole(width, period, stop):
    """Every pixel is right to 1e-3 of its own value, or the doubt says that it is not.

    An even sky has a closed form. The others are compared with an image from points up
    to 34 lambda/D. Without the sky from beyond, pixels of a detector of 3 lambda/D miss
    up to a quarter of the light of an even sky, and those at the rim of one of 40 miss
    a tenth.
    """
    band = Band(NM, NM)
    toy = ToyCoronagraph(band, D, period * LOD, stop=stop, order=140)
    grid = PixelGrid.regular((7, 7), width / 6 * LOD, "arcsec")
    whole = toy.uniform([1.0], [NM], grid).data

    def image(room_lod):
        lattice = points(room_lod)
        x, y = (np.asarray(axis) / LOD for axis in lattice.grid.coordinates())
        inside = np.ones(x.shape)
        for axis in (np.abs(x), np.abs(y)):
            on_the_end = np.isclose(axis, room_lod)
            inside = inside * np.where(on_the_end, 0.5, axis < room_lod)
        inside = inside * lattice.grid.pixel_area * arcsec2rad**2
        light = jnp.stack([inside * sky(x, y) for sky in SKIES.values()])
        got = jax.lax.map(
            lambda one: toy.apply(one[None], [NM], grid, lattice=lattice).data, light
        )
        far = FarSky(lattice, LOD)
        places = far.places()
        sky = [sky(*(axis / LOD for axis in places)) for sky in SKIES.values()]
        mean, doubt = far.seen_from(grid, sky, toy.far_transmission(*places))
        beyond = whole - got[0]
        return got, got + mean * beyond, jnp.abs(doubt * beyond)

    lattice = toy.lattice(PixelGrid.regular((1, 1), width * LOD, "arcsec"))
    room = float(lattice.room_arcsec / LOD)
    np.testing.assert_allclose(room, width / 2 + 8, atol=0.25)
    truth = image(34.0)[1]
    bare, full, doubt = image(room)
    error = np.abs(full / truth - 1)
    assert np.abs(bare[0] / whole - 1).max() > 0.09
    assert error[0].max() < 1e-13
    assert error[1:3].max() < 1e-3
    unsaid = np.where(doubt > 1e-3 * full, 0.0, error)
    # tol: physical, the doubt is an estimate
    assert unsaid.max() < 1e-3
    if width < 10:
        # Belt and clump are beyond the points, and at least the belt is seen by all.
        assert error[3:].max() > 1e-2 and np.all(doubt[3] > 1e-3 * full[3])
