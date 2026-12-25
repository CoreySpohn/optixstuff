"""Values on a lattice, read at places between its points, and the transpose of that."""

from dataclasses import replace
from functools import partial

import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import ulps
from jax.test_util import check_grads
from scipy.integrate import quad
from scipy.special import j0, j1

from optixstuff.grids import PixelGrid
from optixstuff.light import SOURCE_LEFT_OUT, SOURCE_UNKNOWN, Lattice

LOD = 0.016
"""One lambda/D in arcsec, about that of a 6.5 m telescope at 500 nm."""
LIGHT = Lattice(
    PixelGrid((41, 47), 21.3, 18.0, ((0.006, 0), (0, 0.0045)), "arcsec"), 62
)
"""Points 0.372 of the shortest wave apart along x and 0.279 along y, off the middle."""
CLOCK = 0.3
_CANCELS = 20_000
"""How far the rounding of light on the points grows: the sum of the sizes of the
weights in a filter is up to 700 along each axis, and most of that cancels."""


def _patch(step, radius=2.5):
    """Lay points for a field around (5, -3) lambda/D, turned by CLOCK."""
    angle = np.linspace(0, 2 * np.pi, 100)
    rim = radius * np.stack([np.cos(angle), np.sin(angle)], -1) + [5.0, -3.0]
    return Lattice.around(rim * LOD, 0.5 / LOD, step * LOD, CLOCK)


def _places(lattice, count=200, seed=0):
    """Draw places all over the room, its corners among them."""
    part = np.random.default_rng(seed).uniform(-1, 1, (count, 2))
    part[:4] = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    ny, nx = lattice.grid.shape
    margin = 0 if lattice.points is None else lattice.margin
    room = (np.array([nx, ny]) - 1) / 2 - margin
    x, y = ((np.array([nx, ny]) - 1) / 2 + part * room).T
    return np.stack(lattice.grid.pixel_to_unit(x, y), axis=-1)


def _waves(lattice, count=300):
    """Draw waves up to the cutoff along the axes of the points, its corners too."""
    part = np.random.default_rng(1).uniform(-1, 1, (count, 2))
    part[:4] = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    basis = np.asarray(lattice.grid.basis)
    return lattice.cutoff * part @ (basis / np.hypot(*basis)).T


@vv.case("image-registration", "code-verification")
@pytest.mark.parametrize(
    ("lattice", "most"),
    [(LIGHT, 5e-5), (_patch(0.5), 8e-3)],
    ids=["light", "solved"],
)
def test_the_worst_wave_is_read_as_well_as_stated(lattice, most):
    """Waves in closed form, everywhere in the room, against the error it states.

    Fails if the points count along the other axis, or the room is larger than the
    points can serve. ``most`` was measured apart from this library for light (spike:
    1.9e-5 along one axis), and is for solved weights what a trial gave (spike: 5.3e-3).
    A disk of points is read to twice the error (spike: 1.2 times). Fails if it uses a
    point beside it, or lacks the corners of the points around a place (165 times).
    """
    at, waves = _places(lattice), _waves(lattice)
    points = np.stack([np.ravel(axis) for axis in lattice.grid.coordinates()], -1)
    values = np.exp(2j * np.pi * waves @ points.T).reshape(-1, *lattice.grid.shape)
    read, words = lattice.read(values, at)
    missed = np.abs(np.asarray(read) - np.exp(2j * np.pi * waves @ at.T))
    np.testing.assert_array_equal(words, 0)
    assert 0.8 * lattice.error < missed.max() < 1.02 * lattice.error
    assert lattice.error < most
    blended = replace(lattice, values_error=1e-3)
    np.testing.assert_allclose(blended.error, lattice.error + 1e-3)
    # Solved weights change with rounding, by a millionth, in ways that no wave feels. A
    # place on the rim is on a point, and rounding tells which other points it takes.
    compiled, _ = jax.jit(lattice.read)(values, at)
    np.testing.assert_allclose(compiled, read, rtol=0, atol=0.1 * lattice.error)
    if lattice.points:
        rim = np.linspace(0, 2 * np.pi, 200)
        at = 0.045 * np.stack([np.cos(rim), np.sin(rim)], -1)
        known = lattice.disk(0.045)
        table = lattice.filtered(np.where(known, values, np.nan), known)
        missed = lattice.at(table, at)[0] - np.exp(2j * np.pi * waves @ at.T)
        assert np.abs(missed).max() < 2 * lattice.error
    else:
        # Solved reads use every sample even when asked for a small disk.
        assert lattice.disk(0.045).all()


@vv.case("image-registration", "code-verification")
def test_points_are_laid_around_the_places_and_turned_like_the_pupil():
    """A square pupil turned from x toward y, and a patch of 4 by 2 lambda/D with it.

    The rectangle needs 9 by 5 points half a lambda/D apart. Fails if a place that was
    asked for is not in the room, if points are wasted, or if they turn the other way:
    the waves of the corners of the pupil are then beyond the cutoff.
    """
    c, s = np.cos(CLOCK), np.sin(CLOCK)
    axes = np.array([[c, s], [-s, c]])
    part = np.random.default_rng(0).uniform(-1, 1, (50, 2))
    part[:4] = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    places = (part * [2, 1] @ axes + [5.0, -3.0]) * LOD
    lattice = Lattice.around(places, 0.5 / LOD, 0.5 * LOD, CLOCK)
    assert lattice.grid.shape == (5, 9)
    waves = 0.5 * part @ axes / LOD
    points = np.stack([np.ravel(axis) for axis in lattice.grid.coordinates()], -1)
    values = np.exp(2j * np.pi * waves @ points.T).reshape(-1, 5, 9)
    read, words = lattice.read(values, places)
    np.testing.assert_array_equal(words, 0)
    exact = np.exp(2j * np.pi * waves @ places.T)
    np.testing.assert_allclose(read, exact, rtol=0, atol=1.02 * lattice.error)


@vv.case("image-registration", "code-verification")
def test_a_gaussian_is_read_with_its_slope():
    """A Gaussian and its slope in closed form, wider along x than along y.

    Its waves beyond the cutoff hold 1e-9 of it, so the error of the lattice bounds
    that of the read, and 2 pi times the cutoff times it that of the slope, to a factor
    of three for the slope of the kernel itself (spike: 1.1). Fails if x and y change
    places, or if the derivative in the place is not that of the value.
    """
    middle, width = np.array([0.011, -0.007]), np.array([1.6, 1.0]) * LOD

    def gaussian(x, y):
        return jnp.exp(
            -(((x - middle[0]) / width[0]) ** 2 + ((y - middle[1]) / width[1]) ** 2) / 2
        )

    at = jnp.asarray(_places(LIGHT))
    values = gaussian(*LIGHT.grid.coordinates())
    read, pull = jax.vjp(lambda at: LIGHT.read(values, at)[0], at)
    truth = gaussian(at[:, 0], at[:, 1])
    np.testing.assert_allclose(read, truth, rtol=0, atol=LIGHT.error)
    slope = -(at - middle) / width**2 * truth[:, None]
    np.testing.assert_allclose(
        pull(jnp.ones(len(at)))[0],
        slope,
        rtol=0,
        atol=3 * 2 * np.pi * LIGHT.cutoff * LIGHT.error,
    )


@vv.case("image-registration", "code-verification")
@pytest.mark.parametrize("width", [0.3, 0.6])
def test_a_blob_on_the_points_has_its_image(width):
    """A Gaussian blob through a clear round pupil, from its light on the points.

    The truth is the transfer function of the pupil times that of the blob, integrated
    here with SciPy. The image of the points is a sum of Airy patterns. The error of the
    lattice bounds the difference, as a share of the peak pi/4 of one pattern. Fails if
    light is lost, lands a fraction of a step away, or has x and y exchanged.
    """

    def transfer(f):
        return 2 / np.pi * (np.arccos(f) - f * np.sqrt(1 - f**2))

    def image(r):
        blob = partial(np.multiply, -2 * (np.pi * width) ** 2)
        return quad(
            lambda f: (
                2 * np.pi * f * j0(2 * np.pi * f * r) * transfer(f) * np.exp(blob(f**2))
            ),
            0,
            1,
            epsabs=1e-12,
        )[0]

    grid = PixelGrid((77, 83), 41.0, 36.0, ((0.375, 0.0), (0.0, 0.375)), "arcsec")
    lattice = Lattice(grid, 1.0)
    middle = np.array([1.13, -0.62])
    # Cells of an eighth, which lie nowhere special against the points.
    pitch, count = 0.125, 2 * int(8 * width / 0.125) + 1
    center = (count - 1) / 2 - middle / pitch
    cells = PixelGrid((count, count), *center, ((pitch, 0.0), (0.0, pitch)), grid.unit)
    x, y = (np.asarray(axis) for axis in cells.coordinates())
    light = np.exp(-(((x - middle[0]) ** 2 + (y - middle[1]) ** 2) / width**2) / 2)
    light *= pitch**2 / (2 * np.pi * width**2)
    onto = lattice.deposit_cells(light, cells)
    np.testing.assert_allclose(jnp.sum(onto), light.sum(), rtol=lattice.error)
    # A round blob looks the same with x and y exchanged, and this light does not.
    uneven = light * np.random.default_rng(0).uniform(size=(2, *cells.shape))
    one_by_one, _ = lattice.deposit(
        uneven.reshape(2, -1), np.stack([x.ravel(), y.ravel()], -1)
    )
    np.testing.assert_allclose(
        lattice.deposit_cells(uneven, cells),
        one_by_one,
        rtol=0,
        atol=ulps(_CANCELS, light.sum()),
    )
    px, py = (np.asarray(axis) for axis in grid.coordinates())
    for r in (0.0, 1.0, 2.0):
        for toward in ((r, 0.0), (0.0, -r)):
            place = middle + toward
            away = np.pi * np.hypot(px - place[0], py - place[1])
            airy = np.pi / 4 * (2 * j1(away) / away) ** 2
            np.testing.assert_allclose(
                np.sum(airy * onto), image(r), rtol=0, atol=np.pi / 4 * lattice.error
            )


@vv.case("image-registration", "code-verification")
@pytest.mark.parametrize("lattice", [LIGHT, _patch(0.45)])
@pytest.mark.parametrize("kind", [float, complex])
def test_read_deposit_and_weights_are_one_thing(lattice, kind):
    """The transpose for real and complex numbers, an even value, and the matrix.

    All of it to rounding, with room for the sum of the sizes of the weights, and the
    even value to the error of the lattice. The values are waves, as for others the
    filtered points cancel. Fails if a complex deposit is conjugated, the weights of a
    place do not add to 1, or one of the three uses other weights.
    """
    rng = np.random.default_rng(0)
    at = _places(lattice, 30)

    def draw(*shape):
        parts = rng.normal(size=(2, *shape))
        return parts[0] if kind is float else parts[0] + 1j * parts[1]

    x, y = map(np.asarray, lattice.grid.coordinates())
    turn = np.tensordot(_waves(lattice)[:20], np.stack((x, y)), 1)
    values = np.tensordot(draw(2, 3, 20), np.cos(2 * np.pi * turn), 1)
    light = draw(2, 3, len(at))
    matrix, _ = lattice.weights(at)
    read, _ = lattice.read(values, at)
    onto, _ = lattice.deposit(light, at)
    assert read.dtype == onto.dtype == np.dtype(kind)
    scale = np.abs(matrix).sum(axis=1).max()
    near = partial(np.testing.assert_allclose, rtol=0)
    size = np.abs(values).max() * scale
    near(read, values.reshape(2, 3, -1) @ matrix.T, atol=ulps(64, size))
    grows = _CANCELS if lattice.points else 64
    near(onto.reshape(2, 3, -1), light @ matrix, atol=ulps(grows, 4 * scale))
    near(jnp.sum(read * light), jnp.sum(values * onto), atol=ulps(grows, 30 * size))
    slack = 2 * lattice.error if lattice.points else ulps(64, scale)
    even, _ = lattice.read(jnp.full(lattice.grid.shape, 7.0), at)
    near(even, 7, atol=7 * slack)
    near(jnp.sum(onto, (-2, -1)), light.sum(-1), atol=slack * np.abs(light).sum())


@pytest.mark.parametrize("lattice", [LIGHT, _patch(0.45, radius=1.0)])
def test_the_place_can_be_differentiated(lattice):
    """Both ways of weighing, complex values, forward and reverse, twice.

    The tolerance is that of a central difference at this step.
    """
    rng = np.random.default_rng(0)
    parts = rng.normal(size=(2, *lattice.grid.shape))
    values, light = parts[0] + 1j * parts[1], rng.normal(size=3) + 0.5j

    def split(z):
        return jnp.stack([z.real, z.imag])

    @jax.jit
    def both(at_lod):
        read, _ = lattice.read(values, at_lod * LOD)
        onto, _ = lattice.deposit(light, at_lod * LOD)
        return split(read), split(jnp.sum(onto * values, (-2, -1)))

    at = jnp.asarray(_places(lattice, 7)[4:]) / LOD
    check_grads(both, (at,), order=2, modes=("fwd", "rev"), eps=1e-4, rtol=1e-5)


@pytest.mark.parametrize("points", [10, None])
def test_a_place_outside_the_room_is_marked(points):
    """Fails if it is read as a plain zero, moves the others, or spoils a derivative.

    The rim itself is in the room, also when a place on it is off by rounding.
    """
    lattice = replace(LIGHT, points=points)
    # The narrower side, 41 points, sets the square, and 7 on each side are margin.
    room = 20 if points is None else 13
    np.testing.assert_allclose(lattice.room_arcsec, room * 0.0045)
    corner = _places(lattice)[3]
    inside = [corner * (1 - 1e-12), corner * (1 + 1e-12), [0.0, 0.0]]
    outside = [corner * [1.01, 1], corner * [1, 1.01], [np.nan, 0], [0, -np.inf]]
    at = jnp.asarray(np.array([*inside, *outside]))
    x, y = lattice.grid.coordinates()
    values = 2.0 + x - 3 * y

    def total(at):
        read, words = lattice.read(values, at)
        return jnp.sum(read), (read, words)

    slope, (read, words) = jax.grad(total, has_aux=True)(at)
    np.testing.assert_array_equal(words[:3], 0)
    np.testing.assert_array_equal(words[3:], SOURCE_LEFT_OUT | SOURCE_UNKNOWN)
    np.testing.assert_allclose(read[:3], 2 + at[:3, 0] - 3 * at[:3, 1], atol=1e-4)
    np.testing.assert_array_equal(slope[3:], 0)
    onto, same = lattice.deposit(jnp.ones(7), at)
    np.testing.assert_array_equal(same, words)
    slack = lattice.error if points else ulps(256, 1.0)
    np.testing.assert_allclose(jnp.sum(onto), 3, rtol=slack)


def test_a_lattice_refuses_what_it_cannot_hold():
    """Fails if a lattice that misreads its values can be built or used in silence."""
    grid = LIGHT.grid
    lod = PixelGrid.regular((41, 41), 0.375, "pixel")
    for wrong, message in (
        (lambda: Lattice(lod, 1.0), "arcsec"),
        (lambda: Lattice(grid, 1 / 0.012), "0.5 of the shortest wave"),
        (lambda: Lattice(grid, 0.0), "positive"),
        (lambda: Lattice(grid, 62, 0), "at least 2"),
        (lambda: Lattice(grid, 62, margin=21), "leave no room"),
        (lambda: jax.vmap(_with_step)(jnp.array([0.1, 0.2])), "fixed grid"),
    ):
        with pytest.raises(ValueError, match=message):
            wrong()
    at = _places(LIGHT, 5)
    cells = PixelGrid.regular((3, 4), 0.002, "arcsec")
    c, s = 0.002 * np.cos(1e-3), 0.002 * np.sin(1e-3)
    turned = PixelGrid((3, 4), 1.5, 1.0, ((c, -s), (s, c)), "arcsec")
    wide = PixelGrid.regular((3, 100), 0.002, "arcsec")
    # An axis of length one would be taken for all points, places or cells.
    for wrong, message in (
        (lambda: LIGHT.read(np.ones((1, 47)), at), "must end in"),
        (lambda: LIGHT.deposit(np.ones(1), at), "must end in"),
        (lambda: LIGHT.deposit_cells(np.ones((3, 1)), cells), "must end in"),
        (lambda: LIGHT.read(np.ones(grid.shape), at[0]), "one .x, y. per place"),
        (lambda: LIGHT.deposit_cells(np.ones((3, 4)), turned), "on the axes"),
        (lambda: LIGHT.deposit_cells(np.ones((3, 100)), wide), "beyond the room"),
    ):
        with pytest.raises(ValueError, match=message):
            wrong()


def _with_step(step):
    """Build a lattice whose step is traced."""
    return Lattice(PixelGrid.regular((41, 41), step, "arcsec"), 1.0).error
