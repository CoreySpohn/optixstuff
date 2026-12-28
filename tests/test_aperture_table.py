"""Aperture tables: their checks, their status, and the read between their points."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.status import INFEASIBLE_RATE, NONFINITE
from hwoutils.testing import ulps
from jax.test_util import check_grads

from optixstuff.aperture_table import ApertureTable, IdealCircle
from optixstuff.apertures import Circular
from optixstuff.grids import Frame, PixelGrid
from optixstuff.light import PIXEL_UNKNOWN, SOURCE_LEFT_OUT, SOURCE_UNKNOWN

FRAME = Frame(550.0, 6.0, "circumscribed")
LATTICE = PixelGrid.regular((6, 8), 0.1, "arcsec", center=(3.0, 2.0), frame=FRAME)
NODES = np.array([540.0, 560.0])
ROW, NODE = np.array([0.0, 100.0]), np.array([0.0, 10.0])


def field(x, y, extra=0.0):
    """A quadratic in the place, which a cubic between points gives exactly."""
    return 2 + x - 3 * y + 5 * x * y - 7 * x**2 + 4 * y**2 + extra * (1 + x)


def sums(lattice=LATTICE):
    """Sums that differ in both rows and at both nodes, so that none can be swapped."""
    x, y = map(np.asarray, lattice.coordinates())
    return field(x[..., None], y[..., None], ROW.reshape(2, 1, 1, 1) + NODE + 1)


def table(lattice=LATTICE, nodes=NODES, source=None, status=0, aperture=None):
    source = sums(lattice) if source is None else source
    return ApertureTable(lattice, nodes, source, status, aperture or Circular(0.7))


@pytest.mark.parametrize("run", ["plain", "compiled", "mapped"])
def test_a_read_gives_both_sums_at_its_place(run):
    """Fails if x and y, the rows or the nodes are swapped.

    The places are a point of the lattice, one between points, and the two ends of the
    part that can be read. Without the axis of the nodes there is one value for all.
    """
    built, one = table(), table(source=sums()[..., 0])
    places = np.array([[0.1, 0.0], [0.234, -0.057], [-0.2, -0.1], [0.3, 0.2]])
    if run == "mapped":
        source, status = jax.vmap(built.at)(places)
    else:
        read = eqx.filter_jit(built.at) if run == "compiled" else built.at
        source, status = map(jnp.stack, zip(*map(read, places), strict=True))
    np.testing.assert_array_equal(status, 0)
    for (x, y), got in zip(places, source, strict=True):
        wanted = field(x, y, ROW[:, None] + NODE + 1)
        np.testing.assert_allclose(got, wanted, rtol=0, atol=ulps(64, 200.0))
        np.testing.assert_allclose(one.at([x, y])[0], wanted[:, 0], rtol=1e-13)


def test_the_read_says_what_it_does_not_know():
    """Fails if a word is lost, spreads too far, or an edge of the table is not one.

    The lattice runs from -0.3 to 0.4 in x and from -0.2 to 0.3 in y, and can be read
    one step inside that.
    """
    words = np.zeros(LATTICE.shape, int)
    words[4, 6] = PIXEL_UNKNOWN
    words[1, 1] = SOURCE_LEFT_OUT
    bad = sums()
    bad[1, 0, 0, 1] = np.nan
    bad[0, 4, 6] = 1e3  # brighter than all, and unknown
    built = table(status=words, source=bad)
    np.testing.assert_array_equal(built.peak_throughput, sums()[0].max((0, 1)))
    read = eqx.filter_jit(built.at)
    for place, status in (
        ((-0.05, 0.0), SOURCE_LEFT_OUT),
        ((0.15, 0.05), PIXEL_UNKNOWN),
        ((-0.2, -0.1), SOURCE_LEFT_OUT | NONFINITE),
        ((0.05, 0.0), 0),
        ((-0.21, 0.0), SOURCE_UNKNOWN | SOURCE_LEFT_OUT),
        ((0.31, 0.1), SOURCE_UNKNOWN),
        ((0.1, 0.21), SOURCE_UNKNOWN),
        ((np.nan, 0.0), SOURCE_UNKNOWN),
    ):
        source, word = read(jnp.array(place))
        assert word & status == status and (status or word == 0), place
        assert np.isfinite(source).all()


def test_the_read_has_a_derivative_everywhere():
    """Fails if a derivative is wrong, jumps at a point, or is lost outside the table.

    A sine is used because the cubic is not exact for it. Across a point of the
    lattice the value and the slope have to be continuous.
    """
    x, y = map(np.asarray, LATTICE.coordinates())
    waves = (2 + np.sin(9 * x + 4 * y)) * np.array([1.0, 2.0]).reshape(2, 1, 1)
    built = table(source=waves)

    @jax.jit
    def read(place):
        return built.at(place * 0.1)[0]

    check_grads(read, (jnp.array([1.3, 0.4]),), order=1, atol=1e-6, rtol=1e-6)
    slope = jax.jit(jax.jacfwd(read))
    left, right = (slope(jnp.array([1.0 + d, 0.4])) for d in (-1e-9, 1e-9))
    np.testing.assert_allclose(left, right, rtol=1e-6)
    ends = jax.jit(jax.jacrev(read))
    for place in ([3.0, 2.0], [9.0, 0.0]):
        assert np.isfinite(ends(jnp.array(place))).all()
    # At an end of the table the slope is the one inside it, and not half of it.
    at_end, inside = (ends(jnp.array([p, 1.0]))[0] for p in (3.0, 3.0 - 1e-9))
    np.testing.assert_allclose(at_end, inside, rtol=1e-6)


def test_halving_the_step_divides_the_error_by_eight():
    """Fails if the interpolation has a lower order than the docstring says."""

    def error(step):
        count = round(0.8 / step) + 1
        lattice = PixelGrid.regular((count, count), step, "arcsec", frame=FRAME)
        x, y = map(np.asarray, lattice.coordinates())
        waves = np.broadcast_to(2 + np.sin(9 * x + 4 * y), (2, *lattice.shape))
        places = np.random.default_rng(0).uniform(-0.2, 0.2, (200, 2))
        got = jax.vmap(table(lattice, source=waves).at)(places)[0][:, 0]
        return np.max(np.abs(got - 2 - np.sin(9 * places[:, 0] + 4 * places[:, 1])))

    assert 6 < error(0.1) / error(0.05) < 20


def line(values, step=0.1):
    """A table with one row of sums along x, from two steps left of the axis."""
    values = jnp.asarray(values)
    lattice = PixelGrid.regular(
        (5, values.shape[-1]), step, "arcsec", center=(2, 2), frame=FRAME
    )
    return table(lattice, source=jnp.zeros((2, *lattice.shape)) + values)


def test_no_read_is_negative():
    """Fails if a sum of light can fall below zero between its points.

    Random tables, half of them zeros, with entries over ten decades. The value stays
    below the largest entry times the bound of the four numbers that it averages.
    """
    rng = np.random.default_rng(0)
    decades = 10.0 ** rng.uniform(-10, 0, (2, 6, 8, 12))
    built = table(
        nodes=np.arange(1.0, 13), source=decades * rng.integers(0, 2, decades.shape)
    )
    places = rng.uniform((-0.2, -0.1), (0.3, 0.2), (4000, 2))
    source, status = jax.jit(jax.vmap(built.at))(places)
    assert np.min(source) >= 0
    assert np.max(source) < 8
    assert not np.any(status)


def test_a_read_near_a_deep_null_is_close_to_its_value():
    """Fails if the errors relative to the value are larger than the docstring says.

    The light grows as the fourth power of the distance from the null. The bounds are
    those measured, one digit up.
    """
    built = line(np.arange(-2.0, 12.0) ** 4)
    read = jax.jit(jax.vmap(lambda x: built.at(jnp.stack([x, 0.0]))[0][0]))
    for first, bound in ((1, 0.26), (2, 0.035), (3, 0.011), (4, 0.005), (8, 0.001)):
        at = first + np.linspace(0, 1, 21)[1:-1]
        assert np.max(np.abs(read(jnp.asarray(at * 0.1)) / at**4 - 1)) < bound


def test_a_reduced_slope_is_the_same_on_both_sides():
    """Fails if the slope at a point is reduced in one of its two cells only.

    The entries fall and rise by decades, so that most slopes are reduced. The
    sides differ by the curvature over the distance between the two reads.
    """
    values = np.array([1.0, 10.0, 0.1, 0.0, 0.0, 3.0, 0.2, 8.0, 0.001, 5.0])
    built = line(values)
    slope = jax.jit(jax.vmap(jax.grad(lambda x: built.at([0.1 * x, 0.0])[0][0])))
    points = np.arange(0.0, 6.0)
    left, right = (np.asarray(slope(points + side)) for side in (-1e-8, 1e-8))
    np.testing.assert_allclose(left, right, rtol=0, atol=1e-5)
    # The first point has the third value. At a zero the slope is zero.
    np.testing.assert_allclose(left[[0, 1, 2, 4]], [-0.3, 0.0, 0.0, 0.6], atol=1e-5)


@pytest.mark.parametrize(
    ("bad", "word"), [(np.nan, NONFINITE), (-1.0, INFEASIBLE_RATE)]
)
def test_a_value_that_is_no_sum_leaves_the_slopes_finite(bad, word):
    """Fails if a masked entry spoils a derivative of what is read beside it.

    A read that is unknown is masked after it, so its reverse slope still runs through
    the entry. The slope in the entries themselves has to be finite too, at zeros also.
    """
    source = sums()
    source[0, 1, 2, 0] = bad

    @jax.jit
    def masked(place, source):
        got, status = table(source=source).at(place)
        return jnp.where(status == 0, jnp.sum(got), 0.0)

    place = jnp.array([0.0, 0.0])
    assert table(source=source).at(place)[1] == word
    slopes = jax.grad(masked, argnums=(0, 1))(place, jnp.asarray(source))
    for slope in (*slopes, jax.jacfwd(masked)(place, jnp.asarray(source))):
        assert np.all(np.isfinite(slope))

    @jax.jit
    def total(values):
        return line(values).at([0.05, 0.0])[0][0]

    assert np.all(np.isfinite(jax.grad(total)(jnp.zeros(8))))
    entries = jnp.array([4.0, 1.0, 0.5, 2.0, 3.0, 5.0, 5.0, 5.0])
    check_grads(total, (entries,), order=1, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (dict(source=np.ones((2, 8, 6))), "throughput has shape"),
        (dict(source=np.ones((2, 6, 8, 3))), "throughput has shape"),
        (dict(nodes=[0.0, 550.0]), "nodes_nm"),
        (dict(aperture=0.7), "Circular or an IdealCircle"),
        (dict(status=np.zeros((6, 8), bool)), "integer"),
    ],
)
def test_a_table_refuses_a_false_description(change, message):
    """Fails if arrays, nodes or an aperture that contradict each other are stored."""
    with pytest.raises((TypeError, ValueError), match=message):
        table(**change)


@pytest.mark.parametrize(
    ("lattice", "message"),
    [
        (PixelGrid.regular((6, 8), 0.1, "arcsec"), "frame"),
        (PixelGrid.regular((6, 8), 0.1, "lod", frame=FRAME), "arcsec"),
        (PixelGrid.regular((3, 8), 0.1, "arcsec", frame=FRAME), "4 by 4"),
    ],
)
def test_a_table_refuses_a_lattice_it_cannot_read(lattice, message):
    """Fails if a radius in lambda/D has no meaning, or four points do not exist."""
    with pytest.raises(ValueError, match=message):
        table(lattice)


def test_an_ideal_circle_holds_the_light_inside_it():
    """Fails if the rule of the circle loses its area or its radius.

    A round Gaussian of light 1 with a width of half a lambda/D has
    1 - exp(-2 (r / (lambda/D))^2) of it inside a radius r.
    """
    lod = FRAME.lod_to_arcsec(FRAME.reference_wavelength_nm)
    grid = PixelGrid.regular((41, 45), 0.25 * lod, "arcsec")
    x, y = grid.coordinates()
    light = 2 / np.pi / lod**2 * jnp.exp(-2 * (x**2 + y**2) / lod**2)
    inside = jnp.sum(light * IdealCircle(0.7).weights_on(FRAME, grid, (0.0, 0.0)))
    np.testing.assert_allclose(inside, 1 - np.exp(-2 * 0.7**2), rtol=1e-7)


def test_an_ideal_circle_needs_an_area():
    """Fails if a circle of radius zero is accepted."""
    with pytest.raises(ValueError, match="radius_lod"):
        IdealCircle(0.0)
