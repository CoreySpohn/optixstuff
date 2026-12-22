"""Aperture tables: their checks, their status, and the read between their points."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import ulps
from jax.test_util import check_grads

from optixstuff.aperture_table import ApertureTable, IdealCircle
from optixstuff.apertures import Circular, HalfMaximum
from optixstuff.grids import Frame, PixelGrid
from optixstuff.light import PIXEL_UNKNOWN, SOURCE_LEFT_OUT, SOURCE_UNKNOWN
from optixstuff.status import INFEASIBLE_RATE, NONFINITE

FRAME = Frame(550.0, 6.0, "circumscribed")
LATTICE = PixelGrid.regular((6, 8), 0.1, "arcsec", center=(3.0, 2.0), frame=FRAME)
CELLS = PixelGrid.regular((2, 3), 0.2, "arcsec")
DIAMETERS = np.array([0.0, 0.01, 0.03])
NODES = np.array([540.0, 560.0])


def field(x, y, extra=0.0):
    """A quadratic in the position, which a cubic between points gives exactly."""
    return 2 + x - 3 * y + 5 * x * y - 7 * x**2 + 4 * y**2 + extra * (1 + x)


def star(x, y, diameter, extra=0.0):
    """A polynomial in the square of the diameter, of the degree of three diameters."""
    return field(x, y, extra) * (1 + 900 * diameter**2 - 4e5 * diameter**4)


def sums(lattice=LATTICE, chromatic=True):
    """All arrays of a table, each with its own offset so that none can be swapped."""
    x, y = map(np.asarray, lattice.coordinates())
    row = np.array([0.0, 100.0]).reshape(2, 1, 1)
    node = np.array([0.0, 10.0])
    cell = np.arange(6.0).reshape(CELLS.shape)
    source = field(x[..., None], y[..., None], row[..., None] + node + 1)
    disk = field(x[..., None, None], y[..., None, None], row[..., None, None] + cell)
    at = DIAMETERS[:, None, None]
    return dict(
        source=source if chromatic else source[..., 0],
        star=star(x, y, at, row[:, None] + 2),
        sky=field(x, y, row + 3),
        charge=field(x, y, row + 4),
        read=field(x, y, row + 5),
        disk=disk,
        cells=CELLS,
    )


def table(lattice=LATTICE, diameters=DIAMETERS, nodes=NODES, **changes):
    parts = dict(sums(lattice), status=0, aperture=Circular(0.7))
    return ApertureTable(lattice, diameters, nodes, **{**parts, **changes})


@pytest.mark.parametrize("run", ["plain", "compiled", "mapped"])
def test_a_read_gives_every_sum_at_its_position(run):
    """Fails if x and y, the rows, two arrays, or the axes of a sum are swapped.

    The positions are a point of the lattice, one between points, and the two ends of
    the part that can be read.
    """
    built = table()
    places = np.array([[0.1, 0.0], [0.234, -0.057], [-0.2, -0.1], [0.3, 0.2]])
    spans = np.array([0.0, 0.0123, 0.01, 0.03])
    if run == "mapped":
        many = jax.vmap(built.at)(places, spans)
        reads = [jax.tree.map(lambda leaf: leaf[i], many) for i in range(len(places))]  # noqa: B023
    else:
        read = eqx.filter_jit(built.at) if run == "compiled" else built.at
        reads = [read(*args) for args in zip(places, spans, strict=True)]
    row, node, cell = np.array([0.0, 100.0]), np.array([0.0, 10.0]), np.arange(6.0)
    for (x, y), diameter, got in zip(places, spans, reads, strict=True):
        expected = dict(
            source=field(x, y, row[:, None] + node + 1),
            star=star(x, y, diameter, row + 2),
            sky=field(x, y, row + 3),
            charge=field(x, y, row + 4),
            read=field(x, y, row + 5),
            disk=field(x, y, row[:, None, None] + cell.reshape(CELLS.shape)),
        )
        assert got.status == 0
        for name, value in expected.items():
            np.testing.assert_allclose(
                getattr(got, name), value, rtol=0, atol=ulps(64, 200.0), err_msg=name
            )


def test_an_array_without_nodes_is_the_same_at_every_node():
    """Fails if an absent axis is confused with the axis of the cells or positions."""
    built = table(**sums(chromatic=False))
    got = built.at([0.234, -0.057], 0.0)
    assert got.source.shape == (2,)
    np.testing.assert_allclose(got.source[0], field(0.234, -0.057, 1.0), rtol=1e-13)
    assert table(disk=None, cells=None).at([0.0, 0.0], 0.0).disk is None


def test_the_read_says_what_it_does_not_know():
    """Fails if a word is lost, spreads too far, or an edge of the table is not one.

    The lattice runs from -0.3 to 0.4 in x and from -0.2 to 0.3 in y, and can be read
    one step inside that.
    """
    words = np.zeros(LATTICE.shape, int)
    words[4, 6] = PIXEL_UNKNOWN
    words[1, 1] = SOURCE_LEFT_OUT
    bad = sums()["sky"]
    bad[1, 0, 0] = np.nan
    built = table(status=words, sky=bad)
    read = eqx.filter_jit(built.at)
    for place, diameter, status in (
        ((-0.05, 0.0), 0.0, SOURCE_LEFT_OUT),
        ((0.15, 0.05), 0.0, PIXEL_UNKNOWN),
        ((-0.2, -0.1), 0.0, SOURCE_LEFT_OUT | NONFINITE),
        ((0.0, 0.0), 0.03, 0),
        ((0.0, 0.0), 0.0301, SOURCE_UNKNOWN),
        ((-0.21, 0.0), 0.0, SOURCE_UNKNOWN | SOURCE_LEFT_OUT),
        ((0.31, 0.1), 0.0, SOURCE_UNKNOWN),
        ((0.1, 0.21), 0.0, SOURCE_UNKNOWN),
        ((np.nan, 0.0), 0.0, SOURCE_UNKNOWN),
    ):
        got = read(jnp.array(place), jnp.array(diameter))
        assert got.status & status == status, (place, diameter)
        if status == 0:
            assert got.status == 0
        assert np.isfinite(got.source).all()
    single = table(diameters=[0.01], star=sums()["star"][:, 1:2])
    assert single.at([0.1, 0.0], 0.01).status == 0
    assert single.at([0.1, 0.0], 0.011).status == SOURCE_UNKNOWN


def test_the_read_has_a_derivative_everywhere():
    """Fails if a derivative is wrong, jumps at a point, or is lost outside the table.

    A sine is used because the cubic is not exact for it. Across a point of the
    lattice the value and the slope have to be continuous.
    """
    x, y = map(np.asarray, LATTICE.coordinates())
    waves = (2 + np.sin(9 * x + 4 * y)) * np.array([1.0, 2.0]).reshape(2, 1, 1)
    built = table(source=waves)

    @jax.jit
    def read(place, diameter):
        got = built.at(place * 0.1, diameter * 0.01)
        return got.source, got.star

    check_grads(read, (jnp.array([1.3, 0.4]), 1.7), order=1, atol=1e-6, rtol=1e-6)
    slope = jax.jit(jax.jacfwd(read))
    left, right = (slope(jnp.array([1.0 + d, 0.4]), 1.0)[0] for d in (-1e-9, 1e-9))
    np.testing.assert_allclose(left, right, rtol=1e-6)
    ends = jax.jit(jax.jacrev(read, argnums=(0, 1)))
    for place, diameter in (([3.0, 2.0], 3.0), ([9.0, 0.0], 1.0), ([1.0, 0.0], 9.0)):
        for leaf in jax.tree.leaves(ends(jnp.array(place), diameter)):
            assert np.isfinite(leaf).all()
    # At an end of the table the slope is the one inside it, and not half of it.
    at_end, inside = (ends(jnp.array([p, 1.0]), 1.0)[0][0] for p in (3.0, 3.0 - 1e-9))
    np.testing.assert_allclose(at_end, inside, rtol=1e-6)


def test_halving_the_step_divides_the_error_by_eight():
    """Fails if the interpolation has a lower order than the docstring says."""

    def error(step):
        count = round(0.8 / step) + 1
        lattice = PixelGrid.regular((count, count), step, "arcsec", frame=FRAME)
        x, y = map(np.asarray, lattice.coordinates())
        waves = np.broadcast_to(2 + np.sin(9 * x + 4 * y), (2, *lattice.shape))
        zero = np.zeros((2, *lattice.shape))
        built = ApertureTable(
            lattice,
            [0.0],
            [550.0],
            source=waves,
            star=zero[:, None],
            sky=zero,
            charge=zero,
            read=zero,
            status=0,
            aperture=IdealCircle(0.7),
        )
        places = np.random.default_rng(0).uniform(-0.2, 0.2, (200, 2))
        got = jax.vmap(lambda place: built.at(place, 0.0).source[0])(places)
        return np.max(np.abs(got - 2 - np.sin(9 * places[:, 0] + 4 * places[:, 1])))

    assert 6 < error(0.1) / error(0.05) < 20


def line(values, step=0.1, diameters=(0.0,), leak=0.0):
    """A table with one row of sums along x, from two steps left of the axis."""
    values = jnp.asarray(values)
    count = values.shape[-1]
    lattice = PixelGrid.regular((5, count), step, "arcsec", center=(2, 2), frame=FRAME)
    zero = jnp.zeros((2, *lattice.shape))
    leak = jnp.broadcast_to(jnp.asarray(leak), (len(diameters),))
    return ApertureTable(
        lattice,
        diameters,
        [550.0],
        source=zero + values,
        star=zero[:, None] + leak[:, None, None],
        sky=zero,
        charge=zero,
        read=zero,
        status=0,
        aperture=IdealCircle(0.7),
    )


def test_no_read_is_negative():
    """Fails if a sum of light or noise can fall below zero between its points.

    Random tables, half of it zeros, with entries over ten decades. The value stays
    below the largest entry times the bound of the four numbers that it averages.
    """
    rng = np.random.default_rng(0)
    decades = 10.0 ** rng.uniform(-10, 0, (2, 12, 6, 8))
    sums_ = decades * rng.integers(0, 2, decades.shape)
    diameters = np.sort(rng.uniform(0.0, 0.03, 12))
    built = table(
        diameters=diameters, star=sums_, source=sums_[:, 0], disk=None, cells=None
    )
    places = rng.uniform((-0.2, -0.1), (0.3, 0.2), (4000, 2))
    spans = rng.uniform(diameters[0], diameters[-1], 4000)
    reads = jax.jit(jax.vmap(built.at))(places, spans)
    for value in (reads.source, reads.star):
        assert np.min(value) >= 0
        assert np.max(value) < 8
    assert not np.any(reads.status)


def test_a_read_near_a_deep_null_is_close_to_its_value():
    """Fails if the errors relative to the value are larger than the docstring says.

    The light grows as the fourth power of the distance from the null, and a star's leak
    as that of its diameter. The bounds are those measured, one digit up.
    """
    steps = np.arange(-2.0, 12.0)
    built = line(steps**4)
    read = jax.jit(jax.vmap(lambda x: built.at(jnp.stack([x, 0.0]), 0.0).source[0]))
    for first, bound in ((1, 0.26), (2, 0.035), (3, 0.011), (4, 0.005), (8, 0.001)):
        at = first + np.linspace(0, 1, 21)[1:-1]
        assert np.max(np.abs(read(jnp.asarray(at * 0.1)) / at**4 - 1)) < bound
    diameters = np.array([0.0, 0.01, 0.02, 0.03])
    built = line(steps**4, diameters=diameters, leak=diameters**4)
    for diameter in (0.003, 0.005, 0.017, 0.029):
        star = built.at([0.0, 0.0], diameter).star[0]
        np.testing.assert_allclose(star, diameter**4, rtol=1e-12)


def test_a_reduced_slope_is_the_same_on_both_sides():
    """Fails if the slope at a point is reduced in one of its two cells only.

    The entries fall and rise by decades, so that most slopes are reduced. The
    sides differ by the curvature over the distance between the two reads.
    """
    values = np.array([1.0, 10.0, 0.1, 0.0, 0.0, 3.0, 0.2, 8.0, 0.001, 5.0])
    built = line(values)
    slope = jax.jit(
        jax.vmap(jax.grad(lambda x: built.at([0.1 * x, 0.0], 0.0).source[0]))
    )
    points = np.arange(0.0, 6.0)
    left, right = (np.asarray(slope(points + side)) for side in (-1e-8, 1e-8))
    np.testing.assert_allclose(left, right, rtol=0, atol=1e-5)
    # The first point has the third value. At a zero the slope is zero.
    np.testing.assert_allclose(left[[0, 1, 2, 4]], [-0.3, 0.0, 0.0, 0.6], atol=1e-5)


def test_a_diameter_far_away_does_not_matter():
    """Fails if one noisy entry moves the leak of a star of quite another size."""
    diameters = np.linspace(0.0, 0.006, 13)
    leak = (diameters / 0.006) ** 4
    read = [
        line(np.ones(8), diameters=diameters, leak=values).at([0.0, 0.0], 0.0058)
        for values in (leak, np.where(np.arange(13) == 5, 1.5 * leak, leak))
    ]
    np.testing.assert_array_equal(read[0].star, read[1].star)


@pytest.mark.parametrize("name", ["source", "star", "read"])
def test_a_table_built_in_a_compiled_function_checks_its_axes(name):
    """Fails if a traced axis is not checked, or only a read of one array sees it."""
    parts = dict(sums(), status=0, aperture=Circular(0.7))

    @eqx.filter_jit
    def read(diameters, nodes):
        built = ApertureTable(LATTICE, diameters, nodes, **parts)
        return getattr(built.at(jnp.zeros(2), 0.0), name)

    good = jnp.asarray(DIAMETERS), jnp.asarray(NODES)
    assert np.all(np.isfinite(read(*good)))
    for bad in ([0.0, 0.01, 0.01], [0.0, 0.03, 0.01], [0.0, 0.01, np.nan]):
        with pytest.raises(RuntimeError, match="must increase"):
            jax.block_until_ready(read(jnp.array(bad), good[1]))
    with pytest.raises(RuntimeError, match="must be positive"):
        jax.block_until_ready(read(good[0], jnp.array([0.0, 550.0])))


@pytest.mark.parametrize(
    ("bad", "word"), [(np.nan, NONFINITE), (-1.0, INFEASIBLE_RATE)]
)
def test_a_value_that_is_no_sum_leaves_the_slopes_finite(bad, word):
    """Fails if a masked entry spoils a derivative of what is read beside it.

    A read that is unknown is masked after it, so its reverse slope still runs through
    the entry. The slope in the entries themselves has to be finite too, at zeros also.
    """
    parts = dict(sums(), status=0, aperture=Circular(0.7))
    source = parts.pop("source")
    source[0, 1, 2, 0] = bad

    @jax.jit
    def masked(place, source):
        got = ApertureTable(LATTICE, DIAMETERS, NODES, **parts, source=source)
        got = got.at(place, 0.0)
        return jnp.where(got.status == 0, jnp.sum(got.source), 0.0)

    place = jnp.array([0.0, 0.0])
    assert table(source=source).at(place, 0.0).status == word
    slopes = jax.grad(masked, argnums=(0, 1))(place, jnp.asarray(source))
    for slope in (*slopes, jax.jacfwd(masked)(place, jnp.asarray(source))):
        assert np.all(np.isfinite(slope))

    @jax.jit
    def total(values):
        return line(values).at([0.05, 0.0], 0.0).source[0]

    assert np.all(np.isfinite(jax.grad(total)(jnp.zeros(8))))
    entries = jnp.array([4.0, 1.0, 0.5, 2.0, 3.0, 5.0, 5.0, 5.0])
    check_grads(total, (entries,), order=1, atol=1e-6, rtol=1e-6)


def test_one_diameter_per_read():
    """Fails if a vector of diameters is multiplied into one answer."""
    with pytest.raises(ValueError, match="one number"):
        table().at([0.0, 0.0], [0.005, 0.015])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (dict(source=np.ones((2, 8, 6))), "source has shape"),
        (dict(source=np.ones((2, 6, 8, 3))), "source has shape"),
        (dict(star=np.ones((2, 6, 8))), "star has shape"),
        (dict(charge=np.ones((2, 6, 8, 2))), "charge has shape"),
        (dict(disk=np.ones((2, 6, 8, 3, 2))), "disk has shape"),
        (dict(cells=None), "together"),
        (dict(diameters=[0.0, 0.03, 0.01]), "increase"),
        (dict(diameters=[-0.1, 0.03, 0.05]), "increase"),
        (dict(nodes=[0.0, 550.0]), "nodes_nm"),
        (dict(aperture=HalfMaximum()), "Circular or an IdealCircle"),
        (dict(aperture=Circular(0.7, "peak")), "centered"),
        (dict(status=np.zeros((6, 8), bool)), "integer"),
    ],
)
def test_a_table_refuses_a_false_description(change, message):
    """Fails if arrays, axes or an aperture that contradict each other are stored."""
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


def test_an_ideal_circle_needs_an_area():
    """Fails if a circle of radius zero is accepted."""
    with pytest.raises(ValueError, match="radius_lod"):
        IdealCircle(0.0)
