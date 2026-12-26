"""Records of sampled light: status, axis names, band rules, modes and the pose."""

from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.precision import PrecisionError
from hwoutils.status import NONFINITE
from hwoutils.testing import ulps
from jax.test_util import check_grads
from numpy.polynomial import Legendre

from optixstuff import light
from optixstuff.grids import Image as Samples
from optixstuff.grids import Measure, PixelGrid, SkyOrientation, resample
from optixstuff.light import (
    BandRule,
    Image,
    Passband,
    Pose,
    Wavefront,
    as_passband,
)
from optixstuff.spectral import Band, Knots, Transmission

GRID = PixelGrid.regular((4, 5), 0.1, "arcsec")
BAND = Band(500.0, 560.0)


def _same(actual, expected, n_ops=8):
    """Compare at the roundoff of a sum of ``n_ops`` terms."""
    peak = np.max(np.abs(expected), initial=0.0)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=ulps(n_ops, peak))


def _random(shape, seed=0):
    """Values and status words, about half of them zero, on GRID."""
    rng = np.random.default_rng(seed)
    data = rng.normal(size=(*shape, *GRID.shape))
    words = rng.integers(0, 1 << 20, size=data.shape) * rng.integers(0, 2, data.shape)
    return data, words.astype(np.int32)


@vv.case("image-registration", "code-verification")
def test_an_image_must_say_what_is_known():
    """Fails if an image can be built without a status, or with a mask as one."""
    data = np.ones(GRID.shape, np.float32)
    with pytest.raises(TypeError, match="status"):
        Image(data=data, grid=GRID, axes=(), measure="total")
    for wrong in (None, np.ones(GRID.shape, bool), 0.0):
        with pytest.raises((TypeError, ValueError)):
            Image(data, wrong, GRID, (), "total")
    image = Image(data, 0, GRID, (), "total")
    assert image.data.dtype == jnp.float64
    assert image.status.dtype == jnp.int32
    assert image.status.shape == GRID.shape
    # A word keeps all its 32 bits, and one that has more is refused.
    top = Image(data, 1 << 31, GRID, (), "total")
    assert np.all(top.status == np.iinfo(np.int32).min)
    for wide in (1 << 32, -(1 << 31) - 1):
        with pytest.raises(ValueError, match="32 bits"):
            Image(data, wide, GRID, (), "total")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (dict(axes=("source", "nodes")), "not names of axes"),
        (dict(axes=("node",)), "one name per axis"),
        (dict(axes=("node", "node")), "repeat"),
        (dict(axes=("source", "node"), data=np.ones((2, 5, 4))), "grid's shape"),
        (dict(measure="integral"), "measure"),
        (dict(cutoff=1.0), "only a density"),
        (dict(measure="density", cutoff=0.0), "positive"),
        (dict(status=np.zeros((2, *GRID.shape), int)), "broadcast|Incompatible"),
    ],
)
def test_an_image_refuses_a_false_description(change, message):
    """Fails if an unnamed axis, a wrong measure or a cutoff of totals is accepted."""
    parts = dict(
        data=np.ones((2, 3, *GRID.shape)),
        status=0,
        grid=GRID,
        axes=("source", "node"),
        measure="total",
    )
    Image(**parts)
    with pytest.raises(ValueError, match=message):
        Image(**{**parts, **change})


def test_an_image_refuses_a_traced_grid():
    """Fails if a traced pitch or roll leaves its transformation as static data."""

    def draw(step, roll_deg):
        sky = SkyOrientation(roll_deg)
        grid = PixelGrid.regular(GRID.shape, step, "arcsec", orientation=sky)
        return Image(jnp.ones(GRID.shape), 0, grid, (), "total")

    assert draw(0.1, 27.0).grid.orientation.pa_y_deg == 27.0
    with pytest.raises(ValueError, match="not traced"):
        jax.vmap(lambda step: draw(step, 27.0))(jnp.array([0.1, 0.2]))
    with pytest.raises(ValueError, match="not traced"):
        jax.vmap(lambda roll: draw(0.1, roll))(jnp.array([27.0, 67.0]))


def test_the_two_kinds_of_status():
    """Fails if a left-out source stops a read, or an unnamed bit has no kind."""
    words = [light.SOURCE_UNKNOWN, light.PIXEL_UNKNOWN, light.SOURCE_LEFT_OUT]
    np.testing.assert_array_equal(
        light.is_unknown(jnp.array([0, *words])), [0, 1, 1, 0]
    )
    np.testing.assert_array_equal(
        light.is_left_out(jnp.array([0, *words])), [0, 0, 0, 1]
    )
    every = jnp.left_shift(jnp.int32(1), jnp.arange(32, dtype=jnp.int32))
    unknown, left_out = light.is_unknown(every), light.is_left_out(every)
    np.testing.assert_array_equal(unknown, ~left_out)
    assert np.flatnonzero(left_out).tolist() == list(range(16, 24))
    # Both kinds in one word stay readable.
    both = light.PIXEL_UNKNOWN | light.SOURCE_LEFT_OUT
    assert light.is_unknown(both) and light.is_left_out(both)


@vv.case("image-registration", "code-verification")
@pytest.mark.parametrize("run", ["plain", "compiled", "mapped"])
def test_sums_match_dense_ones_and_keep_every_status(run):
    """Every operation against numpy sums and bitwise or, in three ways of running.

    Fails if a sum runs along the wrong axis, a word is dropped, added instead
    of combined, or hidden by a weight of zero.
    """
    batch = 3
    a, a_words = _random((batch, 2, 4), 0)
    b, b_words = _random((batch, 2, 4), 1)
    w_node, w_component = np.array([0.5, 0.0, -2.0, 3.0]), np.array([1.5, 4.0])

    def reads(a, a_words, b, b_words):
        axes = ("component", "node")
        first = Image(a, a_words, GRID, axes, "density", 2.0)
        second = Image(b, b_words, GRID, axes, "density", 2.0)
        return (
            first + second,
            first.weigh("node", w_node),
            first.weigh("component", w_component),
            first.weigh("exposure", w_node),
            (first + second).weigh("node", w_node).weigh("component", w_component),
        )

    parts = (a, a_words, b, b_words)
    if run == "mapped":
        got = jax.vmap(reads)(*parts)
    else:
        fn = eqx.filter_jit(reads) if run == "compiled" else reads
        rows = [fn(*(x[i] for x in parts)) for i in range(batch)]
        got = jax.tree.map(lambda *x: jnp.stack(x), *rows)

    either = np.bitwise_or.reduce
    expected = [
        (a + b, a_words | b_words, ("component", "node")),
        (np.einsum("ecnij,n->ecij", a, w_node), either(a_words, 2), ("component",)),
        (np.einsum("ecnij,c->enij", a, w_component), either(a_words, 1), ("node",)),
        (a * w_node.sum(), a_words, ("component", "node")),
        (
            np.einsum("ecnij,n,c->eij", a + b, w_node, w_component),
            either(a_words | b_words, (1, 2)),
            (),
        ),
    ]
    for image, (data, words, axes) in zip(got, expected, strict=True):
        assert image.axes == axes
        assert (image.measure, image.cutoff) == ("density", 2.0)
        _same(image.data, data, 32)
        np.testing.assert_array_equal(image.status, words)


@vv.case("image-registration", "code-verification")
def test_names_stay_true_under_vmap():
    """Fails if a mapped axis takes a name from an axis that has one.

    The three axis lengths differ, so a sum along the wrong one has another shape.
    """
    data, words = _random((2, 3, 4))
    weights = np.array([1.0, 2.0, 3.0, 4.0])

    def one(data, words):
        return Image(data, words, GRID, ("node",), "total")

    twice = jax.vmap(jax.vmap(one))(data, words)
    assert twice.axes == ("node",)
    outside = twice.weigh("node", weights)
    inside = jax.vmap(jax.vmap(lambda *x: one(*x).weigh("node", weights)))(data, words)
    for image in (outside, inside):
        assert image.axes == ()
        _same(image.data, np.einsum("epnij,n->epij", data, weights))
        np.testing.assert_array_equal(image.status, np.bitwise_or.reduce(words, 2))
    # A batch adds to an image without one.
    shifted = twice + one(data[0, 0], words[0, 0])
    _same(shifted.data, data + data[0, 0])
    np.testing.assert_array_equal(shifted.status, words | words[0, 0])

    # The caller names the mapped axes, and drops a name before mapping over it.
    named = replace(twice, axes=("exposure", "source", "node"))
    _same(
        named.weigh("source", weights[:3]).data,
        np.einsum("epnij,p->enij", data, [1, 2, 3]),
    )

    def drop(image):
        return replace(image, axes=image.axes[1:]).weigh("node", weights)

    _same(jax.vmap(drop)(named).data, np.einsum("epnij,n->epij", data, weights))
    # A name whose axis was mapped away is refused in both branches and in a sum.
    for read in (
        lambda image: image.weigh("node", weights),
        lambda image: image.weigh("mode", weights),
        lambda image: image + image,
    ):
        with pytest.raises(ValueError, match="mapped away"):
            jax.vmap(read)(named)


@vv.case("image-registration", "code-verification")
def test_sources_and_nodes_of_equal_number_keep_their_words():
    """Two sources at two nodes, with one bad entry: the second node of the first.

    The lengths are equal, so only the names can tell the axes apart. The sums
    over nodes are 1 + 2 x 2 and 10 + 2 x 20. Fails if the documented way to
    map over sources, or over a named axis, puts a word on the wrong sum.
    """
    grid = PixelGrid.regular((1, 1), 0.1, "arcsec")
    values = jnp.array([[1.0, 2.0], [10.0, 20.0]])[..., None, None]
    words = jnp.array([[0, light.PIXEL_UNKNOWN], [0, 0]])[..., None, None]

    @jax.jit
    def stack(values, words):
        one = jax.vmap(lambda v, w: Image(v, w, grid, ("node",), "total"))
        images = one(values, words)
        return replace(images, axes=("source", *images.axes))

    def check(image, axes, data, bad):
        assert image.axes == axes
        np.testing.assert_array_equal(image.data[..., 0, 0], data)
        np.testing.assert_array_equal(light.is_unknown(image.status[..., 0, 0]), bad)

    images, weights = stack(values, words), jnp.array([1.0, 2.0])
    check(images.weigh("node", weights), ("source",), [5, 50], [True, False])
    check(images.weigh("source", weights), ("node",), [21, 42], [False, True])

    def over_nodes(image):
        return replace(image, axes=("source",)).weigh("source", weights)

    mapped = jax.vmap(over_nodes, in_axes=1)(images)
    named = replace(mapped, axes=("node",))
    check(named, ("node",), [21, 42], [False, True])


@vv.case("image-registration", "code-verification")
@pytest.mark.parametrize("wrap", [lambda f: f, jax.jit], ids=["plain", "compiled"])
def test_a_value_that_is_not_finite_is_never_called_known(wrap):
    """Fails if NaN or infinity leaves an operation with a clean word, or is replaced.

    The bad value comes from the data, from a weight and from an overflow, in
    the constructor, both branches of weigh and a sum. Other bits stay.
    """
    data = np.ones((2, *GRID.shape))
    data[0, 1, 2], data[0, 2, 3] = np.nan, np.inf
    word, large = light.SOURCE_LEFT_OUT, np.finfo(float).max

    @wrap
    def build(data, weights, scale):
        image = Image(data, word, GRID, ("node",), "total")
        whole = Image(
            scale * jnp.ones((2, *GRID.shape)), word, GRID, ("node",), "total"
        )
        return {
            "built": image,
            "summed": image.weigh("node", jnp.array([0.0, 1.0])),
            "scaled": image.weigh("mode", jnp.array([0.0, 1.0])),
            "added": image + whole,
            "bad weight, summed": whole.weigh("node", weights),
            "bad weight, scaled": whole.weigh("mode", weights),
            "overflow": whole + whole,
        }

    images = build(data, jnp.array([1.0, np.nan]), large)
    for name, image in images.items():
        values, words = np.asarray(image.data), np.asarray(image.status)
        bad = ~np.isfinite(values)
        assert bad.any(), name
        np.testing.assert_array_equal(words, np.where(bad, word | NONFINITE, word))
    assert np.isnan(images["built"].data[0, 1, 2])
    assert (~np.isfinite(images["summed"].data)).sum() == 2


def test_sums_refuse_what_would_make_the_image_false():
    """Fails if unequal images add, or weights of a wrong length broadcast."""
    image = Image(np.ones((3, *GRID.shape)), 0, GRID, ("node",), "density", 2.0)
    moved = PixelGrid.regular(GRID.shape, 0.1, "arcsec", center=(0.0, 0.0))
    others = {
        "axes": replace(image, axes=("source",)),
        "measure": replace(image, measure="total", cutoff=None),
        "cutoff": replace(image, cutoff=3.0),
        "grids": replace(image, grid=moved),
        "named axes": Image(
            np.ones((1, *GRID.shape)), 0, GRID, ("node",), "density", 2.0
        ),
    }
    for message, other in others.items():
        with pytest.raises(ValueError, match=message):
            image + other
    with pytest.raises(TypeError):
        image + 1.0
    for wrong in (np.ones(1), np.ones(4)):
        with pytest.raises(ValueError, match="weights for 3"):
            image.weigh("node", wrong)
    with pytest.raises(ValueError, match="not names of axes"):
        image.weigh("nodes", np.ones(3))
    with pytest.raises(ValueError, match="one axis"):
        image.weigh("node", 2.0)
    for axis in ("node", "mode"):
        with pytest.raises(TypeError, match="complex"):
            image.weigh(axis, np.ones(3) * 1j)
    # Narrow weights widen before they are summed, whether the axis is there or not.
    narrow = np.array([1.0, 1e-8, -1.0], np.float32)
    present, absent = (image.weigh(axis, narrow) for axis in ("node", "mode"))
    _same(present.data, absent.data[0])
    assert np.all(present.data > 0)


@vv.case("image-registration", "code-verification")
def test_components_of_a_small_scene_sum_by_name():
    """Star, two planets and sky over three nodes against one dense sum.

    One planet lies beyond the data of the optics: the pixels near it are
    unknown and the whole image reports it. Fails if the flux of a component
    meets the spot of another, or if either report is lost on the way.
    """
    rule = BandRule.from_band(BAND, order=3)
    offsets = np.array([[0.0, 0.0], [0.1, -0.1], [0.2, 0.1]])
    flux = np.array([[5.0, 6.0, 7.0], [0.5, 0.4, 0.3], [0.2, 0.2, 0.1]])
    sky = np.array([0.01, 0.02, 0.03])
    reach = 0.15
    x, y = map(np.asarray, GRID.coordinates())

    def spot(offset, nm, xp):
        square = (x - offset[0]) ** 2 + (y - offset[1]) ** 2
        return xp.exp(-square / (2 * (1e-4 * nm) ** 2))

    def columns(offset):
        data = jax.vmap(lambda nm: spot(offset, nm, jnp))(rule.nodes_nm)
        placed = jnp.max(jnp.abs(offset)) < reach
        near = jnp.hypot(x - offset[0], y - offset[1]) < 0.12
        words = jnp.where(near, light.SOURCE_UNKNOWN, 0) | light.SOURCE_LEFT_OUT
        return Image(
            data * placed, jnp.where(placed, 0, words), GRID, ("node",), "total"
        )

    @jax.jit
    def expected(offsets, flux, sky):
        one = jax.vmap(lambda o, f: columns(o).weigh("node", rule.weights_nm * f))
        sources = replace(one(offsets, flux), axes=("source",))
        flat = Image(jnp.ones(GRID.shape), 0, GRID, (), "total")
        lit = flat.weigh("node", rule.weights_nm * sky)
        return sources.weigh("source", jnp.ones(len(offsets))) + lit

    image = expected(offsets, flux, sky)
    nodes, weights = np.asarray(rule.nodes_nm), np.asarray(rule.weights_nm)
    dense = np.zeros(GRID.shape)
    for q in range(3):
        lit = [flux[s, q] * spot(offsets[s], nodes[q], np) for s in range(2)]
        dense += weights[q] * (sky[q] + sum(lit))
    _same(image.data, dense, 32)
    near = np.hypot(x - 0.2, y - 0.1) < 0.12
    assert 0 < near.sum() < near.size
    np.testing.assert_array_equal(light.is_unknown(image.status), near)
    assert np.all(light.is_left_out(image.status))


@vv.case("image-registration", "code-verification")
def test_an_image_can_be_a_carry_and_is_differentiated_through():
    """Fails if a sum in a scan changes structure, or status blocks a derivative."""
    data, words = _random((4,))

    def total(weights):
        def add(image, row):
            values, word, weight = row
            return image + Image(weight * values, word, GRID, (), "total"), None

        dark = Image(jnp.zeros(GRID.shape), 0, GRID, (), "total")
        return jax.lax.scan(add, dark, (data, words, weights))[0]

    weights = jnp.array([0.3, -1.0, 2.0, 0.1])
    image = total(weights)
    _same(image.data, np.einsum("nij,n->ij", data, weights))
    np.testing.assert_array_equal(image.status, np.bitwise_or.reduce(words, 0))

    def weighed(weights):
        return Image(data, words, GRID, ("node",), "total").weigh("node", weights)

    check_grads(lambda w: weighed(w**2).data, (weights,), order=2, eps=1e-4)


@vv.case("spectral-quadrature", "code-verification")
@pytest.mark.parametrize("breaks", [(), (512.0, 530.0)])
def test_coarse_keeps_the_sums_of_its_rule(breaks):
    """Sums of Legendre polynomials over the whole band, for every size of the rule.

    Up to degree 2n - 1 they equal those of the full rule to roundoff, and the
    next one does not. Fails if the claimed degree is too high, a node leaves
    the band, or a size up to the full one is refused.
    """
    rule = BandRule.from_band(BAND, order=4, breaks_nm=breaks)
    size, roundoff = rule.nodes_nm.size, ulps(64, BAND.width_nm)

    def sums(rule, degree):
        scaled = (np.asarray(rule.nodes_nm) - 530.0) / 30.0
        return np.asarray(rule.weights_nm) @ np.polynomial.legendre.legvander(
            scaled, degree
        )

    for n in range(1, size + 1):
        coarse = rule.coarse(n)
        assert coarse.nodes_nm.size == n
        kept, own = sums(rule, 2 * n), sums(coarse, 2 * n)
        np.testing.assert_allclose(own[:-1], kept[:-1], rtol=0, atol=roundoff)
        if n < size:
            assert abs(own[-1] - kept[-1]) > 1e6 * roundoff
    assert coarse is rule


@vv.case("spectral-quadrature", "code-verification")
def test_coarse_misses_an_integrand_that_jumps():
    """The error of a coarse rule on a step at each break, against closed forms.

    The full rule is exact. The coarse error is far above roundoff, and it is
    bounded: a Gauss rule misplaces at most the weight of one node at a jump
    (the Chebyshev-Markov-Stieltjes inequality). Fails if the full rule loses its
    breaks, or a coarse rule passes for an exact one.
    """
    rule = BandRule.from_band(BAND, order=4, breaks_nm=(512.0, 530.0))
    exact = 1.0 * 12 - 3.0 * 18 + 0.5 * 30

    def integral(rule):
        nodes, weights = np.asarray(rule.nodes_nm), np.asarray(rule.weights_nm)
        steps = np.array([1.0, -3.0, 0.5])[np.searchsorted([512.0, 530.0], nodes)]
        return steps @ weights, weights.max()

    assert abs(integral(rule)[0] - exact) <= ulps(64, 81.0)
    for n in (2, 4, 7):
        value, widest = integral(rule.coarse(n))
        assert 0.1 < abs(value - exact) < (4.0 + 3.5) * widest


def test_coarse_of_a_rule_with_nodes_on_the_band_edges():
    """Fails if a node at an edge is moved, or a coarse one lands outside.

    The trapezoid rule is the case with weight on both edges. Two nodes match
    its sums of 1, x, x^2 and x^3 over the band scaled to -1 to 1: for five
    nodes the second moment is 3/8 of the width and the odd ones vanish.
    """
    nodes = np.linspace(BAND.low_nm, BAND.high_nm, 5)
    rule = BandRule(nodes, 15.0 * np.array([0.5, 1, 1, 1, 0.5]), BAND)
    coarse = rule.coarse(2)
    _same(coarse.nodes_nm, 530.0 + 30.0 * np.sqrt(0.375) * np.array([-1, 1]))
    _same(coarse.weights_nm, np.array([30.0, 30.0]))
    for n in range(1, 5):
        assert rule.coarse(n).nodes_nm.size == n


def test_a_rule_holds_fixed_numbers():
    """Fails if a compiled function sees traced nodes, or takes one rule for another.

    An equal rule built again shares the program. A traced node is refused.
    """
    traces = []

    @eqx.filter_jit
    def few(rule):
        coarse = rule.coarse(3)
        traces.append(coarse)
        return coarse, jnp.sum(rule.weights_nm)

    for order in (4, 4, 3):
        rule = BandRule.from_band(BAND, order=order, breaks_nm=(512.0,))
        coarse, width = few(rule)
        assert coarse == rule.coarse(3) and jax.tree.leaves(coarse) == []
        _same(width, 60.0)
    assert len(traces) == 2 and traces[0] != traces[1]
    with pytest.raises(TypeError, match="concrete"):
        jax.jit(lambda nm: BandRule(nm, [60.0], BAND).nodes_nm)(jnp.array([530.0]))


def test_a_subset_keeps_whole_nodes_and_the_whole_weight():
    """Fails if a node is moved by one bit, is not the one nearest the mean, or repeats.

    An optic may look its maps up by the exact wavelength.
    """
    nodes = np.array([501.0, 503.0, 510.0, 520.0, 535.0, 537.0, 558.0])
    weights = np.array([1.0, 1.0, 13.0, 15.0, 13.0, 2.0, 15.0])
    rule = BandRule(nodes, weights, BAND)
    for n, places, totals in (
        (1, [4], [60.0]),
        (2, [2, 5], [30.0, 30.0]),
        (3, [2, 3, 6], [15.0, 28.0, 17.0]),
    ):
        few = rule.subset(n)
        np.testing.assert_array_equal(few.nodes_nm, nodes[places])
        _same(few.weights_nm, np.array(totals))
    np.testing.assert_array_equal(rule.subset(7).nodes_nm, nodes)
    # Fails if runs of zero weight lose a constant or divide by zero.
    sparse = BandRule(nodes, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 60.0], BAND)
    for few in (sparse.subset(3), sparse.coarse(3)):
        _same(few.condense(np.ones(7)), np.ones(3))
        _same(few.weights_nm @ few.condense(nodes), 60.0 * nodes[-1])


def test_a_rule_keeps_its_pieces():
    """Fails if a layout is lost, or reaches a rule with other nodes."""
    rule = BandRule.from_band(BAND, order=2, breaks_nm=(512.0, 530.0))
    assert rule.pieces == ((500.0, 512.0, 2), (512.0, 530.0, 2), (530.0, 560.0, 2))
    assert BandRule(rule.nodes_nm, rule.weights_nm, BAND).pieces is None
    assert rule.coarse(6).pieces == rule.subset(6).pieces == rule.pieces
    assert rule.coarse(3).pieces is None and rule.subset(3).pieces is None


@vv.case("spectral-quadrature", "code-verification")
@pytest.mark.parametrize("run", ["plain", "compiled", "mapped"])
def test_a_condensed_spectrum_keeps_its_sums(run):
    """A random spectrum on 68 nodes with breaks, against the sums of the full rule.

    They agree for polynomials of degree n - 1 after ``coarse``, and for a constant
    after ``subset``, and the next degree does not. Fails if a share goes to the wrong
    node, has the wrong sign, or grows where nodes crowd at the breaks.
    """
    rng = np.random.default_rng(0)
    rule = BandRule.from_band(BAND, order=4, breaks_nm=rng.uniform(501, 559, 16))
    assert rule.nodes_nm.size == 68
    spectra = rng.uniform(0.0, 1.0, (3, 68))

    def sums(rule, values, degree):
        scaled = (rule.nodes_nm - 530.0) / 30.0
        powers = np.polynomial.legendre.legvander(np.asarray(scaled), degree)
        return np.asarray(values * rule.weights_nm) @ powers

    def condense(few):
        if run == "mapped":
            return jax.vmap(few.condense)(spectra)
        call = lambda rule, values: rule.condense(values, axis=1)  # noqa: E731
        return (eqx.filter_jit(call) if run == "compiled" else call)(few, spectra)

    for n in (1, 4, 7, 17):
        for few, degree in ((rule.coarse(n), n - 1), (rule.subset(n), 0)):
            assert np.sum(np.abs(few._held_shares), axis=1).max() < 3
            own = sums(few, condense(few), degree + 1)
            full = sums(rule, spectra, degree + 1)
            _same(own[:, : degree + 1], full[:, : degree + 1], 256)
            assert np.max(np.abs(own[:, -1] - full[:, -1])) > 1e-9
            _same(few.condense(np.ones(68)), np.ones(n), 64)
    # A coarse rule of a coarse rule condenses from the full one.
    twice, once = rule.coarse(7).coarse(3), rule.coarse(3)
    _same(twice.condense(spectra, axis=1), once.condense(spectra, axis=1), 64)
    chained = rule.subset(17).subset(4)
    _same(sums(chained, chained.condense(spectra, 1), 0), sums(rule, spectra, 0), 64)
    np.testing.assert_array_equal(rule.condense(spectra, axis=-1), spectra)
    for few in (rule, rule.coarse(4)):
        with pytest.raises(ValueError, match="68 nodes of the full rule"):
            few.condense(spectra)


def test_a_rule_integrates_over_its_own_band_only():
    """Fails if a throughput hides in the weights, or coarse adds nodes."""
    rule = BandRule.from_band(BAND, order=2, breaks_nm=(512.0,))
    for n in (0, 5):
        for fewer in (rule.coarse, rule.subset):
            with pytest.raises(ValueError, match="from 1 to 4"):
                fewer(n)
    with pytest.raises(TypeError):
        rule.coarse(1.5)
    with pytest.raises(ValueError, match="positive width"):
        BandRule([500.0], [0.0], Band(500.0, 500.0))
    with pytest.raises(ValueError, match="throughput"):
        BandRule(rule.nodes_nm, 0.4 * rule.weights_nm, BAND)
    beside = np.concatenate([[BAND.low_nm - 5e-5], rule.nodes_nm[1:]])
    for nodes in (rule.nodes_nm + 60.0, rule.nodes_nm[::-1], beside):
        with pytest.raises(ValueError, match="inside the band"):
            BandRule(nodes, rule.weights_nm, BAND)
    with pytest.raises(ValueError, match="shape"):
        BandRule(rule.nodes_nm, 60.0, BAND)


@vv.case("image-registration", "code-verification")
def test_modes_are_matched_by_name():
    """Fails if a mode meets another's shape, or its row of the spread.

    The optic sums three mode maps in its own order. The reference reads the
    coefficients from dictionaries, for one wavefront and for a mapped stack.
    """
    names, own = ("focus", "tilt", "coma"), ("tilt", "coma", "focus")
    maps = dict(zip(own, np.random.default_rng(0).normal(size=(3, 4, 5)), strict=True))
    basis = jnp.stack([maps[name] for name in own])
    mean = np.array([[1.0, 20.0, 300.0], [2.0, 30.0, 400.0]])
    spread = np.arange(1.0, 7.0).reshape(3, 2)

    def surface(mean, z, nm):
        seen = Wavefront(names, mean, spread).match(own)
        assert seen.names == own
        coefficients = seen.mean_nm + seen.spread_nm @ z
        return jnp.tensordot(coefficients, basis, axes=1) / nm

    z, nodes = np.array([0.5, -2.0]), np.array([500.0, 560.0, 600.0])
    over_nodes = jax.vmap(surface, in_axes=(None, None, 0))
    got = jax.jit(jax.vmap(over_nodes, in_axes=(0, None, None)))(mean, z, nodes)
    moved = mean + spread @ z
    dense = sum(np.multiply.outer(moved[:, i], maps[n]) for i, n in enumerate(names))
    _same(got, dense[:, None] / nodes[None, :, None, None], 32)
    check_grads(lambda m: surface(m, z, 5.0), (mean[0] / 100,), order=1, eps=1e-4)
    assert Wavefront(names, mean[0]).match(own).spread_nm is None


def test_wavefronts_with_other_modes_add():
    """Fails if a mode that one of them lacks is lost, or the scatter is correlated.

    A command to two modes and a drift in two, one of them the same.
    """
    command = Wavefront(("tilt", "focus"), [1.0, 2.0])
    drift = Wavefront(("focus", "coma"), [30.0, 40.0], [[3.0], [4.0]])
    both = command + drift
    assert both.names == ("tilt", "focus", "coma")
    np.testing.assert_array_equal(both.mean_nm, [1.0, 32.0, 40.0])
    np.testing.assert_array_equal(both.spread_nm, [[0.0], [3.0], [4.0]])
    assert (command + command).spread_nm is None
    twice = drift + drift
    np.testing.assert_array_equal(twice.spread_nm, [[3.0, 3.0], [4.0, 4.0]])


def test_a_wavefront_the_optic_does_not_know_is_refused():
    """Fails if an unknown or repeated mode is dropped, or a missing one is not zero."""
    seen = Wavefront(("tilt", "focus"), [1.0, 2.0], [[3.0], [4.0]])
    padded = seen.match(("focus", "coma", "tilt"))
    np.testing.assert_array_equal(padded.mean_nm, [2.0, 0.0, 1.0])
    np.testing.assert_array_equal(padded.spread_nm, [[4.0], [0.0], [3.0]])
    with pytest.raises(ValueError, match=r"modes \['focus'\], and the optic has"):
        seen.match(("tilt",))
    with pytest.raises(ValueError, match="repeat"):
        seen.match(("tilt", "focus", "tilt"))
    with pytest.raises(ValueError, match="mean_nm"):
        Wavefront(("tilt", "focus"), [1.0])
    with pytest.raises(ValueError, match="spread_nm"):
        Wavefront(("tilt", "focus"), [1.0, 2.0], [1.0, 2.0])


@vv.case("image-registration", "code-verification")
def test_a_pose_moves_the_image_towards_its_shift():
    """Sign anchor: a spot at (0.1, 0) moved by (0.2, -0.1) lands at (0.3, -0.1).

    Read with the shift in pixels that every present read takes, on a grid with
    another pitch than one. Fails if the sign, the axis order or the unit of the
    shift differs from theirs.
    """
    grid = PixelGrid.regular((7, 9), 0.1, "arcsec")
    spot = np.zeros(grid.shape)
    spot[3, 5] = 1.0
    samples = Samples(spot, grid, (), Measure.integral(), "photon")

    @jax.jit
    def read(pose):
        shift = grid.shift_to_pixels(pose.shift_arcsec)
        return resample(samples, grid, shift_xy_px=shift).data

    moved = np.asarray(read(Pose([0.2, -0.1])))
    assert np.unravel_index(moved.argmax(), grid.shape) == (2, 7)
    x, y = grid.pixel_to_unit(7, 2)
    _same(jnp.stack([x, y]), np.array([0.3, -0.1]))
    with pytest.raises(ValueError, match="shape"):
        Pose([0.2])


def test_the_records_refuse_a_process_without_64_bits():
    """Fails if a record is built in 32 bits where 64-bit values do not exist."""
    builders = (
        lambda: Image(np.ones(GRID.shape), 0, GRID, (), "total"),
        lambda: BandRule([530.0], [60.0], BAND),
        lambda: Wavefront(("tilt",), [1.0]),
        lambda: Pose([0.0, 0.0]),
    )
    for build in builders:
        build()
        with jax.enable_x64(False), pytest.raises(PrecisionError, match="float64"):
            build()


@pytest.mark.parametrize(("n", "cycles"), [(2, 0.56), (4, 1.5), (10, 4.4)])
def test_a_rule_holds_the_ring_that_it_says(n, cycles):
    """Fails if held_lod promises a separation at which the nodes are wrong.

    A ring at ``s`` lambda/D slides by ``s * center * (1/low - 1/high)`` of its periods
    across a band. A cosine with that many periods, at its worst phase, integrates with
    n Gauss nodes to 3.5 percent; with a fifth more periods it does not.
    """
    rule = BandRule.from_band(BAND, order=n)
    per_lod = BAND.center_nm * (1 / BAND.low_nm - 1 / BAND.high_nm)
    np.testing.assert_allclose(rule.held_lod() * per_lod, cycles, rtol=0.03)

    def error(periods):
        x = (rule.nodes_nm - BAND.center_nm) / (BAND.high_nm - BAND.low_nm)
        w = rule.weights_nm / rule.weights_nm.sum()
        k = 2 * np.pi * periods
        got = w @ np.cos(k * x)
        return abs(got - np.sinc(periods))

    assert error(rule.held_lod() * per_lod) < 0.036
    assert error(1.3 * rule.held_lod() * per_lod) > 0.036
    # Bare nodes hold what they are found to hold: these of the same number, less.
    ends, weights = np.linspace(500.0, 560.0, n), np.full(n, 60.0 / (n - 1))
    weights[[0, -1]] /= 2
    rule, gauss = BandRule(ends, weights, BAND), rule
    assert error(rule.held_lod() * per_lod) < 0.036
    assert 0 < rule.held_lod() < 0.8 * gauss.held_lod()
    assert BandRule(gauss.nodes_nm, gauss.weights_nm, BAND).held_lod() > (
        0.9 * gauss.held_lod()
    )


def test_only_a_rule_that_left_the_number_open_gets_nodes():
    """Fails if nodes that a caller chose change, or an open rule does not reach."""
    breaks = [520.0]
    free = BandRule.from_band(BAND, breaks_nm=breaks)
    far = free.reaching(60.0)
    assert far.held_lod() >= 60.0 > free.held_lod()
    assert [p[:2] for p in far.pieces] == [p[:2] for p in free.pieces]
    _same(far.weights_nm.sum(), free.weights_nm.sum())
    assert not far.open
    assert free.reaching(1.0).nodes_nm.size == free.nodes_nm.size
    for said in (
        BandRule.from_band(BAND, order=4),
        BandRule.from_band(BAND, field_lod=3),
    ):
        assert said.reaching(60.0) is said
    # No number of nodes reaches this, and the search would not end.
    with pytest.raises(ValueError, match="separation_lod"):
        free.reaching(np.inf)


CURVE_NM = np.linspace(490.0, 570.0, 161)
"""Knots of a filter with structure, half a nm apart, beyond the band on both sides."""
SPECTRUM_NM = np.linspace(499.0, 561.0, 300)


def _curve(moved=0.0):
    """A filter with ripples that is dark in its middle, at its knots."""
    x = (CURVE_NM - moved - 530.0) / 30.0
    return np.where(abs(x) < 0.95, 1 + 0.3 * np.sin(25 * x), 0) * (abs(x) > 0.2)


def _whole(passed, spectrum, image):
    """The integral of three functions of wavelength, on cells between all knots."""
    edges = np.unique([500.0, 560.0, *CURVE_NM, *SPECTRUM_NM])
    edges = edges[(edges >= 500.0) & (edges <= 560.0)]
    unit, weight = np.polynomial.legendre.leggauss(10)
    half = np.diff(edges)[:, None] / 2
    x = edges[:-1, None] + half * (unit + 1)
    light = np.interp(x, CURVE_NM, passed) * np.interp(x, SPECTRUM_NM, spectrum)
    return np.sum(half * weight * light * image(x))


@vv.case("spectral-quadrature", "code-verification")
@pytest.mark.parametrize(("order", "breaks_nm"), [(3, ()), (12, ()), (3, (512, 531))])
def test_a_passband_keeps_the_light_of_spectrum_and_filter(order, breaks_nm):
    """Every polynomial below the order keeps its sum, with a slope for every value.

    The spectrum has lines and the filter ripples, and it is dark in the middle, over
    a whole piece in the last case. It has also moved by 4 nm since the nodes were
    placed. The slope in one value of the filter is the light under its two flanks,
    whatever the nodes. The allowance is what a parabola leaves of the polynomial of
    twelve nodes over a cell.
    """
    rng = np.random.default_rng(0)
    spectrum = 1 - 0.9 * (rng.random(300) > 0.7)
    rule = BandRule.from_band(BAND, order=order, breaks_nm=breaks_nm)
    rule = rule.following(CURVE_NM, _curve())

    @jax.jit
    def light(passed, powers):
        curve = Transmission(CURVE_NM, passed)
        seen = Passband(rule, curve, CURVE_NM)
        flux = seen.moments(
            lambda nm: jnp.interp(nm, SPECTRUM_NM, spectrum), SPECTRUM_NM, 1
        )
        return powers @ (seen.weights_nm * seen.response * flux), seen.response

    images = [Legendre.basis(d, domain=[500.0, 560.0]) for d in range(order)]
    powers = np.stack([image(rule.nodes_nm) for image in images])
    for passed in (_curve(), _curve(4.0)):
        got, response = light(passed, powers)
        want = [_whole(passed, spectrum, image) for image in images]
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-9 * want[0])
        flat = _whole(passed, np.ones(300), images[0])
        np.testing.assert_allclose(rule.weights_nm @ response, flat, rtol=1e-12)
    # The filter is dark at some of these knots, and light can still appear there.
    slope = jax.grad(lambda passed: light(passed, powers)[0][0])(_curve())
    for i in (30, 80, 121):
        one = _whole(np.eye(1, 161, i)[0], spectrum, images[0])
        np.testing.assert_allclose(slope[i], one, rtol=1e-9)


def test_a_filter_around_a_change_of_sign_gives_no_number():
    """Fails if the light that a node loses to opposite signs is taken as none.

    The polynomial of the first node is odd about the second one. A symmetric triangle
    there leaves nothing of a flat spectrum, but something of one with a slope.
    """
    rule = BandRule.from_band(BAND, order=2)
    center = rule.nodes_nm[1]
    knots = [center - 10, center, center + 10]
    seen = Passband(rule, Transmission(knots, [0.0, 1.0, 0.0]), knots)
    found = seen.moments(lambda nm: 1 + (nm - center) / 100, degree=1)
    assert np.isnan(found).any()


def test_a_steep_filter_and_a_faint_wing_keep_their_light():
    """Fails if a filter gets the rule of a flatter one, or a wing at 1e-4 no light."""
    ends, rule = [500.0, 560.0], BandRule.from_band(BAND, order=3)
    for power in (0, 20):
        seen = Passband(rule, lambda nm, p=power: ((nm - 530) / 30) ** p, ends, power)
        light = seen.weights_nm @ seen.response
        np.testing.assert_allclose(light, 60 / (power + 1), rtol=1e-12)
    rule = BandRule.from_band(BAND, order=3, breaks_nm=[540.0])
    wing = Passband(rule, lambda nm: jnp.where(nm < 540, 1e-4, 1.0), [*ends, 540.0], 0)
    np.testing.assert_allclose(wing.moments(jnp.ones_like), 1, rtol=1e-12)


def test_nodes_go_where_a_filter_passes_light():
    """Gauss nodes of the filter hold twice the degree for light without lines.

    A flat filter moves nothing, and neither does another scale. Fails too if the rule
    then passes for that of an ideal filter, or bare nodes are moved.
    """
    rule = BandRule.from_band(BAND, order=4)
    placed = rule.following(CURVE_NM, _curve())
    _same(placed.weights_nm.sum(), 60.0)
    flat = _whole(_curve(), np.ones(300), lambda x: 1 + 0 * x) / 60.0
    for degree in range(8):
        image = Legendre.basis(degree, domain=[500.0, 560.0])
        want = _whole(_curve(), np.ones(300), image) / flat
        got = placed.weights_nm @ image(placed.nodes_nm)
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-4)
    assert placed.pieces == rule.pieces and placed.of_instrument
    assert placed.following(CURVE_NM, 0.3 * _curve()) is placed
    assert rule.following([400.0, 700.0], [0.4, 0.4]) is rule
    assert rule.following([400.0, 450.0], [0.4, 0.4]) is rule
    for few in (placed.coarse(2), placed.subset(2), placed.reaching(50.0)):
        assert few.of_instrument
    with pytest.raises(ValueError, match="bare nodes"):
        BandRule(rule.nodes_nm, rule.weights_nm, BAND).following(CURVE_NM, _curve())


def test_the_rule_of_an_instrument_is_no_passband():
    """Fails if a sky could be read as if the filter passed all light."""
    rule = BandRule.from_band(BAND)
    ideal = as_passband(rule)
    _same(ideal.response, np.ones(4))
    _same(ideal.moments(lambda nm: nm), rule.nodes_nm, 64)
    assert as_passband(ideal) is ideal
    with pytest.raises(ValueError, match=r"ready\.passband"):
        as_passband(rule.owned())
    with pytest.raises(ValueError, match="needs the curve"):
        Passband(rule.owned())
    with pytest.raises(TypeError, match="Passband"):
        as_passband(BAND)
    bare = Passband(BandRule(rule.nodes_nm, rule.weights_nm, BAND))
    _same(bare.moments(lambda nm: nm), rule.nodes_nm)
    with pytest.raises(ValueError, match="pieces"):
        bare.moments(lambda nm: nm, [530.0])
    with pytest.raises(ValueError, match="leaves the table"):
        ideal.moments(lambda nm: nm, Knots([510.0, 560.0]), 1)
    with pytest.raises(ValueError, match="leaves the table"):
        ideal.moments(lambda nm: nm, Knots([510.0, 560.0]))
    # Flat light fills the band even when every smooth cell is a whole piece.
    pieces = BandRule.from_band(BAND, breaks_nm=np.linspace(500, 560, 17), order=4)
    reach = Passband(pieces).held_lod(jnp.ones_like, Knots([500.0, 560.0]))
    assert reach == pieces.held_lod()
    # And there is no reach of light that nobody knows.
    with pytest.raises(ValueError, match="leaves the table"):
        ideal.held_lod(lambda nm: nm, Knots([510.0, 560.0]))
    _same(ideal.moments(lambda nm: nm, Knots([490.0, 560.0])), rule.nodes_nm, 64)
    # Steps of 0.1 nm miss the edge of the band by rounding, and are still a table.
    fine = Knots(np.arange(450.0, 600.0, 0.1))
    _same(ideal.moments(lambda nm: nm, fine), rule.nodes_nm, 64)
    # Nobody knows the light behind a filter whose curve is not a number.
    hole = Passband(rule.owned(), lambda nm: jnp.where(nm < 505.0, jnp.nan, 1.0))
    assert np.all(np.isnan(hole.moments(lambda nm: nm)))


@pytest.mark.parametrize("line_nm", [505.0, 531.0, 552.0])
def test_a_line_shortens_the_reach(line_nm):
    """The reach of one line, against the ring at the line less the one from the nodes.

    A ring at ``s`` lambda/D has the phase ``2 pi s 530 / nm``. The nodes give a line
    the polynomials of the nodes at its wavelength. Smooth light keeps the reach.
    """
    rule = BandRule.from_band(BAND, order=8)
    seen = Passband(rule)
    assert seen.held_lod(lambda nm: 1 / nm) == rule.held_lod()
    width = 0.01
    knots = line_nm + width * np.linspace(-1, 1, 9)
    reach = seen.held_lod(
        lambda nm: jnp.where(abs(nm - line_nm) < width, 1.0, 0.0), knots, 0
    )
    q = rule.nodes_nm
    share = [np.prod((line_nm - q[q != x]) / (x - q[q != x])) for x in q]
    s = np.linspace(0, rule.held_lod(), 65)[:, None]
    ring = np.exp(2j * np.pi * s * 530.0 / q) @ share
    off = np.abs(ring - np.exp(2j * np.pi * s[:, 0] * 530.0 / line_nm)) > 0.035
    np.testing.assert_allclose(reach, s[np.argmax(off) - 1, 0], rtol=1e-12)
    assert 0 < reach < 0.9 * rule.held_lod()
    assert seen.held_lod(lambda nm: jnp.where(nm > line_nm, jnp.nan, 1.0)) == 0


def test_a_smooth_color_can_shorten_the_reach():
    """Fails if an exactly integrated polynomial skips the ring check.

    The ring has phase proportional to inverse wavelength. Compare the advertised
    limit with a 64-point integral at the worst phase, within the stated 3.5%.
    """
    seen = Passband(BandRule.from_band(BAND, order=2))

    def color(nm):
        return ((nm - BAND.low_nm) / BAND.width_nm) ** 2

    reach = seen.held_lod(color, degree=2)
    x, w = BAND.mean_rule(64)
    turn = 2j * np.pi * BAND.center_nm * reach
    exact = (w * color(x)) @ np.exp(turn / x)
    read = (seen.weights_nm * color(seen.nodes_nm)) @ np.exp(turn / seen.nodes_nm)
    assert reach > 0 and abs(read / BAND.width_nm - exact) <= 0.035 * (w @ color(x))
