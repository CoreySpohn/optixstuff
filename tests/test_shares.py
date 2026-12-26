"""The share of each sample inside an outline that is moved and offset.

Truth sources, none of which shares code with ``Outline.shares``: the closed form of a
circle on square samples (``optixstuff.apertures``), polygons clipped to every sample,
Fourier transforms of polygons whose corners are moved here in NumPy, and areas of
plane figures.
"""

import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import ulps

from optixstuff import Arc, Outline, PixelGrid, Placement, Segment
from optixstuff.apertures import _circle_square_weights

PENTAGON = np.array([(2.4, 0.0), (0.9, 2.3), (-1.8, 1.7), (-2.2, -1.1), (0.3, -2.5)])
PIVOT = np.array([0.2, -0.1])
# Shift in m, clock, log magnification, both shears, offset in m.
MOVE = np.array([0.031, -0.047, 0.21, 0.03, 0.02, -0.035, 0.013])
D = 6.0
GRID = PixelGrid.pupil(48)


def _loop(points, *, hole=False):
    points = [tuple(p) for p in np.asarray(points, float)[:: -1 if hole else 1]]
    return [
        Segment(*ends) for ends in zip(points, points[1:] + points[:1], strict=True)
    ]


def _area(points):
    after = np.roll(points, -1, axis=0)
    return np.sum(points[:, 0] * after[:, 1] - points[:, 1] * after[:, 0]) / 2


def _circle(center, radius, *, ccw=True):
    start = (center[0] + radius, center[1])
    return [Arc(start, start, tuple(center), ccw=ccw)]


def _outline(*loops, names=()):
    return Outline.from_loops(loops, unit="m", frame="stop", names=names)


def _placement(move):
    return Placement(
        shift_m=move[:2],
        clock_rad=move[2],
        log_magnification=move[3],
        shear=move[4:6],
        pivot_m=PIVOT,
        frame="stop",
    )


def _part():
    """A pentagon with a round hole and a cap whose arc meets its chord at corners."""
    turn = np.array([0.3, 2.6])
    ends = (-1.0, 0.5) + 0.5 * np.stack((np.cos(turn), np.sin(turn)), axis=1)
    p, q = (tuple(end) for end in ends)
    cap = [Segment(p, q), Arc(q, p, (-1.0, 0.5), ccw=False)]
    return _outline(_loop(PENTAGON), _circle((0.6, -0.4), 0.7, ccw=False), cap)


def _moved_by_hand(points, move):
    """Corners offset by the lines beside them, then sheared, turned and shifted."""
    ahead, behind = np.roll(points, -1, axis=0), np.roll(points, 1, axis=0)
    out = []
    for a, p, b in zip(behind, points, ahead, strict=True):
        ways = np.stack((p - a, b - p))
        normals = np.stack((ways[:, 1], -ways[:, 0]), axis=1)
        normals /= np.hypot(*ways.T)[:, None]
        out.append(np.linalg.solve(normals, normals @ p + move[6]))
    a, b = move[4:6]
    values, axes = np.linalg.eigh([[a, b], [b, -a]])
    stretch = axes @ np.diag(np.exp(values + move[3])) @ axes.T
    cos, sin = np.cos(move[2]), np.sin(move[2])
    linear = np.array([[cos, -sin], [sin, cos]]) @ stretch
    return PIVOT + move[:2] + (np.array(out) - PIVOT) @ linear.T


def _clipped(points, grid, unit_m):
    """Shares of a convex polygon, clipped to each sample by its four sides."""
    x, y = (np.asarray(axis) for axis in grid.regular_axes())
    step = grid.step
    found = np.zeros(grid.shape)
    for i, j in np.ndindex(grid.shape):
        polygon = (points / unit_m - (x[j], y[i])) / step
        for axis in (0, 1):
            for sign in (1, -1):
                room = 0.5 - sign * polygon[:, axis]
                after = np.roll(polygon, -1, axis=0)
                there = np.roll(room, -1)
                kept = []
                for p, q, a, b in zip(polygon, after, room, there, strict=True):
                    if a >= 0:
                        kept.append(p)
                    if (a > 0 > b) or (a < 0 < b):
                        kept.append(p + (q - p) * a / (a - b))
                polygon = np.array(kept).reshape(-1, 2)
        found[i, j] = _area(polygon)
    return found


def _wave(points, k):
    """The transform of a polygon at cycles per meter k, from its edges alone."""
    way = np.roll(points, -1, axis=0) - points
    a, b = points @ k.T, way @ k.T
    side = np.outer(way[:, 0], k[:, 1]) - np.outer(way[:, 1], k[:, 0])
    waves = side * np.exp(-2j * np.pi * (a + b / 2)) * np.sinc(b)
    return waves.sum(axis=0) / (2j * np.pi * np.sum(k * k, axis=1))


@vv.case("outline-shares", "code-verification", basis="floating-point")
@pytest.mark.float64_only(reason="the bound is that of 64 bits")
@pytest.mark.parametrize(
    ("center", "radius"),
    [
        ((0.0, 0.0), 5.0),
        ((0.13, 0.4), 12.3),
        ((0.3, -0.2), 0.02),
        ((0.5, 0.5), 0.5),
        ((0.0, 0.0), 0.5),
    ],
    ids=[
        "through corners",
        "large",
        "inside one sample",
        "touches four sides",
        "midpoint",
    ],
)
def test_a_circle_has_its_closed_form(center, radius):
    """Fails if an arc is taken as its chord or loses a crossing with a sample's side.

    The circle of radius 5 passes through the corners (3, 4) and touches a side at each
    of its four ends. The slopes in its place and radius are finite there, and the
    slope of its area in the radius is its circumference. Where it touches a side, the
    chord behind that side is a root, so a slope has half of the digits.
    """
    grid = PixelGrid.regular((29, 30), 1.0, "meter", center=(14.5, 14.5))
    if center == (0.0, 0.0) and radius == 0.5:
        # Put each tangency halfway along a quarter circle.
        grid = PixelGrid.regular((5, 5), 1.0, "meter")
        start = (radius * np.cos(-np.pi / 4), radius * np.sin(-np.pi / 4))
        circle = _outline([Arc(start, start, center)])
    else:
        circle = _outline(_circle(center, radius))
    columns, rows = grid.regular_axes()
    want = _circle_square_weights(
        rows[:, None] - center[1], columns[None] - center[0], jnp.asarray(radius)
    )
    np.testing.assert_allclose(circle.shares(grid), want, atol=1e-12, rtol=0)

    def moved(v):
        return circle.shares(grid, Placement(shift_m=v[:2], frame="stop"), v[2])

    slopes = np.asarray(jax.jacfwd(moved)(jnp.zeros(3)))
    assert np.all(np.isfinite(slopes))
    total = slopes.sum(axis=(0, 1))
    np.testing.assert_allclose(total, [0, 0, 2 * np.pi * radius], atol=1e-7)


@vv.case("outline-shares", "code-verification", basis="floating-point")
@pytest.mark.float64_only(reason="the bound is that of 64 bits")
def test_a_moved_polygon_is_its_corners_moved_by_hand():
    """Fails if an offset has the other sign, or a move is made in another order.

    The shares are those of the moved polygon clipped to each sample. Its image is
    asked too: the sum over the samples of a wave is the transform of the polygon times
    that of a sample, plus the same at every whole number of waves per sample more,
    where the middles of the samples, half a sample beside the axis, give the sign.
    """
    outline, points = _outline(_loop(PENTAGON)), _moved_by_hand(PENTAGON, MOVE)
    shares = np.asarray(
        outline.shares(GRID, _placement(MOVE), MOVE[6], pupil_diameter_m=D)
    )
    np.testing.assert_allclose(shares, _clipped(points, GRID, D), atol=1e-12, rtol=0)
    # Corners cut off by the radius of the offset would be another figure.
    area = _area(points)
    np.testing.assert_allclose(shares.sum() * (D / 48) ** 2, area, rtol=1e-12)

    x = (np.arange(48) - 23.5) / 48
    more = np.stack(np.meshgrid(np.arange(-90, 91), np.arange(-90, 91)), -1)
    more = more.reshape(-1, 2)
    sign = 1 - 2 * (more.sum(axis=1) % 2)
    for k in np.array([(0.62, 0.24), (-2.4, 1.4), (5.2, 5.8)]):  # waves across D
        rows, columns = (np.exp(-2j * np.pi * each * x) for each in k[::-1])
        every = k + 48 * more
        want = _wave(points, every / D) * np.sinc(every / 48).prod(axis=1) * sign
        np.testing.assert_allclose(
            rows @ shares @ columns * (D / 48) ** 2, want.sum(), atol=1e-7 * area
        )


@vv.case("outline-shares", "code-verification", basis="floating-point")
@pytest.mark.float64_only(reason="the bound is that of 64 bits")
def test_a_strut_across_a_circle_leaves_two_caps():
    """Fails if a hole adds light, or an edge along the sides of samples is lost.

    A strut of three rows crosses a circle: the rows beside it are those of the circle.
    Then the part turns, and its area is that of the circle less that of the strip.
    """
    grid = PixelGrid.regular((40, 40), 1.0, "meter")
    radius, half = 14.3, 1.5
    x = np.sqrt(radius**2 - half**2)
    caps = [[Arc((x, s * half), (-x, s * half), (0, 0), ccw=s > 0)] for s in (1, -1)]
    caps[0].append(Segment((-x, half), (x, half)))
    caps[1] = [Arc((-x, -half), (x, -half), (0, 0)), Segment((x, -half), (-x, -half))]
    part = _outline(*caps)
    middle = Placement(shift_m=(0.0, 0.0), frame="stop")
    want = np.array(_outline(_circle((0, 0), radius)).shares(grid))
    rows = np.arange(40) - 19.5
    want *= np.clip(np.abs(rows) + 0.5 - half, 0, 1)[:, None]
    # The row in the middle of two samples is cut in half.
    np.testing.assert_allclose(
        part.shares(grid, middle)[rows > 2], want[rows > 2], atol=1e-12
    )
    strip = 2 * (half * x + radius**2 * np.arcsin(half / radius))
    turned = part.shares(grid, Placement(clock_rad=0.4, frame="stop"))
    np.testing.assert_allclose(turned.sum(), np.pi * radius**2 - strip, rtol=1e-12)
    hole = _outline(_circle((0, 0), radius), _circle((1.1, 2.0), 3.0, ccw=False))
    np.testing.assert_allclose(
        hole.shares(grid).sum(), np.pi * (radius**2 - 9), rtol=1e-12
    )


@pytest.mark.float64_only(reason="differences of 32 bits do not reach 1e-6")
@pytest.mark.medium(reason="first and second slopes of lines and arcs, 8 s cold")
def test_the_slopes_are_those_of_differences():
    """Fails if a slope in place, turn, size, shear or offset is wrong, or a second one.

    The part has lines, an arc that meets a line at a corner, and a whole circle that
    the shear turns into an ellipse.
    """
    part = _part()
    weights = jnp.asarray(np.random.default_rng(0).standard_normal(GRID.shape))

    @jax.jit
    def drawn(move):
        return part.shares(GRID, _placement(move), move[6], pupil_diameter_m=D)

    slope = jax.jit(jax.grad(lambda move: jnp.sum(weights * drawn(move))))
    steps = 1e-6 * np.eye(7)
    each = np.stack([(drawn(MOVE + h) - drawn(MOVE - h)) / 2e-6 for h in steps], -1)
    found = np.asarray(jax.jacfwd(drawn)(jnp.asarray(MOVE)))
    size = np.abs(each).max(axis=(0, 1))
    np.testing.assert_allclose(found / size, each / size, atol=1e-6)
    back = np.einsum("ij,ijk", weights, found)
    np.testing.assert_allclose(slope(MOVE), back, rtol=1e-9)
    twice = np.stack([(slope(MOVE + h) - slope(MOVE - h)) / 2e-6 for h in steps])
    curved = np.asarray(jax.jacfwd(slope)(jnp.asarray(MOVE)))
    np.testing.assert_allclose(curved, twice, atol=1e-6 * np.abs(twice).max())


@vv.case("outline-shares", "code-verification", basis="exact-algebra")
def test_an_edge_on_a_side_has_the_mean_of_both_slopes(precision):
    """Fails if the slope of an edge on the side of a sample is that of one neighbor.

    A square of 3 by 3 whole samples, also on places that rounding puts beside the
    side. Moved by a small x, its right edge opens the column behind it, and moved back
    it shuts the last open one. The slope counts half of each, and so does an offset.
    The contour of a raster of zeros and ones lies like this.
    """
    corners = np.array([(-1.5, -1.5), (1.5, -1.5), (1.5, 1.5), (-1.5, 1.5)])
    grid = PixelGrid.regular((7, 7), 1.0, "meter")
    column = np.array([0, -0.5, -0.5, 0, 0.5, 0.5, 0])
    row = np.array([0, 0, 1, 1, 1, 0, 0])
    beside = float(ulps(4, jnp.asarray(1.5, precision)))
    for off in (0.0, beside, -beside):
        square = _outline(_loop(corners + off))

        def moved(x):
            place = Placement(shift_m=jnp.stack((x, 0 * x)), frame="stop")
            return square.shares(grid, place)  # noqa: B023

        zero = jnp.zeros((), precision)
        slope = jax.jacfwd(moved)(zero)
        atol = float(ulps(64, jnp.ones((), precision)))
        np.testing.assert_allclose(slope, row[:, None] * column, atol=atol)
        grown = jax.jacfwd(lambda d: square.shares(grid, None, d))(zero)  # noqa: B023
        np.testing.assert_allclose(grown.sum(), 12.0, atol=20 * atol)


@vv.case("outline-shares", "code-verification", basis="exact-algebra")
def test_an_offset_keeps_the_corners(precision):
    """Fails if corners are rounded, or an offset by name moves another edge.

    A rectangle of 3 by 2 with offsets p of its two long edges and q of the short ones
    is 3 + 2 q by 2 + 2 p. With rounded corners it would open less by the part of the
    four squares outside a circle. The lens between two circles of radius 2 has corners
    too, where circles of radius 2 + p meet. A name that no edge has, and two names
    without a corner between them, are refused.
    """
    corners = np.array([(-1.5, -1.0), (1.5, -1.0), (1.5, 1.0), (-1.5, 1.0)])
    part = _outline(_loop(corners), names=("long", "short") * 2)
    grid = PixelGrid.regular((40, 40), 0.1, "meter")

    def area(offset):
        return part.shares(grid, None, offset).sum() * 0.01

    p, q = jnp.asarray(0.07, precision), jnp.asarray(-0.12, precision)
    tol = float(ulps(400, jnp.asarray(6.0, precision)))
    want = (3 + 2 * float(q)) * (2 + 2 * float(p))
    np.testing.assert_allclose(area({"long": p, "short": q}), want, atol=tol)
    np.testing.assert_allclose(area({"long": p}), 3 * (2 + 2 * float(p)), atol=tol)
    same = (3 + 2 * float(p)) * (2 + 2 * float(p))
    np.testing.assert_allclose(area(p), same, atol=tol)
    assert (4 - np.pi) * float(p) ** 2 > 10 * tol
    low, high, r = (0.0, -(3**0.5)), (0.0, 3**0.5), 2 + float(p)
    lens = _outline([Arc(low, high, (-1.0, 0.0)), Arc(high, low, (1.0, 0.0))])
    want = 2 * r**2 * np.arccos(1 / r) - 2 * np.sqrt(r**2 - 1)
    area_lens = lens.shares(grid, None, p).sum() * 0.01
    np.testing.assert_allclose(area_lens, want, atol=tol)
    with pytest.raises(ValueError, match="'gap'"):
        area({"gap": p})
    middle = np.insert(corners, 1, (0.0, -1.0), axis=0)
    with pytest.raises(ValueError, match="without a corner"):
        _outline(_loop(middle), names=("a", "b", "b", "b", "a"))


@vv.case("outline-shares", "code-verification", basis="exact-algebra")
def test_an_offset_beyond_the_radius_of_an_arc(precision):
    """Fails if an arc that turned around is drawn on the other side of its center.

    Or if closing an arc on its chord gives a singular slope. The area of
    a semicircle is pi r^2 / 2, so its slope vanishes at zero radius.

    A square of half width h with corners rounded by r opens ``4 h**2 - (4 - pi) r**2``.
    An offset d adds to h and to r, also where the sum of r and d is negative. A round
    hole that is closed by more than its radius does not open again.
    """
    h, r = 8.0, 1.0
    grid = PixelGrid.regular((24, 24), 1.0, "meter")
    ends = [(h, r - h), (h, h - r), (h - r, h), (r - h, h)]
    ends += [(-x, -y) for x, y in ends]
    centers = [(h - r, h - r), (r - h, h - r), (r - h, r - h), (h - r, r - h)]
    square = []
    for k, center in enumerate(centers):
        a, b, c = ends[2 * k], ends[2 * k + 1], ends[(2 * k + 2) % 8]
        square += [Segment(a, b), Arc(b, c, center, ccw=True)]
    rounded, pierced = (
        _outline(square),
        _outline(square, _circle((0.2, 0.1), 0.5, ccw=False)),
    )
    tol = float(ulps(600, jnp.asarray(200.0, precision)))
    opened = jax.value_and_grad(lambda d: rounded.shares(grid, None, d).sum())
    for offset in (0.4, -0.6, -1.0, -1.7):  # at -1 the corners are just sharp
        area = 4 * (h + offset) ** 2 - (4 - np.pi) * (r + offset) ** 2
        rate = 8 * (h + offset) - 2 * (4 - np.pi) * (r + offset)
        got = opened(jnp.asarray(offset, precision))
        np.testing.assert_allclose(got, (area, rate), atol=tol)
    closed, slope = jax.value_and_grad(
        lambda d: (
            pierced.shares(grid, None, d).sum() - rounded.shares(grid, None, d).sum()
        )
    )(jnp.asarray(0.9, precision))
    np.testing.assert_allclose([closed, slope], 0, atol=tol)
    # Dividing the same hole into semicircles cannot make it open again.
    a, b, c = (0.7, 0.1), (-0.3, 0.1), (0.2, 0.1)
    split = _outline(square, [Arc(a, b, c, False), Arc(b, a, c, False)])
    d = jnp.asarray(0.9, precision)
    np.testing.assert_allclose(
        split.shares(grid, None, d), rounded.shares(grid, None, d), atol=tol
    )
    # Two arcs of radius 5 about (-3, 0) and (3, 0) close at radius 3 on one point.
    low, high = (0.0, -4.0), (0.0, 4.0)
    lens = _outline([Arc(low, high, (-3.0, 0.0)), Arc(high, low, (3.0, 0.0))])
    shut = jnp.asarray(-2.0, precision)
    for slope in (jax.grad, jax.jacfwd):
        assert slope(lambda d: lens.shares(grid, None, d).sum())(shut) == 0
    a, b = (1.0, 0.0), (-1.0, 0.0)
    cap = _outline([Arc(a, b, (0.0, 0.0)), Segment(b, a)], names=("rim", "base"))

    def area(d):
        return cap.shares(grid, edge_offset={"rim": d}).sum()

    offsets = jnp.asarray([-0.75, -1.0], precision)
    slopes = jax.jit(jax.vmap(jax.grad(area)))(offsets)
    np.testing.assert_allclose(slopes, np.pi * (1 + offsets), atol=ulps(32, 1.0))


@vv.case("outline-shares", "code-verification", basis="exact-algebra")
def test_an_arc_that_an_offset_turns_round(precision):
    """Fails if an arc that an offset shrinks through zero goes all the way round.

    Two struts of a pupil cover the edge of its central hole between them, and the arc
    of that edge ends beyond its start. In a square with rounded corners the offset is
    larger than their radius. The open area goes on as the smooth function of the
    offset that it was, less the small loop that the edge makes.
    """
    center, outer, hole, side = (0.0, 0.0), 2.0, 0.5, 0.35

    def across(radius, side):
        """Area beside two lines at right angles, within a circle about the origin."""
        far = np.sqrt(radius**2 - side**2)
        turn = np.arcsin(far / radius) - np.arcsin(side / radius)
        return side * (side - far) + radius**2 / 2 * turn

    a, c = (np.sqrt(radius**2 - side**2) for radius in (outer, hole))
    petal = [
        Arc((a, side), (side, a), center),
        Segment((side, a), (side, c)),
        Arc((side, c), (c, side), center, ccw=False),
        Segment((c, side), (a, side)),
    ]
    part = _outline(petal, names=("rim", "strut", "hole", "strut"))
    grid = PixelGrid.regular((44, 44), 0.1, "meter")
    tol = float(ulps(200, jnp.asarray(4.0, precision)))
    for offset in (0.0, -0.002, -0.02, -0.05):
        d = jnp.asarray(offset, precision)
        found = part.shares(grid, None, {"strut": d}).sum() * 0.01
        want = across(outer, side - offset) - across(hole, side - offset)
        np.testing.assert_allclose(found, want, atol=tol, err_msg=str(offset))

    way = [(1.0, -0.9), (1.0, 0.9), (0.9, 1.0), (-0.9, 1.0)]
    way = way + [(-x, -y) for x, y in way]
    middles = [(0.9, 0.9), (-0.9, 0.9), (-0.9, -0.9), (0.9, -0.9)]
    edges = []
    for i, middle in enumerate(middles):
        p, q, r = way[2 * i], way[2 * i + 1], way[(2 * i + 2) % 8]
        edges += [Segment(p, q), Arc(q, r, middle)]
    for offset in (-0.05, -0.12, -0.15):
        d = jnp.asarray(offset, precision)
        found = _outline(edges).shares(grid, None, d).sum() * 0.01
        round_, rim = 0.01 * np.pi, 7.2 + 0.2 * np.pi
        want = 3.96 + round_ + (rim + np.pi * offset) * offset
        np.testing.assert_allclose(found, want, atol=tol, err_msg=str(offset))


@vv.case("outline-shares", "code-verification", basis="exact-algebra")
def test_loops_that_an_offset_lets_overlap_add_up(precision):
    """Fails if overlapping loops are cut, or the closed ones leave light in a row.

    Two squares of 2.6 stand 0.4 apart. With an offset of 0.5 they share a strip of 0.6
    by 3.6, whose samples count twice. Beside the loops every row is dark again.
    """
    corners = 1.3 * np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)])
    pair = _outline(*(_loop(corners + np.array([x, 0.0])) for x in (-1.5, 1.5)))
    grid = PixelGrid.regular((12, 15), 1.0, "meter")
    shares = np.asarray(pair.shares(grid, None, jnp.asarray(0.5, precision)))
    tol = float(ulps(16, jnp.ones((), precision)))
    np.testing.assert_allclose(shares[5, 7], 1.6, atol=tol)
    np.testing.assert_allclose(shares.sum(), 2 * 3.6**2, atol=50 * tol)
    assert np.max(np.abs(shares[:, 12:])) <= tol


@pytest.mark.float64_only(reason="the joints are off by the ninth decimal")
def test_round_corners_of_a_rounded_drawing():
    """Fails if joints that are smooth but for the digits of a drawing give no number.

    A square of half width 8 with corners rounded by 1, turned by angles that no drawing
    writes out, with coordinates to 8 to 10 decimals. The area is known on paper.
    """
    h, r, grid = 8.0, 1.0, PixelGrid.regular((26, 26), 1.0, "meter")
    ways = np.array([(1, -1), (1, 1), (-1, 1), (-1, -1)])
    for digits, turn in [(n, 0.3 + 0.01 * k) for n in (8, 9, 10) for k in range(4)]:
        cos, sin = np.cos(turn), np.sin(turn)

        def at(x, y):
            return tuple(np.round((cos * x - sin * y, sin * x + cos * y), digits))  # noqa: B023

        square = []
        for k, (x, y) in enumerate(ways):
            u, v = ways[k - 1], ways[(k + 1) % 4]
            into, out = (x - u[0], y - u[1]), (v[0] - x, v[1] - y)
            middle = (x * (h - r), y * (h - r))
            ends = [
                (middle[0] + r * way[1] / 2, middle[1] - r * way[0] / 2)
                for way in (into, out)
            ]
            square.append((at(*ends[0]), at(*ends[1]), at(*middle)))
        loop = []
        for k, (a, b, center) in enumerate(square):
            loop += [Arc(a, b, center, ccw=True), Segment(b, square[(k + 1) % 4][0])]
        try:
            part = _outline(loop)
        except ValueError:
            continue  # the ends of an arc are farther than allowed from one circle
        for offset in (0.0, 0.4):
            want = 4 * (h + offset) ** 2 - (4 - np.pi) * (r + offset) ** 2
            np.testing.assert_allclose(
                part.shares(grid, None, offset).sum(), want, atol=1e-6
            )


def test_a_mirrored_grid_and_what_lies_outside():
    """Fails if a grid that is mirrored, turned or too small for the part is misread.

    The two grids have their axes exchanged, so their shares are transposed. Rows and
    columns that a smaller grid leaves out change nothing in the others. A size that
    the pieces of the edges cannot follow gives NaN and no wrong number.
    """
    part, move = _part(), _placement(MOVE)
    turned = PixelGrid((14, 15), 7, 6.5, ((0.4, -0.3), (0.3, 0.4)), "meter")
    mirrored = PixelGrid((15, 14), 6.5, 7, ((-0.3, 0.4), (0.4, 0.3)), "meter")
    whole = np.asarray(part.shares(turned, move, MOVE[6]))
    atol = float(ulps(64, jnp.ones(())))
    np.testing.assert_allclose(
        part.shares(mirrored, move, MOVE[6]), whole.T, atol=atol, rtol=0
    )
    cut = PixelGrid((8, 7), 4, 2.5, ((0.4, -0.3), (0.3, 0.4)), "meter")
    np.testing.assert_allclose(
        part.shares(cut, move, MOVE[6]), whole[4:12, 3:10], atol=atol, rtol=0
    )
    far = Placement(log_magnification=np.log(4.0), frame="stop")
    assert np.all(np.isnan(part.shares(turned, far)))
    with pytest.raises(ValueError, match="pupil_diameter_m"):
        part.shares(GRID)
    with pytest.raises(ValueError, match="arcsec"):
        part.shares(PixelGrid.regular((4, 4), 1.0, "arcsec"))


def _raster(points, n, gray=1):
    """Whether the middle of each of n by n samples lies in a convex polygon."""
    axis = (np.arange(n * gray) + 0.5) / gray - n / 2
    x, y = np.meshgrid(axis, axis)
    inside = np.ones(x.shape)
    for p, q in zip(points, np.roll(points, -1, axis=0), strict=True):
        inside *= (q[0] - p[0]) * (y - p[1]) >= (q[1] - p[1]) * (x - p[0])
    return inside.reshape(n, gray, n, gray).mean(axis=(1, 3))


def test_the_outline_of_a_raster_has_the_open_side_on_its_left():
    """Fails if a hole runs like a rim, or a raster open at its border is refused.

    An annulus, and a square that fills its raster, on a grid whose y axis points down.
    """
    n = 40
    grid = PixelGrid((n, n), 19.5, 19.5, ((0.1, 0.0), (0.0, -0.1)), "meter")
    radius = np.hypot(*np.meshgrid(np.arange(n) - 19.5, np.arange(n) - 19.5))
    ring = Outline.from_sampled((radius < 14) & (radius > 6), grid, frame="stop")
    outer, hole = sorted(
        (_area(np.asarray(p)) for p in ring.boundary()),
        reverse=True,
    )
    assert hole < 0 < outer
    edge = 2 * np.pi * (14 + 6)
    assert abs((outer + hole) * 100 - np.pi * (14**2 - 6**2)) < 0.1 * edge
    full = Outline.from_sampled(np.ones((n, n)), grid, frame="stop")
    np.testing.assert_allclose(full.shares(grid)[1:-1, 1:-1], 1.0)
    with pytest.raises(ValueError, match="one half"):
        Outline.from_sampled(np.zeros((n, n)), grid, frame="stop")


@pytest.mark.parametrize(("gray", "straight"), [(1, 1.0), (16, 0.0)])
def test_the_edge_of_a_raster_moves_by_its_offset(gray, straight):
    """Fails if an offset moves the staircase of a raster and not its edge.

    A pentagon on 200 samples. The area that an offset adds is that of the polygon,
    whose edges and corners are known, to 0.5 percent. The staircase of a raster of
    zeros and ones is 5 percent longer, and is what is drawn without ``straight_px``.
    The outline also lies where the polygon does.
    """
    points = 35.0 * PENTAGON
    grid = PixelGrid.regular((200, 200), 1.0, "meter")
    raster, offset = _raster(points, 200, gray), 0.4

    def gain(straight_px):
        edge = Outline.from_sampled(raster, grid, frame="stop", straight_px=straight_px)
        return float((edge.shares(grid, None, offset) - edge.shares(grid)).sum())

    still = np.zeros(7)
    grown = _moved_by_hand(points, np.array([*still[:6], offset]))
    want = _area(grown) - _area(points)
    assert abs(gain(straight) / want - 1) < 5e-3
    back = Outline.from_sampled(raster, grid, frame="stop", straight_px=straight)
    away = np.abs(np.asarray(back.shares(grid)) - _raster(points, 200, 16))
    # Over 400 samples of edge: 0.07 of each, and 0.004 of each from open shares.
    assert away.sum() < (45 if gray == 1 else 2.5)
    if gray == 1:
        assert gain(0.0) / want - 1 > 0.04


def test_straight_edges_lie_along_their_staircase():
    """Fails if a corner is left on an outer point of the staircase, and not on a line.

    Hexagons of 200 samples, turned by six angles. Their rasters of zeros and ones open
    as much as they do, so straight edges have to as well. With a corner on a point of
    the raster the edges lie 0.06 samples too far out on average, and 0.02 without.
    """
    n, out = 430, []
    grid = PixelGrid.regular((n, n), 1.0, "meter")
    for turn in 0.1 + 0.15 * np.arange(6):
        angles = turn + np.arange(6) * np.pi / 3
        points = 200.0 * np.stack((np.cos(angles), np.sin(angles)), axis=1)
        raster = _raster(points, n)
        edge = Outline.from_sampled(raster, grid, frame="stop", straight_px=1.0)
        out.append((_area(edge.vertices.values) - raster.sum()) / (6 * 200))
    assert abs(np.mean(out)) < 0.04
