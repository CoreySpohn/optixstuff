"""Code verification of placement charts and outlines."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import ulps

from optixstuff import Arc, FittedPlacement, FocalPlacement, Outline, Placement, Segment

PIVOT = (1.5, -0.5)
EXTENT = 8.0  # largest coordinate magnitude in the fixtures, in meters


def _outline():
    """Asymmetric part: outer loop with a tangent arc and a corner arc, one hole.

    Edges, counterclockwise: bottom, right, quarter arc about (2, 2) that joins
    the right edge tangentially, a slanted edge that meets the arc at a corner,
    and the left edge. The hole is a clockwise circle.
    """
    outer = [
        Segment((0, 0), (4, 0)),
        Segment((4, 0), (4, 2)),
        Arc((4, 2), (2, 4), (2, 2)),
        Segment((2, 4), (0, 1)),
        Segment((0, 1), (0, 0)),
    ]
    hole = [Arc((1.9, 1.0), (1.9, 1.0), (1.5, 1.0), ccw=False)]
    return Outline.from_loops([outer, hole], unit="m", frame="stop")


def _placement(precision, *, pivot=PIVOT, shear=(0.3, -0.2), frame="stop"):
    return Placement(
        shift_m=jnp.asarray([0.6, -0.4], precision),
        clock_rad=jnp.asarray(0.5, precision),
        log_magnification=jnp.asarray(0.2, precision),
        shear=jnp.asarray(shear, precision),
        pivot_m=pivot,
        frame=frame,
    )


def _oracle(placement, points, *, order="nominal"):
    """float64 reference built from an eigendecomposition of S, not the series.

    Args:
        placement: Placement whose rounded parameters are the inputs.
        points: Part-frame points.
        order: ``nominal``, ``shift_first`` or ``shear_after_clock``; the last
            two are the failing mutants.
    """
    t = np.asarray(placement.shift_m, np.float64)
    clock = float(placement.clock_rad)
    m = float(placement.log_magnification)
    a, b = np.asarray(placement.shear, np.float64)
    g = np.array([[a, b], [b, -a]])
    values, vectors = np.linalg.eigh(g)
    expg = (vectors * np.exp(values)) @ vectors.T
    rot = np.array([[np.cos(clock), -np.sin(clock)], [np.sin(clock), np.cos(clock)]])
    c = np.asarray(placement.pivot_m.values)
    u = np.asarray(points, np.float64)
    if order == "shift_first":
        return c + (u - c + t) @ (np.exp(m) * rot @ expg).T
    if order == "shear_after_clock":
        return c + t + (u - c) @ (np.exp(m) * expg @ rot).T
    return c + t + (u - c) @ (np.exp(m) * rot @ expg).T


def _tol(precision, n=4):
    return float(ulps(n, jnp.asarray(EXTENT, precision)))


@vv.case("placement-chart", "code-verification")
@pytest.mark.parametrize("shear", [(0.3, -0.2), (0.02, 0.05), (0.0, 0.0)])
def test_noncommuting_transforms_at_a_noncentral_pivot(shear, precision):
    """Fails if the map is composed in another order than shear, clock, shift.

    Shift, clock, magnification and shear are all nonzero about a pivot away
    from the origin, so the shear and clock matrices do not commute and the
    shift does not commute with either. The reference is float64 from an
    eigendecomposition of the shear, an independent route to the exponential;
    it takes the rounded parameters. The tolerance is ``ulps(4, extent)`` at
    the largest coordinate (basis: the spec; the measured reference error is
    at most 0.5 of ``ulps(1, extent)`` in both lanes). The two mutants, the
    shift applied before the linear part and the shear and clock matrices
    swapped, miss by at least 10^5 ``ulps(1, extent)`` (float32) and 10^14
    (float64), and the test requires 10^3 tolerances; the swap is the same map
    at zero shear.

    Args:
        shear: Two shear coordinates, in the series branch, the closed branch
            and zero.
        precision: Active floating-point dtype.
    """
    placement = _placement(precision, shear=shear)
    points = np.asarray(_outline().vertices.values, np.float64).astype(precision)
    placed = np.asarray(placement.apply(points), np.float64)
    tol = _tol(precision, 4)
    expected = _oracle(placement, points.astype(np.float64))
    assert np.max(np.abs(placed - expected)) <= tol
    shift_first = _oracle(placement, points.astype(np.float64), order="shift_first")
    assert np.max(np.abs(placed - shift_first)) > 1e3 * tol
    swapped = _oracle(placement, points.astype(np.float64), order="shear_after_clock")
    if shear != (0.0, 0.0):
        assert np.max(np.abs(placed - swapped)) > 1e3 * tol


@vv.case("placement-chart", "code-verification")
def test_pivot_is_invariant_and_fixed(precision):
    """Fails if the pivot moves under the map or a change of pivot changes the map.

    The pivot image is the pivot plus the shift. Re-expressing the same map
    about another pivot leaves every placed point unchanged to 8 ULP (basis:
    one extra matrix-vector product and a subtraction), and the inverse
    returns the points.

    Args:
        precision: Active floating-point dtype.
    """
    placement = _placement(precision)
    points = jnp.asarray(_outline().vertices.values, precision)
    pivot = jnp.asarray(PIVOT, precision)
    np.testing.assert_allclose(
        placement.apply(pivot),
        pivot + placement.shift_m,
        atol=_tol(precision, 2),
        rtol=0,
    )
    moved = placement.about((-2.0, 3.0))
    np.testing.assert_allclose(
        moved.apply(points), placement.apply(points), atol=_tol(precision, 4), rtol=0
    )
    np.testing.assert_allclose(
        placement.inverse(placement.apply(points)),
        points,
        atol=_tol(precision, 4),
        rtol=0,
    )


@vv.case("placement-chart", "code-verification")
def test_prior_scaled_increments_round_trip(precision):
    """Fails if the scaling is not nominal plus scale times increment.

    Six increments of different sizes against six scales that span two
    decades give back the same increments through ``increments``, to 4 ULP
    of the coordinate over its scale (basis: one product, one sum, one
    difference and one quotient; the difference cancels the nominal).
    The map is differentiable at zero shear (no NaN from the shear norm).

    Args:
        precision: Active floating-point dtype.
    """
    nominal = _placement(precision, shear=(0.0, 0.0))
    scale = np.array([0.01, 0.02, 0.003, 0.05, 0.1, 0.2])
    z = jnp.asarray([1.0, -2.0, 0.5, 3.0, -0.25, 0.75], precision)
    placement = nominal.displaced(z, scale)
    expected = nominal.vector() + jnp.asarray(scale, precision) * z
    np.testing.assert_array_equal(placement.vector(), expected)
    # Subtracting the nominal cancels, so the error is a few ULP of the
    # coordinate divided by its scale.
    tol = np.asarray(ulps(4, jnp.abs(nominal.vector()) + jnp.abs(expected))) / scale
    err = np.abs(np.asarray(placement.increments(nominal, scale) - z, np.float64))
    assert np.all(err <= tol)
    grad = jax.jacfwd(
        lambda v: nominal.displaced(v, scale).apply(jnp.ones(2, precision))
    )(z)
    assert np.all(np.isfinite(np.asarray(grad)))
    with pytest.raises(ValueError, match="share type, pivot and frame"):
        placement.increments(nominal.about((0.0, 0.0)), scale)
    with pytest.raises(ValueError, match="shape"):
        nominal.displaced(1.0, scale)  # a scalar is not broadcast


@vv.case("placement-chart", "code-verification")
def test_fitted_coordinate_is_one_prior_scaled_leaf_of_qualified_names(precision):
    """Fails if z is not nominal plus scale times z on the named coordinates only.

    Two coordinates (clock and the second shear entry) are fitted with their
    own scales; the other four stay at the nominal exactly. The placement
    equals ``displaced`` with the increments on those two slots (exact: one
    product and one sum on the same rounded values), ``z`` is the only leaf
    and its gradient is the scale times the coordinate sensitivity (finite),
    a coordinate the renderer has not qualified is refused, and so are
    repeated or unknown names and a wrong-sized scale or ``z``. The mutant
    that applies a scalar increment to all six coordinates moves the shift too.

    Args:
        precision: Active floating-point dtype.
    """
    nominal = _placement(precision)
    qualified = ("clock", "shear_xy", "shift_x")
    scale = np.array([0.02, 0.1])
    fit = FittedPlacement.from_nominal(
        nominal, ("clock", "shear_xy"), scale, qualified=qualified
    )
    assert [leaf.shape for leaf in jax.tree_util.tree_leaves(fit)] == [(2,)]
    np.testing.assert_array_equal(fit.placement().vector(), nominal.vector())
    z = jnp.asarray([1.5, -2.0], precision)
    moved = FittedPlacement.from_nominal(
        nominal, ("clock", "shear_xy"), scale, qualified=qualified, z=z
    ).placement()
    full = jnp.zeros(6, precision).at[jnp.asarray([2, 5])].set(z)
    expected = nominal.displaced(full, np.array([1, 1, 0.02, 1, 1, 0.1]))
    np.testing.assert_array_equal(moved.vector(), expected.vector())
    np.testing.assert_array_equal(moved.shift_m, nominal.shift_m)
    assert type(moved) is Placement and moved.frame == nominal.frame
    grad = jax.jacfwd(
        lambda v: eqx.tree_at(lambda f: f.z, fit, v).placement().vector()
    )(z)
    assert np.all(np.isfinite(np.asarray(grad)))
    np.testing.assert_allclose(grad[2, 0], 0.02, rtol=0, atol=float(_tol(precision, 4)))
    with pytest.raises(ValueError, match="not qualified"):
        FittedPlacement.from_nominal(
            nominal, ("log_magnification",), [0.1], qualified=qualified
        )
    with pytest.raises(ValueError, match="distinct names"):
        FittedPlacement.from_nominal(
            nominal, ("clock", "clock"), [0.1, 0.1], qualified=qualified
        )
    with pytest.raises(ValueError, match="distinct names"):
        FittedPlacement.from_nominal(nominal, ("roll",), [0.1], qualified=("roll",))
    with pytest.raises(ValueError, match="scale"):
        FittedPlacement.from_nominal(
            nominal, ("clock",), [0.1, 0.2], qualified=qualified
        )
    with pytest.raises(ValueError, match="scale"):
        FittedPlacement.from_nominal(nominal, ("clock",), [-0.1], qualified=qualified)
    with pytest.raises(ValueError, match="z must"):
        FittedPlacement.from_nominal(
            nominal, ("clock",), [0.1], qualified=qualified, z=jnp.zeros(3, precision)
        )


@vv.case("placement-chart", "code-verification")
def test_positive_clock_turns_x_toward_y(precision):
    """Fails if the clock sign or axis order is reversed.

    A quarter turn about the origin takes +x to +y exactly in the convention
    stated by the type, to 4 ULP of unity.

    Args:
        precision: Active floating-point dtype.
    """
    placement = Placement(clock_rad=jnp.asarray(np.pi / 2, precision), frame="stop")
    np.testing.assert_allclose(
        placement.apply(jnp.asarray([1.0, 0.0], precision)),
        [0.0, 1.0],
        atol=float(ulps(4, jnp.ones((), precision))),
        rtol=0,
    )


@vv.case("placement-chart", "code-verification")
def test_edge_offset_is_positive_outward_on_outer_and_inner_loops(precision):
    """Fails if the offset sign follows the winding, not the transmitting side.

    The outer loop grows and the clockwise hole shrinks for a positive
    offset. The straight corner is a miter, the arc joined tangentially keeps
    its junction, and the corner between the arc and the slanted edge lies on
    the grown circle at distance d from the slanted edge's line. All to 16 ULP
    at the largest coordinate (basis: sqrt and trigonometry on the arc).

    Args:
        precision: Active floating-point dtype.
    """
    d = 0.05
    outer, hole = (np.asarray(x, np.float64) for x in _outline().boundary(None, d, 16))
    tol = _tol(precision, 16)
    # Verbatim vertices: bottom-left miter, then the bottom-right and tangent joins.
    np.testing.assert_allclose(outer[0], [-d, -d], atol=tol, rtol=0)
    np.testing.assert_allclose(outer[1], [4 + d, -d], atol=tol, rtol=0)
    np.testing.assert_allclose(outer[2], [4 + d, 2], atol=tol, rtol=0)
    arc = outer[3:18]
    np.testing.assert_allclose(np.hypot(*(arc - [2, 2]).T), 2 + d, atol=tol, rtol=0)
    corner = outer[18]
    assert abs(np.hypot(*(corner - [2, 2])) - (2 + d)) <= tol
    normal = np.array([-3.0, 2.0]) / np.hypot(3, 2)  # right of (2,4) -> (0,1)
    np.testing.assert_allclose(normal @ (corner - [2, 4]), d, atol=tol, rtol=0)
    np.testing.assert_allclose(
        np.hypot(*(hole - [1.5, 1.0]).T), 0.4 - d, atol=tol, rtol=0
    )
    outer_negative, _ = (
        np.asarray(x, np.float64) for x in _outline().boundary(None, -d, 16)
    )
    np.testing.assert_allclose(outer_negative[0], [d, d], atol=tol, rtol=0)


@vv.case("placement-chart", "code-verification")
def test_edge_offset_is_a_part_property_scaled_by_magnification(precision):
    """Fails if the offset is applied after the magnification.

    A unit circle offset by 0.1 and then magnified by 2 about its center has
    radius (1 + 0.1) * 2 = 2.2; applying the offset after the magnification
    gives 2.1. The derivative of the placed radius with respect to the offset
    is the magnification. 8 ULP at the radius (basis: exp, sqrt, a rotation).

    Args:
        precision: Active floating-point dtype.
    """
    circle = Outline.from_loops(
        [[Arc((1.0, 0.0), (1.0, 0.0), (0.0, 0.0))]], unit="m", frame="stop"
    )
    placement = Placement(
        log_magnification=jnp.asarray(np.log(2.0), precision), frame="stop"
    )

    def radius(offset):
        (points,) = circle.boundary(placement, offset, 12)
        return jnp.hypot(points[:, 0], points[:, 1])

    tol = float(ulps(4, jnp.asarray(2.2, precision)))
    np.testing.assert_allclose(radius(0.1), 2.2, atol=tol, rtol=0)
    assert abs(float(radius(0.1)[0]) - 2.1) > 1e3 * tol
    grad = jax.jacfwd(radius)(jnp.asarray(0.1, precision))
    np.testing.assert_allclose(grad, 2.0, atol=tol, rtol=0)


@vv.case("placement-chart", "code-verification")
def test_focal_outline_in_mas_and_unit_mismatch(precision):
    """Fails if a focal outline is not placed in its own unit or frame.

    A square in mas, placed by a focal placement with a quarter-turn clock
    about the origin, lands on the rotated square to 4 ULP of its extent. A
    meter placement, or a placement in another frame, is refused.

    Args:
        precision: Active floating-point dtype.
    """
    corners = [(-20.0, -10.0), (20.0, -10.0), (20.0, 10.0), (-20.0, 10.0)]
    square = Outline.from_loops(
        [
            [
                Segment(a, b)
                for a, b in zip(corners, corners[1:] + corners[:1], strict=True)
            ]
        ],
        unit="mas",
        frame="mask",
    )
    placement = FocalPlacement(
        clock_rad=jnp.asarray(np.pi / 2, precision), frame="mask"
    )
    (points,) = square.boundary(placement)
    rotated = np.array([(10.0, -20.0), (10.0, 20.0), (-10.0, 20.0), (-10.0, -20.0)])
    tol = float(ulps(4, jnp.asarray(20.0, precision)))
    np.testing.assert_allclose(points, rotated, atol=tol, rtol=0)
    with pytest.raises(ValueError, match="does not match outline"):
        square.boundary(Placement(frame="mask"))
    with pytest.raises(ValueError, match="does not match outline"):
        square.boundary(FocalPlacement(frame="other"))


def test_outline_construction_refusals():
    """Fails if a malformed outline is accepted."""
    base = [Segment((0, 0), (1, 0)), Segment((1, 0), (1, 1)), Segment((1, 1), (0, 0))]
    assert Outline.from_loops([base], unit="m", frame="f").digest.startswith("tree:")
    with pytest.raises(ValueError, match="close"):
        Outline.from_loops([base[:2]], unit="m", frame="f")
    with pytest.raises(ValueError, match="unit"):
        Outline.from_loops([base], unit="px", frame="f")
    with pytest.raises(ValueError, match="support"):
        Outline.from_loops([base], unit="m", frame="f", support=[[0, 0.5], [0, 1]])
    with pytest.raises(ValueError, match="cusp"):
        Outline.from_loops(
            [[Segment((0, 0), (1, 0)), Segment((1, 0), (0, 0))]], unit="m", frame="f"
        )
    with pytest.raises(ValueError, match="one circle"):
        Outline.from_loops(
            [[Arc((1, 0), (0, 2), (0, 0)), Segment((0, 2), (1, 0))]],
            unit="m",
            frame="f",
        )
    with pytest.raises(ValueError, match="shape"):
        Placement(pivot_m=(0.0, 0.0, 0.0))
    # Identical geometry has an identical digest; a changed frame does not.
    again = Outline.from_loops([base], unit="m", frame="f")
    other = Outline.from_loops([base], unit="m", frame="g")
    assert again.digest == Outline.from_loops([base], unit="m", frame="f").digest
    assert again.digest != other.digest
