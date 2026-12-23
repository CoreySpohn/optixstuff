"""Segment layout and limiting hexagonal geometry."""

import equinox as eqx
import ineedvalidation as vv
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import ulps

import optixstuff as ox


def _pupil(n=3):
    return ox.SegmentedPupil(
        n_rings=n, segment_point_to_point_m=1.65, segment_gap_m=0.012
    )


class TestSegmentedPupil:
    def test_segment_centers_count_matches_n_segments(self):
        p = _pupil()
        assert p.segment_centers_m.shape == (37, 2)
        assert p.n_segments == 1 + 3 * 3 * 4

    def test_center_segment_at_origin(self):
        np.testing.assert_array_equal(_pupil().segment_centers_m[0], [0.0, 0.0])

    @pytest.mark.parametrize("n", [0, 1, 2, 3])
    def test_scalar_interface(self, n):
        """16 working-precision eps for the diameters and the area (leaves)."""
        p = _pupil(n)
        a, g = 0.825, 0.012
        pitch = np.sqrt(3) * a + g
        circ = 2 * np.sqrt((np.sqrt(3) * n * pitch / 2 + a) ** 2 + (n * pitch / 2) ** 2)
        insc = (
            np.sqrt(3) * a
            if n == 0
            else 2
            * np.hypot(
                np.sqrt(3) * n * pitch / 2 + a / 2,
                np.sqrt(3) * a / 2 if n % 2 == 0 else 0,
            )
        )
        diameters = [p.diameter("circumscribed"), p.diameter("inscribed")]
        np.testing.assert_allclose(
            diameters,
            [circ, insc],
            rtol=16 * np.finfo(jnp.result_type(*diameters)).eps,
        )
        # The area is a leaf in the working precision.
        np.testing.assert_allclose(
            p.collecting_area_m2,
            (1 + 3 * n * (n + 1)) * 6 * np.sqrt(3) / 4 * a * a,
            rtol=16 * np.finfo(p.collecting_area_m2.dtype).eps,
        )

    def test_segments_fit_within_diameter(self):
        p = _pupil()
        assert (
            float(jnp.linalg.norm(p.segment_centers_m, axis=1).max())
            < p.diameter("circumscribed") / 2
        )

    def test_is_pytree_jittable(self):
        """One float64 rounding of the host-computed segment area."""
        p = _pupil()
        area = eqx.filter_jit(lambda q: q.collecting_area_m2)(p)
        np.testing.assert_allclose(
            area, 37 * 6 * np.sqrt(3) / 4 * 0.825**2, rtol=2 * np.finfo(np.float64).eps
        )

    def test_non_hexagon_centers_raise(self):
        with pytest.raises(ValueError, match="hexagon"):
            ox.SegmentedPupil(
                n_rings=2, segment_point_to_point_m=1.65, segment_shape="keystone"
            )


@vv.case("unit-segment-phase", "code-verification", basis="floating-point")
@pytest.mark.parametrize(("n", "gap_m"), [(0, 0.0), (2, 0.0), (3, 0.012)])
def test_outline_is_the_edge_of_the_segments(n, gap_m):
    """Fails if a loop has another size, place, order or sense, or is turned.

    Each loop runs counterclockwise around its own center and encloses the area of a
    hexagon, and the farthest corner lies on the circumscribed circle. Points left of
    all six edges of a loop are those that ``sample`` counts for the segment.
    """
    pupil = ox.SegmentedPupil(
        n_rings=n, segment_point_to_point_m=1.65, segment_gap_m=gap_m
    )
    outline = pupil.outline
    assert outline.loop_sizes == (6,) * pupil.n_segments and not any(outline.kinds)
    start = outline.vertices.values.reshape(-1, 6, 2)
    edge = np.roll(start, -1, axis=1) - start
    radius_m = pupil.circumscribed_diameter_m / 2
    atol = ulps(16, radius_m**2)
    np.testing.assert_allclose(
        start.mean(axis=1), pupil.segment_centers_m, atol=atol, rtol=0
    )
    area_m2 = np.sum(start[..., 0] * edge[..., 1] - start[..., 1] * edge[..., 0], 1) / 2
    np.testing.assert_allclose(
        area_m2, 6 * np.sqrt(3) / 4 * 0.825**2, atol=atol, rtol=0
    )
    np.testing.assert_allclose(
        np.hypot(*np.moveaxis(start, -1, 0)).max(), radius_m, atol=atol, rtol=0
    )
    grid = ox.PixelGrid.regular((40, 41), 2 * radius_m / 40, "meter")
    x, y = np.meshgrid(*grid.regular_axes())
    inside = np.ones((pupil.n_segments, 40, 41), dtype=bool)
    for side in range(6):
        (x0, y0), (dx, dy) = start[:, side].T, edge[:, side].T
        along_x = np.multiply.outer(dx, y) - (dx * y0)[:, None, None]
        along_y = np.multiply.outer(dy, x) - (dy * x0)[:, None, None]
        inside &= along_x > along_y
    np.testing.assert_array_equal(pupil.sample(grid, per_segment=True), inside)
    for own, loop in zip(pupil.segment_outlines, start, strict=True):
        np.testing.assert_array_equal(own.vertices.values, loop)


@vv.regression
def test_parity_binary_pupil():
    """Fails if the binary entrance changes at any odd or even grid point.

    Test-only copy of the former binary union in host precision.
    """
    pupil = _pupil(1)
    for n in (32, 33):
        grid = ox.PixelGrid.pupil(n)
        x = (np.arange(n) - grid.center_x) * grid.step * pupil.circumscribed_diameter_m
        a = pupil.segment_point_to_point_m / 2
        expected = np.zeros(grid.shape, bool)
        for cx, cy in pupil.segment_centers_m:
            dx = np.sqrt(3) * np.abs(x - cx)
            dy = np.abs(x[:, None] - cy)
            expected |= (dy <= np.sqrt(3) / 2 * a) & (dx + dy <= np.sqrt(3) * a)
        np.testing.assert_array_equal(pupil.sample(grid), expected)
        np.testing.assert_array_equal(pupil.amplitude(grid), expected)


@vv.case("unit-segment-phase", "code-verification")
def test_union_never_exceeds_one():
    """Fails if a closed face belongs to both segments or to neither.

    Exact midpoint ownership at a vertex, a face, a gap and a half-open
    pixel. Fractional planes sum exactly with four samples per axis.
    """
    pupil = ox.SegmentedPupil(n_rings=1, segment_point_to_point_m=2)
    face = ox.PixelGrid.regular((2, 1), np.sqrt(3) / 2, "meter", center=(0, 0))
    masks = pupil.sample(face, per_segment=True)
    np.testing.assert_array_equal(masks[:, 1, 0], [1, 0, 0, 0, 0, 0, 0])
    separated = ox.SegmentedPupil(
        n_rings=1, segment_point_to_point_m=2, segment_gap_m=0.2
    )
    gap = ox.PixelGrid.regular((2, 1), np.sqrt(3) / 2 + 0.1, "meter", center=(0, 0))
    np.testing.assert_array_equal(separated.sample(gap)[:, 0], [1, 0])
    single = ox.SegmentedPupil(n_rings=0, segment_point_to_point_m=2)
    vertex = ox.PixelGrid.regular((1, 3), 1.0, "meter")
    np.testing.assert_array_equal(single.sample(vertex), [[1, 1, 1]])
    np.testing.assert_array_equal(single.sample(face, subpixels=2)[:, 0], [1, 0.5])
    grid = ox.PixelGrid.pupil(21)
    union = pupil.sample(grid, subpixels=4)
    np.testing.assert_array_equal(
        pupil.sample(grid, subpixels=4, per_segment=True).sum(0), union
    )
    assert np.max(union) == 1
    with pytest.raises(ValueError, match="subpixels"):
        pupil.sample(grid, subpixels=0)
    with pytest.raises(ValueError, match="meter"):
        pupil.sample(ox.PixelGrid.regular((2, 2), 1, "arcsec"))


@vv.case("unit-segment-phase", "solution-verification", refined_parameter="subpixels")
def test_pupil_area_ladder():
    """Fails if subpixel refinement leaves the center-sampled area unchanged.

    Measure convergence to the analytic area. Hard edges have no fixed
    order, so only the net refinement gain must be positive.
    """
    pupil = _pupil(1)
    grid = ox.PixelGrid.pupil(17)
    exact = 7 * 3 * np.sqrt(3) / 2 * 0.825**2
    pixel_area = (pupil.circumscribed_diameter_m / 17) ** 2
    errors = []
    for count in (1, 4, 8, 16, 32):
        area = np.asarray(pupil.sample(grid, subpixels=count)).sum() * pixel_area
        errors.append(abs(area / exact - 1))
    orders = np.log2(np.array(errors[1:-1]) / errors[2:])
    print("Relative area errors", np.array(errors), "fractional orders", orders)
    assert errors[-1] < errors[0] and orders.sum() > 0


@vv.regression
def test_parity_fractional_segments():
    """Fails if the old 16 by 16 midpoint masks move away from shared faces.

    Test-only copy of the former projection test on a gapped pupil.
    The fraction is an exactly representable count divided by 256.
    """
    pupil = _pupil(1)
    grid = ox.PixelGrid.pupil(13)
    pitch = pupil.circumscribed_diameter_m / 13
    axis = (np.arange(13) - 6) * pitch
    offsets = ((np.arange(16) + 0.5) / 16 - 0.5) * pitch
    points = (axis[:, None] + offsets).ravel()
    expected = []
    for cx, cy in pupil.segment_centers_m:
        mask = np.ones((points.size, points.size), bool)
        for angle in np.pi / 2 + np.arange(3) * np.pi / 3:
            projected = np.cos(angle) * (points - cx) + np.sin(angle) * (
                points[:, None] - cy
            )
            mask &= projected**2 <= (np.cos(np.pi / 6) * 0.825) ** 2
        expected.append(mask.reshape(13, 16, 13, 16).mean(axis=(1, 3)))
    actual = pupil.sample(grid, subpixels=16, per_segment=True)
    np.testing.assert_array_equal(actual, expected)
