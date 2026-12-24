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
    hexagon, and the farthest corner lies on the circumscribed circle. ``amplitude`` is
    the sum of the shares of the single loops.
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
    single = sum(own.shares(grid) for own in pupil.segment_outlines)
    drawn = pupil.amplitude(grid)
    rounding = ulps(256, np.ones((), drawn.dtype))
    np.testing.assert_allclose(drawn, single, atol=float(rounding), rtol=0)
    for own, loop in zip(pupil.segment_outlines, start, strict=True):
        np.testing.assert_array_equal(own.vertices.values, loop)
