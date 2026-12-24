"""Pupil geometry from independent dimensions and header metadata."""

import dataclasses
import inspect

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.leaves import as_float_leaf

from optixstuff import AbstractPupil, SegmentedPupil, SimplePupil


def concrete_subclasses(base):
    result = []
    for cls in base.__subclasses__():
        if not inspect.isabstract(cls):
            result.append(cls)
        result.extend(concrete_subclasses(cls))
    return result


@pytest.mark.parametrize("cls", concrete_subclasses(AbstractPupil))
def test_pupil_contract(cls):
    """Floating-point: 16 working-precision eps for hex distances and areas."""
    if cls is SimplePupil:
        pupil = cls(
            circumscribed_diameter_m=6.0,
            inscribed_diameter_m=5.0,
            collecting_area_m2=20.0,
        )
        expected = (6.0, 5.0, 20.0)
    elif cls is SegmentedPupil:
        n, a, gap = 2, 0.825, 0.004
        pitch = np.sqrt(3) * a + gap
        pupil = cls(n_rings=n, segment_point_to_point_m=2 * a, segment_gap_m=gap)
        # Extreme outer-ring vertex and nearest reentrant perimeter vertex.
        circ = 2 * np.hypot(np.sqrt(3) * n * pitch / 2 + a, n * pitch / 2)
        insc = 2 * np.hypot(np.sqrt(3) * n * pitch / 2 + a / 2, np.sqrt(3) * a / 2)
        area = (1 + 3 * n * (n + 1)) * 6 * (np.sqrt(3) / 4) * a * a
        expected = (circ, insc, area)
    else:
        pytest.fail(f"Add a primitive fixture for {cls.__name__}")
    diameters = [pupil.diameter("circumscribed"), pupil.diameter("inscribed")]
    np.testing.assert_allclose(
        diameters,
        expected[:2],
        rtol=16 * np.finfo(jnp.result_type(*diameters)).eps,
    )
    # The area is a leaf in the working precision.
    np.testing.assert_allclose(
        pupil.collecting_area_m2,
        expected[2],
        rtol=16 * np.finfo(pupil.collecting_area_m2.dtype).eps,
    )
    assert pupil.diameter("inscribed") < pupil.diameter("circumscribed")
    with pytest.raises(ValueError, match="convention"):
        pupil.diameter("effective")
    assert pupil.frame(500.0).diameter_m == pupil.diameter("circumscribed")
    frame = pupil.frame(500.0, "inscribed")
    assert frame.diameter_m == pupil.diameter("inscribed")
    assert frame.diameter_convention == "inscribed"
    for name in ("diameter_m", "area_m2"):
        assert not hasattr(pupil, name)


@pytest.mark.parametrize("cls", [SimplePupil, SegmentedPupil])
def test_frame_takes_the_float64_construction_diameter(cls):
    """Fails if a pupil diameter is a leaf or its Frame depends on the precision.

    Truth: the float64 diameters of the construction inputs, none of which is
    a float32 number (SimplePupil: the inputs 7.2 m and 6.1 m; SegmentedPupil:
    the closed-form ring diameters evaluated here in float64). Basis:
    floating-point, the frame diameter is within 4 float64 ULPs of the truth,
    while the float32 rounding of a diameter is about 1e-8 relative, ten
    million times larger, so a diameter stored as a working-precision leaf
    fails after narrowing. The diameters are static host floats and the
    collecting area is the only leaf, so narrowing the pupil to float32 leaves
    the Frame identical. A SimplePupil rebuilt with ``dataclasses.replace`` at
    8.3 m, also not a float32 number, has a frame of exactly 8.3 m.
    """
    from hwoutils.leaves import canonical

    if cls is SimplePupil:
        pupil = cls(
            circumscribed_diameter_m=7.2,
            inscribed_diameter_m=6.1,
            collecting_area_m2=30.0,
        )
        truth = {"circumscribed": 7.2, "inscribed": 6.1}
    else:
        n, a, gap = 2, 0.825, 0.004
        pitch = np.sqrt(3) * a + gap
        pupil = cls(n_rings=n, segment_point_to_point_m=2 * a, segment_gap_m=gap)
        truth = {
            "circumscribed": 2
            * np.hypot(np.sqrt(3) * n * pitch / 2 + a, n * pitch / 2),
            "inscribed": 2
            * np.hypot(np.sqrt(3) * n * pitch / 2 + a / 2, np.sqrt(3) * a / 2),
        }
    leaves = jax.tree.leaves(pupil)
    assert len(leaves) == 1 and leaves[0] is pupil.collecting_area_m2
    narrowed = canonical(pupil, precision="float32")
    for convention, diameter in truth.items():
        assert type(pupil.diameter(convention)) is float
        frame = pupil.frame(500.0, convention)
        assert narrowed.frame(500.0, convention) == frame
        np.testing.assert_array_max_ulp(
            np.float64(frame.diameter_m), np.float64(diameter), maxulp=4
        )
    if cls is SimplePupil:
        rebuilt = dataclasses.replace(narrowed, circumscribed_diameter_m=8.3)
        assert rebuilt.frame(500.0).diameter_m == 8.3


def test_a_traced_or_array_diameter_is_refused_and_the_area_batches():
    """Fails if a pupil takes a diameter it cannot hold as a static host float.

    Truth: the structural contract. A diameter, segment size or gap built
    under ``jax.jit`` is a tracer and raises TypeError at construction; an
    array diameter raises ValueError; both messages name the collecting area as
    the quantity to batch. A pupil with a scalar diameter and an array area
    builds, and ``jax.vmap`` over it returns the areas. Exact: refusals and an
    identity map.
    """
    with pytest.raises(TypeError, match="collecting_area_m2"):
        jax.jit(
            lambda d: SimplePupil(circumscribed_diameter_m=d, collecting_area_m2=30.0)
        )(7.2)
    with pytest.raises(TypeError, match="segment_gap_m"):
        jax.jit(
            lambda g: SegmentedPupil(
                n_rings=1, segment_point_to_point_m=1.0, segment_gap_m=g
            )
        )(0.01)
    with pytest.raises(ValueError, match="collecting_area_m2"):
        SimplePupil(
            circumscribed_diameter_m=jnp.full(2, 7.2),
            collecting_area_m2=jnp.full(2, 30.0),
        )
    with pytest.raises(ValueError, match="at most the circumscribed one"):
        SimplePupil(
            circumscribed_diameter_m=6.0,
            inscribed_diameter_m=7.0,
            collecting_area_m2=30.0,
        )
    batched = SimplePupil(
        circumscribed_diameter_m=7.2, collecting_area_m2=jnp.asarray([30.0, 31.0])
    )
    areas = jax.vmap(lambda p: p.collecting_area_m2)(batched)
    np.testing.assert_array_equal(areas, batched.collecting_area_m2)


def test_pupils_of_one_diameter_share_a_compiled_program():
    """Fails if a new collecting area retraces, or a new diameter does not.

    Truth: the count of Python traces of one ``eqx.filter_jit`` function built
    inside the test. The area is a leaf, so two pupils of one diameter and
    different areas trace once; the diameter is static, so a third pupil of
    another diameter traces again. Exact counts, as deltas within the test.
    """
    traces = []

    @eqx.filter_jit
    def area_per_diameter(pupil):
        traces.append(None)
        return pupil.collecting_area_m2 / pupil.diameter("circumscribed")

    first = SimplePupil(circumscribed_diameter_m=7.2, collecting_area_m2=30.0)
    area_per_diameter(first)
    area_per_diameter(dataclasses.replace(first, collecting_area_m2=31.0))
    assert len(traces) == 1
    area_per_diameter(dataclasses.replace(first, circumscribed_diameter_m=8.3))
    assert len(traces) == 2


def _hexagon_edge(edge):
    """Pupil, edge height in meters, circumscribed diameter and covered side.

    ``single``: one flat-top hexagon of half-size a = 0.825 m on the axis, top
    edge at y = sqrt(3) a / 2, covered below. ``ring``: one ring with a = 0.75 m
    and a gap of 0.3 m; the outer segment above the axis is centered at
    y = p = sqrt(3) a + gap and its lower edge at y = p - sqrt(3) a / 2, covered
    above. Every value is the closed form evaluated here in float64.
    """
    if edge == "single":
        a = 0.825
        pupil = SegmentedPupil(n_rings=0, segment_point_to_point_m=2 * a)
        return pupil, np.sqrt(3) / 2 * a, 2 * a, -1
    a, gap = 0.75, 0.3
    pupil = SegmentedPupil(n_rings=1, segment_point_to_point_m=2 * a, segment_gap_m=gap)
    pitch = np.sqrt(3) * a + gap
    circumscribed = 2 * np.hypot(np.sqrt(3) * pitch / 2 + a, pitch / 2)
    return pupil, pitch - np.sqrt(3) / 2 * a, circumscribed, 1


@pytest.mark.parametrize("offset", [-1e-9, 1e-9])
@pytest.mark.parametrize("edge", ["single", "ring"])
def test_segment_edge_is_decided_in_float64(edge, offset):
    """Fails if the segment mask is decided in float32 arithmetic or geometry.

    Truth: the closed-form edge heights of ``_hexagon_edge``. A pixel center
    is placed a relative 1e-9 inside or outside the edge, far beyond float64
    roundoff (1e-16) and well inside float32 rounding (6e-8), where float32
    arithmetic in the comparisons puts the outer pixel inside. The ring case
    has a gap of 0.2 segment sizes, so its edge height and the circumscribed
    scale of the grid depend on size and gap with different weights: a size
    and gap rounded to float32 before the geometry (0.3 m is not a float32
    number) move the edge by about 7e-9 relative to the grid, and the mask
    flips. The single hexagon has D = 2a and does not see that rounding.
    Basis: exact, the mask is 0 or 1, for the host geometry.
    """
    from optixstuff.grids import PixelGrid

    pupil, height, circumscribed, covered = _hexagon_edge(edge)
    # Row 0 is the axis, inside the center segment; row 1 lies at
    # y = step * D_circ, a relative ``offset`` from the edge.
    step = height * (1 + offset) / circumscribed
    grid = PixelGrid.regular((2, 1), step, "pupil_diameter", center=(0.0, 0.0))
    amplitude = np.asarray(pupil.amplitude(grid))
    expected = 1.0 if np.sign(offset) == covered else 0.0
    np.testing.assert_array_equal(amplitude[:, 0], [1.0, expected])


def test_sampled_amplitude_of_a_simple_pupil_is_the_lattice_disk():
    """Fails if the disk amplitude of a filled circular pupil moves.

    Truth: the pixel count of a radius-0.5 disk on a 64-pixel pupil grid, which
    is the exact integer lattice count of x^2 + y^2 <= 0.25 with half-pixel
    centres (counted independently here with integers); tolerance is exact
    because every value is 0 or 1.
    """
    from optixstuff.grids import PixelGrid

    grid = PixelGrid.pupil(64)
    pupil = SimplePupil(circumscribed_diameter_m=6.0, collecting_area_m2=28.0)
    amplitude = np.asarray(pupil.amplitude(grid))
    k = np.arange(64) - 31.5
    lattice = (k[None, :] ** 2 + k[:, None] ** 2) <= 0.25 * 64**2
    np.testing.assert_array_equal(amplitude, lattice.astype(float))
    assert set(np.unique(amplitude)) == {0.0, 1.0}


def test_a_pupil_without_a_sampled_form_refuses_by_name():
    """Fails if the abstract amplitude stops refusing by class name."""

    class Bare(AbstractPupil):
        collecting_area_m2: jax.Array = eqx.field(default=1.0, converter=as_float_leaf)

        def diameter(self, convention):
            return 1.0

    from optixstuff.grids import PixelGrid

    with pytest.raises(NotImplementedError, match="Bare"):
        Bare().amplitude(PixelGrid.pupil(8))


@pytest.mark.parametrize("n_rings", [0, 1, 2])
def test_segmented_amplitude_area_matches_the_hexagon_area_formula(n_rings):
    """Fails if the sampled segments drift from the stated geometry.

    Truth: the analytic collecting area (1+3n(n+1))*6*(sqrt(3)/4)*a^2 for a
    gap of 0.1 segment sizes. The sampled area is a pixel count whose edge error
    scales with the perimeter, so the basis is 2 percent at 512 pixels across
    the circumscribed diameter (measured about 0.2 percent). Gaps must be dark:
    the lit fraction of a gapped pupil is below that of the closed one.
    """
    from optixstuff.grids import PixelGrid

    grid = PixelGrid.pupil(512)
    pupil = SegmentedPupil(
        n_rings=n_rings, segment_point_to_point_m=1.0, segment_gap_m=0.1
    )
    lit = float(np.asarray(pupil.amplitude(grid)).sum())
    sampled_area = lit * (grid.step * pupil.circumscribed_diameter_m) ** 2
    assert float(sampled_area) == pytest.approx(
        float(pupil.collecting_area_m2), rel=2e-2
    )
    closed = SegmentedPupil(n_rings=n_rings, segment_point_to_point_m=1.0)
    closed_area = (
        float(np.asarray(closed.amplitude(grid)).sum())
        * (grid.step * closed.circumscribed_diameter_m) ** 2
    )
    assert float(closed_area) == pytest.approx(
        float(closed.collecting_area_m2), rel=2e-2
    )
