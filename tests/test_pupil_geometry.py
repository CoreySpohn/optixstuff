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
    # The frame holds the float64 diameter; the leaf is it at working precision.
    leaf = pupil.diameter("circumscribed")
    assert np.asarray(pupil.frame(500.0).diameter_m, dtype=leaf.dtype) == leaf
    assert pupil.pupil_id is None
    frame = pupil.frame(500.0, "inscribed")
    leaf = pupil.diameter("inscribed")
    assert np.asarray(frame.diameter_m, dtype=leaf.dtype) == leaf
    assert frame.diameter_convention == "inscribed"
    for name in ("diameter_m", "area_m2"):
        assert not hasattr(pupil, name)


@pytest.mark.parametrize("cls", [SimplePupil, SegmentedPupil])
def test_frame_takes_the_float64_construction_diameter(cls):
    """Fails if a pupil builds its static Frame from a working-precision leaf.

    Truth: the float64 diameters of the construction inputs, none of which is
    a float32 number (SimplePupil: the inputs 7.2 m and 6.1 m; SegmentedPupil:
    the closed-form ring diameters evaluated here in float64). Basis: the Frame
    is a static host value and must not depend on the leaf precision, so the
    pupil narrowed to float32 gives the identical Frame, and its diameter is
    within 4 float64 ULPs of the truth (the float32 rounding of the leaf is
    about 1e-8 relative, ten million times larger). A leaf replaced with
    ``eqx.tree_at`` is a new diameter, and the frame follows it. A pupil
    rebuilt with ``dataclasses.replace`` keeps the frame, and a batched pupil
    still builds.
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
    narrowed = canonical(pupil, precision="float32")
    for convention, diameter in truth.items():
        frame = pupil.frame(500.0, convention)
        assert narrowed.frame(500.0, convention) == frame
        np.testing.assert_array_max_ulp(
            np.float64(frame.diameter_m), np.float64(diameter), maxulp=4
        )
    moved = eqx.tree_at(lambda p: p.circumscribed_diameter_m, pupil, as_float_leaf(8.0))
    assert moved.frame(500.0).diameter_m == 8.0
    if cls is SimplePupil:
        # A rebuilt pupil keeps the float64 diameters of the one it copies.
        rebuilt = dataclasses.replace(narrowed, pupil_id="design-a")
        assert rebuilt.frame(500.0) == pupil.frame(500.0)
        # A batched pupil (for vmap) keeps no host copy and still builds.
        batched = cls(
            circumscribed_diameter_m=jnp.full(2, 7.2),
            collecting_area_m2=jnp.full(2, 30.0),
        )
        assert jax.vmap(lambda p: p.collecting_area_m2)(batched).shape == (2,)


@pytest.mark.parametrize("offset", [-1e-9, 1e-9])
def test_segment_edge_is_decided_in_float64(offset):
    """Fails if the segment mask is decided in float32 arithmetic.

    Truth: one flat-top hexagon of half-size a = 0.825 m centred on the axis
    has its top edge at y = sqrt(3) a / 2. A pixel centre is placed a relative
    1e-9 inside or outside that edge, far beyond float64 roundoff (1e-16) and
    well inside float32 rounding (6e-8), where float32 arithmetic puts the
    outer pixel inside. Basis: exact, the mask is 0 or 1, in both precisions,
    since the coverage is decided on the host from the float64 geometry.
    """
    from optixstuff.grids import PixelGrid

    a = 0.825
    pupil = SegmentedPupil(n_rings=0, segment_point_to_point_m=2 * a)
    # Row 1 of the grid lies at y = step * D_circ, with D_circ = 2 a for n = 0.
    step = np.sqrt(3) / 2 * a * (1 + offset) / (2 * a)
    grid = PixelGrid.regular((2, 1), step, "pupil_diameter", center=(0.0, 0.0))
    amplitude = np.asarray(pupil.amplitude(grid))
    np.testing.assert_array_equal(amplitude[:, 0], [1.0, 1.0 if offset < 0 else 0.0])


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
        pupil_id: None = None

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
