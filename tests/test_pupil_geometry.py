"""Pupil geometry from independent dimensions and header metadata."""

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
    assert pupil.pupil_id is None
    frame = pupil.frame(500.0, "inscribed")
    assert frame.diameter_m == pupil.diameter("inscribed")
    assert frame.diameter_convention == "inscribed"
    for name in ("diameter_m", "area_m2"):
        assert not hasattr(pupil, name)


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
