"""Pupil geometry from independent dimensions and header metadata."""

import inspect

import numpy as np
import pytest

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
    """Floating-point: 16 float64 eps for hex distances and six triangle areas."""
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
    np.testing.assert_allclose(
        [
            pupil.diameter("circumscribed"),
            pupil.diameter("inscribed"),
            pupil.collecting_area_m2,
        ],
        expected,
        rtol=16 * np.finfo(float).eps,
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


def test_sampled_amplitude_is_a_disk_for_simple_and_refused_for_segmented():
    """Fails if the disk amplitude moves or a pupil without one stops refusing.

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
    segmented = SegmentedPupil(n_rings=1, segment_point_to_point_m=1.0)
    with pytest.raises(NotImplementedError, match="SegmentedPupil"):
        segmented.amplitude(grid)
