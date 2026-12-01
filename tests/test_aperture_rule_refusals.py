"""Aperture rule parameters: which values are accepted and how a refusal reads."""

import numpy as np
import pytest

from optixstuff.apertures import Circular, HalfMaximum

BAD_RADII = [0.0, -0.7, np.nan, np.inf, -np.inf]
BAD_FRACTIONS = [0.0, 1.0, -0.1, 1.5, np.nan, np.inf]


@pytest.mark.parametrize("radius", BAD_RADII)
def test_circular_refuses_a_bad_radius(radius):
    """Fails if a bad radius is accepted or its message changes."""
    with pytest.raises(ValueError) as err:
        Circular(radius)
    assert str(err.value) == "radius_lod must be finite and in (0.0, inf)"


@pytest.mark.parametrize("radius", [1e-9, 0.7, 25.0])
def test_circular_accepts_a_positive_radius(radius):
    """Fails if a finite positive radius is refused."""
    assert Circular(radius).radius_lod == radius


@pytest.mark.parametrize("fraction", BAD_FRACTIONS)
def test_half_maximum_refuses_a_bad_fraction(fraction):
    """Fails if a fraction outside (0, 1) is accepted or its message changes."""
    with pytest.raises(ValueError) as err:
        HalfMaximum(fraction)
    assert str(err.value) == "fraction must be finite and in (0.0, 1.0)"


@pytest.mark.parametrize("fraction", [1e-9, 0.5, 1 - 1e-12])
def test_half_maximum_accepts_an_interior_fraction(fraction):
    """Fails if a fraction strictly inside the unit interval is refused."""
    assert HalfMaximum(fraction).fraction == fraction
