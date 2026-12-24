"""A warm surface against the black body of the constants."""

import numpy as np
import pytest
from hwoutils.constants import c, h, k_B
from hwoutils.testing import ulps

import optixstuff as ox
from optixstuff.spectral import Transmission


def test_a_surface_shines_as_its_share_of_a_black_body():
    """Fails if a factor of the radiance is lost, or an emissivity is misread.

    Closed form ``2 c / lambda^4 / expm1(h c / (lambda k T))`` in photons/s/m^2/nm/sr,
    times the emissivity, as a number or by wavelength. Eight operations at the scale of
    the exponent.
    """
    nm = np.array([500.0, 1000.0, 2000.0])
    exponent = h * c / (nm * 1e-9 * k_B * 290.0)
    radiance = 2 * c / (nm * 1e-9) ** 4 / np.expm1(exponent) * 1e-9
    table = Transmission(nm, [0.638, 0.638, 0.319])
    for emissivity, share in ((0.638, 0.638), (table, [0.638, 0.638, 0.319]), (0, 0)):
        np.testing.assert_allclose(
            ox.WarmSurface(290.0, emissivity).photon_radiance(nm),
            radiance * np.asarray(share),
            rtol=float(ulps(8, 1 + exponent.max())),
            atol=0,
        )
    for bad in (
        (0.0, 0.5),
        (np.nan, 0.5),
        (290.0, 1.2),
        (290.0, -0.1),
        (290.0, [0.1, 0.2]),
        (290.0, Transmission([500.0, 600.0], [0.5, 1.5])),
    ):
        with pytest.raises(ValueError):
            ox.WarmSurface(*bad)
