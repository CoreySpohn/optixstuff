"""The cubic-spline read of ``resample``: samples of a density, integrals of cells."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import ulps

from optixstuff.grids import (
    Image,
    Measure,
    PixelGrid,
    SkyOrientation,
    coverage,
    resample,
)

DENSITY = Measure.density("grid")


@pytest.mark.parametrize("flip", [1.0, -1.0], ids=["same", "flipped"])
def test_a_cubic_field_is_read_exactly(flip):
    """Fails if the spline loses its prefilter, its end condition, an axis or the area.

    Truth: algebra. The not-a-knot spline of a cubic is the cubic, so the separable
    field q(y) p(x), stored on 36 by 52 cells of 0.22 by 0.3 arcsec, reads as itself at
    the centers of pixels of 0.37 by 0.29 arcsec. As cell integrals (the field times the
    cell area) it reads as the product of the exact integrals over each pixel.

    Floating-point basis. Allow 128 operations at the largest value for the coordinate
    map, the prefilter and the sums over two axes.
    """

    def p(t):
        return 1.0 + 0.05 * t - 4e-3 * t**2 + 3e-4 * t**3

    def p_integral(t):
        return t + 0.025 * t**2 - 4e-3 / 3 * t**3 + 7.5e-5 * t**4

    def q(t):
        return 0.7 - 0.03 * t + 2e-3 * t**2 - 5e-4 * t**3

    def q_integral(t):
        return 0.7 * t - 0.015 * t**2 + 2e-3 / 3 * t**3 - 1.25e-4 * t**4

    source = PixelGrid((36, 52), 25.5, 17.5, ((0.3, 0.0), (0.0, 0.22)), "arcsec")
    target = PixelGrid(
        (22, 35), 17.2, 10.9, ((0.37 * flip, 0.0), (0.0, 0.29)), "arcsec"
    )
    x, y = source.coordinates()
    tx, ty = (np.asarray(v) for v in target.coordinates())
    integrals = (q_integral(ty + 0.145) - q_integral(ty - 0.145)) * (
        p_integral(tx + 0.185) - p_integral(tx - 0.185)
    )
    for measure, data, expected in (
        (DENSITY, q(y) * p(x), q(ty) * p(tx)),
        (Measure.integral(), q(y) * p(x) * source.pixel_area, integrals),
    ):
        read = resample(
            Image(data, source, (), measure, "flux", "cubic_spline"), target
        )
        assert read.measure == measure
        known = np.asarray(
            coverage(source, target, reconstruction="cubic_spline", measure=measure)
        )
        assert known.sum() > 300
        np.testing.assert_allclose(
            np.asarray(read.data)[known],
            expected[known],
            rtol=0,
            atol=float(ulps(128, np.max(np.abs(expected[known])))),
        )


def test_a_rotation_is_refused_also_when_it_is_traced():
    """Fails if a target that is rotated, or may be under ``jit``, is read unturned.

    The spline matrices work along the axes. A target that shares the orientation of the
    source reads under a traced pixel scale, to 128 roundings.
    """
    orientation = SkyOrientation(0.0)
    source = PixelGrid.regular((40, 40), 0.5, "arcsec", orientation=orientation)
    x, y = source.coordinates()
    image = Image(1.0 + 0.01 * x - 0.02 * y, source, (), DENSITY, "f", "cubic_spline")

    def turned(angle):
        return PixelGrid.regular(
            (12, 12), 0.7, "arcsec", orientation=SkyOrientation(angle)
        )

    with pytest.raises(NotImplementedError, match="rotated"):
        resample(image, turned(45.0))
    with pytest.raises(NotImplementedError, match="orientation"):
        jax.jit(lambda angle: resample(image, turned(angle)).data)(30.0)

    def scaled(step, orientation=orientation):
        basis = ((step, 0.0), (0.0, step))
        grid = PixelGrid((12, 12), 5.5, 5.5, basis, "arcsec", None, orientation)
        return resample(image, grid).data

    with pytest.raises(NotImplementedError, match="rotated"):
        jax.jit(lambda step: scaled(step, SkyOrientation(45.0)))(0.7)

    np.testing.assert_allclose(
        jax.jit(scaled)(jnp.asarray(0.7)), scaled(0.7), rtol=float(ulps(128, 1.0))
    )
