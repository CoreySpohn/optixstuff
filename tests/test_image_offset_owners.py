"""The detector registration is the one owner of the image offset."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import make_telescope
from hwoutils.testing import ulps

import optixstuff as ox


def _view(registration_mas=None):
    return ox.Observatory(
        make_telescope(),
        (
            ox.Instrument(
                "a",
                attenuating_elements=(ox.ConstantThroughput(0.9, name="a"),),
                detector=ox.IdealDetector(
                    pixel_scale_arcsec=0.01,
                    shape=(8, 8),
                    registration_mas=registration_mas,
                ),
            ),
        ),
    ).select("a")


def test_default_reports_none():
    """Fails if an unset registration reports a value (exact None expected)."""
    assert _view().image_offset_arcsec() is None


def test_view_reports_the_registration_in_arcsec():
    """Fails if the unit is wrong.

    Truth: 12 and -3 mas divided by 1000; one division, 4 ulp.
    """
    np.testing.assert_allclose(
        _view([12.0, -3.0]).image_offset_arcsec(),
        [0.012, -0.003],
        rtol=0,
        atol=float(ulps(4, 0.012)),
    )


def test_offset_is_a_differentiable_leaf():
    """Fails if the registration cannot be a traced or differentiated leaf.

    Truth: the view is linear in the registration, so the gradient of the x
    component is exactly [1e-3, 0].
    """
    view = _view([12.0, -3.0])

    def x_arcsec(offset):
        edited = eqx.tree_at(
            lambda v: v.instrument.detector.registration_mas, view, offset
        )
        return edited.image_offset_arcsec()[0]

    gradient = jax.jit(jax.grad(x_arcsec))(jnp.array([12.0, -3.0]))
    np.testing.assert_allclose(gradient, [1e-3, 0.0], rtol=1e-6)


def test_offset_must_be_a_pair():
    """Fails if a scalar is accepted as a registration."""
    with pytest.raises(ValueError, match="shape"):
        ox.IdealDetector(pixel_scale_arcsec=0.01, shape=(8, 8), registration_mas=1.0)
