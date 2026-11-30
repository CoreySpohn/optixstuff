"""Hardware owners of an image offset and their sum."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import make_telescope
from hwoutils.testing import ulps

import optixstuff as ox


def _view(element_mas=None, registration_mas=None, extra=()):
    elements = (
        ox.ConstantThroughput(0.9, name="a", image_offset_mas=element_mas),
        *extra,
    )
    return ox.Observatory(
        make_telescope(),
        (
            ox.Instrument(
                "a",
                attenuating_elements=elements,
                detector=ox.IdealDetector(
                    pixel_scale_arcsec=0.01,
                    shape=(8, 8),
                    registration_mas=registration_mas,
                ),
            ),
        ),
    ).select("a")


def test_default_holds_no_leaf_and_reports_none():
    """Fails if an unset offset adds a leaf or a value to the hardware.

    Truth: leaf counts of the same module with the field absent (compared
    through the tree structure of an element built without the keyword) and
    an exact None from the view.
    """
    element = ox.ConstantThroughput(0.9)
    with_offset = ox.ConstantThroughput(0.9, image_offset_mas=[1.0, 2.0])
    assert len(jax.tree_util.tree_leaves(with_offset)) == (
        len(jax.tree_util.tree_leaves(element)) + 1
    )
    assert element.image_offset_mas is None
    assert _view().image_offset_arcsec() is None


def test_view_sums_the_element_trains_and_the_detector_in_arcsec():
    """Fails if an owner is dropped or the unit is wrong.

    Truth: closed-form sum of 12 + 5 + 1 and -3 + 2 + 0.5 mas, divided by
    1000; float arithmetic on three terms, 4 ulp.
    """
    extra = (ox.ConstantThroughput(1.0, name="b", image_offset_mas=[5.0, 2.0]),)
    view = _view([12.0, -3.0], [1.0, 0.5], extra)
    np.testing.assert_allclose(
        view.image_offset_arcsec(),
        [0.018, -0.0005],
        rtol=0,
        atol=float(ulps(4, 0.018)),
    )
    assert _view(registration_mas=[1.0, 0.5]).image_offset_arcsec().shape == (2,)


def test_offset_is_a_differentiable_leaf():
    """Fails if the offset cannot be a traced or differentiated leaf.

    Truth: the view is linear in each owner, so the gradient of the x
    component with respect to the element offset is exactly [1e-3, 0].
    """
    view = _view([12.0, -3.0])

    def x_arcsec(offset):
        edited = eqx.tree_at(
            lambda v: v.instrument.attenuating_elements[0].image_offset_mas,
            view,
            offset,
        )
        return edited.image_offset_arcsec()[0]

    gradient = jax.jit(jax.grad(x_arcsec))(jnp.array([12.0, -3.0]))
    np.testing.assert_allclose(gradient, [1e-3, 0.0], rtol=1e-6)


def test_offset_must_be_a_pair():
    """Fails if a scalar or a longer vector is accepted as an offset."""
    with pytest.raises(ValueError, match="shape"):
        ox.ConstantThroughput(1.0, image_offset_mas=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="shape"):
        ox.IdealDetector(pixel_scale_arcsec=0.01, shape=(8, 8), registration_mas=1.0)


def test_telescope_train_may_not_carry_an_image_offset():
    """Fails if an offset upstream of the coronagraph is summed or silently kept.

    Truth: an offset before the coronagraph moves the star on the mask, which
    is a pointing error and not a displacement of the finished image, so the
    telescope refuses it at construction with a ValueError that names the
    element, while an unset telescope element is accepted.
    """
    with pytest.raises(ValueError, match="mirror"):
        make_telescope(
            attenuating_elements=(
                ox.ConstantThroughput(0.9, name="mirror", image_offset_mas=[1, 2]),
            )
        )
    make_telescope(attenuating_elements=(ox.ConstantThroughput(0.9, name="mirror"),))
    assert _view().image_offset_arcsec() is None


def test_an_offset_written_onto_the_telescope_is_refused_at_select():
    """Fails if ``eqx.tree_at`` can slip a telescope-train offset past the check.

    Truth: the same rule as at construction; ``tree_at`` skips
    ``__check_init__``, so the view refuses the offset by name when it is
    built.
    """
    observatory = ox.Observatory(
        make_telescope(
            attenuating_elements=(ox.ConstantThroughput(0.9, name="mirror"),)
        ),
        (
            ox.Instrument(
                "a",
                detector=ox.IdealDetector(pixel_scale_arcsec=0.01, shape=(8, 8)),
            ),
        ),
    )
    edited = eqx.tree_at(
        lambda o: o.telescope.attenuating_elements[0].image_offset_mas,
        observatory,
        jnp.array([1.0, 2.0]),
        is_leaf=lambda x: x is None,
    )
    with pytest.raises(ValueError, match="mirror"):
        edited.select("a")
