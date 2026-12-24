"""Models built from Python numbers hold strong JAX leaves of one precision."""

import jax.numpy as jnp
import pytest
from hwoutils.leaves import check_tree

import optixstuff as ox
from optixstuff.grids import Frame, PixelGrid
from optixstuff.psflet_pack import TEMPLATE_ORIGIN, PsfletPack


def _focal_response():
    grid = PixelGrid.focal(2, 0.25, Frame(500.0, 1.0, "circumscribed"))
    return ox.FocalResponse(
        jnp.ones((1, 2, 2)) * (1 + 0j),
        jnp.ones((1, 1, 2, 2)) * (1 + 0j),
        grid,
        [12.0],
        wavelengths_nm=[500.0],
        wavelength_law="opd",
    )


def _psflet_pack():
    offsets = jnp.linspace(-1.0, 1.0, 5)
    templates = jnp.zeros((1, 1, 5, 5), dtype=jnp.float32)
    return PsfletPack(
        templates=templates,
        offsets=offsets,
        wavelengths_nm=[650.0],
        field_xy=[[0, 0]],
        template_origin=TEMPLATE_ORIGIN,
    )


BUILDERS = {
    "simple_pupil": lambda: ox.SimplePupil(
        circumscribed_diameter_m=6.0, collecting_area_m2=28.0
    ),
    "segmented_pupil": lambda: ox.SegmentedPupil(
        n_rings=1, segment_point_to_point_m=1.5, segment_gap_m=0.01
    ),
    "warm_surface": lambda: ox.WarmSurface(290.0, 0.5),
    "constant_throughput": lambda: ox.ConstantThroughput(0.8),
    "focal_response": _focal_response,
    "psflet_pack_narrow_templates": _psflet_pack,
}


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_python_numbers_become_strong_leaves(name):
    """Fails if a field keeps a Python number, a weak array or mixed precision.

    Truth source: the leaf rule of ``hwoutils.leaves.check_tree``. The check is
    exact (an empty violation tuple), with no numerical tolerance.
    """
    assert check_tree(BUILDERS[name]()) == ()
