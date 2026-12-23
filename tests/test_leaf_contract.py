"""Models built from Python numbers hold strong JAX leaves of one precision."""

import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.leaves import HostGrid, check_tree
from hwoutils.precision import float_dtype, precision_of

import optixstuff as ox
from optixstuff.apertures import Circular
from optixstuff.grids import Frame, PixelGrid
from optixstuff.psflet_pack import TEMPLATE_ORIGIN, PsfletPack
from optixstuff.spectral import Band


def _focal_response():
    grid = PixelGrid.focal(2, 0.25, Frame(500.0, 1.0, "circumscribed"))
    return ox.FocalResponse(
        jnp.ones((2, 2)) * (1 + 0j),
        jnp.ones((1, 2, 2)) * (1 + 0j),
        grid,
        12.0,
        500.0,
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


def _lenslet():
    return ox.LensletDisperser(
        pitch_m=174e-6,
        pixsize_m=13e-6,
        angle_rad=0.46,
        lam_ref_nm=660.0,
        pix_per_reselt=2.0,
        dispersion_coeffs=[100.0, 0.0],
        psflet_params=[0.7],
        psflet_ref_nm=660.0,
        grid_kind="square",
        n_lenslets=8,
        psflet_kind="gaussian",
        detector_shape=(256, 256),
    )


BUILDERS = {
    "post_processing": lambda: ox.PostProcessing(background_variance_factor=1.0),
    "instrument_flux_scale": lambda: ox.Instrument(
        "imager",
        detector=ox.IdealDetector(pixel_scale_arcsec=0.01, shape=(64, 96)),
    ),
    "simple_pupil": lambda: ox.SimplePupil(
        circumscribed_diameter_m=6.0, collecting_area_m2=28.0
    ),
    "segmented_pupil": lambda: ox.SegmentedPupil(
        n_rings=1, segment_point_to_point_m=1.5, segment_gap_m=0.01
    ),
    "warm_emission": lambda: ox.WarmEmission(290.0, 0.5),
    "warm_surface": lambda: ox.WarmSurface(290.0, 0.5),
    "constant_throughput": lambda: ox.ConstantThroughput(0.8),
    "lenslet_disperser": _lenslet,
    "rates_python_numbers": lambda: ox.Rates(
        (Band(400, 500),), "photon", planet=1.0, thermal=2.0, n_pix=3.0
    ),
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


def _records():
    axis = np.array([0.5, 1.0, 2.0, 4.0])
    tau = np.array([0.05, 0.3, 0.6, 0.7])
    area = np.array([0.8, 0.9, 1.0, 1.0])
    frame = Frame(500.0, 6.0, "circumscribed")
    sky = ox.SampledProfile(
        axis, tau, quantity="uniform_sky_response", frame=frame, interpolation="linear"
    )

    def record(diameters, rows, uniform_sky=None):
        leak = np.array([1e-6, 1e-8, 3e-10, 1e-10]) * (1 + np.arange(rows))[:, None]
        return ox.PerformanceCurves(
            axis,
            frame,
            Circular(0.7),
            tau,
            area,
            leak,
            leak / area,
            leak / tau,
            1.1,
            8.0,
            stellar_diameters_lod=diameters,
            throughput_variance=tau,
            core_area_variance_lod2=area,
            leakage_fraction_variance=leak,
            leakage_density_variance_lod2=leak / area,
            uniform_sky=uniform_sky,
        )

    return {
        "sampled_profile": sky,
        "curves_one_diameter": record(0.01, 1),
        "curves_k_diameters": record([0.0, 0.05, 0.2], 3, uniform_sky=sky),
    }


@pytest.mark.parametrize(
    "name", ["sampled_profile", "curves_one_diameter", "curves_k_diameters"]
)
def test_performance_records_hold_working_precision_leaves(name):
    """Fails if a record keeps NumPy tables, fits or axes as leaves.

    Truth source: the leaf rule of ``hwoutils.leaves.check_tree`` and the
    construction precision of ``hwoutils.precision.float_dtype``. Exact: an
    empty violation tuple, one precision, and static float64 host axes.
    """
    record = _records()[name]
    assert check_tree(record) == ()
    assert precision_of(record) == float_dtype()
    assert isinstance(record.separation_lod, HostGrid)
    assert record.separation_lod.values.dtype == np.float64
    diameters = getattr(record, "stellar_diameters_lod", None)
    assert diameters is None or isinstance(diameters, HostGrid)
