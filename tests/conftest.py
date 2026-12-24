"""Shared fixtures for optixstuff tests."""

import importlib.util
import os
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import settings

import optixstuff as ox
from optixstuff.grids import PixelGrid
from optixstuff.linear_remainder import peak_row_norm

# Released hwoutils versions may not include the optional budget plugin yet.
pytest_plugins = []
if importlib.util.find_spec("hwoutils.testbudget") is not None:
    pytest_plugins.append("hwoutils.testbudget.plugin")
if importlib.util.find_spec("hwoutils.internal_refs") is not None:
    pytest_plugins.append("hwoutils.internal_refs")
if importlib.util.find_spec("hwoutils.precision_guard") is not None:
    pytest_plugins.append("hwoutils.precision_guard")
if importlib.util.find_spec("hwoutils.leaves_contract") is not None:
    pytest_plugins.append("hwoutils.leaves_contract")

# Drawn shapes are programs, so the quick tier draws the same examples every run: the
# unique-program count the CI gate compares must not move with the hypothesis seed.
settings.register_profile("quick", max_examples=25, deadline=None, derandomize=True)
settings.register_profile("nightly", max_examples=200, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "quick"))


@pytest.fixture(scope="session")
def phoenix():
    """A rough stellar spectrum: knots [nm] and photon flux density, peak one.

    The public PHOENIX-ACES 5800 K, log g 4.5, solar-metallicity spectrum
    (Husser et al. 2013, A&A 553, A6) as tabulated by
    ``skyscapes.io.from_phoenix``, cut to 535 to 665 nm (2972 knots, linear
    between them) and divided by its maximum.
    """
    path = Path(__file__).parent / "data" / "phoenix_5800K_logg4.5_535_665nm.npz"
    with np.load(path) as data:
        return data["wavelength_nm"], data["photon_flux_density"]


@pytest.fixture
def record_property(record_property):
    """Record test properties as Python values, which xdist can serialize."""

    def record(name, value):
        if isinstance(value, (np.generic, np.ndarray)):
            value = value.tolist()
        record_property(name, value)

    return record


def make_small_response():
    """Two modes in nm of the path on a small asymmetric complex field."""
    pupil = ox.SimplePupil(circumscribed_diameter_m=6.0, collecting_area_m2=28.0)
    grid = PixelGrid.regular((3, 4), 0.37, "lod", frame=pupil.frame(500.0))
    y, x = np.indices(grid.shape)
    return ox.FocalResponse(
        ((1 + 0.1 * x) + 1j * (0.4 - 0.2 * y))[None],
        np.stack([(0.3 + 0.2j) * (x + 1), (-0.2 + 0.4j) * (y + 1)])[None],
        grid,
        [7.3],
        wavelengths_nm=[500.0],
        wavelength_law="opd",
    )


@pytest.fixture
def small_response():
    """Two modes in nm of the path on a small asymmetric complex field."""
    return make_small_response()


def record_from_basis(
    *,
    command_law,
    bounded,
    pure_phase,
    path_gain,
    field,
    basis,
    scale,
    factor=1.0,
    wavelength_domain_nm,
    exact=None,
):
    """Return a remainder record of a command basis, with empty diagnostics."""
    field = jnp.asarray(field)
    factored = jnp.asarray(factor) * jnp.asarray(basis)
    dtype = jnp.result_type(field.real, factored.real, 1.0)
    scale = jnp.asarray(scale, dtype=dtype)
    return ox.LinearRemainder(
        command_law=command_law,
        is_exact=(bounded and command_law == "affine") if exact is None else exact,
        bounded=bounded,
        pure_phase=pure_phase,
        path_gain=jnp.asarray(path_gain, dtype=dtype),
        row_gain=peak_row_norm(factored, jnp.ones_like(scale), scale, field),
        scale=scale,
        wavelength_domain_nm=jnp.asarray(wavelength_domain_nm, dtype=dtype),
        center=0,
        probe_radii=jnp.empty((0, 0), dtype=dtype),
        probe_errors=jnp.empty((0, 0), dtype=dtype),
        suggested_radius=jnp.zeros((), dtype=dtype),
        exceedance_upper=jnp.ones((), dtype=dtype),
    )
