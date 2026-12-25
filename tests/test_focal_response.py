"""The linear response of a focal field: its layout, its record and its modes."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import (
    make_small_response,
    record_from_basis,
)
from hwoutils.leaves import canonical
from hwoutils.status import NO_LINEAR_BOUND, NONFINITE, OUT_OF_LINEAR_RANGE
from hwoutils.testing import ulps

import optixstuff as ox
from optixstuff.grids import Frame, PixelGrid


def test_focal_response_integrates_density_over_the_grid():
    """Fails if either amplitude skips or repeats the pixel-area conversion."""
    grid = PixelGrid.focal(2, 0.25, Frame(500.0, 1.0, "circumscribed"))
    nominal = jnp.array([[[1 + 2j, -3j], [2 - 1j, 0.5j]]])
    jacobian = jnp.array([[[[0.5j, 1.0], [-2 * (1 + 1j), 0.0]]]])
    response = ox.FocalResponse(
        nominal, jacobian, grid, [12.0], wavelengths_nm=[500.0], wavelength_law="opd"
    )
    e_pixel, g_pixel = response.per_pixel()
    np.testing.assert_allclose(
        [jnp.sum(jnp.abs(e_pixel) ** 2), jnp.sum(jnp.abs(g_pixel) ** 2)],
        [19.25 / 16.0, 9.25 / 16.0],
        rtol=1e-7,
    )


def test_focal_response_requires_law_matching_layout(small_response):
    """The response layout contract is exact (mutation, no numeric tolerance).

    Fails if the law defaults to OPD, accepts unknown values, or permits
    scaling an already tabulated sensitivity.
    """
    r = small_response
    with pytest.raises(TypeError, match="wavelength_law"):
        ox.FocalResponse(r.e_nom, r.G, r.grid, r.input_energy, wavelengths_nm=[500.0])
    assert replace(r, wavelength_law=None).wavelengths_nm.shape == (1,)
    with pytest.raises(ValueError, match="e_nom"):
        replace(r, e_nom=r.e_nom[0], G=r.G[0])
    with pytest.raises(ValueError, match=r"opd.*amplitude"):
        replace(r, wavelength_law="unknown")
    with pytest.raises(ValueError, match="wavelength_law=None"):
        replace(
            r,
            e_nom=jnp.repeat(r.e_nom, 2, axis=0),
            G=jnp.repeat(r.G, 2, axis=0),
            input_energy=[1, 2],
        )


def _bounded_record(n_modes=2):
    """A bounded pure-phase record at the 500 nm node of ``small_response``.

    Unit modes on three grid points with a unit path gain: for two modes the
    bound of a displacement is its squared Euclidean norm.
    """
    return record_from_basis(
        command_law="exponential",
        bounded=True,
        pure_phase=True,
        path_gain=1.0,
        field=jnp.ones(3),
        basis=jnp.ones((n_modes, 3)),
        scale=jnp.ones(n_modes),
        factor=1j,
        wavelength_domain_nm=(500.0, 500.0),
    )


def test_missing_record_sets_no_linear_bound(small_response):
    """Fails if a linear law without a bound reports a curable range exit.

    A response with no record, or with a record that is neither exact nor
    bounded, sets NO_LINEAR_BOUND on every wavelength and displacement, even
    a zero one, and never OUT_OF_LINEAR_RANGE. A bounded record past its
    tolerance or off its node sets OUT_OF_LINEAR_RANGE. A complex
    coefficient is refused before arithmetic.
    """
    response = small_response
    eps = jnp.array([[0.0, 0.0], [1.0, 0.0]])
    unbounded = replace(_bounded_record(), bounded=False)
    for record in (None, unbounded):
        open_law = replace(response, remainder=record, tolerance=0.006)
        np.testing.assert_array_equal(
            open_law.command_status(eps), [NO_LINEAR_BOUND] * 2
        )
        np.testing.assert_array_equal(
            open_law.wavelength_status(jnp.array([500.0, 600.0])),
            [NO_LINEAR_BOUND] * 2,
        )
    bounded = replace(response, remainder=_bounded_record(), tolerance=0.006)
    out = OUT_OF_LINEAR_RANGE
    np.testing.assert_array_equal(bounded.command_status(eps), [0, out])
    with pytest.raises(TypeError, match="real floating"):
        bounded.command_status(jnp.array([[0.0, 1e-3j]]))
    np.testing.assert_array_equal(
        bounded.wavelength_status(jnp.array([500.0, 600.0])), [0, out]
    )


@pytest.mark.parametrize("law", ["opd", "amplitude"])
def test_wavelength_status_accepts_single_plane_domain(small_response, law):
    """Fails if a single-plane law rejects wavelengths inside its domain."""
    response = replace(
        small_response,
        wavelength_law=law,
        remainder=replace(
            _bounded_record(), wavelength_domain_nm=jnp.array([450.0, 550.0])
        ),
    )
    out = OUT_OF_LINEAR_RANGE
    np.testing.assert_array_equal(
        response.wavelength_status(jnp.array([449.0, 510.0, 551.0])), [out, 0, out]
    )


def test_wavelength_status_matches_rounded_nodes(precision):
    """Fails if a nearby node or slice is rejected, or a distant one matches."""
    nodes = jnp.array([500.1, 600.1], dtype=jnp.float32)
    response, base = canonical(
        (make_small_response(), _bounded_record()), precision="float32"
    )
    record = replace(base, wavelength_domain_nm=nodes)
    table = replace(
        response,
        e_nom=jnp.repeat(response.e_nom, 2, axis=0),
        G=jnp.repeat(response.G, 2, axis=0),
        input_energy=jnp.repeat(response.input_energy, 2),
        wavelength_law=None,
        remainder=record,
        wavelengths_nm=nodes,
    )
    sample = table.at_wavelength(nodes[0])
    interpolated = table.at_wavelength(jnp.mean(nodes))

    near = jnp.asarray(500.1, dtype=precision)
    # At 500 nm, 1e-3 nm is more than four float32 ULPs.
    wavelengths = jnp.stack([near, near + 1e-3, nodes[1].astype(precision)])
    status = eqx.filter_jit(ox.FocalResponse.wavelength_status)
    out = OUT_OF_LINEAR_RANGE
    np.testing.assert_array_equal(status(table, wavelengths), [0, out, 0])
    np.testing.assert_array_equal(status(sample, wavelengths), [0, out, out])
    np.testing.assert_array_equal(status(interpolated, wavelengths), [out, out, out])


def test_edge_node_admitted_by_response(small_response):
    """Fails if dispatch and linear validity differ at four float32 spacings."""
    spacing = np.spacing(np.float32(500))
    wave = jnp.asarray(500 + spacing * np.array([-5, -4, -3, -1, 0, 1, 3, 4, 5]))
    response = replace(small_response, remainder=_bounded_record())
    inside = eqx.filter_jit(response.wavelength_status)(wave) == 0
    np.testing.assert_array_equal(inside, ox.within_band(np.asarray(wave), 500, 500))


def test_complex_increment(small_response):
    """Fails if the mode contraction loses a complex phase or singleton plane."""
    base = small_response
    response = replace(
        base,
        remainder=_bounded_record(),
        tolerance=0.25,
    )
    command = jnp.array([0.125, -0.25])
    before = command[0] * base.G[0, 0] + command[1] * base.G[0, 1]
    np.testing.assert_array_equal(response.increment(command), before[None])
    field, word = eqx.filter_jit(ox.FocalResponse.field)(response, command)
    assert field.shape == (1, 3, 4) and word.shape == (1,) and int(word[0]) == 0
    np.testing.assert_allclose(
        field[0], base.e_nom[0] + before, rtol=float(ulps(4, 1.0)), atol=0
    )
    for value in (jnp.array([1, 2]), jnp.array([1j, 0j])):
        with pytest.raises(TypeError, match="real floating"):
            response.field(value)
    with pytest.raises(ValueError, match="trailing"):
        response.increment(command[:1])
    broken = replace(response, G=response.G.at[0, 0, 1, 2].set(jnp.nan))
    value, word = broken.field(command)
    assert value[0, 1, 2] == 0 and word[0] == NONFINITE
    nonfinite, status = response.field(jnp.array([jnp.nan, 0.0]))
    np.testing.assert_array_equal(nonfinite, 0)
    np.testing.assert_array_equal(status, [NONFINITE])
    double, word = response.field(command, wavelength_nm=1000.0)
    np.testing.assert_array_equal(double[0], base.e_nom[0] + before / 2)
    assert word[0] == OUT_OF_LINEAR_RANGE


def test_response_nodes():
    """Fails if interpolated amplitudes acquire the certificate of a node."""
    grid = PixelGrid.focal(1, 0.25, Frame(500, 1, "circumscribed"))
    record = replace(_bounded_record(1), wavelength_domain_nm=[500, 700])
    response = ox.FocalResponse(
        jnp.array([1j, -1j])[:, None, None],
        jnp.array([1.0, 3.0])[:, None, None, None],
        grid,
        [1.0, 3.0],
        wavelengths_nm=[500.0, 700.0],
        wavelength_law=None,
        remainder=record,
        tolerance=1.0,
    )
    eps = jnp.array([0.5])
    evaluate = eqx.filter_jit(ox.FocalResponse.field)
    sample = eqx.filter_jit(ox.FocalResponse.at_wavelength)
    field, word = evaluate(response, eps)
    np.testing.assert_array_equal(field[:, 0, 0], [0.5 + 1j, 1.5 - 1j])
    np.testing.assert_array_equal(word, [0, 0])
    middle = sample(response, jnp.asarray(600.0))
    np.testing.assert_array_equal(middle.input_energy, [2])
    value, word = evaluate(middle, eps)
    np.testing.assert_array_equal(value, [[[1]]])
    assert not middle.exact_node and word[0] == OUT_OF_LINEAR_RANGE
    # A knot on a straight line retains the slope of the line.
    linear = replace(
        response,
        wavelengths_nm=[500.0, 600.0, 700.0],
        e_nom=jnp.array([1j, 0j, -1j])[:, None, None],
        G=jnp.array([1.0, 2.0, 3.0])[:, None, None, None],
        input_energy=[1.0, 2.0, 3.0],
    )
    slope = jax.grad(lambda nm: linear.at_wavelength(nm).e_nom.imag.sum())(600.0)
    np.testing.assert_array_max_ulp(slope, slope.dtype.type(-0.01), maxulp=2)
    for wave, expected in ((500.0, 0), (600.0, OUT_OF_LINEAR_RANGE), (700.0, 0)):
        _, word = evaluate(response, eps, wavelength_nm=jnp.asarray(wave))
        assert word[0] == expected
    # A distant relabeling cannot certify the original single-node slice.
    slice_ = replace(sample(response, jnp.asarray(500.0)), wavelengths_nm=[550.0])
    assert evaluate(slice_, eps)[1][0] == OUT_OF_LINEAR_RANGE
    for bad in (
        dict(input_energy=1.0),
        dict(wavelengths_nm=None),
        dict(wavelengths_nm=[500.0]),
        dict(exact_node=[True]),
    ):
        with pytest.raises(ValueError):
            replace(response, **bad)
    with pytest.raises(ValueError, match="increase"):
        replace(response, wavelengths_nm=[700, 500])


def test_rescale_preserves_bound_meaning():
    """Fails if the error bound ignores pitch, energy or stale probe data."""
    grid = PixelGrid.focal(1, 0.25, Frame(500, 1, "circumscribed"))
    record = replace(
        _bounded_record(1),
        path_gain=0.25,
        probe_radii=jnp.ones((1, 1)),
        probe_errors=jnp.ones((1, 1)),
        suggested_radius=1.0,
        exceedance_upper=0.1,
    )
    response = ox.FocalResponse(
        jnp.ones((1, 1, 1)),
        1j * jnp.ones((1, 1, 1, 1)),
        grid,
        [1.0],
        wavelengths_nm=[500.0],
        wavelength_law="opd",
        remainder=record,
        tolerance=1.0,
    )
    changed = response.rescaled(grid=PixelGrid.focal(1, 0.5, grid.frame))
    assert changed.remainder.path_gain == 0.5
    assert (
        changed.remainder.probe_errors.size == changed.remainder.probe_radii.size == 0
    )
    assert (
        changed.remainder.exceedance_upper == 1
        and changed.remainder.suggested_radius == 0
    )
    assert changed.tolerance is None and response.rescaled().tolerance is None
    dim = changed.rescaled(input_energy=[4.0])
    assert dim.remainder.path_gain == record.path_gain
    step = jnp.array([0.25])
    for item in (response, changed, dim):
        residual = abs(np.exp(0.25j) - complex(item.field(step)[0][0, 0, 0]))
        normalized = residual * np.sqrt(
            item.grid.pixel_area / float(item.input_energy[0])
        )
        assert (
            0.99 * item.remainder.bound(step)
            <= normalized
            <= item.remainder.bound(step)
        )
    limits = np.finfo(record.path_gain.dtype)
    high = replace(response, remainder=replace(record, path_gain=limits.max))
    assert not high.rescaled(grid=changed.grid).remainder.bounded
    low = replace(response, remainder=replace(record, path_gain=limits.tiny))
    assert low.rescaled(input_energy=[4.0]).remainder.path_gain == limits.tiny
    # The bound of two wavelengths holds for the one whose field grows more.
    both = replace(record, wavelength_domain_nm=jnp.array([500.0, 600.0]))
    two = ox.FocalResponse(
        jnp.ones((2, 1, 1)),
        1j * jnp.ones((2, 1, 1, 1)),
        grid,
        [1.0, 1.0],
        wavelengths_nm=[500.0, 600.0],
        wavelength_law=None,
        remainder=both,
    )
    uneven = two.rescaled(input_energy=[4.0, 0.25]).remainder
    assert uneven.path_gain == 2 * record.path_gain
    with pytest.raises(ValueError, match="remap"):
        response.rescaled(grid=replace(grid, center_x=1))


def test_construction_refuses_parts_that_do_not_fit(small_response):
    """Fails if a malformed response is built, or a mode is left without its name.

    A remainder record for another number of modes, with an infinite scale or a
    one-sided domain, a negative or vector tolerance, misshaped or NaN wavelength
    nodes, a reference that is not that of the grid, and names that repeat or are too
    few.
    """
    for change in (
        dict(scale=jnp.array([jnp.inf, jnp.inf])),
        dict(wavelength_domain_nm=[500.0]),
    ):
        with pytest.raises(ValueError):
            replace(_bounded_record(), **change)
    for changes in [
        {"input_energy": 0.0},
        {"input_energy": [1.0, 2.0]},
        {"e_nom": jnp.ones((2, 4))},
        {"G": jnp.ones((2, 4))},
        {"wavelengths_nm": [600.0]},
        {"remainder": _bounded_record(n_modes=1)},
        {"tolerance": -1.0},
        {"tolerance": [0.1, 0.2]},
        {"source_nodes_nm": jnp.ones((1, 2))},
        {"source_nodes_nm": jnp.array([500.0, jnp.nan])},
        {"wavelengths_nm": jnp.array([500.0, 600.0])},
        {"wavelengths_nm": jnp.ones((1, 1))},
        {"names": ("tip", "tip")},
        {"names": ("tip",)},
    ]:
        with pytest.raises(ValueError):
            replace(small_response, **changes)
    assert small_response.names == ("mode 0", "mode 1")
