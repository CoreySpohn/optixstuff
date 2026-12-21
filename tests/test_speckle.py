"""Verification of the linear speckle law, native geometry and time clock."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import (
    SinusoidalSpeckle,
    make_instrument,
    make_linear_speckle,
    table_coronagraph,
)
from hwoutils.constants import d2s, s2d
from hwoutils.epoch import Epoch
from hwoutils.precision import PrecisionError
from hwoutils.testing import ulps

import optixstuff as ox
from optixstuff.grids import Frame, Image, Measure, PixelGrid, resample
from optixstuff.spectral import Band, Quadrature


def test_focal_response_integrates_density_over_the_grid():
    """Fails if either amplitude skips or repeats the pixel-area conversion."""
    grid = PixelGrid.focal(2, 0.25, Frame(500.0, 1.0, "circumscribed"))
    nominal = jnp.array([[1 + 2j, -3j], [2 - 1j, 0.5j]])
    jacobian = jnp.array([[[0.5j, 1.0], [-2 * (1 + 1j), 0.0]]])
    response = ox.FocalResponse(
        nominal, jacobian, grid, 12.0, 500.0, wavelength_law="opd"
    )
    e_pixel, g_pixel = response.per_pixel()
    np.testing.assert_allclose(
        [jnp.sum(jnp.abs(e_pixel) ** 2), jnp.sum(jnp.abs(g_pixel) ** 2)],
        [19.25 / 16.0, 9.25 / 16.0],
        rtol=1e-7,
    )


@pytest.mark.parametrize(("law", "expected"), [("amplitude", 1.0), ("opd", 0.25)])
def test_wavelength_law_halo_ratio(law, expected):
    """Squared OPD phase and achromatic transmission give analytic halo ratios.

    Scaling every sensitivity by
    reference wavelength over wavelength incorrectly quarters the amplitude halo.

    Floating-point basis. Allow 12 operations for amplitude scaling, complex
    magnitude squared, pixel area and forming the halo ratio.
    """
    grid = PixelGrid.focal(2, 0.25, Frame(500.0, 1.0, "circumscribed"))
    response = ox.FocalResponse(
        jnp.zeros(grid.shape, dtype=complex),
        jnp.full((1, *grid.shape), 0.3 + 0.2j),
        grid,
        1.0,
        500.0,
        wavelength_law=law,
    )
    field = SinusoidalSpeckle(
        response, jnp.ones(1), jnp.zeros(1), jnp.zeros(1), epoch=Epoch()
    )
    blue, red = field.realize(wavelength_nm=jnp.array([500, 1000])).image.data
    np.testing.assert_allclose(red / blue, expected, rtol=float(ulps(12, 1.0)), atol=0)


def test_focal_response_requires_law_matching_layout(linear_speckle):
    """The response layout contract is exact (mutation, no numeric tolerance).

    Fails if the law defaults to OPD, accepts unknown values, or permits
    scaling an already tabulated sensitivity.
    """
    r = linear_speckle.response
    with pytest.raises(TypeError, match="wavelength_law"):
        ox.FocalResponse(r.e_nom, r.G, r.grid, r.input_energy, 500.0)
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


def test_law_and_cancellation(linear_speckle):
    """Fails if conjugation, energy normalization or stable cross term is lost.

    At eps=1e-18 with E=G=1, the naive difference is exactly zero; the
    nonzero 2e-18 cross term must instead survive.

    Floating-point basis. Allow 32 operations at the nominal intensity scale
    for the phase, complex contraction and intensity calculation. Allow 16
    relative operations for the isolated nonzero cross term.
    """
    field = linear_speckle
    time = 0.17
    eps = np.array([0.03, -0.02]) + np.array([0.05, 0.04]) * np.sin(
        time * np.array([2.0, 3.0])
    )
    nominal, g = np.asarray(field.response.e_nom[0]), np.asarray(field.response.G[0])
    delta_e = np.einsum("m,myx->yx", eps, g)
    expected = (
        (np.abs(nominal + delta_e) ** 2 - np.abs(nominal) ** 2)
        * field.grid.pixel_area
        / 7.3
    )
    got = field.realize(wavelength_nm=500.0, elapsed_s=time).image.data
    np.testing.assert_allclose(
        got,
        expected,
        rtol=0,
        atol=float(
            ulps(32, np.max(np.abs(nominal) ** 2) * field.grid.pixel_area / 7.3)
        ),
    )
    tiny = eqx.tree_at(
        lambda f: (f.response.e_nom, f.response.G, f.offset_nm, f.amplitude_nm),
        field,
        (
            jnp.ones_like(field.response.e_nom),
            jnp.stack(
                [
                    jnp.ones_like(field.response.e_nom),
                    jnp.zeros_like(field.response.e_nom),
                ],
                axis=1,
            ),
            jnp.array([1e-18, 0.0]),
            jnp.zeros(2),
        ),
    )
    naive = (np.abs(np.complex128(1) + 1e-18) ** 2 - 1) / 7.3
    assert naive == 0
    np.testing.assert_allclose(
        tiny.realize(wavelength_nm=500.0).image.data,
        (2e-18 + 1e-36) * field.grid.pixel_area / 7.3,
        rtol=float(ulps(16, 1.0)),
        atol=0,
    )


def test_chromatic_linear_and_quadratic_terms(linear_speckle, precision):
    """Fails if G ignores wavelength or if e_nom is scaled with G.

    Exact algebra: at twice lambda_ref the linear term halves and quadratic
    term quarters, within 32 eps of the per-pixel term scale.
    """
    field = linear_speckle
    halo = eqx.tree_at(
        lambda f: f.response.e_nom, field, jnp.zeros_like(field.response.e_nom)
    )
    wavelengths = jnp.array([500.0, 1000.0])
    delta_e = np.einsum("m,myx->yx", [0.03, -0.02], np.asarray(field.response.G[0]))
    linear = (
        2
        * np.real(np.conj(np.asarray(field.response.e_nom[0])) * delta_e)
        * field.grid.pixel_area
        / 7.3
    )
    quadratic = np.abs(delta_e) ** 2 * field.grid.pixel_area / 7.3
    got = field.realize(wavelength_nm=wavelengths).image.data
    quadratic_got = halo.realize(wavelength_nm=wavelengths).image.data
    floor = 32 * np.finfo(precision).eps
    for i, scale in enumerate([1.0, 0.5]):
        np.testing.assert_allclose(quadratic_got[i], scale**2 * quadratic, rtol=floor)
        np.testing.assert_allclose(
            got[i] - quadratic_got[i],
            scale * linear,
            rtol=0,
            atol=floor * np.max(np.abs(linear)),
        )


def test_broadened_node_integral(linear_speckle):
    """Fails if a band-center sample replaces the normalized node integral.

    Weights in nm sum to widths 200, 200 nm. For zero nominal field,
    center error is B*(mean(r^2)-r_c^2),
    where B=|G eps|^2/E_in and r=500/lambda; it is nonzero in both bands.

    Floating-point basis. Allow 32 operations for the weighted node sum and
    coherent read. For the halo difference use the full halo scale before
    subtraction, with 32 operations for both operands.
    """
    field = linear_speckle
    nodes = np.array([[400.0, 500.0, 600.0], [600.0, 700.0, 800.0]])
    weights = np.array([[40.0, 120.0, 40.0], [50.0, 100.0, 50.0]])
    quadrature = Quadrature((Band(400, 600), Band(600, 800)), nodes, weights)
    expected = np.stack(
        [
            sum(
                w * np.asarray(field.realize(wavelength_nm=node).image.data)
                for node, w in zip(band, weight, strict=True)
            )
            / weight.sum()
            for band, weight in zip(nodes, weights, strict=True)
        ]
    )
    got = field.broadened(quadrature=quadrature).image
    np.testing.assert_allclose(got.data, expected, rtol=float(ulps(32, 1.0)), atol=0)
    assert got.leading_axes == ("band",)
    compiled = eqx.filter_jit(field.broadened)(quadrature=quadrature).image
    np.testing.assert_allclose(
        compiled.data,
        got.data,
        rtol=0,
        atol=float(ulps(32, jnp.max(jnp.abs(got.data)))),
    )
    halo = eqx.tree_at(
        lambda f: f.response.e_nom, field, jnp.zeros_like(field.response.e_nom)
    )
    b = (
        np.abs(np.einsum("m,myx->yx", [0.03, -0.02], np.asarray(field.response.G[0])))
        ** 2
        * field.grid.pixel_area
        / 7.3
    )
    correction = (weights * (500 / nodes) ** 2).sum(axis=1) / weights.sum(axis=1)
    correction -= (500 / np.array([500.0, 700.0])) ** 2
    assert np.all(correction > 0.01)
    difference = (
        halo.broadened(quadrature=quadrature).image.data
        - halo.realize(wavelength_nm=jnp.array([500.0, 700.0])).image.data
    )
    np.testing.assert_allclose(
        difference,
        correction[:, None, None] * b,
        rtol=0,
        atol=float(ulps(32, np.max(np.abs(b)))),
    )


_EPOCHS_D = (60000.123, 60000.125)


@pytest.mark.float32_only(reason="checks float32 epoch conditioning and traced refusal")
def test_elapsed_s_conditions_absolute_times_before_narrowing():
    """Fails if an absolute time is rounded before subtracting the epoch.

    The float64 reference subtracts before converting days to seconds.
    The only float32 rounding is storage of the offset, so compare exactly
    to the correctly rounded reference. A float64 JAX array retains the
    input when it leaves its construction scope; a trace still requires x64.
    """
    elapsed_under_jit = eqx.filter_jit(lambda field, time: field.elapsed_s(time))
    for epoch in _EPOCHS_D:
        field = make_linear_speckle(epoch_d=epoch)
        time = epoch + 10 * s2d
        reference = np.float32((np.float64(time) - epoch) * d2s)
        with jax.enable_x64():
            carried = jnp.asarray(time)
        for concrete in (time, np.asarray(time, ">f8"), carried):
            elapsed = field.elapsed_s(concrete)
            assert elapsed.dtype == jnp.float32
            np.testing.assert_array_equal(elapsed, reference)
        with pytest.raises(PrecisionError, match=r"pass elapsed_s.*Enable x64"):
            elapsed_under_jit(field, carried)


def test_elapsed_s_refuses_reduced_precision_at_a_nonzero_epoch(precision):
    """Subtracting a nonzero epoch requires the original absolute time.

    Host, device and traced float32 absolute times are refused in either
    lane. Complex values are refused even when they occupy eight bytes.
    At epoch zero, one day is exactly 86400 seconds in both output dtypes.
    """
    anchored = make_linear_speckle(epoch_d=_EPOCHS_D[0])
    time = np.float32(_EPOCHS_D[0] + 10 * s2d)
    compiled = eqx.filter_jit(lambda field, t: field.elapsed_s(t))
    remedy = r"elapsed_s formed on the host.*original"
    for reduced in (time, jnp.asarray(time), np.float16(1)):
        with pytest.raises(PrecisionError, match=remedy):
            anchored.elapsed_s(reduced)
    with pytest.raises(PrecisionError, match=remedy):
        compiled(anchored, jnp.asarray(time))
    with pytest.raises(ValueError, match="time_d"):
        anchored.elapsed_s(np.complex64(time))

    zero = make_linear_speckle()
    with jax.enable_x64():
        carried = jnp.asarray(np.float64(1.0))
    assert carried.dtype == np.float64
    for days in (np.float32(1), jnp.asarray(1.0, dtype=precision), carried):
        for elapsed in (zero.elapsed_s(days), compiled(zero, days)):
            expected_dtype = min(
                np.dtype(days.dtype), np.dtype(precision), key=lambda d: d.itemsize
            )
            assert elapsed.dtype == expected_dtype
            np.testing.assert_array_equal(elapsed, 86400)


@pytest.mark.float64_only(reason="absolute epoch must retain the sub-day offset")
def test_elapsed_s_eager_equals_jit_under_x64():
    """Fails if the host, device and traced paths of the kernel disagree.

    Times ``epoch + k * 2**-20`` d are exact in binary64, so ``time - epoch``
    is exact (Sterbenz) and the elapsed seconds are ``k * 86400 / 2**20``
    exactly, one rounding at most. Exact comparison for the host call, the
    eager call on a JAX array and the jit call; ``realize`` through each
    equals the field anchored at zero read at those seconds, eager against
    eager and compiled against compiled. Eager against compiled images agree
    to 64 float64 eps of the largest pixel, not bitwise: the compiled program
    fuses multiply-adds (8.7e-19 seen on 1e-3 pixels). Fails if the
    device path subtracts in float32 or forms ``time * d2s - epoch * d2s``.
    """
    epoch = _EPOCHS_D[0]
    field = make_linear_speckle(epoch_d=epoch)
    zero = make_linear_speckle()
    k = np.array([1.0, 3.0, 7.0, 121.0, 1001.0, 12345.0])
    times = epoch + k * 2.0**-20
    np.testing.assert_array_equal(times - epoch, k * 2.0**-20)
    exact = k * 2.0**-20 * 86400.0
    host = field.elapsed_s(times)
    device = field.elapsed_s(jnp.asarray(times))
    traced = jax.jit(lambda t: field.elapsed_s(t))(times)
    for got in (host, device, traced):
        assert got.dtype == jnp.float64
        np.testing.assert_array_equal(got, exact)
    render = eqx.filter_jit(
        lambda f, t: f.realize(wavelength_nm=500.0, elapsed_s=t).image
    )
    eager = zero.realize(wavelength_nm=500.0, elapsed_s=exact).image.data
    compiled = render(zero, exact).data
    for elapsed in (host, device, traced):
        np.testing.assert_array_equal(
            field.realize(wavelength_nm=500.0, elapsed_s=elapsed).image.data, eager
        )
        np.testing.assert_array_equal(render(field, elapsed).data, compiled)
    floor = 64 * np.finfo(np.float64).eps * np.max(np.abs(eager))
    np.testing.assert_allclose(compiled, eager, rtol=0, atol=floor)


def test_coefficients_eager_equals_jit(precision):
    """Fails if ``coefficients(elapsed_s=)`` branches on the argument's type.

    Truth: the eager call, against ``eqx.filter_jit`` for Python floats, NumPy
    arrays and JAX arrays, in each precision. Tolerance basis floating-point:
    the compiled program contracts ``offset + amplitude * sin`` into one fused
    multiply-add, which drops one rounding, so the two agree to 4 eps of the
    term scale ``|offset| + |amplitude|`` (0.08 nm), not bitwise. A branch that
    casts a JAX array through float32 moves the x64 result by about 1e-9 nm.
    """
    field = make_linear_speckle()
    coefficients = eqx.filter_jit(field.coefficients)
    floor = 4 * np.finfo(precision).eps * 0.08
    for elapsed in (0.1, np.array([0.1, 0.7, 2.3]), jnp.array([0.1, 0.7, 2.3])):
        eager = field.coefficients(elapsed_s=elapsed)
        assert eager.dtype == precision
        np.testing.assert_allclose(
            coefficients(elapsed_s=elapsed), eager, rtol=0, atol=floor
        )


def test_epoch_is_static_metadata_checked_by_the_kernel():
    """Fails if ``epoch_d`` becomes a leaf or the kernel stops checking its type.

    Two fields that differ only in ``epoch_d`` have the same leaves, bitwise,
    and different tree structures (a static field is part of the structure);
    with ``epoch_d`` a leaf the leaves differ and the structures agree. A field
    whose ``epoch_d`` was swapped for an array raises ``TypeError`` from
    ``elapsed_s``. Exact.
    """
    field = make_linear_speckle(epoch_d=np.float64(_EPOCHS_D[0]))
    other = make_linear_speckle(epoch_d=5.0)
    assert type(field.epoch_d) is float
    leaves = jax.tree_util.tree_leaves(field)
    assert not any(leaf is field.epoch_d for leaf in leaves)
    others = jax.tree_util.tree_leaves(other)
    assert len(leaves) == len(others)
    for a, b in zip(leaves, others, strict=True):
        np.testing.assert_array_equal(a, b)
    assert jax.tree_util.tree_structure(field) != jax.tree_util.tree_structure(other)
    with pytest.raises(TypeError):
        eqx.tree_at(lambda f: f.epoch_d, field, jnp.asarray(1.0))
    swapped = replace(field)
    object.__setattr__(swapped, "epoch_d", jnp.asarray(_EPOCHS_D[0]))
    with pytest.raises(TypeError, match="epoch_d"):
        swapped.elapsed_s(_EPOCHS_D[0] + 10 * s2d)


@pytest.mark.parametrize("epoch", [None, 2460000.5, "tdb"])
def test_every_speckle_field_checks_its_epoch_in_the_base_class(epoch):
    """Fails if a subclass can skip the epoch type or the finite clock origin.

    A subclass of the abstract base that defines no ``__check_init__`` of its
    own (and the linear field) refuses a missing, float or text epoch with
    ``TypeError`` and a non-finite ``epoch_d`` with ``ValueError``; a valid
    epoch constructs. Exact.
    """
    grid = make_linear_speckle().grid

    class Bare(ox.AbstractSpeckleField):
        grid: PixelGrid
        epoch: object
        epoch_d: float = eqx.field(static=True, converter=float, default=0.0)

        def spectral_breaks_nm(self):
            return np.empty(0)

        def realize(self, *, wavelength_nm, elapsed_s=0.0):
            raise NotImplementedError

    assert "__check_init__" not in vars(Bare)
    with pytest.raises(TypeError, match="Epoch"):
        Bare(grid, epoch)
    with pytest.raises(TypeError, match="Epoch"):
        make_linear_speckle(epoch=epoch if epoch is not None else 1.0)
    with pytest.raises(ValueError, match="epoch_d"):
        Bare(grid, Epoch(), epoch_d=float("nan"))
    assert Bare(grid, Epoch(), 0.5).epoch_d == 0.5


def test_image_geometry_jit_and_time_batching(linear_speckle, precision):
    """Fails if native sampling is stamped, metadata lost, or time axes collide.

    Geometry uses 6 m and lambda[nm]*1e-9 *180/pi*3600/D; 16 float64 eps.
    JIT/vmap agree within 32 eps of the maximum image value (operation order).
    """
    field = linear_speckle
    nodes = jnp.array([[400.0, 600.0], [700.0, 800.0]])
    image = field.realize(wavelength_nm=nodes, elapsed_s=0.2).image
    assert isinstance(image, Image)
    assert image.grid == field.grid
    assert image.grid.step == 0.37
    assert not hasattr(field, "pixel_scale_lod")
    assert image.leading_axes == ("band", "quadrature")
    assert (image.measure, image.quantity, image.reconstruction) == (
        Measure.integral(),
        "stellar_flux_fraction",
        "band_limited",
    )
    for wavelength in [500.0, 1000.0]:
        angular_grid = image.grid.to_arcsec(wavelength)
        expected_step = 0.37 * wavelength * 1e-9 / 6 * 180 / np.pi * 3600
        np.testing.assert_allclose(
            angular_grid.step, expected_step, rtol=16 * np.finfo(float).eps
        )
        assert angular_grid.center_x == 1.5
        assert angular_grid.center_y == 1.0
    # The field lives on its footprint: a target wholly outside it reads zero,
    # not a reflected copy of the edge.
    shifted = PixelGrid.regular(
        field.grid.shape, 0.37, "lod", center=(40.0, 40.0), frame=field.grid.frame
    )
    far = resample(image, shifted)
    np.testing.assert_array_equal(far.data, 0.0)
    compiled = eqx.filter_jit(field.realize)(
        wavelength_nm=nodes, elapsed_s=jnp.array(0.2)
    ).image
    np.testing.assert_allclose(
        compiled.data, image.data, rtol=32 * np.finfo(precision).eps
    )
    assert compiled.grid == image.grid
    times = jnp.array([0.0, 0.2, 0.7])
    loop = np.stack(
        [field.realize(wavelength_nm=nodes, elapsed_s=t).image.data for t in times]
    )
    mapped = jax.vmap(
        lambda t: field.realize(wavelength_nm=nodes, elapsed_s=t).image.data
    )(times)
    batched = field.realize(wavelength_nm=nodes, elapsed_s=times).image
    assert batched.leading_axes == ("band", "quadrature", "time_0")
    floor = 32 * np.finfo(precision).eps * np.max(np.abs(loop))
    np.testing.assert_allclose(mapped, loop, rtol=0, atol=floor)
    np.testing.assert_allclose(
        batched.data, np.moveaxis(loop, 0, 2), rtol=0, atol=floor
    )


@pytest.mark.float64_only(reason="finite-difference gradient reference")
def test_coefficient_gradient(linear_speckle):
    """Fails if eps is detached or the interference derivative is incorrect.

    Central difference h=1e-5 is exact for this quadratic apart from roundoff;
    1e-10 absolute covers O(eps_machine/h) in these order-one field units.
    Compare each mode's derivative at every pixel, avoiding sum cancellation.
    """
    field = linear_speckle

    def realize_eps(eps):
        changed = eqx.tree_at(lambda f: f.offset_nm, field, eps)
        return changed.realize(wavelength_nm=650.0).image.data

    eps = jnp.array([0.03, -0.02])
    gradient = jax.jacfwd(realize_eps)(eps)
    h = 1e-5
    finite = np.stack(
        [
            (
                np.asarray(realize_eps(eps + direction * h))
                - np.asarray(realize_eps(eps - direction * h))
            )
            / (2 * h)
            for direction in np.eye(2)
        ],
        axis=-1,
    )
    np.testing.assert_allclose(gradient, finite, rtol=0, atol=1e-10)


def test_coefficient_null_curvature(linear_speckle):
    """Fails if a zero perturbation loses the quadratic intensity term.

    At the reference wavelength the summed intensity has Hessian twice the
    real Gram matrix per unit input energy. Allow 32 operations for scaling,
    complex products and the reduction over twelve pixels.
    """
    field = linear_speckle

    def excess(offset):
        changed = eqx.tree_at(lambda f: f.offset_nm, field, offset)
        return changed.realize(wavelength_nm=500.0).image.data.sum()

    _, response = field.response.per_pixel()
    modes = np.asarray(response).reshape(2, -1)
    gram = (modes.conj() @ modes.T).real
    expected = 2 * gram / np.asarray(field.response.input_energy)
    actual = jax.hessian(excess)(jnp.zeros_like(field.offset_nm))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=ulps(32, expected.max()))


def test_dark_field_flux_fraction(linear_speckle):
    """Fails if two subnormal component squares erase a normal intensity.

    Each pixel has two components of 0.75 * sqrt(tiny). Allow 12 operations
    for pixel scaling, the complex magnitude, squaring and normalization.
    """
    field = linear_speckle
    tiny = np.finfo(field.offset_nm.dtype).tiny
    unit = jnp.ones_like(field.response.e_nom) / np.sqrt(field.grid.pixel_area).item()
    dark = eqx.tree_at(
        lambda f: (
            f.response.e_nom,
            f.response.G,
            f.response.input_energy,
            f.offset_nm,
        ),
        field,
        (
            jnp.zeros_like(unit),
            jnp.stack([unit, 1j * unit], axis=1),
            jnp.asarray([2.0**20 * tiny]),
            jnp.full_like(field.offset_nm, 0.75 * np.sqrt(tiny)),
        ),
    )
    fraction = dark.realize(wavelength_nm=500.0).image.data
    np.testing.assert_allclose(
        fraction, 1.125 / 2**20, rtol=float(ulps(12, 1.0)), atol=0
    )


def test_exposure_average(linear_speckle, precision):
    """Fails if averaging coefficients, a step left in days or metadata loss.

    Truth: the mean of ``realize`` at ``s0 + (i + 0.5) * T / n`` seconds.
    Midpoint sum/JIT: 32 eps. Three refinements (4, 8, 16) of a
    smooth sinusoidal quadratic must give second-order ratios in [3.8,4.2].
    """
    field = linear_speckle
    nodes = jnp.array([[450.0, 550.0]])
    keywords = dict(wavelength_nm=nodes, exposure_s=1.0, start_elapsed_s=0.1)
    expected = np.mean(
        [
            field.realize(wavelength_nm=nodes, elapsed_s=0.1 + (i + 0.5) / 8).image.data
            for i in range(8)
        ],
        axis=0,
    )
    average = field.realize_average(**keywords).image
    np.testing.assert_allclose(
        average.data, expected, rtol=32 * np.finfo(precision).eps
    )
    assert average.grid == field.grid
    assert average.leading_axes == ("band", "quadrature")
    assert average.reconstruction == "band_limited"
    compiled = eqx.filter_jit(field.realize_average)(**keywords).image
    np.testing.assert_allclose(
        compiled.data, expected, rtol=32 * np.finfo(precision).eps
    )
    np.testing.assert_allclose(
        field.realize_average(**keywords, n_sub=1).image.data,
        field.realize(wavelength_nm=nodes, elapsed_s=0.6).image.data,
        rtol=32 * np.finfo(precision).eps,
    )
    levels = [field.realize_average(**keywords, n_sub=n).image.data for n in [4, 8, 16]]
    ratio = np.max(np.abs(levels[0] - levels[1])) / np.max(
        np.abs(levels[1] - levels[2])
    )
    assert 3.8 < ratio < 4.2
    # Averaging the coefficient trajectory omits its nonzero quadratic variance.
    mean_eps = jnp.mean(
        field.coefficients(elapsed_s=0.1 + (jnp.arange(8) + 0.5) / 8), axis=0
    )
    mean_field = eqx.tree_at(
        lambda f: (f.offset_nm, f.amplitude_nm), field, (mean_eps, jnp.zeros(2))
    )
    assert (
        np.max(
            np.abs(average.data - mean_field.realize(wavelength_nm=nodes).image.data)
        )
        > 1e-5
    )
    static = eqx.tree_at(lambda f: f.amplitude_nm, field, jnp.zeros(2))
    np.testing.assert_allclose(
        static.realize_average(**keywords).image.data,
        static.realize(wavelength_nm=nodes).image.data,
        rtol=32 * np.finfo(precision).eps,
    )
    for bad in [0, -1, 1.5]:
        with pytest.raises(ValueError, match="n_sub"):
            field.realize_average(**keywords, n_sub=bad)


def test_construction_and_optical_path(linear_speckle):
    """Fails if abstractness, ingredient geometry or optional path wiring breaks.

    Structural assertions are exact; malformed fields must fail at construction,
    including a remainder record for another number of modes, with an infinite
    scale or a one-sided domain, a negative or vector tolerance, misshaped or
    NaN wavelength nodes, and a slice of a table with no sampled wavelength.
    """
    field = linear_speckle
    for cls in [ox.AbstractSpeckleField, ox.LinearSpeckleField]:
        with pytest.raises(TypeError):
            cls()
    with pytest.raises(TypeError):
        field.realize(500.0)
    # Days passed positionally would be read as seconds; the keyword is required.
    with pytest.raises(TypeError):
        field.coefficients(1.0)
    with pytest.raises(TypeError):
        field.realize(wavelength_nm=500.0, time_d=1.0)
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
        {"reference_wavelength_nm": 600.0},
        {"grid": PixelGrid.regular((3, 4), 0.37, "arcsec")},
        {"remainder": _bounded_record(n_modes=1)},
        {"tolerance": -1.0},
        {"tolerance": [0.1, 0.2]},
        {"wavelength_nodes_nm": jnp.ones((1, 2))},
        {"wavelength_nodes_nm": jnp.array([500.0, jnp.nan])},
        {"wavelength_nodes_nm": jnp.array([500.0, 600.0])},
        {"sampled_wavelength_nm": jnp.ones(2)},
    ]:
        with pytest.raises(ValueError):
            replace(field, response=replace(field.response, **changes))
    with pytest.raises(ValueError, match="epoch_d"):
        replace(field, epoch_d=np.inf)
    assert isinstance(field, SinusoidalSpeckle)
    path = make_instrument(table_coronagraph(), speckle=field).select("imager")
    assert path.speckle is field
    assert any(
        line.startswith("  speckle:") for line in repr(path.instrument).splitlines()
    )
    default = make_instrument(table_coronagraph()).select("imager")
    assert default.speckle is None
    assert "speckle:" not in repr(default.instrument)


def test_realize_accepts_python_sequences(linear_speckle):
    """Fails if a list of Python numbers is refused or widens the field.

    Exact-algebra basis: the list and the array of the same values evaluate the
    same expression, so the images agree exactly.
    """
    field = linear_speckle
    times = [0.0, 0.17, 0.5]
    got = field.realize(wavelength_nm=500.0, elapsed_s=times).image.data
    expected = field.realize(
        wavelength_nm=500.0,
        elapsed_s=jnp.asarray(times, dtype=field.response.e_nom.real.dtype),
    ).image.data
    assert got.dtype == expected.dtype
    np.testing.assert_array_equal(got, expected)


def _bounded_record(n_modes=2):
    """A bounded pure-phase record at the 500 nm node of ``linear_speckle``.

    Unit modes on three grid points with a unit path gain: for two modes the
    bound of a displacement is its squared Euclidean norm.
    """
    return ox.LinearRemainder.from_basis(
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


class _HeldSpeckle(SinusoidalSpeckle):
    """Holds its offset at every time, so a NaN time gives finite coefficients."""

    def coefficients(self, *, elapsed_s):
        return jnp.broadcast_to(self.offset_nm, (*jnp.shape(elapsed_s), 2))


def test_missing_record_sets_no_linear_bound(linear_speckle):
    """Fails if a linear law without a bound reports a curable range exit.

    A response with no record, or with a record that is neither exact nor
    bounded, sets NO_LINEAR_BOUND on every wavelength and displacement, even
    a zero one, and never OUT_OF_LINEAR_RANGE. A bounded record past its
    tolerance or off its node sets OUT_OF_LINEAR_RANGE. A complex
    coefficient is refused before arithmetic.
    """
    response = linear_speckle.response
    eps = jnp.array([[0.0, 0.0], [1.0, 0.0]])
    unbounded = replace(_bounded_record(), bounded=False)
    for record in (None, unbounded):
        open_law = replace(response, remainder=record, tolerance=0.006)
        np.testing.assert_array_equal(
            open_law.command_status(eps), [ox.NO_LINEAR_BOUND] * 2
        )
        np.testing.assert_array_equal(
            open_law.wavelength_status(jnp.array([500.0, 600.0])),
            [ox.NO_LINEAR_BOUND] * 2,
        )
    bounded = replace(response, remainder=_bounded_record(), tolerance=0.006)
    out = ox.OUT_OF_LINEAR_RANGE
    np.testing.assert_array_equal(bounded.command_status(eps), [0, out])
    with pytest.raises(TypeError, match="real floating"):
        bounded.command_status(jnp.array([[0.0, 1e-3j]]))
    np.testing.assert_array_equal(
        bounded.wavelength_status(jnp.array([500.0, 600.0])), [0, out]
    )


@pytest.mark.parametrize("law", ["opd", "amplitude"])
def test_wavelength_status_accepts_single_plane_domain(linear_speckle, law):
    """Fails if a single-plane law rejects wavelengths inside its domain."""
    response = replace(
        linear_speckle.response,
        wavelength_law=law,
        remainder=replace(
            _bounded_record(), wavelength_domain_nm=jnp.array([450.0, 550.0])
        ),
    )
    out = ox.OUT_OF_LINEAR_RANGE
    np.testing.assert_array_equal(
        response.wavelength_status(jnp.array([449.0, 510.0, 551.0])), [out, 0, out]
    )


def test_wavelength_status_matches_rounded_nodes(precision):
    """Fails if a nearby node or slice is rejected, or a distant one matches."""
    with jax.enable_x64(False):
        nodes = jnp.array([500.1, 600.1], dtype=jnp.float32)
        response = make_linear_speckle().response
        record = replace(_bounded_record(), wavelength_domain_nm=nodes)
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
    if precision == np.dtype(np.float32):
        # One ULP below the endpoint exercises the slack with float32 alone.
        near = jnp.nextafter(near, -jnp.inf)
    # At 500 nm, 1e-3 nm is more than four float32 ULPs.
    wavelengths = jnp.stack([near, near + 1e-3, nodes[1].astype(precision)])
    status = eqx.filter_jit(ox.FocalResponse.wavelength_status)
    out = ox.OUT_OF_LINEAR_RANGE
    np.testing.assert_array_equal(status(table, wavelengths), [0, out, 0])
    np.testing.assert_array_equal(status(sample, wavelengths), [0, out, out])
    np.testing.assert_array_equal(status(interpolated, wavelengths), [out, out, out])


def test_realization_carries_the_linear_range_word(linear_speckle):
    """Fails if a realization omits, inverts or misplaces its linear-range word.

    A response with no remainder record has no bound, so every realization
    reports NO_LINEAR_BOUND. With a bounded record (the bound is the
    squared norm of the displacement: 0.0030 at 0.25 s, 0.0065 at 0.75 s and
    0.0054 at 1.25 s), a tolerance of 0.006 reports zero at 0.25 s on the
    record's node, and the range bit at 0.75 s or off the node, in a
    (wavelength, time) word of unequal axes; the record leaves the numbers
    alone. A NaN coefficient, a NaN time a trajectory maps to finite
    coefficients, or a NaN pixel from finite coefficients adds NONFINITE.
    ``realize_average`` combines the words of every sample and ``broadened``
    the words of every active node, whichever sample or node is out of
    range. Exact.
    """
    field = linear_speckle
    times = jnp.array([0.25, 0.75])
    missing = field.realize(wavelength_nm=500.0, elapsed_s=times)
    assert isinstance(missing, ox.SpeckleRealization)
    assert missing.status.dtype == jnp.int32
    np.testing.assert_array_equal(missing.status, [ox.NO_LINEAR_BOUND] * 2)

    response = replace(field.response, remainder=_bounded_record(), tolerance=0.006)
    bounded = replace(field, response=response)
    out = ox.OUT_OF_LINEAR_RANGE
    inside = bounded.realize(
        wavelength_nm=jnp.array([500.0, 600.0, 700.0]), elapsed_s=times
    )
    np.testing.assert_array_equal(inside.status, [[0, out], [out, out], [out, out]])
    np.testing.assert_array_equal(inside.image.data[0], missing.image.data)

    for nan_field, range_bit in ((field, ox.NO_LINEAR_BOUND), (bounded, 0)):
        nan = replace(nan_field, offset_nm=jnp.array([jnp.nan, 0.0]))
        assert nan.realize(wavelength_nm=500.0).status == ox.NONFINITE | range_bit
    held = _HeldSpeckle(
        response,
        offset_nm=field.offset_nm,
        amplitude_nm=field.amplitude_nm,
        angular_frequency_per_s=field.angular_frequency_per_s,
        epoch=field.epoch,
    )
    np.testing.assert_array_equal(
        held.realize(wavelength_nm=500.0, elapsed_s=jnp.array([0.0, jnp.nan])).status,
        [0, ox.NONFINITE],
    )
    dark = replace(response, e_nom=response.e_nom.at[0, 0].set(jnp.nan))
    pixel = replace(bounded, response=dark).realize(wavelength_nm=500.0, elapsed_s=0.25)
    assert pixel.status == ox.NONFINITE

    for start in (0.0, 0.5):  # the out-of-range sample last, then first
        average = bounded.realize_average(
            wavelength_nm=500.0, exposure_s=1.0, start_elapsed_s=start, n_sub=2
        )
        assert average.status == out
    first = bounded.realize_average(wavelength_nm=500.0, exposure_s=0.5, n_sub=1)
    assert first.status == 0
    for nodes in ([[499.0, 500.0]], [[500.0, 501.0]]):
        band = Quadrature((Band(498.0, 502.0),), jnp.array(nodes), jnp.ones((1, 2)))
        broad = bounded.broadened(quadrature=band, elapsed_s=0.25)
        np.testing.assert_array_equal(broad.status, [out])
        assert broad.image.leading_axes == ("band",)

    inactive = Quadrature((Band(498, 502),), [[500.0, 501.0]], [[1.0, 0.0]])
    result = bounded.broadened(quadrature=inactive, elapsed_s=times)
    np.testing.assert_array_equal(result.status, [[0, out]])
    np.testing.assert_array_equal(result.image.data[0], inside.image.data[0])


def test_edge_node_admitted_by_response(linear_speckle):
    """Fails if dispatch and linear validity differ at four float32 spacings."""
    spacing = np.spacing(np.float32(500))
    wave = jnp.asarray(500 + spacing * np.array([-5, -4, -3, -1, 0, 1, 3, 4, 5]))
    response = replace(linear_speckle.response, remainder=_bounded_record())
    inside = eqx.filter_jit(response.wavelength_status)(wave) == 0
    np.testing.assert_array_equal(inside, ox.within_band(np.asarray(wave), 500, 500))


def test_complex_increment(linear_speckle):
    """Fails if the mode contraction loses a complex phase or singleton plane."""
    base = linear_speckle.response
    old = ox.FocalResponse(
        base.e_nom[0],
        base.G[0],
        base.grid,
        base.input_energy[0],
        500.0,
        wavelength_law="opd",
    )
    response = replace(
        base,
        remainder=_bounded_record(),
        tolerance=0.25,
    )
    command = jnp.array([0.125, -0.25])
    # Test-only copy of the original monochromatic contraction.
    before = jnp.einsum("m,myx->yx", command, old.G)
    np.testing.assert_array_equal(response.increment(command), before[None])
    field, word = eqx.filter_jit(ox.FocalResponse.field)(response, command)
    assert field.shape == (1, 3, 4) and word.shape == (1,) and int(word[0]) == 0
    np.testing.assert_allclose(
        field[0], old.e_nom + before, rtol=float(ulps(4, 1.0)), atol=0
    )
    np.testing.assert_array_equal(response.per_pixel()[1][0], old.per_pixel()[1])
    for value in (jnp.array([1, 2]), jnp.array([1j, 0j])):
        with pytest.raises(TypeError, match="real floating"):
            response.field(value)
    with pytest.raises(ValueError, match="trailing"):
        response.increment(command[:1])
    broken = replace(response, G=response.G.at[0, 0, 1, 2].set(jnp.nan))
    value, word = broken.field(command)
    assert value[0, 1, 2] == 0 and word[0] == ox.NONFINITE
    nonfinite, status = response.field(jnp.array([jnp.nan, 0.0]))
    np.testing.assert_array_equal(nonfinite, 0)
    np.testing.assert_array_equal(status, [ox.NONFINITE])
    double, word = response.field(command, wavelength_nm=1000.0)
    np.testing.assert_array_equal(double[0], old.e_nom + before / 2)
    assert word[0] == ox.OUT_OF_LINEAR_RANGE
    assert ox.spectral_axis_names(0) == ()
    assert ox.spectral_axis_names(1) == ("wavelength",)
    assert ox.spectral_axis_names(2) == ("band", "quadrature")
    assert ox.spectral_axis_names(3) == ("wavelength_0", "wavelength_1", "wavelength_2")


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
    assert not middle.exact_node and word[0] == ox.OUT_OF_LINEAR_RANGE
    for wave, expected in ((500.0, 0), (600.0, ox.OUT_OF_LINEAR_RANGE), (700.0, 0)):
        _, word = evaluate(response, eps, wavelength_nm=jnp.asarray(wave))
        assert word[0] == expected
    # A distant relabeling cannot certify the original single-node slice.
    slice_ = replace(sample(response, jnp.asarray(500.0)), wavelengths_nm=[550.0])
    assert evaluate(slice_, eps)[1][0] == ox.OUT_OF_LINEAR_RANGE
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
    assert changed.tolerance is None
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
    with pytest.raises(ValueError, match="remap"):
        response.rescaled(grid=replace(grid, center_x=1))
