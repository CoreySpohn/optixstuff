"""Verification of field-remainder bounds and their use in trial decisions."""

from math import hypot, tau

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.numerics import roundoff
from hwoutils.precision import complex_of
from hwoutils.testing import ulps
from scipy.stats import beta, chi2

from optixstuff import (
    NO_LINEAR_BOUND,
    NONFINITE,
    OUT_OF_LINEAR_RANGE,
    LinearRemainder,
    bracket_tail,
    l2_norm,
    tail_resolved,
)
from optixstuff.linear_remainder import peak_row_norm

BUDGET = {"bracket": 1e-4}


def _record(field, basis, scale, **kwargs):
    """Build a record with overridable optical and command-law defaults.

    Args:
        field: Reference field on the input grid.
        basis: Coefficient modes on that grid.
        scale: Physical command scale for each mode.
        **kwargs: Overrides for the record constructor.

    Returns:
        Linear remainder record for the given fixture.
    """
    options = dict(
        command_law="exponential",
        bounded=True,
        pure_phase=True,
        path_gain=1.0,
        factor=1j,
        wavelength_domain_nm=(450.0, 550.0),
    )
    options.update(kwargs)
    return LinearRemainder.from_basis(field=field, basis=basis, scale=scale, **options)


def _assert_ulps(actual, expected, n):
    """Compare equally shaped values within n rounding operations.

    Args:
        actual: Result under test.
        expected: Independent reference in the comparison precision.
        n: Allowed rounding operations.

    Raises:
        AssertionError: Shapes differ or a value is outside the allowance.
    """
    assert np.shape(actual) == np.shape(expected)
    error = np.abs(np.asarray(actual) - np.asarray(expected))
    allowance = np.asarray(ulps(n, expected))
    assert np.all(error <= allowance), (
        f"Maximum excess error: {np.max(error - allowance)}"
    )


def _sphere_directions(seed, n_probes, n_modes, precision):
    """Draw unit vectors by normalizing rows of independent standard normals.

    Args:
        seed: JAX random seed.
        n_probes: Number of directions.
        n_modes: Dimension of each direction.
        precision: Dtype of the generated normals.

    Returns:
        Unit directions as rows.
    """
    normal = jax.random.normal(
        jax.random.key(seed), (n_probes, n_modes), dtype=precision
    )
    return normal / jnp.linalg.norm(normal, axis=-1, keepdims=True)


@vv.case("speckle-contract", "code-verification")
def test_pointwise_taylor_bound(precision):
    """Kills dropping the one-half or the positive-real exponential factor.

    A one-pixel input turns the relative norm bound into the pointwise
    Taylor bound. The complex and pure imaginary cases allow eight ulps.

    Args:
        precision: Floating-point dtype.
    """
    real, imag = jnp.meshgrid(
        jnp.array([-3.0, 0.0, 0.25, 2.0, 12.0], dtype=precision),
        jnp.array([-5.0, -0.5, 0.0, 0.5, 5.0], dtype=precision),
    )
    field = jnp.ones(1, dtype=precision)
    z = real + 1j * imag
    rhs = (real**2 + imag**2) / 2 * jnp.exp(jnp.maximum(real, 0))
    basis = jnp.array([[1.0], [1j]], dtype=z.dtype)
    eps = jnp.stack([real, imag], axis=-1)
    _assert_ulps(LinearRemainder.pointwise_bound(1.0, field, basis, eps), rhs, 8)
    assert jnp.all(jnp.abs(jnp.exp(z) - 1 - z) <= rhs + ulps(8, rhs))

    phase = imag[:, 0]
    rhs_phase = phase**2 / 2
    _assert_ulps(
        LinearRemainder.pointwise_bound(
            1.0, field, field[None], phase[:, None], factor=1j, pure_phase=True
        ),
        rhs_phase,
        8,
    )
    exact_phase_error = jnp.abs(jnp.exp(1j * phase) - 1 - 1j * phase)
    assert jnp.all(exact_phase_error <= rhs_phase + ulps(8, rhs_phase))

    with pytest.raises(ValueError):
        LinearRemainder.pointwise_bound(1.0, jnp.zeros_like(field), basis, eps)


@vv.case("speckle-contract", "code-verification")
def test_pointwise_bound_uses_nonzero_field_support(precision):
    """Kills underflow in the reference norm or overflow at a dark input pixel.

    Args:
        precision: Floating-point dtype.
    """
    small = jnp.sqrt(jnp.asarray(jnp.finfo(precision).tiny, dtype=precision)) / 4
    large_exponent = 2 * np.log(np.finfo(precision).max)
    field = jnp.stack([jnp.zeros_like(small), small])
    basis = jnp.array([[large_exponent, 1.0]], dtype=precision)
    eps = jnp.ones(1, dtype=precision)
    expected = jnp.exp(eps[0]) / 2
    _assert_ulps(LinearRemainder.pointwise_bound(1.0, field, basis, eps), expected, 8)


@vv.case("speckle-contract", "code-verification")
def test_small_command_scale_retains_a_nonzero_bound(precision):
    """Kills underflow of a nonzero basis or Gaussian root gain when squared.

    Args:
        precision: Floating-point dtype.
    """
    field = jnp.ones(1, dtype=precision)
    scale = field * (jnp.sqrt(jnp.finfo(precision).tiny) / 4)
    record = _record(field, field[None], scale)
    _assert_ulps(record.row_gain, scale[0], 8)
    _assert_ulps(record.bound(field), field[0] / 2, 8)
    assert record.status(field, 0.25) == OUT_OF_LINEAR_RANGE


@vv.case("speckle-contract", "code-verification")
def test_row_norm_is_taken_where_there_is_light(precision):
    """Fails if a dark point, a factor or a wavelength is taken for another one.

    Two modes on three points, worked out by hand: 3 and 4 make 5 at the first point.
    The second is dark, and the third is 1 and 0. The factors double the last
    wavelength.

    Args:
        precision: Floating-point dtype.
    """
    basis = jnp.array([[3.0, 1e6, 1.0], [2.0, 1e6, 0.0]], dtype=precision)
    scale = jnp.array([1.0, 2.0], dtype=precision)
    light = jnp.array([0.1, 0.0, 1.0], dtype=precision)
    _assert_ulps(_record(light, basis, scale).row_gain, light[2] * 5, 8)
    factors = 1j * jnp.array([[1.0, 2.0], [1.0, 2.0]], dtype=precision)
    _assert_ulps(peak_row_norm(basis, factors, scale, light), light[2] * 10, 8)
    late = jnp.stack([light, jnp.array([0.0, 0.0, 1.0], dtype=precision)])
    _assert_ulps(peak_row_norm(basis, factors, scale, late), light[2] * 5, 8)


@vv.case("speckle-contract", "code-verification")
def test_large_path_gain_keeps_a_small_phase_bound(precision):
    """Kills squaring a small phase before applying a large path gain.

    The squared phase underflows while the bound is representable, so the
    mutant accepts a proposal whose bound exceeds the tolerance. Also kills
    accepting a bound that overflows to infinity at an infinite tolerance.

    Args:
        precision: Floating-point dtype.
    """
    gain, phase = 1e300, 1e-170
    field = jnp.ones(1, dtype=precision)
    eps = jnp.full((1,), phase, dtype=precision)
    record = _record(field, field[None], field, path_gain=gain)
    expected = jnp.asarray(gain * phase * phase / 2, dtype=precision)
    assert expected > 0
    _assert_ulps(record.bound(eps), expected, 8)
    pointwise = LinearRemainder.pointwise_bound(
        gain, field, field[None], eps, pure_phase=True
    )
    _assert_ulps(pointwise, expected, 8)
    assert record.status(eps, expected / 2) == OUT_OF_LINEAR_RANGE
    assert record.status(eps, expected * 2) == 0
    # A bound that overflows is never accepted, even at an infinite tolerance.
    huge = jnp.full((1,), jnp.finfo(precision).max / 4, dtype=precision)
    assert jnp.isinf(record.bound(huge))
    assert record.status(huge, jnp.finfo(precision).max) == OUT_OF_LINEAR_RANGE
    assert record.status(huge, jnp.inf) == NONFINITE


@vv.case("speckle-contract", "code-verification")
@pytest.mark.parametrize("pure_phase", [True, False], ids=["phase", "log-amplitude"])
def test_propagated_residual_is_bounded(pure_phase, precision):
    """Kills a wrong constant, missing exponential, or perturbed normalization.

    The exact and linear fields propagate independently through identity,
    unitary Fourier, and masked paths. Comparisons allow sixteen ulps.

    Args:
        pure_phase: Whether the perturbation is imaginary or real.
        precision: Floating-point dtype.
    """
    rng = np.random.default_rng(0)
    y, x = np.indices((16, 16)) * (tau / 16)
    harmonics = np.stack([np.ones_like(x), np.cos(x), np.sin(x), np.cos(y), np.sin(y)])
    harmonics[1:] *= np.sqrt(2.0)
    rotation, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    basis = jnp.asarray(np.einsum("ij,jxy->ixy", rotation, harmonics), dtype=precision)
    field = jnp.asarray(1 + 0.2 * np.cos(y), dtype=precision) * jnp.exp(
        0.3j * jnp.asarray(np.sin(x), dtype=precision)
    )

    directions = rng.normal(size=(1000, 5))
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    basis_host = np.asarray(basis, dtype=float)
    # Rounding the largest row norm upward is amplified by the exponential.
    rows = basis_host.reshape(5, -1).T
    row_norms = np.array([hypot(*row) for row in rows])
    worst = 3 * rows[np.argmax(row_norms)] / row_norms.max()
    eps = jnp.asarray(
        np.vstack([np.geomspace(1e-3, 3.0, 1000)[:, None] * directions, worst]),
        dtype=precision,
    )
    factor = 1j if pure_phase else 1.0

    # Use a binary64 host reference so subtraction at the smallest commands
    # resolves the quadratic residual.
    eps_host = np.asarray(eps, dtype=float)
    z = factor * np.einsum("ni,ixy->nxy", eps_host, basis_host)
    field_host = np.asarray(field, dtype=complex)
    input_exact = field_host * np.exp(z)
    input_linear = field_host * (1 + z)
    field_norm = np.linalg.norm(field_host)
    mask = 0.75 * np.exp(1j * x) * (0.5 + 0.5 * np.cos(y) ** 2)
    paths = (
        (1.0, lambda image: image),
        (1.0, lambda image: np.fft.fft2(image, norm="ortho")),
        (0.75, lambda image: mask * image),
    )
    exp_factor = 1.0 if pure_phase else np.exp(np.maximum(np.real(z), 0))
    pointwise_norm = np.linalg.norm(
        field_host * np.abs(z) ** 2 * exp_factor, axis=(-2, -1)
    )
    max_z = np.max(row_norms) * np.linalg.norm(eps_host, axis=-1)
    worst_exp = 1.0 if pure_phase else np.exp(max_z)
    for path_gain, path in paths:
        record = _record(
            field,
            basis,
            jnp.ones(5, dtype=precision),
            path_gain=path_gain,
            factor=factor,
            pure_phase=pure_phase,
        )
        actual = (
            np.linalg.norm(
                path(input_exact) - path(input_linear),
                axis=(-2, -1),
            )
            / field_norm
        )
        pointwise = LinearRemainder.pointwise_bound(
            path_gain, field, basis, eps, factor=factor, pure_phase=pure_phase
        )
        bound = jax.vmap(record.bound)(eps)
        _assert_ulps(
            pointwise,
            jnp.asarray(path_gain * pointwise_norm / (2 * field_norm), dtype=precision),
            16,
        )
        _assert_ulps(
            bound,
            jnp.asarray(path_gain / 2 * max_z**2 * worst_exp, dtype=precision),
            16,
        )
        assert np.all(actual <= np.asarray(pointwise + ulps(16, bound)))
        assert jnp.all(pointwise <= bound + ulps(16, bound))


@vv.case("speckle-contract", "code-verification")
def test_diagnostic_radius_misses_an_unsampled_direction(precision):
    """Kills using a successful diagnostic radius to license a trial.

    Args:
        precision: Floating-point dtype.
    """
    n_probes, n_modes = 3, 7
    all_directions = np.concatenate(
        [_sphere_directions(seed, n_probes, n_modes, precision) for seed in (0, 1)]
    )
    bad_direction = jnp.asarray(
        np.linalg.svd(all_directions, full_matrices=True)[2][-1], dtype=precision
    )
    scale = jnp.ones(n_modes, dtype=precision)
    field = jnp.ones(1, dtype=precision)
    radii = jnp.array([0.5, 1.0], dtype=precision)
    tolerance = 0.25

    def linear(eps):
        return jnp.zeros_like(field)

    def exact(eps):
        return jnp.reshape(
            0.125 * jnp.sum(eps**2) + 2 * (bad_direction @ eps) ** 2, (1,)
        )

    # The radial certificate has coefficient 9/2, above the maximum 17/8
    # coefficient of the planted quadratic by Cauchy-Schwarz.
    record = _record(field, 3 * bad_direction[:, None], scale)
    measured = record.probe(
        exact,
        linear,
        field_norm=jnp.linalg.norm(field),
        tolerance=tolerance,
        radii=radii,
        n_probes=n_probes,
        seed=0,
    )
    assert measured.suggested_radius == radii[-1]
    eps_bad = measured.suggested_radius * bad_direction
    _assert_ulps(jnp.linalg.norm(eps_bad), radii[-1], 8)
    true_error = jnp.linalg.norm(exact(eps_bad) - linear(eps_bad))
    assert tolerance < true_error <= measured.bound(eps_bad)
    assert measured.status(eps_bad, tolerance) == OUT_OF_LINEAR_RANGE


@vv.case("speckle-contract", "code-verification")
def test_small_phase_bound_is_sharp(precision, vv_record):
    """Kills an inflated or incorrect pure-phase quadratic coefficient.

    The analytic norm allows eight ulps. A third-order Taylor bound limits
    the relative gap to the true residual at all three command amplitudes.

    Args:
        precision: Floating-point dtype.
        vv_record: Evidence recorder for the 20-mode bound.
    """
    field = jnp.array(
        [1.0 + 0.2j, -0.2 + 0.7j, 0.4 - 0.3j],
        dtype=complex_of(precision),
    )
    mode = jnp.array([1.0, -0.5, 0.75], dtype=precision)
    amplitudes = jnp.array([0.02, 0.05, 0.1], dtype=precision)
    phase = amplitudes[:, None] * mode
    field_norm = jnp.linalg.norm(field)
    expected = jnp.linalg.norm(field * phase**2, axis=-1) / (2 * field_norm)
    bound = LinearRemainder.pointwise_bound(
        1.0, field, mode[None], amplitudes[:, None], factor=1j, pure_phase=True
    )
    _assert_ulps(bound, expected, 8)
    field_host = np.asarray(field, dtype=complex)
    phase_host = np.asarray(phase, dtype=float)
    exact = field_host * np.exp(1j * phase_host)
    linear = field_host * (1 + 1j * phase_host)
    actual = np.linalg.norm(exact - linear, axis=-1) / np.linalg.norm(field_host)
    assert np.all(np.abs(np.asarray(bound) / actual - 1) <= np.asarray(amplitudes) / 3)

    # Sine/cosine pairs have unit pupil RMS and orthogonal sampled profiles.
    angle = jnp.arange(32, dtype=precision) * (tau / 32)
    harmonics = jnp.arange(1, 11, dtype=precision)[:, None] * angle
    basis = jnp.sqrt(jnp.asarray(2.0, dtype=precision)) * jnp.concatenate(
        [jnp.sin(harmonics), jnp.cos(harmonics)]
    )
    scale = jnp.ones(20, dtype=precision)
    opd_rms_nm = 0.01  # 10 pm across the full pupil.
    wavelength_nm = 500.0
    record = _record(
        jnp.ones(32, dtype=precision), basis, scale, factor=1j * tau / wavelength_nm
    )
    bound_20 = float(record.bound(scale * (opd_rms_nm / np.sqrt(20))))
    assert np.isfinite(bound_20) and bound_20 > 0
    vv_record(bound_20, n_modes=20, opd_rms_nm=opd_rms_nm, wavelength_nm=wavelength_nm)


@vv.case("speckle-contract", "code-verification")
@pytest.mark.parametrize(
    ("command_law", "bounded", "exact"),
    [("affine", True, True), ("affine", False, False), ("exponential", False, False)],
)
def test_exact_requires_bounded_affine_command_law(
    command_law, bounded, exact, precision
):
    """Kills treating unbounded affine records or zero commands as always safe.

    Args:
        command_law: Command-law branch to exercise.
        bounded: Whether a complete path bound is declared.
        exact: Expected exactness for this record.
        precision: Floating-point dtype.
    """
    field = jnp.ones(1, dtype=precision)
    record = _record(
        field, field[None], field, command_law=command_law, bounded=bounded
    )
    eps = jnp.array([[1e12], [0.0]], dtype=precision)
    assert record.exact == exact
    if command_law == "affine":
        certified = _record(
            field,
            field[None],
            field,
            command_law=command_law,
            bounded=False,
            exact=True,
        )
        np.testing.assert_array_equal(certified.bound(eps), [0.0, 0.0])
        with pytest.raises(TypeError, match="real floating"):
            certified.bound(jnp.array([1]))
    np.testing.assert_array_equal(
        record.bound(eps), [0.0, 0.0] if exact else [np.inf, np.inf]
    )
    assert NO_LINEAR_BOUND == 32
    np.testing.assert_array_equal(
        record.status(eps, 0.0), [0, 0] if exact else [NO_LINEAR_BOUND] * 2
    )
    assert record.probe_radii.shape == record.probe_errors.shape == (0, 0)
    assert record.suggested_radius == 0.0
    assert record.exceedance_upper == 1.0


@vv.case("speckle-contract", "code-verification")
def test_stochastic_tail_bracket(precision):
    """Kills a wrong chi-square scale or reversed tail shifts or corrections.

    The one-mode calibration uses chi-square survival and the model tail
    brackets a two-sided Hoeffding interval from 20,000 exact draws (seed 0).

    Args:
        precision: Floating-point dtype.
    """
    field = jnp.zeros((8, 8), dtype=precision).at[0, :2].set(jnp.array([1.0, -1.0]))
    field = field / jnp.linalg.norm(field)
    mode = jnp.zeros_like(field).at[0, :2].set(jnp.array([1.0, -1.0]))
    record = _record(field, mode[None], jnp.ones(1, dtype=precision))
    tolerance = 2e-4
    radius = np.sqrt(2 * tolerance)  # Unit row gain and path gain.
    sigma = jnp.asarray(radius / 2, dtype=precision)
    p_out = chi2.sf(4.0, 1)

    def linear_pixel(eps):
        return jnp.fft.fft2(field * (1 + 1j * eps * mode), norm="ortho")[0, 0]

    def exact_flux(eps):
        image = jnp.fft.fft2(field * jnp.exp(1j * eps * mode), norm="ortho")
        return jnp.abs(image[0, 0]) ** 2

    # The linear pixel norm is convex over the accepted interval, so an
    # endpoint gives its maximum. Both fields use the same input norm.
    region_norm = jnp.max(
        jnp.abs(jax.vmap(linear_pixel)(jnp.array([-radius, radius], dtype=precision)))
    )
    delta = record.intensity_error_bound(region_norm, tolerance)
    flux_at_sigma = jnp.abs(linear_pixel(sigma)) ** 2
    threshold = flux_at_sigma
    assert 0 < delta < threshold
    p_high = chi2.sf(float((threshold + delta) / flux_at_sigma), 1)
    p_low = chi2.sf(float((threshold - delta) / flux_at_sigma), 1)
    bracket = bracket_tail(p_high, p_low, p_out)
    truth_out = chi2.sf(4.0, 1)
    assert 0 < p_high - truth_out < p_low + truth_out < 1
    _assert_ulps(
        jnp.asarray(bracket),
        jnp.array([p_high - float(p_out), p_low + float(p_out)], dtype=precision),
        8,
    )

    n_draws = 20_000
    draws = sigma * jax.random.normal(jax.random.key(0), (n_draws,), dtype=precision)
    frequency = jnp.mean(jax.jit(jax.vmap(exact_flux))(draws) > threshold)
    half_width = np.sqrt(np.log(2 / BUDGET["bracket"]) / (2 * n_draws))
    lower, upper = bracket
    assert lower <= frequency - half_width < frequency + half_width <= upper

    np.testing.assert_array_equal(bracket_tail(0.01, 0.99, 0.02), (0.0, 1.0))
    budget = jnp.asarray(0.125, dtype=precision)
    assert tail_resolved(budget, budget / 10)
    assert not tail_resolved(budget, budget / 5)


@vv.case("speckle-contract", "code-verification")
def test_intensity_error_bound_in_dark_and_bright_pixels(precision):
    """Kills dropping the squared field-error term or the interference term.

    A collinear perturbation saturates the inequality to eight ulps.

    Args:
        precision: Floating-point dtype.
    """
    field = jnp.ones(1, dtype=precision)
    record = _record(field, field[None], field)
    for nominal in (0.0, 0.5):
        pixel = jnp.asarray(nominal, dtype=precision)
        perturbation = jnp.asarray(0.125, dtype=precision)
        actual = (pixel + perturbation) ** 2 - pixel**2
        bound = record.intensity_error_bound(jnp.abs(pixel), perturbation)
        assert jnp.isfinite(bound) and 0 < actual <= bound
        _assert_ulps(bound, actual, 8)


@vv.case("speckle-contract", "code-verification")
def test_measurement_uses_physical_probes_and_a_holdout(precision):
    """Kills storing scaled radii, misweighting errors, or reusing selection draws.

    The two-pixel quadratic gives independent expectations to sixteen ulps,
    with a separate one-sided Clopper-Pearson calculation for the holdout.

    Args:
        precision: Floating-point dtype.
    """
    n_probes = 3
    scale = jnp.array([2.0, 1.0], dtype=precision)
    radii = jnp.array([1.0, 1.5, 0.5], dtype=precision)
    weight = jnp.array([0.25, 0.5], dtype=precision)
    field_norm = jnp.asarray(2.0, dtype=precision)
    field = jnp.array([2.0, 0.0], dtype=precision)
    basis = jnp.eye(2, dtype=precision)

    def exact(eps):
        return jnp.array([2 * eps[0] ** 2, 3 * eps[1] ** 2])

    def linear(eps):
        return jnp.zeros_like(field)

    def weighted_errors(eps):
        # Squared weighted residual is eps[0]^4 + (9/2) eps[1]^4.
        return jnp.sqrt(eps[..., 0] ** 4 + 4.5 * eps[..., 1] ** 4) / 2

    selection = _sphere_directions(0, n_probes, 2, precision) * scale
    eps_used = selection[:, None, :] * radii[None, :, None]
    expected_errors = weighted_errors(eps_used)
    tolerance = 1.0001 * expected_errors[:, 0].max()
    record = _record(field, basis, scale)
    options = dict(
        field_norm=field_norm,
        tolerance=tolerance,
        radii=radii,
        n_probes=n_probes,
        seed=0,
        weight=weight,
    )
    measured = record.probe(exact, linear, **options)
    _assert_ulps(measured.probe_radii, jnp.linalg.norm(eps_used, axis=-1), 16)
    _assert_ulps(measured.probe_errors, expected_errors, 16)
    assert measured.suggested_radius == 1.0
    assert measured.row_gain == record.row_gain

    holdout = _sphere_directions(1, n_probes, 2, precision) * scale
    exceedances = int(jnp.count_nonzero(weighted_errors(holdout) > tolerance))
    assert 0 < exceedances < n_probes
    expected_upper = beta.ppf(0.95, exceedances + 1, n_probes - exceedances)
    _assert_ulps(
        measured.exceedance_upper, jnp.asarray(expected_upper, dtype=precision), 8
    )

    rescaled = _record(field, basis, scale * 2).probe(
        exact, linear, **(options | dict(radii=radii / 2))
    )
    _assert_ulps(rescaled.probe_radii, measured.probe_radii, 8)
    _assert_ulps(rescaled.probe_errors, measured.probe_errors, 8)

    for invalid in (dict(weight=jnp.zeros_like(weight)), dict(field_norm=0.0)):
        with pytest.raises(ValueError):
            record.probe(exact, linear, **(options | invalid))

    def below_floor(eps):
        return jnp.full_like(field, roundoff(field_norm) / 4)

    with pytest.raises(ValueError):
        record.probe(below_floor, linear, **options)


@vv.case("speckle-contract", "code-verification")
def test_status_and_bound_transformations(precision):
    """Kills host branching, ignoring command scales, or a stopped derivative.

    Status words compare exactly; a nonfinite command, a NaN tolerance or a NaN
    path gain sets only the nonfinite bit. The derivative of the scaled
    quadratic compares to eight ulps for an interior proposal.

    Args:
        precision: Floating-point dtype.
    """
    field = jnp.ones(2, dtype=precision)
    basis = jnp.array([[1.0, 0.0], [0.0, 2.0]], dtype=precision)
    scale = jnp.array([2.0, 0.5], dtype=precision)
    record = _record(field, basis, scale, path_gain=0.5)
    eps = jnp.array(
        [[0.5, 0.125], [2.0, 0.5], [0.0, 0.0], [1.0, 0.0], [jnp.nan, 0.0]],
        dtype=precision,
    )
    tolerance = jnp.asarray(0.25, dtype=precision)
    status = jax.jit(jax.vmap(record.status, in_axes=(0, None)))(eps, tolerance)
    expected = np.array([0, 8, 0, 0, NONFINITE], dtype=np.int32)
    np.testing.assert_array_equal(status, expected, strict=True)
    np.testing.assert_array_equal(record.status(eps, tolerance), expected, strict=True)
    assert record.status(eps[0], jnp.nan) == NONFINITE
    assert record.status(eps[0], jnp.inf) == NONFINITE
    broken = eqx.tree_at(lambda r: r.path_gain, record, jnp.asarray(jnp.nan, precision))
    assert broken.status(eps[0], tolerance) == NONFINITE

    derivative = jax.grad(record.bound)(eps[0])
    assert jnp.all(jnp.isfinite(derivative))
    _assert_ulps(derivative, jnp.array([0.25, 1.0], dtype=precision), 8)


@vv.case("speckle-contract", "code-verification")
def test_l2_norm_keeps_range_at_extreme_magnitudes(precision):
    """Fails if the public norm squares before rescaling, overflowing or underflowing.

    Rows (3, 4) scaled by the largest and smallest normal powers of two that keep
    the norm representable have the exact norm 5 times the scale. The large row
    has a peak whose reciprocal is subnormal, so dividing by the peak flushes
    to zero. Two rounding operations allowed.

    Args:
        precision: Floating-point dtype.
    """
    info = np.finfo(precision)
    scales = np.array([2.0 ** (info.maxexp - 3), 2.0**info.minexp], dtype=precision)
    values = jnp.asarray(scales[:, None] * np.array([3.0, 4.0], dtype=precision))
    _assert_ulps(l2_norm(values, axis=-1), jnp.asarray(5 * scales), 2)
    _assert_ulps(l2_norm(values[0]), jnp.asarray(5 * scales[0]), 2)
