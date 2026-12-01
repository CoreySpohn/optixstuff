"""Analytic circle means that detect coordinate, scale and normalization errors."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.map_coordinates import map_coordinates
from hwoutils.testing import ulps
from scipy.special import i0, j1

from optixstuff.performance import azimuthal_mean_profile

# Share compilation across cases to keep this analytic unit file inexpensive.
_circle_mean = jax.jit(azimuthal_mean_profile)
_selectable_circle_mean = eqx.filter_jit(azimuthal_mean_profile)


@pytest.mark.float64_only(reason="stored float64 reference values")
def test_keys_bit_identical():
    """Pin float64 CPU values captured before adding the quintic reader.

    The stored bits come from macOS; Linux differs by one unit in the last
    place, so the stored values allow a few ULPs while the default and the
    explicit Keys path must agree exactly on one machine.
    """
    y, x = np.indices((16, 19))
    image = ((7 * x + 11 * y) % 23) / 32.0
    radii = np.array([0, 0.3, 2.25, 6.5, 9, 11.25, 14, 20])
    expected = np.array(
        [
            4602838248358674432,
            4602361469332650918,
            4599785533096927238,
            4599657244376053817,
            4600173806480846896,
            4598346295681330144,
            0,
            0,
        ],
        dtype=np.uint64,
    )
    with jax.default_device(jax.devices("cpu")[0]):
        default = np.asarray(_circle_mean(image, (6.25, 9.5), radii))
        explicit = np.asarray(
            _selectable_circle_mean(
                image, jnp.array([6.25, 9.5]), radii, interpolation="keys"
            )
        )
    np.testing.assert_array_max_ulp(default, expected.view(np.float64), maxulp=4)
    np.testing.assert_array_equal(explicit.view(np.uint64), default.view(np.uint64))


@pytest.mark.parametrize("center", [(63.5, 63.5), (59.25, 67.75)])
def test_quadratic_circle_mean(center):
    """Preserve the axis, row/column order, radius scale and pixel-area units.

    Floating-point basis. Allow 64 operations for circle coordinates, the
    cubic weights on each axis, their products, and the angular reduction.
    """
    pixel_scale = 0.25
    y, x = (np.indices((128, 128)) - 63.5) * pixel_scale
    # Linear and unequal quadratic terms expose swapped axes/offset centers.
    density = 2 + 0.1 * x + 0.2 * y + 0.3 * x**2 + 0.7 * y**2
    radii_lod = np.array([0, 3, 3.03125, 5, 10])
    cy, cx = (np.asarray(center) - 63.5) * pixel_scale
    expected = 2 + 0.1 * cx + 0.2 * cy + 0.3 * cx**2 + 0.7 * cy**2
    expected = expected + radii_lod**2 / 2
    actual = np.asarray(
        _circle_mean(density * pixel_scale**2, center, radii_lod / pixel_scale)
    )
    np.testing.assert_allclose(
        actual / pixel_scale**2, expected, rtol=float(ulps(64, 1.0)), atol=0
    )


def test_displaced_gaussian_circle_mean():
    """A smooth asymmetric map agrees with its closed-form full-circle mean."""
    pixel_scale = 0.25
    y, x = (np.indices((128, 128)) - 63.5) * pixel_scale
    image = np.exp(-((x - 1) ** 2 + (y + 2) ** 2) / 18)
    radii = np.array([0, 3, 3.03125, 5, 10])
    expected = np.exp(-(radii**2 + 5) / 18) * i0(radii * np.sqrt(5) / 9)
    actual = np.asarray(_circle_mean(image, (63.5, 63.5), radii / pixel_scale))
    # An accuracy requirement against the analytic mean, not stored reader values.
    np.testing.assert_allclose(actual, expected, rtol=5e-5)


def test_partial_circle_normalizes_only_in_image_arcs():
    """A constant stays constant on short corner arcs and vanishes outside.

    Floating-point basis. Allow 64 operations at unit scale for Keys weights,
    angular reduction and normalization. Exterior circles are exactly zero.
    """
    corner = np.hypot(63.5, 63.5)
    radii = np.array([0, 64, 80, corner - 0.001, corner, corner + 0.001])
    actual = np.asarray(_circle_mean(np.ones((128, 128)), (63.5, 63.5), radii))
    np.testing.assert_allclose(
        actual, [1, 1, 1, 1, 1, 0], rtol=float(ulps(64, 1.0)), atol=0
    )


@pytest.mark.parametrize("pixel_scale", [0.25, 0.125])
@pytest.mark.parametrize(
    "kind",
    [
        "airy",
        pytest.param(
            "gaussian",
            marks=pytest.mark.float64_only(
                reason="analytic Gaussian convergence residual below float32 resolution"
            ),
        ),
    ],
)
def test_quintic_analytic_circle_mean(pixel_scale, kind):
    """Quintic reaches twice the measured spline error at both pixel scales."""
    size = round(32 / pixel_scale)
    center = (size - 1) / 2
    y, x = (np.indices((size, size)) - center) * pixel_scale
    radii = np.array([3.0, 5.0, 10.0])
    if kind == "airy":
        z = np.pi * np.hypot(y, x)
        image = (2 * j1(z) / z) ** 2
        expected = (2 * j1(np.pi * radii) / (np.pi * radii)) ** 2
        bounds = (
            np.array([0.0844264, 0.0672181, 0.0387699])
            if pixel_scale == 0.25
            else np.array([0.000600227, 0.000424109, 0.000228349])
        )
    else:
        image = np.exp(-((x - 1) ** 2 + (y + 2) ** 2) / 18)
        expected = np.exp(-(radii**2 + 5) / 18) * i0(radii * np.sqrt(5) / 9)
        bounds = (
            np.array([2.91480e-9, 1.07434e-8, 6.25964e-8])
            if pixel_scale == 0.25
            else np.array([4.75842e-11, 1.60183e-10, 9.59399e-10])
        )
    actual = np.asarray(
        _selectable_circle_mean(
            image,
            (center, center),
            radii / pixel_scale,
            n_theta=2048,
            interpolation="quintic",
        )
    )
    assert np.all(100 * np.abs(actual / expected - 1) < 2 * bounds)


def test_quintic_partial_circle_and_tangency():
    """Quintic preserves in-image normalization, tangencies and exterior zero.

    Floating-point basis. Allow 128 operations at unit scale for the separable
    quintic prefilter, six spline weights per axis and angular normalization.
    Exterior circles are exactly zero.
    """
    corner = np.hypot(7.5, 9.5)
    actual = np.asarray(
        _selectable_circle_mean(
            np.ones((16, 20)),
            (7.5, 9.5),
            np.array([0, 8, 10, corner - 0.001, corner, corner + 0.001]),
            interpolation="quintic",
        )
    )
    np.testing.assert_allclose(
        actual, [1, 1, 1, 1, 1, 0], rtol=float(ulps(128, 1.0)), atol=0
    )


def test_quintic_image_gradient():
    """The prefilter and spatial evaluation participate in reverse-mode AD.

    Floating-point basis. Allow 128 operations for the transposed angular
    reduction, separable prefilter, and summing the image cotangents.
    """

    def total(image):
        return azimuthal_mean_profile(
            image,
            (7.5, 9.5),
            jnp.array([0.0, 2.3, 9.0, 20.0]),
            interpolation="quintic",
        ).sum()

    image = jnp.arange(320, dtype=float).reshape(16, 20) / 320
    gradient = np.asarray(eqx.filter_jit(jax.grad(total))(image))
    assert np.all(np.isfinite(gradient))
    # Three nonempty circles: adding a constant adds it to each mean.
    np.testing.assert_allclose(gradient.sum(), 3, rtol=float(ulps(128, 1.0)), atol=0)


def test_unknown_interpolation_rejected():
    """A misspelled option must not silently read a different interpolant."""
    with pytest.raises(ValueError, match="interpolation"):
        azimuthal_mean_profile(
            np.ones((8, 8)), (3.5, 3.5), np.array([1]), interpolation="qunitic"
        )


def _gaussian_image():
    y, x = np.indices((16, 20))
    return np.exp(-((x - 10) ** 2 + (y - 6) ** 2) / 20)


@pytest.mark.float64_only(reason="finite-difference gradient reference")
@pytest.mark.parametrize("interpolation", ["keys", "quintic"])
@pytest.mark.parametrize("radii", [[2.3, 4.1], [8.5, 9.4]])
def test_coordinate_gradients(interpolation, radii):
    """Radius and center derivatives agree with finite differences off tangencies.

    Tolerance basis. The central difference at step 1e-4 has truncation error
    of order step**2 times the third derivative of the smooth map (about
    1e-8 to 1e-7); the angular sum adds float64 rounding near 1e-12 / step.
    atol and rtol of 1e-4 leave three orders of margin. The second radius pair
    crosses the image edges, so the clipped edge angles are in play.
    """
    from jax.test_util import check_grads

    image = _gaussian_image()

    def read(parameters):
        return azimuthal_mean_profile(
            image,
            (parameters[0], parameters[1]),
            parameters[2:],
            interpolation=interpolation,
        ).sum()

    parameters = jnp.array([7.3, 9.2, *radii])
    gradient = np.asarray(eqx.filter_jit(jax.grad(read))(parameters))
    assert np.all(np.isfinite(gradient))
    check_grads(
        eqx.filter_jit(read),
        (parameters,),
        order=1,
        modes=("rev",),
        eps=1e-4,
        atol=1e-4,
        rtol=1e-4,
    )


@pytest.mark.parametrize("interpolation", ["keys", "quintic"])
@pytest.mark.parametrize("offset", [0.0, 1e-3, -1e-3, 3.0, -3.0])
def test_gradients_finite_at_clip_edges(interpolation, offset):
    """Center and radius gradients stay finite where a circle meets an edge.

    The circles are placed so the row edge ratios (0 - cy) / r and
    (ny - 1 - cy) / r are exactly -1 and 1 (offset 0) or within 1e-3 of them
    on either side, and the column ratio is exactly -1; offsets of 3 pixels
    put circles well outside. Finiteness alone is the claim here; the
    agreement with finite differences is tested above.
    """
    image = jnp.asarray(_gaussian_image(), dtype=float)
    radii = jnp.array([6.0, 6.0 + offset, 9.0 + offset, 7.5 + offset])

    def read(center, radii):
        return azimuthal_mean_profile(
            image, center, radii, interpolation=interpolation
        ).sum()

    for center in (jnp.array([6.0, 9.0]), jnp.array([7.5, 9.0])):
        grads = eqx.filter_jit(jax.grad(read, argnums=(0, 1)))(center, radii)
        assert all(np.all(np.isfinite(np.asarray(g))) for g in grads)


def test_quintic_nearest_sample_extension():
    """Nonconstant edge samples match an independently prefiltered nearest halo.

    Floating-point basis. Allow 128 operations for the two prefilters and six
    quintic weights per axis at the unit sample scale. The SciPy reference is
    evaluated in float64.
    """
    y, x = np.indices((8, 11))
    image = ((7 * x + 11 * y) % 23) / 32.0
    centers = np.array([[0.2, 0.4], [0.1, 9.8], [6.9, 0.25], [6.8, 9.7]])
    # SciPy degree-5 spline_filter on samples edge-padded by 48 pixels,
    # evaluated with map_coordinates(order=5, prefilter=False), float64.
    expected = [
        0.14425356796312336,
        0.1354142496969667,
        0.29370149975107673,
        0.28342768901968746,
    ]

    @eqx.filter_jit
    def read(image, centers):
        return jax.vmap(
            lambda center: azimuthal_mean_profile(
                image,
                center,
                jnp.array([0.0]),
                interpolation="quintic",
            )[0]
        )(centers)

    actual = np.asarray(read(image, centers))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=float(ulps(128, 1.0)))


@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (3, 4)])
def test_quintic_interpolates_small_images(shape):
    """Degenerate and small rectangular images reproduce their pixel-center data.

    Floating-point basis. Allow 128 operations at peak image scale for the two
    prefilters, six weights per axis and summation; this includes zero
    samples.
    """
    image = np.arange(np.prod(shape), dtype=float).reshape(shape) / 7
    centers = np.indices(shape).reshape(2, -1).T

    @eqx.filter_jit
    def read(image, centers):
        return jax.vmap(
            lambda center: azimuthal_mean_profile(
                image,
                center,
                jnp.array([0.0]),
                interpolation="quintic",
            )[0]
        )(centers)

    actual = np.asarray(read(image, centers))
    np.testing.assert_allclose(
        actual, image.ravel(), rtol=0, atol=float(ulps(128, np.max(np.abs(image))))
    )


def _keys_reference(image, center, radii_pix, n_theta):
    """Forward-only keys reader with the clipped inverse-trig edge angles.

    Kept in the test as the reference for the sanitized angles in the reader:
    only the two edge-angle lines differ from it.
    """
    image = jnp.asarray(image, dtype=jnp.result_type(image, 1.0))
    ny, nx = image.shape
    radii = jnp.asarray(radii_pix, dtype=image.dtype)[:, None]
    safe_radii = jnp.where(radii > 0, radii, 1.0)
    y_edges = (jnp.array([0, ny - 1]) - center[0]) / safe_radii
    x_edges = (jnp.array([0, nx - 1]) - center[1]) / safe_radii
    y_angles = jnp.arcsin(jnp.clip(y_edges, -1, 1))
    x_angles = jnp.arccos(jnp.clip(x_edges, -1, 1))
    crossings = jnp.mod(
        jnp.concatenate([y_angles, jnp.pi - y_angles, x_angles, -x_angles], axis=1),
        2 * jnp.pi,
    )
    ends = jnp.broadcast_to(jnp.array([0.0, 2 * jnp.pi]), (radii.shape[0], 2))
    edges = jnp.sort(jnp.concatenate([ends, crossings], axis=1), axis=1)

    def coordinates(theta):
        return center[0] + radii * jnp.sin(theta), center[1] + radii * jnp.cos(theta)

    def in_image(rows, cols, tolerance=0.0):
        return (
            (rows >= -tolerance)
            & (rows <= ny - 1 + tolerance)
            & (cols >= -tolerance)
            & (cols <= nx - 1 + tolerance)
        )

    mid = (edges[:, :-1] + edges[:, 1:]) / 2
    lengths = jnp.where(in_image(*coordinates(mid)), jnp.diff(edges, axis=1), 0.0)
    cumulative = jnp.concatenate(
        [jnp.zeros_like(radii), jnp.cumsum(lengths, axis=1)], axis=1
    )
    total_length = cumulative[:, -1:]
    positions = total_length * ((jnp.arange(n_theta) + 0.5) / n_theta)
    index = (
        jax.vmap(lambda c, t: jnp.searchsorted(c, t, side="right"))(
            cumulative, positions
        )
        - 1
    )
    index = jnp.clip(index, 0, lengths.shape[1] - 1)
    theta = (
        jnp.take_along_axis(edges, index, axis=1)
        + positions
        - jnp.take_along_axis(cumulative, index, axis=1)
    )
    values = map_coordinates(image, coordinates(theta), order=3, mode="nearest")
    rows, cols = coordinates(edges)
    inside = in_image(rows, cols, 8 * jnp.finfo(image.dtype).eps * max(ny, nx))
    endpoints = map_coordinates(image, [rows, cols], order=3, mode="nearest")
    count = jnp.sum(inside, axis=1)
    tangent_mean = jnp.sum(jnp.where(inside, endpoints, 0.0), axis=1) / jnp.maximum(
        count, 1
    )
    return jnp.where(total_length[:, 0] > 0, jnp.mean(values, axis=1), tangent_mean)


def test_keys_forward_matches_the_clipped_reference_bitwise():
    """Fails if the sanitized edge angles change a forward keys value by one bit.

    The 16 by 20 image has row edges at 0 and 15 and column edges at 0 and 19.
    The centers put circles exactly on the clip edge, inside it and beyond it
    on each side, and the radii run from a point to past every corner.
    """
    image = jnp.asarray(_gaussian_image())
    centers = [
        (6.0, 9.0),
        (7.5, 9.0),
        (7.5, 9.5),
        (0.0, 0.0),
        (15.0, 19.0),
        (-3.0, 22.0),
        (20.0, -4.0),
        (7.3, 9.2),
    ]
    radii = jnp.asarray(
        [0.0, 0.3, 2.0, 6.0, 7.5, 8.5, 9.0, 9.5, 12.0, 15.0, 19.0, 30.0]
    )
    n_theta = 2 * max(image.shape)
    for center in centers:
        center = jnp.asarray(center, dtype=image.dtype)
        got = _circle_mean(image, center, radii)
        want = jax.jit(_keys_reference, static_argnums=3)(image, center, radii, n_theta)
        assert np.asarray(got).tobytes() == np.asarray(want).tobytes(), center
