"""Detector-grid coupling against independent, finite-frame matrix products."""

from functools import partial

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_detector_head_support import bound, make_detector
from test_detector_head_support import rates as pixel_rates
from test_discrepancy import _assert_ulps, _indexed_record, _selected

import optixstuff as ox
from optixstuff.status import HEAD_ACCURACY, INFEASIBLE_RATE, OUT_OF_LINEAR_RANGE

SHAPE = (4, 5)
TAPS = np.array([[0, 1, 2], [3, 18, 1], [4, 2, 1]]) / 32
BANDS = (ox.Band(400, 500), ox.Band(500, 600), ox.Band(600, 700))


def _view(kernel, *records, sigma=None):
    response = ox.PixelResponse(diffusion_sigma_px=sigma, ipc_kernel=kernel)
    return _selected(
        *records,
        shape=SHAPE,
        head=partial(ox.GaussianDetector, pixel_response=response),
    )


def _dense(kernel):
    pixels = list(np.ndindex(SHAPE))
    matrix = np.zeros((len(pixels), len(pixels)), dtype=kernel.dtype)
    for i, (y, x) in enumerate(pixels):
        for j, (v, u) in enumerate(pixels):
            if abs(v - y) <= 1 and abs(u - x) <= 1:
                matrix[i, j] = kernel[1 + v - y, 1 + u - x]
    return matrix


def _rates(precision, bands, *, scale=1, **kwargs):
    image = jnp.arange(1, 1 + len(bands) * np.prod(SHAPE), dtype=precision)
    image = scale * image.reshape(len(bands), *SHAPE)
    return ox.Rates(
        bands,
        "electron",
        **{
            name: (i + 1) * image + i
            for i, name in enumerate(ox.Rates.component_names())
        },
        **kwargs,
    )


@vv.case("detector-readout", "code-verification")
@pytest.mark.parametrize("bands", [BANDS[:1], BANDS])
def test_gain_then_coupling(precision, bands):
    """Distinguish the two orders by their commutator on every source and band.

    Args:
        precision: Active floating-point dtype.
        bands: Passbands of the rate and variance cubes.
    """
    delta = (np.arange(np.prod(SHAPE)).reshape(SHAPE) % 5 - 2) / 8
    record = _indexed_record(
        precision, SHAPE, jnp.asarray(delta[None], dtype=precision), [1]
    )
    kernel = np.asarray(TAPS, dtype=precision)
    matrix = _dense(kernel)
    gain = np.diag(1 + delta.ravel()).astype(precision)
    variance = _rates(precision, bands, scale=3, status=HEAD_ACCURACY)
    rates = _rates(precision, bands, variance=variance, status=OUT_OF_LINEAR_RANGE)
    actual = _view(kernel, record).detector_frame(rates)
    assert actual.status == HEAD_ACCURACY | OUT_OF_LINEAR_RANGE
    assert actual.variance.status == HEAD_ACCURACY
    for name in rates.component_names():
        source = np.asarray(getattr(rates, name)).reshape(len(bands), -1).T
        coupled = getattr(actual, name).reshape(len(bands), -1).T
        _assert_ulps(coupled, matrix @ gain @ source, precision)
        reverse = gain @ matrix @ source
        commutator = (matrix @ gain - gain @ matrix) @ source
        _assert_ulps(coupled - reverse, commutator, precision)
        # Dyadic data give exact differences. Each band has a visible order effect.
        assert np.all(np.max(np.abs(commutator), axis=0) > 0.25)
        delivered = getattr(actual.variance, name).reshape(len(bands), -1).T
        input_variance = np.asarray(getattr(variance, name)).reshape(len(bands), -1).T
        _assert_ulps(delivered, matrix**2 @ gain**2 @ input_variance, precision)


@vv.case("detector-readout", "code-verification")
@pytest.mark.parametrize("kind", ["response", "offset"])
def test_gaussian_model_variance(precision, kind):
    """Shot variance follows the coupled mean before the electronic offset.

    Args:
        precision: Active floating-point dtype.
        kind: Response or offset record installed on the detector.
    """
    rates = _rates(precision, BANDS[:1])
    delta = np.arange(np.prod(SHAPE), dtype=precision).reshape(SHAPE) / 16
    record = _indexed_record(precision, SHAPE, delta[None], [1], kind=kind)
    view = _view(TAPS, record)
    result = view.detector_frame(rates)
    offset = view.detector_offset()
    gain = 1 + delta if kind == "response" else 1
    if kind == "offset":
        _assert_ulps(offset, delta, precision)
    else:
        assert offset is None
    assert result.variance is None
    expected = (_dense(TAPS) @ np.ravel(rates.total() * gain)).reshape(1, *SHAPE)
    mean, variance = view.detector.mean_and_variance(
        result, ox.FramePlan(1, 1), offset=offset
    )
    _assert_ulps(variance, expected, precision)
    _assert_ulps(mean, expected if offset is None else expected + delta, precision)


@vv.case("detector-readout", "code-verification")
@pytest.mark.parametrize("nested", [False, True])
def test_default_frame(precision, nested):
    """Implicit, explicit and empty responses preserve every base output byte.

    Args:
        precision: Active floating-point dtype.
        nested: Whether rates include an independent variance record.
    """
    base = _selected(shape=SHAPE, head=ox.GaussianDetector)
    rates = _rates(
        precision,
        BANDS,
        status=OUT_OF_LINEAR_RANGE,
        variance=_rates(precision, BANDS, status=HEAD_ACCURACY) if nested else None,
    )
    expected = base.detector_frame(rates)
    for response in (None, ox.PixelResponse(), ox.PixelResponse(0.5)):
        view = _selected(
            shape=SHAPE, head=partial(ox.GaussianDetector, pixel_response=response)
        )
        actual = view.detector_frame(rates)
        assert actual.frame == expected.frame == "detector"
        with pytest.raises(ValueError, match="already"):
            view.detector_frame(actual)
        # A leaf of another dtype keeps it, and so does every other leaf.
        mixed = eqx.tree_at(lambda r: r.planet, rates, rates.planet.astype(jnp.float16))
        for output, original in zip(
            jax.tree.leaves(view.detector_frame(mixed)),
            jax.tree.leaves(mixed),
            strict=True,
        ):
            assert output.dtype == original.dtype
        assert actual.status == rates.status
        for output, default, original in zip(
            jax.tree.leaves(actual),
            jax.tree.leaves(expected),
            jax.tree.leaves(rates),
            strict=True,
        ):
            assert np.asarray(output).tobytes() == np.asarray(default).tobytes()
            assert np.asarray(output).tobytes() == np.asarray(original).tobytes()


@vv.case("detector-readout", "code-verification")
def test_interior_charge_and_status(precision):
    """Conserve interior charge independently in each band and carry its status.

    Args:
        precision: Active floating-point dtype.
    """
    image = jnp.zeros((3, *SHAPE), dtype=precision).at[:, 1, 2].set(jnp.arange(1, 4))
    rates = ox.Rates(BANDS, "electron", planet=image, status=OUT_OF_LINEAR_RANGE)
    result = _view(TAPS).detector_frame(rates)
    _assert_ulps(result.planet.sum(axis=(1, 2)), image.sum(axis=(1, 2)), precision)
    assert result.status == OUT_OF_LINEAR_RANGE


@vv.case("detector-readout", "code-verification")
def test_traced_coupling_status(precision):
    """Negative and nonfinite trial outputs set the bit in compiled frames.

    Args:
        precision: Active floating-point dtype.
    """
    rates = ox.Rates(
        BANDS, "electron", thermal=jnp.ones(3, dtype=precision), status=HEAD_ACCURACY
    )

    fixed_width = jnp.asarray(0.25, dtype=precision)

    @jax.jit
    def status(center):
        kernel = jnp.zeros((3, 3), dtype=precision).at[1, 1].set(center)
        return _view(kernel, sigma=fixed_width).detector_frame(rates).status

    assert status(1) == HEAD_ACCURACY
    for bad in (-1, np.nan):
        assert status(bad) == HEAD_ACCURACY | INFEASIBLE_RATE


@vv.case("detector-readout", "code-verification")
def test_coupling_geometry(precision):
    """Reject a wrong detector shape and a weighted aperture on either route.

    Args:
        precision: Active floating-point dtype.
    """
    view = _view(TAPS)
    for rates in (
        ox.Rates(BANDS, "electron", thermal=jnp.ones((3, 2, 2), dtype=precision)),
        ox.Rates(BANDS, "electron", thermal=1, n_pix=2),
    ):
        with pytest.raises(ValueError, match=r"detector shape|per-pixel"):
            view.detector_frame(rates)
        with pytest.raises(ValueError, match=r"detector shape|per-pixel"):
            view.detector_frame(_rates(precision, BANDS, variance=rates))


def _thermal_pixel(taps, rates):
    return _view(taps).detector_frame(rates).thermal[2, 1, 2]


@vv.case("detector-readout", "code-verification")
def test_kernel_gradient(precision):
    """Each compiled tap derivative reads its corresponding neighboring rate.

    Args:
        precision: Active floating-point dtype.
    """
    rates = _rates(precision, BANDS)
    kernel = jnp.asarray(TAPS, dtype=precision)
    grad = jax.jit(jax.grad(_thermal_pixel))(kernel, rates)
    _assert_ulps(grad, rates.thermal[2, :3, 1:4], precision)


@vv.case("detector-readout", "code-verification")
@pytest.mark.float64_only(reason="centered differences on individual coupling taps")
def test_kernel_gradient_finite_difference(precision):
    """Compare all nine compiled tap derivatives with central differences.

    Args:
        precision: Active floating-point dtype.
    """
    rates = _rates(precision, BANDS)
    kernel = jnp.asarray(TAPS, dtype=precision)
    signal = jax.jit(partial(_thermal_pixel, rates=rates))
    grad = jax.jit(jax.grad(signal))(kernel)
    # The signal is linear. Dyadic taps, steps and rates give exact differences.
    step = 1 / 256
    for index in np.ndindex(3, 3):
        derivative = (
            signal(kernel.at[index].add(step)) - signal(kernel.at[index].add(-step))
        ) / (2 * step)
        _assert_ulps(grad[index], derivative, precision)


@vv.case("detector-readout", "code-verification")
def test_traced_kernel_is_judged_by_its_taps(precision):
    """A compiled kernel that creates or destroys charge is flagged for any image.

    Args:
        precision: Active floating-point dtype.
    """
    rates = ox.Rates(
        BANDS[:1],
        "electron",
        planet=-jnp.ones((1, *SHAPE), dtype=precision),
        thermal=2 * jnp.ones((1, *SHAPE), dtype=precision),
    )
    identity = jnp.zeros((3, 3), dtype=precision).at[1, 1].set(1)
    tilted = identity.at[1, 1].set(1.125).at[1, 0].set(-0.125)
    frame = jax.jit(lambda taps: _view(taps).detector_frame(rates).status)
    assert frame(identity) == 0
    for bad in (2 * identity, jnp.zeros_like(identity), tilted):
        assert frame(bad) == INFEASIBLE_RATE


@vv.case("detector-readout", "code-verification")
def test_support_follows_the_taps(precision):
    """An output with a nonzero tap onto an unsupported read is unsupported.

    Args:
        precision: Active floating-point dtype.
    """
    flag = np.ones((1, *SHAPE), dtype=bool)
    flag[0, 1, 2] = False
    rates = ox.Rates(
        BANDS[:1],
        "electron",
        planet=jnp.ones((1, *SHAPE), dtype=precision),
        supported=flag,
    )
    taps = np.zeros((3, 3))
    taps[1, 1], taps[1, 2] = 0.75, 0.25
    result = _view(np.asarray(taps, dtype=precision)).detector_frame(rates)
    expected = np.ones((1, *SHAPE), dtype=bool)
    # Output (y, x) reads (y, x + 1), so only the pixel to the left is affected.
    expected[0, 1, 1:3] = False
    np.testing.assert_array_equal(result.supported, expected)


@vv.case("detector-readout", "code-verification")
def test_gain_frame_has_explicit_band_axis(precision):
    """A detector gain map reaches every band without implicit rank promotion.

    Args:
        precision: Active floating-point dtype.
    """
    delta = jnp.ones((1, *SHAPE), dtype=precision) / 4
    record = _indexed_record(precision, SHAPE, delta, [1])
    rates = _rates(precision, BANDS)
    with jax.numpy_rank_promotion("raise"):
        result = _view(None, record).detector_frame(rates)
    _assert_ulps(result.thermal, 1.25 * rates.thermal, precision)


@pytest.mark.float64_only(reason="detector scores are float64")
@pytest.mark.parametrize("head", [ox.IdealDetector, ox.GaussianDetector])
def test_scores_refuse_raw_electrons_with_a_pixel_response(head):
    """Fails if a detector with a pixel response scores electrons that skipped it.

    Raw electrons raise in every scoring entry point. The same values tagged as
    detector-frame electrons score, as raw electrons do with no response.

    Args:
        head: Count-law and continuous-law detector classes.
    """
    plan = ox.FramePlan(1.0, 2)
    values = [[[1.5, 0.5], [2.0, 1.0]]]
    plain = make_detector(head, shape=(2, 2))
    coupled = make_detector(
        head, shape=(2, 2), pixel_response=ox.PixelResponse(ipc_kernel=TAPS)
    )
    raw, framed = pixel_rates(values), pixel_rates(values, frame="detector")
    observation = bound(coupled, [[[2.0, 1.0], [3.0, 0.0]]], plan)
    scores = [
        lambda d, r: d.log_prob(observation, r),
        lambda d, r: d.pixel_log_prob(observation, r),
        lambda d, r: d.status(observation, r),
        lambda d, r: d.information(observation, r),
        lambda d, r: d.fisher_root(r, plan),
    ]
    if head is ox.GaussianDetector:
        residual = jnp.zeros((1, 2, 2))
        scores.append(lambda d, r: d.whiten(observation, residual, r))
    for score in scores:
        with pytest.raises(ValueError, match="detector_frame"):
            score(coupled, raw)
        score(coupled, framed)
        score(plain, raw)
    assert coupled.log_prob(observation, framed) == plain.log_prob(observation, raw)
