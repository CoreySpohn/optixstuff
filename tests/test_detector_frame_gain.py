"""Detector-frame gain on the detector grid: the default frame and the band axis."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_discrepancy import _assert_ulps, _indexed_record, _selected

import optixstuff as ox
from optixstuff.status import HEAD_ACCURACY, OUT_OF_LINEAR_RANGE

SHAPE = (4, 5)
BANDS = (ox.Band(400, 500), ox.Band(500, 600), ox.Band(600, 700))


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
@pytest.mark.parametrize("nested", [False, True])
def test_default_frame(precision, nested):
    """A detector with no response records preserves every base output byte.

    Fails if framing swaps epochs, changes pixels or passes a batch
    of status words to the scalar constructor.

    Args:
        precision: Active floating-point dtype.
        nested: Whether rates include an independent variance record.
    """
    base = _selected(shape=SHAPE, head=ox.GaussianDetector)

    def at_scale(scale):
        variance = (
            _rates(precision, BANDS, scale=scale**2, status=HEAD_ACCURACY)
            if nested
            else None
        )
        return _rates(
            precision, BANDS, scale=scale, status=OUT_OF_LINEAR_RANGE, variance=variance
        )

    rates = at_scale(1)
    expected = base.detector_frame(rates)
    view = base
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
    scales = jnp.arange(1, len(BANDS) + 1, dtype=precision)
    trials = ox.Trials(
        scales, axes={"epoch": range(len(BANDS))}, layout=("epoch",)
    ).map(at_scale)
    with pytest.raises(ValueError, match=r"Trials\.map"):
        view.detector_frame(trials.values)
    framed = trials.map(view.detector_frame)
    np.testing.assert_array_equal(
        framed.values.status, jnp.full(trials.shape, rates.status)
    )
    assert framed.values.frame == "detector"
    for i, scale in enumerate(scales):
        for output, original in zip(
            jax.tree.leaves(framed.values),
            jax.tree.leaves(at_scale(scale)),
            strict=True,
        ):
            np.testing.assert_array_equal(output[i], original, strict=True)
    for output, default, original in zip(
        jax.tree.leaves(actual),
        jax.tree.leaves(expected),
        jax.tree.leaves(rates),
        strict=True,
    ):
        assert np.asarray(output).tobytes() == np.asarray(default).tobytes()
        assert np.asarray(output).tobytes() == np.asarray(original).tobytes()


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
        view = _selected(record, shape=SHAPE, head=ox.GaussianDetector)
        result = view.detector_frame(rates)
    _assert_ulps(result.thermal, 1.25 * rates.thermal, precision)
