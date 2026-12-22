"""Detector-frame tagging preserves the values on the detector grid."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import make_telescope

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
    """Tagging a detector frame preserves every base output byte.

    Args:
        precision: Active floating-point dtype.
        nested: Whether rates include an independent variance record.
    """
    base = ox.Observatory(
        make_telescope(),
        (
            ox.Instrument(
                "imager",
                detector=ox.GaussianDetector(pixel_scale_arcsec=0.1, shape=SHAPE),
            ),
        ),
    ).select("imager")
    rates = _rates(
        precision,
        BANDS,
        status=OUT_OF_LINEAR_RANGE,
        variance=_rates(precision, BANDS, status=HEAD_ACCURACY) if nested else None,
    )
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
    for output, default, original in zip(
        jax.tree.leaves(actual),
        jax.tree.leaves(expected),
        jax.tree.leaves(rates),
        strict=True,
    ):
        assert np.asarray(output).tobytes() == np.asarray(default).tobytes()
        assert np.asarray(output).tobytes() == np.asarray(original).tobytes()
