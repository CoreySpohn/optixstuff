"""The record of a measured spectrum refuses parts that do not belong together."""

import jax.numpy as jnp
import pytest
from priorities import Factor

from optixstuff.spectrum import Spectrum

pytestmark = pytest.mark.float64_only(reason="a factor holds 64-bit rows")


def test_every_coordinate_needs_its_response_and_its_window():
    """Fails if a transposed response or one window for two channels is stored."""
    factor = Factor(("a", "b"), jnp.zeros(2), jnp.eye(2), jnp.zeros(2), 0.0)
    good = dict(responses=jnp.ones((2, 3)), nodes_nm=jnp.arange(3.0))
    windows = jnp.zeros((2, 2))
    Spectrum(factor, **good, windows_s=windows, parents=["one"])
    with pytest.raises(ValueError, match="one row per coordinate"):
        Spectrum(factor, jnp.ones((3, 2)), good["nodes_nm"], windows, ())
    with pytest.raises(ValueError, match="start and stop"):
        Spectrum(factor, **good, windows_s=jnp.zeros(2), parents=())
