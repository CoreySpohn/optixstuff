"""Construction refusals name the parameter and the accepted range.

Each case builds the smallest object that refuses one value and checks the
whole message, so a change of wording is a visible edit of this file.
"""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

import optixstuff as ox


def _refusal(build, *args, **kwargs):
    with pytest.raises(ValueError) as err:
        build(*args, **kwargs)
    return str(err.value)


@pytest.mark.parametrize("bad", [-1, 0, np.inf])
def test_frame_time_refusal_message(bad):
    """Fails if the frame-time refusal changes wording."""
    message = _refusal(ox.FramePlan, bad, 1)
    assert message == "frame_time_s must be finite and in (0.0, inf)"


def test_a_percentage_is_no_throughput():
    """Fails if a constant element passes 90 times the light that it gets."""
    message = _refusal(ox.ConstantThroughput, 90.0)
    assert message == "throughput must be finite and in [0.0, 1.0]"


def test_n_frames_refusal_message():
    """Fails if the frame-count refusal changes wording."""
    message = _refusal(ox.FramePlan, 1, 2.5)
    assert message == "n_frames must be a nonnegative whole number or NaN"


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
def test_input_energy_refusal_message(small_response, bad):
    """Fails if the input-energy refusal changes wording."""
    with pytest.raises(ValueError) as err:
        replace(small_response, input_energy=jnp.asarray(bad))
    assert str(err.value) == "input_energy must be finite and in (0.0, inf)"
