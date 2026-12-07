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


def _detector(**kwargs):
    return ox.Detector(pixel_scale_arcsec=0.01, shape=(1, 1), **kwargs)


DETECTOR_CASES = [
    ({"survival_fraction": 1.5}, "survival_fraction must be finite and in [0.0, 1.0]"),
    (
        {"survival_fraction": np.nan},
        "survival_fraction must be finite and in [0.0, 1.0]",
    ),
    (
        {"dark_current_e_per_pixel_s": -1.0},
        "dark_current_e_per_pixel_s must be finite and in [0.0, inf)",
    ),
    (
        {"clock_induced_charge_e_per_pixel_frame": np.inf},
        "clock_induced_charge_e_per_pixel_frame must be finite and in [0.0, inf)",
    ),
    ({"read_noise_e_rms": -0.1}, "read_noise_e_rms must be finite and in [0.0, inf)"),
    ({"read_time_s": -0.1}, "read_time_s must be finite and in [0.0, inf)"),
    (
        {"excess_noise_factor_sq": 0.5},
        "excess_noise_factor_sq must be finite and in [1.0, inf)",
    ),
    ({"qe": 1.1}, "QE must be finite and in [0.0, 1.0]"),
    ({"qe": -0.1}, "QE must be finite and in [0.0, 1.0]"),
    (
        {"qe_curve": ([400, 500], [0.5, 1.1])},
        "QE must be finite and in [0.0, 1.0]",
    ),
]


@pytest.mark.parametrize(("kwargs", "message"), DETECTOR_CASES)
def test_detector_refusal_messages(kwargs, message):
    """Fails if a detector refusal stops naming the parameter and range."""
    assert _refusal(_detector, **kwargs) == message


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (
            {"read_noise_e_rms": 0.5},
            "read_noise_e_rms must be finite and in [0.0, 0.0]",
        ),
        (
            {"excess_noise_factor_sq": 2.0},
            "excess_noise_factor_sq must be finite and in [1.0, 1.0]",
        ),
    ],
)
def test_poisson_detector_refusal_messages(kwargs, message):
    """Poisson hardware refuses read and excess noise by field name."""
    assert (
        _refusal(ox.PoissonDetector, pixel_scale_arcsec=0.01, shape=(1, 1), **kwargs)
        == message
    )


@pytest.mark.parametrize(
    "name", ["speckle_residual_fraction", "exozodi_residual_fraction"]
)
def test_residual_fraction_refusal_message(name):
    """Fails if the residual-fraction refusal changes wording."""
    message = _refusal(ox.PostProcessing, background_variance_factor=1.0, **{name: 1.5})
    assert message == RESIDUAL_MESSAGES[name]


RESIDUAL_MESSAGES = {
    name: f"{name} must be finite and in [0.0, 1.0]"
    for name in ("speckle_residual_fraction", "exozodi_residual_fraction")
}


def test_background_variance_factor_refusal_message():
    """Fails if the variance-factor refusal changes wording."""
    message = _refusal(ox.PostProcessing, background_variance_factor=0.5)
    assert message == "background_variance_factor must be finite and in [1.0, inf)"


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ((0.0, 0.5), "temperature_K must be finite and in (0.0, inf)"),
        ((np.nan, 0.5), "temperature_K must be finite and in (0.0, inf)"),
        ((290.0, 1.2), "effective_emissivity must be finite and in [0.0, 1.0]"),
        ((290.0, -0.1), "effective_emissivity must be finite and in [0.0, 1.0]"),
    ],
)
def test_warm_emission_refusal_messages(args, message):
    """Fails if a warm-emission refusal changes wording."""
    assert (
        _refusal(ox.WarmEmission, temperature_K=args[0], effective_emissivity=args[1])
        == message
    )


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
def test_flux_scale_refusal_message(bad):
    """Fails if the flux-scale refusal changes wording."""
    message = _refusal(ox.Instrument, "imager", detector=_detector(), flux_scale=bad)
    assert message == "flux_scale must be finite and in (0.0, inf)"


@pytest.mark.parametrize("bad", [-1, 0, np.inf])
def test_frame_time_refusal_message(bad):
    """Fails if the frame-time refusal changes wording."""
    message = _refusal(ox.FramePlan, bad, 1)
    assert message == "frame_time_s must be finite and in (0.0, inf)"


def test_n_frames_refusal_message():
    """Fails if the frame-count refusal changes wording."""
    message = _refusal(ox.FramePlan, 1, 2.5)
    assert message == "n_frames must be a nonnegative whole number or NaN"


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
def test_input_energy_refusal_message(linear_speckle, bad):
    """Fails if the input-energy refusal changes wording."""
    response = linear_speckle.response
    with pytest.raises(ValueError) as err:
        replace(response, input_energy=jnp.asarray(bad))
    assert str(err.value) == "input_energy must be finite and in (0.0, inf)"
