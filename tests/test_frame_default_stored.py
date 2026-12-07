"""Stored outputs of the default detector-frame path, in both lanes.

With no pixel record and no pixel response installed, the S/N and exposure-time
calculator, the detector yield, ``SelectedInstrument.detector_frame`` and the
detector scores read electron rates exactly as they did before ``Rates`` carried
a frame tag. The values were stored from optixstuff 4e97d1c, the commit before
the tag, by running this file against that commit with
``OPTIXSTUFF_FRAME_REGEN=1``; the code under test never produced them.

Bound. The Mac reproduces every key bit for bit, in both lanes. On the Linux
runner the float32 lane does too, and the float64 lane differs by 1.6 ulps at the
peak of ``electrons/exozodi`` (0.404 of a four-ulp bound, first CI run of this
file): the spectral integral rounds differently there. Four times the larger
maximum gives ``PeakUlps(7)``.
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
from conftest import make_telescope
from hwoutils.testing import PeakUlps, stored_reference
from test_calculator import _detector, _rates
from test_detector_head_support import bound, detector_cases, make_detector, rates

import optixstuff as ox

STORED = Path(__file__).parent / "data" / "frame_default_stored.npz"
REGEN = "OPTIXSTUFF_FRAME_REGEN"
# tol: algorithm, 4 x the Linux float64 maximum of 1.6 ulps; see the docstring
BOUND = PeakUlps(7)
SCORED = (ox.IdealDetector, ox.Detector, ox.GaussianDetector)


def _components(prefix, record):
    """Every source of a record and of its variance record, keyed by name."""
    values = {
        f"{prefix}/{name}": np.asarray(getattr(record, name))
        for name in record.component_names()
    }
    if record.variance is not None:
        values |= _components(f"{prefix}/variance", record.variance)
    values[f"{prefix}/status"] = np.asarray(record.status)
    return values


def _calculator_values():
    """S/N, exposure time, yield and the empty detector frame of one aperture."""
    photons, detector = _rates(), _detector()
    selected = ox.Observatory(
        make_telescope(), (ox.Instrument("imager", detector=detector),)
    ).select("imager")
    electrons = detector.electrons(photons)
    framed = selected.detector_frame(electrons)
    values = _components("electrons", electrons) | _components("frame", framed)
    post = ox.PostProcessing(0.1, 0.2, background_variance_factor=2.0)
    for hardware_name, hardware in (("bare", detector), ("selected", selected)):
        for carrier, record in (("photon", photons), ("electron", electrons)):
            key = f"{hardware_name}/{carrier}"
            values[f"snr/{key}"] = np.asarray(
                ox.snr(
                    record, hardware, 3600.0, frame_time_s=100.0, post_processing=post
                )
            )
            solved = ox.exposure_time(
                record, hardware, 2.0, frame_time_s=100.0, post_processing=post
            )
            values[f"time/{key}"] = np.asarray(solved.time_s)
            values[f"valid/{key}"] = np.asarray(solved.valid)
    return values


def _score_values():
    """Joint and pixel scores of raw electron rates for three heads."""
    plan = ox.FramePlan(2.0, 3)
    rate = rates([[[1.8, 0.4], [2.5, 0.0]]])
    data = [[[3.0, 1.0], [6.0, 0.0]]]
    values = {}
    for cls in SCORED:
        detector = make_detector(cls, shape=(2, 2), **detector_cases()[cls])
        observation = bound(detector, data, plan)
        name = cls.__name__
        values[f"log_prob/{name}"] = np.asarray(detector.log_prob(observation, rate))
        values[f"pixel_log_prob/{name}"] = np.asarray(
            detector.pixel_log_prob(observation, rate)
        )
        values[f"status/{name}"] = np.asarray(detector.status(observation, rate))
    return values


def test_default_frame_path_matches_stored_base(precision):
    """Fails if the default path leaves the stored base output by more than ``BOUND``.

    The scores are float64-only, so the float32 lane stores the calculator keys.
    """
    values = _calculator_values()
    if precision == jnp.float64:
        values |= _score_values()
    stored_reference(STORED, precision, values, BOUND, REGEN)
