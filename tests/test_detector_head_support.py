"""Shared fixtures and subclass checks for detector likelihoods."""

import equinox as eqx
import jax.numpy as jnp
from hwoutils.epoch import Epoch
from scipy.optimize import brentq

import optixstuff as ox
from optixstuff.testing import observations_with_values

BANDS = (ox.Band(450, 500),)
DOCUMENTED = {
    "IdealDetector",
    "PoissonDetector",
    "Detector",
    "GaussianDetector",
    "DeliveredVarianceDetector",
    "EMCCDDetector",
}
PENDING = set()


def measurement(detector, values, plan, *, quantity=None, **kwargs):
    """Build one exposure on the detector grid."""
    image = ox.Image(
        jnp.asarray(values),
        detector.grid,
        ("band",),
        ox.Measure.integral(),
        detector.observable if quantity is None else quantity,
    )
    exposure = ox.Exposure(
        0.0, ox.Pointing(0.0), plan, epoch=Epoch(), instrument="detector", bands=BANDS
    )
    return ox.ExposureData(image, exposure, **kwargs)


def bound(detector, values, plan, *, variance=None, pedestal=None, **kwargs):
    """Bind one exposure, selecting the delivered law when it needs a plane."""
    source = detector.variance_sources[0]
    return detector.bind(
        measurement(detector, values, plan, variance=variance, **kwargs),
        plan,
        variance_source=source,
        pedestal=pedestal,
    )


def rates(values, **kwargs):
    """Build band-integrated electron rates."""
    return ox.Rates(BANDS, "electron", planet=jnp.asarray(values), **kwargs)


def detector_cases():
    """Return comparable hardware with nonzero optional noise contributions."""
    analog = dict(read_noise_e_rms=1.5, excess_noise_factor_sq=1.4)
    poisson = dict(
        dark_current_e_per_pixel_s=0.2, clock_induced_charge_e_per_pixel_frame=0.3
    )
    return {
        ox.IdealDetector: {},
        ox.PoissonDetector: poisson,
        ox.Detector: poisson | analog,
        ox.GaussianDetector: poisson | analog,
        ox.DeliveredVarianceDetector: {},
        ox.EMCCDDetector: poisson
        | dict(em_gain=10.0, threshold_e=5.0, read_noise_e_rms=1.5),
    }


def make_detector(cls, shape=(1, 1), **kwargs):
    """Construct a detector with the chosen image shape."""
    return cls(pixel_scale_arcsec=0.01, shape=shape, **kwargs)


def replace_leaf(tree, where, value):
    """Replace one dynamic leaf without changing the static provenance."""
    return eqx.tree_at(where, tree, jnp.asarray(value))


stack_observations = observations_with_values


@eqx.filter_jit
def _emccd_count_probability(detector, lam):
    log_p, _, failed = detector.count_log_probabilities(lam)
    return jnp.where(failed, jnp.nan, jnp.exp(log_p))


def emccd_signal_rate(detector, signal, frames):
    """Find the source rate for the specified net signal in one-second frames."""
    background = float(detector.dark_current_e_per_pixel_s) + float(
        detector.clock_induced_charge_e_per_pixel_frame
    )

    def probability(rate):
        return float(_emccd_count_probability(detector, jnp.asarray(background + rate)))

    target = probability(0.0) + signal / frames
    return brentq(lambda rate: probability(rate) - target, 0.0, 10.0)
