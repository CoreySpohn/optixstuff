"""Shared fixtures and subclass checks for detector likelihoods."""

import inspect

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.epoch import Epoch
from scipy.optimize import brentq

import optixstuff as ox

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


def concrete_detectors(base=ox.AbstractDetector):
    """Discover concrete detector classes recursively, excluding test doubles."""
    classes = set()
    for cls in base.__subclasses__():
        if not inspect.isabstract(cls) and not cls.__module__.startswith("test_"):
            classes.add(cls)
        classes.update(concrete_detectors(cls))
    return classes


def check_detector_set(documented, *, pending=(), package=None):
    """Assert the documented set and return the discovered concrete classes."""
    classes = concrete_detectors()
    if package is not None:
        classes = {cls for cls in classes if cls.__module__.split(".")[0] == package}
    assert {cls.__name__ for cls in classes} == set(documented) - set(pending)
    return sorted(classes, key=lambda cls: cls.__name__)


def check_contract(detector, observation, rates, *, key):
    """Exercise one bound exposure through the detector's declared capabilities."""
    assert detector.observable in {"electron", "electron/s", "counted frame"}
    assert detector.law in {"exact", "moment_matched"}
    assert set(detector.variance_sources) <= {"model", "delivered"}
    for flag in (
        "pixels_independent",
        "aperture_reducible",
        "has_information",
        "has_factor",
    ):
        assert isinstance(getattr(detector, flag), bool)
    assert isinstance(observation.plan, detector.plan_type)
    assert observation.observable == detector.observable
    assert observation.variance_source in detector.variance_sources
    assert observation.observed.dtype == np.float64
    assert observation.valid.dtype == np.bool_
    for value in (
        *detector.mean_and_variance(
            rates, observation.plan, variance=observation.variance
        ),
        detector.draw(key, rates, observation.plan, variance=observation.variance),
    ):
        assert value.shape == observation.observed.shape
        assert np.all(np.isfinite(value))
    score, status = eqx.filter_jit(
        lambda det, obs, r: (det.log_prob(obs, r), det.status(obs, r))
    )(detector, observation, rates)
    assert score.shape == status.shape == ()
    assert score.dtype == np.float64 and np.isfinite(score)
    assert status.dtype == np.int32 and status == 0
    assert not detector.has_factor or detector.has_information
    if detector.pixels_independent:
        assert (
            detector.pixel_log_prob(observation, rates).shape == observation.valid.shape
        )
    if detector.has_information:
        information = detector.information(observation, rates)
        assert isinstance(information, ox.AbstractInformation)
        tangent = jnp.ones_like(observation.observed)
        rate_part, offset_part = information.product(tangent)
        assert rate_part.shape == tangent.shape
        assert (offset_part is None) == detector.count_law
        assert detector.count_law or offset_part.shape == tangent.shape
        if detector.has_factor:
            rate_part, offset_part = information.factor_transpose(
                information.factor(tangent)
            )
            assert rate_part.shape == tangent.shape
            assert (offset_part is None) == detector.count_law
            assert detector.count_law or offset_part.shape == tangent.shape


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


def stack_observations(observation, values):
    """Stack repetitions of the same bound exposure with different values."""
    count = len(values)
    stacked = jax.tree.map(
        lambda x: jnp.broadcast_to(x, (count, *x.shape)), observation
    )
    return replace_leaf(stacked, lambda obs: obs.observed, values)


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
