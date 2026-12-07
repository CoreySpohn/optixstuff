"""Public contract checks for a detector defined outside the package."""

import sys
from subprocess import run
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from test_detector_head_support import bound, make_detector, rates

import optixstuff as ox
from optixstuff import testing


class AbstractToyDetector(ox.AbstractDetector):
    """Adapt the public ideal-detector law to a downstream detector class."""

    law: ClassVar[str] = "exact"
    pixels_independent: ClassVar[bool] = True
    plan_type: ClassVar[type] = ox.FramePlan
    variance_sources: ClassVar[tuple[str, ...]] = ("model",)
    aperture_reducible: ClassVar[bool] = True
    has_information: ClassVar[bool] = False
    has_factor: ClassVar[bool] = False
    count_law: ClassVar[bool] = True
    backend: eqx.AbstractVar[ox.IdealDetector]

    def quantum_efficiency(self, wavelength_nm):
        return self.backend.quantum_efficiency(wavelength_nm)

    def spectral_breaks_nm(self):
        return self.backend.spectral_breaks_nm()

    def mean_and_variance(self, rates, plan, **kwargs):
        return self.backend.mean_and_variance(rates, plan, **kwargs)

    def draw(self, key, rates, plan, **kwargs):
        return self.backend.draw(key, rates, plan, **kwargs)

    def pixel_log_prob(self, observation, rates, **kwargs):
        return self.backend.pixel_log_prob(observation, rates, **kwargs)

    def log_prob(self, observation, rates, **kwargs):
        return self.backend.log_prob(observation, rates, **kwargs)

    def status(self, observation, rates, **kwargs):
        return self.backend.status(observation, rates, **kwargs)


class ToyDetector(AbstractToyDetector):
    """A concrete downstream detector with its observable and backend declared."""

    observable: ClassVar[str] = "electron"
    backend: ox.IdealDetector = eqx.field(kw_only=True)


class BrokenDetector(ToyDetector):
    """Return a scalar draw for an image observable."""

    def draw(self, key, rates, plan, **kwargs):
        return super().draw(key, rates, plan, **kwargs).sum()


@pytest.mark.float64_only(reason="observation binding and likelihood use float64")
def test_downstream_detector_contract():
    """Discover a downstream class and identify a draw with the wrong shape."""
    classes = testing.check_detector_set(
        {"ToyDetector", "BrokenDetector"}, package=__name__
    )
    assert set(classes) == {ToyDetector, BrokenDetector}
    plan = ox.FramePlan(1.0, 2)
    rate = rates([[[1.8]]])
    key = jax.random.key(3906)
    hardware = {"backend": make_detector(ox.IdealDetector)}
    detector = make_detector(ToyDetector, **hardware)
    testing.check_record_subclass(detector, ox.AbstractDetector)
    observation = bound(detector, [[[2.0]]], plan)
    testing.check_detector_contract(detector, observation, rate, key=key)
    testing.check_likelihood_normalization(
        detector, observation, rate, (jnp.arange(80),)
    )
    # A pixel response must make every score refuse raw electrons; the toy
    # delegates its scores to a backend without one, so it does not.
    response = ox.PixelResponse(ipc_kernel=jnp.zeros((3, 3)).at[1, 1].set(1.0))
    framed = rates([[[1.8]]], frame="detector")
    for responsive, refuses in (
        (make_detector(ox.IdealDetector, pixel_response=response), True),
        (make_detector(ToyDetector, pixel_response=response, **hardware), False),
    ):
        observation = bound(responsive, [[[2.0]]], plan)
        if refuses:
            testing.check_detector_contract(responsive, observation, framed, key=key)
        else:
            with pytest.raises(AssertionError, match="detector_frame"):
                testing.check_detector_contract(
                    responsive, observation, framed, key=key
                )
    broken = make_detector(BrokenDetector, **hardware)
    with pytest.raises(AssertionError, match="draw shape"):
        testing.check_detector_contract(
            broken, bound(broken, [[[2.0]]], plan), rate, key=key
        )


def test_contract_checks_import_without_testing_frameworks():
    """A fresh interpreter can import the checks without a test framework."""
    result = run(
        [
            sys.executable,
            "-c",
            "import sys; import optixstuff.testing; "
            "assert {'pytest', 'hypothesis'}.isdisjoint(sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
