"""Reusable contract checks for downstream test suites.

Supply detectors, records and cases through the public API. The checks use
ordinary assertions and return diagnostics where a test may want to record them.
"""

import dataclasses
import inspect
from collections.abc import Iterable
from math import ceil, floor, isqrt, log2
from typing import ClassVar, get_origin

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.testing import ulps
from jax.scipy.signal import convolve
from scipy.stats import beta, binom, multivariate_normal, norm, poisson, skellam

from optixstuff.data import ExposureData
from optixstuff.detector import (
    AbstractDetector,
    AbstractGaussianDetector,
)
from optixstuff.information import AbstractInformation
from optixstuff.observation import Observation, stack_observations
from optixstuff.status import INFEASIBLE_RATE

__all__ = [
    "CoupledGaussianDetector",
    "FourTapInterpixelCapacitance",
    "check_binding_refusal",
    "check_count_draw_mean",
    "check_dense_information",
    "check_detector_binding",
    "check_detector_contract",
    "check_detector_set",
    "check_draw_moments",
    "check_independent_mask_matches_zeroed_rates_bitwise",
    "check_likelihood_normalization",
    "check_likelihood_value",
    "check_masked_likelihood",
    "check_pixel_normalization",
    "check_point_mass",
    "check_record_subclass",
    "check_residual_matches_scoring_law",
    "check_stacked_likelihood",
    "check_standard_deviation_binding",
    "check_status_lanes",
    "check_variance_wall",
    "compound_poisson_fourth_cumulant",
    "count_draw_variance_interval",
    "count_pair_square_sum_cdf",
    "observations_with_values",
]


class FourTapInterpixelCapacitance:
    """Couple a fraction of each pixel's charge to each axial neighbor.

    Attributes:
        tap: Fraction transferred to each neighbor.
    """

    tap = 0.006

    @property
    def kernel(self):
        """Return the charge-conserving three-by-three kernel."""
        a = self.tap
        return jnp.array([[0, a, 0], [a, 1 - 4 * a, a], [0, a, 0]])


class CoupledGaussianDetector(AbstractGaussianDetector):
    """Model one frame with four equal taps and five electrons of read noise.

    Attributes:
        law: Exact Gaussian scoring law for the fixture.
        ipc: Interpixel capacitance applied before read noise.
    """

    law: ClassVar[str] = "exact"
    ipc: ClassVar = FourTapInterpixelCapacitance()

    def mean_and_variance(self, rates, plan, **kwargs):
        """Propagate charge through the taps and shot variance through their squares.

        Args:
            rates: Band-integrated electron rates.
            plan: Frame integration plan.
            **kwargs: Additional arguments for the frame moments.

        Returns:
            Coupled mean and marginal variance including read noise.
        """
        charge, shot = super().mean_and_variance(rates, plan, **kwargs)
        kernel = self.ipc.kernel[None]
        return convolve(charge, kernel, "same"), convolve(shot, kernel**2, "same") + 25

    def draw(self, key, rates, plan, *, offset=None, variance=None):
        """Draw Gaussian pixels with the coupled moments.

        Args:
            key: JAX random key.
            rates: Band-integrated electron rates.
            plan: Frame integration plan.
            offset: Electronic offset in electrons.
            variance: Optional delivered variance plane.

        Returns:
            A simulated exposure in electrons.
        """
        return self._draw_gaussian(key, rates, plan, offset, variance)


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def _subclasses(base):
    for cls in base.__subclasses__():
        yield cls
        yield from _subclasses(cls)


def _is_concrete(cls):
    if inspect.isabstract(cls):
        return False
    # Equinox annotations can leave a class abstract after its methods are defined.
    pending = {}
    for base in reversed(cls.__mro__):
        for name, annotation in inspect.get_annotations(base).items():
            origin = get_origin(annotation)
            if origin is eqx.AbstractClassVar:
                pending[name] = origin
            elif origin is eqx.AbstractVar:
                pending.setdefault(name, origin)
            else:
                class_var = origin is ClassVar or (
                    isinstance(annotation, str) and annotation.startswith("ClassVar[")
                )
                if not class_var or pending.get(name) is eqx.AbstractClassVar:
                    pending.pop(name, None)
        for name in vars(base):
            pending.pop(name, None)
    return not pending


def _same_leaf(a, b) -> bool:
    """Compare two leaves by shape, dtype and value, NaN matching NaN."""
    a, b = np.asarray(a), np.asarray(b)
    inexact = np.issubdtype(a.dtype, np.inexact)
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and np.array_equal(a, b, equal_nan=inexact)
    )


def check_record_subclass(record, base: type) -> None:
    """Check a subclass of an extensible optixstuff record against the field rules.

    Every init field the subclass adds to ``base``, or redeclares, must be
    keyword-only, both as a field and in a custom constructor, so a field later
    added to ``base`` cannot reorder or break the subclass constructor. The
    record must also rebuild from its own init fields passed by keyword, to an
    equal record (NaN entries match NaN). Run it over one instance of each of
    your subclasses of an optixstuff record.

    Args:
        record: An instance of the subclass.
        base: The optixstuff record it extends, for example
            ``optixstuff.LinearRemainder`` or ``optixstuff.AbstractInformation``.

    Raises:
        AssertionError: If the record is not a subclass of ``base``, a field the
            subclass adds or redeclares is positional, or keyword construction
            fails or gives a different record.
    """
    cls = type(record)
    _require(
        isinstance(record, base) and cls is not base,
        f"{cls.__name__} is not a subclass of {base.__name__}",
    )
    inherited = {field.name: field for field in dataclasses.fields(base)}
    own = [
        field
        for field in dataclasses.fields(cls)
        if field.init and inherited.get(field.name) is not field
    ]
    parameters = inspect.signature(cls.__init__).parameters
    positional = [
        field.name
        for field in own
        if not field.kw_only
        or (
            field.name in parameters
            and parameters[field.name].kind is not inspect.Parameter.KEYWORD_ONLY
        )
    ]
    _require(
        not positional,
        f"{cls.__name__} adds or redeclares positional fields {positional}; "
        "declare them with kw_only=True and keep them keyword-only in __init__",
    )
    values = {
        field.name: getattr(record, field.name)
        for field in dataclasses.fields(cls)
        if field.init
    }
    try:
        rebuilt = cls(**values)
    except TypeError as error:
        raise AssertionError(
            f"{cls.__name__} does not build from its fields by keyword: {error}"
        ) from error
    rebuilt_leaves, rebuilt_tree = jax.tree_util.tree_flatten(rebuilt)
    leaves, tree = jax.tree_util.tree_flatten(record)
    _require(
        rebuilt_tree == tree and all(map(_same_leaf, rebuilt_leaves, leaves)),
        f"{cls.__name__} built by keyword differs from the record",
    )


def check_detector_set(
    documented: Iterable[str], *, package: str, pending: Iterable[str] = ()
) -> list[type[AbstractDetector]]:
    """Match loaded concrete detector subclasses to their documented names.

    Import the modules that define your detectors before calling this check.

    Args:
        documented: Names of the detector classes listed in the documentation.
        package: Module or package name that defines the implementations.
        pending: Documented classes whose implementations have been deferred.

    Returns:
        Discovered classes, sorted by name.

    Raises:
        AssertionError: If the discovered and expected names differ.
    """
    classes = {
        cls
        for cls in _subclasses(AbstractDetector)
        if (cls.__module__ == package or cls.__module__.startswith(package + "."))
        and cls is not CoupledGaussianDetector
        and _is_concrete(cls)
    }
    expected = set(documented) - set(pending)
    found = {cls.__name__ for cls in classes}
    _require(
        found == expected,
        f"detector classes missing: {sorted(expected - found)}; "
        f"undocumented: {sorted(found - expected)}",
    )
    return sorted(classes, key=lambda cls: cls.__name__)


def check_detector_contract(
    detector, observation, rates, *, key, require_count_law_declaration=False
) -> None:
    """Exercise a bound exposure through the detector's declared capabilities.

    Args:
        detector: Detector instance from any package.
        observation: Valid bound exposure at an interior point of the law.
        rates: Band-integrated electron rates for that exposure.
        key: JAX random key for the draw.
        require_count_law_declaration: Require the detector or an intermediate
            base to declare count_law explicitly.

    Raises:
        AssertionError: If a declaration, result or capability is inconsistent.
    """
    cls = type(detector)
    _require(isinstance(cls.count_law, bool), "count_law must be boolean")
    if require_count_law_declaration:
        _require(
            any(
                "count_law" in vars(base)
                for base in cls.__mro__
                if base is not AbstractDetector
            ),
            "declare count_law on the detector class or an intermediate base",
        )
    _require(
        detector.observable in {"electron", "electron/s", "counted frame"},
        "unsupported detector observable",
    )
    _require(detector.law in {"exact", "moment_matched"}, "unsupported detector law")
    _require(
        set(detector.variance_sources) <= {"model", "delivered"},
        "unsupported detector variance_sources",
    )
    for flag in (
        "pixels_independent",
        "aperture_reducible",
        "has_information",
        "has_factor",
    ):
        _require(isinstance(getattr(detector, flag), bool), f"{flag} must be boolean")
    _require(isinstance(observation.plan, detector.plan_type), "incorrect bound plan")
    _require(
        observation.observable == detector.observable, "incorrect bound observable"
    )
    _require(
        observation.variance_source in detector.variance_sources,
        "incorrect bound variance_source",
    )
    _require(observation.observed.dtype == np.float64, "observed must be float64")
    _require(observation.valid.dtype == np.bool_, "valid must be boolean")
    moments = detector.mean_and_variance(
        rates, observation.plan, variance=observation.variance
    )
    draw = detector.draw(key, rates, observation.plan, variance=observation.variance)
    for name, value in zip(("mean", "variance", "draw"), (*moments, draw), strict=True):
        shape = np.shape(value)
        _require(
            shape == observation.observed.shape,
            f"{name} shape {shape} differs from {observation.observed.shape}",
        )
        _require(np.all(np.isfinite(value)), f"{name} must be finite")
    support = detector.input_support(observation.valid)
    _require(
        support.dtype == np.bool_ and support.shape == observation.valid.shape,
        "input support must be a boolean detector image",
    )
    if detector.rate_footprint is None:
        np.testing.assert_array_equal(support, observation.valid)
    score, status = eqx.filter_jit(lambda det, obs, rate: det.score(obs, rate))(
        detector, observation, rates
    )
    _require(
        getattr(score, "shape", None) == getattr(status, "shape", None) == (),
        "score and status must be scalar arrays",
    )
    _require(
        score.dtype == np.float64 and np.isfinite(score), "score must be finite float64"
    )
    _require(status.dtype == np.int32 and status == 0, "status must be int32 zero")
    _require(
        not detector.has_factor or detector.has_information,
        "factor requires information",
    )
    if detector.pixels_independent:
        _require(
            detector.pixel_log_prob(observation, rates).shape
            == observation.valid.shape,
            "pixel score shape differs from valid mask",
        )
    if detector.has_information:
        information = detector.information(observation, rates)
        _require(
            isinstance(information, AbstractInformation), "invalid information operator"
        )
        tangent = jnp.ones_like(observation.observed)
        _check_information_shape(
            information.product(tangent), tangent, detector.count_law
        )
        if detector.has_factor:
            factored = information.factor_transpose(information.factor(tangent))
            _check_information_shape(factored, tangent, detector.count_law)


def check_residual_matches_scoring_law(
    detector, observation, rates, plan, *, covariance=None
) -> None:
    """Compare residuals and normalized scores on the same retained pixels.

    Allow 32 roundings at the output scale for logs, summation over four
    pixels and the symmetric inverse square root of a joint covariance.

    Args:
        detector: Count or Gaussian detector.
        observation: Bound exposure with positive variance on valid pixels.
        rates: Band-integrated electron rates.
        plan: Integration plan used to bind the exposure.
        covariance: Independent reference covariance on retained pixels for
            a joint Gaussian law, in flattened mask order.

    Raises:
        AssertionError: If the moments, score, residual or mask disagree.
    """
    name = type(detector).__name__
    _require(eqx.tree_equal(plan, observation.plan), "plan differs from bound plan")
    offset = None if detector.count_law else 0.25
    result = detector.residual(observation, rates, offset=offset)
    valid = np.asarray(observation.valid)
    data = np.asarray(observation.observed)[valid]
    mean, variance = detector.mean_and_variance(
        rates, plan, offset=offset, variance=observation.variance
    )
    mean, variance = np.asarray(mean)[valid], np.asarray(variance)[valid]
    expected = (data - mean) / np.sqrt(variance)
    if detector.observable == "counted frame":
        frames = np.asarray(plan.n_frames).item()
        score = binom.logpmf(data, frames, mean / frames).sum()
        np.testing.assert_array_max_ulp(variance, mean * (1 - mean / frames), maxulp=8)
    elif detector.count_law:
        score = poisson.logpmf(data, mean).sum()
        np.testing.assert_array_equal(
            variance, mean, err_msg=f"{name} Poisson variance"
        )
    elif detector.pixels_independent:
        score = norm.logpdf(data, mean, np.sqrt(variance)).sum()
    else:
        _require(covariance is not None, f"{name} requires a reference covariance")
        score = multivariate_normal.logpdf(data, mean, covariance)
        values, vectors = np.linalg.eigh(covariance)
        expected = vectors @ ((vectors.T @ (data - mean)) / np.sqrt(values))

    np.testing.assert_array_equal(result.status, 0, err_msg=f"{name} residual status")
    np.testing.assert_array_equal(
        result.defined, valid, err_msg=f"{name} residual definition mask"
    )
    _require(
        np.isnan(np.asarray(result.residual)[~valid]).all(),
        f"{name} masked residuals must be NaN",
    )
    np.testing.assert_allclose(
        result.residual[valid],
        expected,
        rtol=0,
        atol=float(ulps(32, abs(expected).max())),
        err_msg=f"{name} residual differs from the scoring law",
    )
    joint, status = detector.score(observation, rates, offset=offset)
    _require(status == 0, f"{name} unexpected score failure")
    np.testing.assert_array_equal(
        joint, detector.log_prob(observation, rates, offset=offset)
    )
    np.testing.assert_allclose(
        joint,
        score,
        rtol=0,
        atol=float(ulps(32, score)),
        err_msg=f"{name} log probability differs from the normalized score",
    )


def check_independent_mask_matches_zeroed_rates_bitwise(
    detector, observation, rates, plan
) -> None:
    """Check that masked light has no effect on independent detector outputs.

    Args:
        detector: Independent detector with an information operator.
        observation: Bound exposure with masked pixels.
        rates: Band-integrated electron rates in the planet component.
        plan: Integration plan used to bind the exposure.

    Raises:
        AssertionError: If a bright masked input changes any output bit.
    """
    _require(eqx.tree_equal(plan, observation.plan), "plan differs from bound plan")
    base = rates.planet

    def evaluate(fill):
        trial = eqx.tree_at(
            lambda r: r.planet, rates, jnp.where(observation.valid, base, fill)
        )
        info = detector.information(observation, trial)
        result = detector.residual(observation, trial)
        return {
            "log_prob": detector.log_prob(observation, trial),
            "pixel_log_prob": detector.pixel_log_prob(observation, trial),
            "residual": result.residual,
            "defined": result.defined,
            "status": result.status,
            "whiten": None
            if detector.count_law
            else detector.whiten(observation, base, trial),
            "information": info.product(base, None if detector.count_law else base),
        }

    bright = jax.tree_util.tree_leaves_with_path(evaluate(1e6))
    zeroed = jax.tree.leaves(evaluate(0.0))
    for (path, actual), reference in zip(bright, zeroed, strict=True):
        _require(
            np.asarray(actual).tobytes() == np.asarray(reference).tobytes(),
            f"{type(detector).__name__} mask changed {jax.tree_util.keystr(path)}",
        )


def _check_information_shape(product, tangent, count_law):
    rate_part, offset_part = product
    _require(rate_part.shape == tangent.shape, "incorrect rate information shape")
    _require((offset_part is None) == count_law, "incorrect offset information block")
    _require(
        count_law or offset_part.shape == tangent.shape,
        "incorrect offset information shape",
    )


def observations_with_values(observation: Observation, values) -> Observation:
    """Broadcast a bound exposure over alternate observed images for mapping.

    Args:
        observation: Template bound exposure.
        values: Batch of images with a leading sample axis and the template
            observation shape on the remaining axes.

    Returns:
        An observation with a batch axis on every dynamic leaf.
    """
    count = len(values)
    stacked = jax.tree.map(
        lambda x: jnp.broadcast_to(x, (count, *x.shape)), observation
    )
    values = jnp.asarray(values, dtype=observation.observed.dtype)
    return eqx.tree_at(lambda obs: obs.observed, stacked, values)


def _normalization_error(total, atol):
    error = abs(total - 1)
    _require(
        error <= atol, f"likelihood normalization error {error:.6g} exceeds {atol:.6g}"
    )
    return float(error)


def check_likelihood_normalization(
    detector, observation, rates, grids, *, atol=1e-12
) -> float:
    """Check the joint mass or density on caller-supplied scalar grids.

    Use a one-pixel observation and include the count support or enough of the
    continuous density to meet the tolerance. Each supplied grid must pass.

    Args:
        detector: Detector instance.
        observation: Template bound exposure with one valid pixel.
        rates: Rates at which the likelihood is normalized.
        grids: Sequence of one-dimensional count or quadrature grids.
        atol: Maximum absolute error in the total mass.

    Returns:
        Maximum absolute error in the total mass over the grids.

    Raises:
        AssertionError: If the fixture is unsuitable or any grid fails.
    """
    _require(
        observation.observed.size == 1 and bool(np.all(observation.valid)),
        "normalization requires a single valid observed pixel",
    )
    _require(len(grids) > 0, "normalization requires at least one grid")
    evaluate = eqx.filter_jit(jax.vmap(lambda obs: detector.log_prob(obs, rates)))
    errors = []
    for grid in grids:
        grid = np.asarray(grid)
        batch = observations_with_values(
            observation, grid.reshape((len(grid), *observation.observed.shape))
        )
        density = np.exp(evaluate(batch))
        total = density.sum() if detector.count_law else np.trapezoid(density, grid)
        errors.append(_normalization_error(total, atol))
    return max(errors)


def check_pixel_normalization(
    detector, observation, rates, expected_log_mass, *, atol=1e-12
) -> None:
    """Compare masses against a reference and sum over the count support.

    Args:
        detector: Independent count-law detector.
        observation: Bound image containing one count per pixel across the support.
        rates: Rates giving the same count distribution at each pixel.
        expected_log_mass: Reference log masses in the flattened image order.
        atol: Absolute tolerance for each log mass and the total mass.

    Raises:
        AssertionError: If the log masses differ or the mass fails to normalize.
    """
    actual = detector.pixel_log_prob(observation, rates).ravel()
    np.testing.assert_allclose(actual, expected_log_mass, rtol=0, atol=atol)
    _normalization_error(np.exp(actual).sum(), atol)


def check_dense_information(
    detector, observation, rates, dense, condition, directions, *, offset=None
) -> float:
    """Compare information products against an independently assembled matrix.

    Each direction gives the flattened rate block followed by the flattened
    offset block, including zeros in the expected offset block for count laws.

    Args:
        detector: Detector with an expected-information operator.
        observation: Bound exposure with the desired mask.
        rates: Rates at the base point.
        dense: Reference matrix in rate-then-offset order.
        condition: Condition number of the reference retained covariance.
        directions: Rows of basis and mixed test directions.
        offset: Optional electronic offset at the base point.

    Returns:
        Maximum absolute error scaled by the matrix infinity norm.

    Raises:
        AssertionError: If the products exceed the condition-scaled tolerance.
    """
    information = detector.information(observation, rates, offset=offset)
    counts = detector.count_law

    def product(direction):
        d_rate, d_offset = direction.reshape((2, *observation.observed.shape))
        if counts:
            rate_part, none = information.product(d_rate)
            _require(none is None, "count law returned offset information")
            return jnp.stack((rate_part, jnp.zeros_like(rate_part))).ravel()
        return jnp.stack(information.product(d_rate, d_offset)).ravel()

    result = np.asarray(eqx.filter_jit(jax.vmap(product))(directions))
    reference = directions @ dense
    tolerance = 32 * condition * np.finfo(np.float64).eps
    scale = np.linalg.norm(dense, ord=np.inf)
    error = float(np.max(np.abs(result - reference)) / scale)
    _require(
        error <= tolerance,
        f"scaled information error {error:.6g} exceeds {tolerance:.6g}",
    )
    return error


def check_masked_likelihood(
    detector, observation, rate_from_image, clean_rate, infeasible_rates
) -> None:
    """Check a masked score, an empty score and the valid-pixel rate floor.

    Args:
        detector: Detector instance.
        observation: Exposure bound from data with NaNs on invalid pixels.
        rate_from_image: Callable turning a trial rate image into a Rates record.
        clean_rate: Finite image with zero rate at discarded pixels.
        infeasible_rates: Trial with a valid faint negative rate and a masked
            bright rate that would hide the negative rate in an unmasked peak.

    Raises:
        AssertionError: If masking changes a score, gradient or status decision.
    """
    valid = np.asarray(observation.valid)
    _require(valid.any() and not valid.all(), "fixture needs valid and masked pixels")
    np.testing.assert_array_equal(np.asarray(observation.observed)[~valid], 0)
    if observation.variance is not None:
        np.testing.assert_array_equal(np.asarray(observation.variance)[~valid], 1)

    def score(obs, image):
        return detector.log_prob(obs, rate_from_image(image))

    evaluate = jax.jit(jax.value_and_grad(lambda image: score(observation, image)))
    masked_nan = jnp.where(valid, clean_rate, jnp.nan)
    joint, grad = evaluate(masked_nan)
    expected, expected_grad = evaluate(clean_rate)
    _require(
        np.isfinite(joint) and np.all(np.isfinite(grad)),
        "masked score or gradient is nonfinite",
    )
    np.testing.assert_array_equal(joint, expected)
    np.testing.assert_array_equal(grad, expected_grad)
    np.testing.assert_array_equal(np.asarray(grad)[~valid], 0)
    if detector.pixels_independent:
        pixel = detector.pixel_log_prob(observation, rate_from_image(masked_nan))
        masked_sum = jnp.sum(jnp.where(valid, pixel, 0))
        np.testing.assert_array_max_ulp(joint, masked_sum, maxulp=4)

    _require(
        detector.status(observation, infeasible_rates) == INFEASIBLE_RATE,
        "masked pixel changed the rate floor status",
    )
    check_likelihood_value(detector, observation, infeasible_rates, expected=-np.inf)
    empty = eqx.tree_at(
        lambda obs: obs.valid, observation, jnp.zeros_like(observation.valid)
    )
    value, grad = jax.value_and_grad(score, argnums=1)(empty, masked_nan)
    _require(value == 0, "empty observation must score zero")
    np.testing.assert_array_equal(grad, jnp.zeros_like(grad))


def check_likelihood_value(detector, observation, rates, *, expected) -> None:
    """Check the exact joint log likelihood of a bound exposure.

    Args:
        detector: Detector instance.
        observation: Bound exposure.
        rates: Rates for the scoring trial.
        expected: Expected scalar log likelihood, possibly negative infinity.

    Raises:
        AssertionError: If the score differs from the expected value.
    """
    np.testing.assert_array_equal(detector.log_prob(observation, rates), expected)


def check_point_mass(detector, forced, impossible, rates) -> None:
    """Check both scores and information at a deterministic count endpoint.

    Args:
        detector: Count-law detector with expected information.
        forced: Bound exposure at the deterministic count.
        impossible: Bound exposure at another count in the observable support.
        rates: Endpoint rates for both exposures.

    Raises:
        AssertionError: If the masses or endpoint status words are incorrect.
    """
    check_likelihood_value(detector, forced, rates, expected=0)
    check_likelihood_value(detector, impossible, rates, expected=-np.inf)
    _require(
        detector.status(forced, rates) == 0, "point mass score must have zero status"
    )
    _require(
        detector.information(forced, rates).status == INFEASIBLE_RATE,
        "point mass information must be infeasible",
    )


def check_variance_wall(detector, observation, rate_from_image, image) -> None:
    """Check the status, score and gradient for an infeasible model variance.

    Args:
        detector: Detector with a nonpositive or nonfinite variance on this trial.
        observation: Bound exposure.
        rate_from_image: Callable turning a trial rate image into a Rates record.
        image: Trial rate image at the wall.

    Raises:
        AssertionError: If the wall status, value or gradient is incorrect.
    """
    _require(
        detector.status(observation, rate_from_image(image)) == INFEASIBLE_RATE,
        "invalid model variance must set INFEASIBLE_RATE",
    )
    value, gradient = jax.value_and_grad(
        lambda x: detector.log_prob(observation, rate_from_image(x))
    )(image)
    _require(value == -np.inf, "invalid model variance must score negative infinity")
    np.testing.assert_array_equal(gradient, jnp.zeros_like(image))


def _check_refusal(action, field):
    try:
        action()
    except Exception as exc:
        if not isinstance(exc, ValueError) or field not in str(exc):
            raise AssertionError(
                f"expected ValueError naming {field!r}, got {type(exc).__name__}: {exc}"
            ) from exc
    else:
        raise AssertionError(f"expected ValueError naming {field!r}")


def check_binding_refusal(detector, data, plan, *, field, **bind_options) -> None:
    """Require binding to raise a value error naming the rejected field.

    Args:
        detector: Detector instance.
        data: Exposure data for the invalid binding.
        plan: Integration plan for the invalid binding.
        field: Field name that must occur in the error message.
        **bind_options: Options forwarded to the detector's bind method.

    Raises:
        AssertionError: If binding succeeds or raises an error without the field.
    """
    _check_refusal(lambda: detector.bind(data, plan, **bind_options), field)


def check_detector_binding(
    detector, data, plan, *, observed, variance=None, **bind_options
) -> Observation:
    """Check the exact bound values in the detector's observable units.

    Args:
        detector: Detector instance.
        data: Exposure data to bind.
        plan: Integration plan to bind.
        observed: Expected bound image, including safe fills on invalid pixels.
        variance: Expected bound variance image, or None for modeled variance.
        **bind_options: Options forwarded to the detector's bind method.

    Returns:
        The bound observation for additional caller-specific checks.

    Raises:
        AssertionError: If the bound image or variance differs from expectations.
    """
    observation = detector.bind(data, plan, **bind_options)
    np.testing.assert_array_equal(observation.observed, observed)
    if variance is None:
        _require(
            observation.variance is None, "modeled variance must have no bound plane"
        )
    else:
        np.testing.assert_array_equal(observation.variance, variance)
    return observation


def check_standard_deviation_binding(
    detector, data, plan, deviation, expected_variance
) -> None:
    """Check that deviations are squared only under their declared quantity.

    Args:
        detector: Detector accepting delivered variance.
        data: Template exposure data with aligned image and quality planes.
        plan: Integration plan for binding the exposure.
        deviation: Image with quantity equal to standard_deviation.
        expected_variance: Expected squared values in the exposure and observation.

    Raises:
        AssertionError: If a mislabeled plane binds or the square differs.
    """
    quality = dict(
        valid=data.valid,
        flags=data.flags,
        flag_names=data.flag_names,
        invalid_flags=data.invalid_flags,
        built_at=data.built_at,
        origin_yx=data.origin_yx,
    )
    _check_refusal(
        lambda: ExposureData(data.image, data.exposure, variance=deviation, **quality),
        "variance",
    )
    delivered = ExposureData(
        data.image, data.exposure, standard_deviation=deviation, **quality
    )
    np.testing.assert_array_equal(delivered.variance, expected_variance)
    observation = detector.bind(delivered, plan, variance_source="delivered")
    np.testing.assert_array_equal(observation.variance, expected_variance)


def check_status_lanes(
    detector, observation, rate_from_image, images, upstream, expected_status
) -> None:
    """Check that compiled mapped trials preserve lane-local walls and gradients.

    Args:
        detector: Detector instance.
        observation: Common bound exposure.
        rate_from_image: Callable from a trial image and status word to Rates.
        images: Batch of rate images with feasible and infeasible trials.
        upstream: Input status word for each trial.
        expected_status: Expected output status word for each trial. Valid
            trials should have nonzero gradients in every tested direction.

    Raises:
        AssertionError: If a lane leaks a status, value or gradient.
    """

    def evaluate(image, word):
        def score(x):
            rates = rate_from_image(x, status=word)
            return detector.log_prob(observation, rates), detector.status(
                observation, rates
            )

        return jax.value_and_grad(score, has_aux=True)(image)

    (values, status), grads = eqx.filter_jit(jax.vmap(evaluate))(images, upstream)
    np.testing.assert_array_equal(status, expected_status)
    _require(status.dtype == jnp.int32, "status must be int32")
    good = np.asarray(expected_status) == 0
    np.testing.assert_array_equal(np.isfinite(values), good)
    np.testing.assert_array_equal(np.asarray(values)[~good], -np.inf)
    np.testing.assert_array_equal(np.asarray(grads)[~good], 0)
    _require(np.all(np.isfinite(grads)), "mapped gradients must be finite")
    _require(
        np.all(np.asarray(grads)[good] != 0), "valid lanes must retain their gradients"
    )


def check_stacked_likelihood(detector, observations, rates, *, maxulp=4) -> None:
    """Compare mapped and separate scores for independently bound exposures.

    Args:
        detector: Detector instance.
        observations: Bound exposures with distinct stamps and aligned layouts.
        rates: Common rates for the scoring trials.
        maxulp: Maximum allowed difference in units of last place.

    Raises:
        AssertionError: If stamps repeat or mapped scores differ.
    """
    _require(
        len({obs.built_at for obs in observations}) == len(observations),
        "independently bound observations must have distinct stamps",
    )
    batch = stack_observations(observations, axis="event")
    mapped = eqx.filter_jit(jax.vmap(lambda obs: detector.log_prob(obs, rates)))(batch)
    expected = [detector.log_prob(obs, rates) for obs in observations]
    np.testing.assert_array_max_ulp(mapped, expected, maxulp=maxulp)


def compound_poisson_fourth_cumulant(shot_mean, excess_noise_factor_sq):
    """Return the fourth cumulant for Poisson arrivals with gamma gain.

    Args:
        shot_mean: Expected number of input electrons.
        excess_noise_factor_sq: Ratio of gain excess variance to Poisson variance,
            including the Poisson term.

    Returns:
        Fourth cumulant of the gain-normalized counts.
    """
    theta = excess_noise_factor_sq - 1
    return shot_mean * (1 + theta) * (1 + 2 * theta) * (1 + 3 * theta)


def check_count_draw_mean(
    samples, mean, offset, *, tail_level, binomial_frames=None, label="count draws"
) -> float:
    """Compare the exact total of independent counts to the reported mean.

    Args:
        samples: One-dimensional array of independent draws including the offset.
        mean: Reported mean including the offset.
        offset: Constant electronic offset added to each draw.
        tail_level: Error probability allocated to each tail.
        binomial_frames: Binomial trials per draw, or None for Poisson draws.
        label: Name of the case for assertion messages.

    Returns:
        Largest one-sided critical distance in standard deviations.

    Raises:
        AssertionError: If the offset-corrected mean is invalid or the total
            falls outside the exact interval.
    """
    n = samples.size
    count_mean = mean - offset
    _require(count_mean >= 0, f"{label}: reported mean {mean} is below offset {offset}")
    law = (
        poisson(n * count_mean)
        if binomial_frames is None
        else binom(n * binomial_frames, count_mean / binomial_frames)
    )
    lower, upper = law.ppf(tail_level), law.isf(tail_level)
    total = samples.sum() - n * offset
    _require(
        lower <= total <= upper, f"{label}: total {total} outside [{lower}, {upper}]"
    )
    return float(max(law.mean() - lower, upper - law.mean()) / law.std())


def count_pair_square_sum_cdf(variance, frames, pairs, limit) -> np.ndarray:
    """Return the CDF of the sum of squared differences of independent pairs.

    A Poisson difference is Skellam. A binomial difference is the
    autocorrelation of its mass, invariant under exchanging success and
    failure. Squares above the cutoff cannot contribute to the retained sums.

    Args:
        variance: Variance of one count.
        frames: Trials per binomial draw, or None for Poisson draws.
        pairs: Number of pairs, a positive power of two.
        limit: Largest squared sum to retain.

    Returns:
        CDF at every integer from zero through limit.

    Raises:
        AssertionError: If the variance is outside the binomial range or
            the number of pairs is not a positive power of two.
    """
    _require(
        pairs > 0 and pairs.bit_count() == 1, "pairs must be a positive power of two"
    )
    d = np.arange(isqrt(limit) + 1)
    if frames is None:
        mass = skellam.pmf(d, variance, variance)
    else:
        q = variance / frames  # p * (1 - p)
        _require(0 < q <= 0.25, "variance is outside the binomial range")
        p = 2 * q / (1 + np.sqrt(1 - 4 * q))
        counts = binom.pmf(np.arange(frames + 1), frames, p)
        mass = np.correlate(counts, counts, mode="full")[frames:]
        d = d[: frames + 1]
        mass = mass[: d.size]
    square = np.zeros(limit + 1)
    square[d**2] = mass
    square[1:] *= 2  # Either sign gives the same positive square.
    for _ in range(pairs.bit_length() - 1):
        square = np.convolve(square, square)[: limit + 1]
    return np.minimum(np.cumsum(square), 1.0)


def count_draw_variance_interval(variance, frames, tail_level, *, draw_count):
    """Calibrate the lower median of independent block variance estimates.

    Each pair contributes (X-Y)^2/2, an unbiased variance estimate. Group
    enough pairs for at least eight expected squared-difference units per
    block at low rates. Binomial order statistic tails give the interval.

    Args:
        variance: Predicted variance of one count, strictly positive.
        frames: Trials per binomial draw, or None for Poisson draws.
        tail_level: Error probability allocated to each tail.
        draw_count: Number of independent draws, divisible by the block size.

    Returns:
        Pairs per block, median rank, inclusive lower and upper bounds, null
        tail probabilities and powers for variance scaled by 0.5 and 2.

    Raises:
        AssertionError: If the sample size, tail calibration or power is inadequate.
    """
    _require(
        variance > 0 and np.isfinite(variance),
        "count variance must be finite and positive",
    )
    pairs = 1 << max(3, ceil(log2(4 / variance)))
    blocks, remainder = divmod(draw_count, 2 * pairs)
    _require(
        remainder == 0 and blocks >= 2, "draw count needs at least two complete blocks"
    )
    rank = blocks // 2
    limit = ceil(8 * pairs * variance) + 16
    cdf = count_pair_square_sum_cdf(variance, frames, pairs, limit)
    order = beta(rank, blocks - rank + 1)
    lower, upper = np.searchsorted(cdf, [order.ppf(tail_level), order.isf(tail_level)])
    _require(
        0 < lower <= upper and 2 * upper <= limit,
        "variance interval exceeds calibrated support",
    )

    def rejection_tails(factor):
        below = cdf[ceil(lower / factor) - 1]
        within_upper = cdf[floor(upper / factor)]
        return binom.sf(rank - 1, blocks, below), binom.cdf(
            rank - 1, blocks, within_upper
        )

    null = rejection_tails(1.0)
    _require(
        max(null) <= tail_level,
        f"variance {variance}: null tails {null} exceed allocation",
    )
    powers = tuple(sum(rejection_tails(factor)) for factor in (0.5, 2.0))
    _require(
        min(powers) >= 0.99, f"variance {variance}: insufficient gain powers {powers}"
    )
    return pairs, rank, lower, upper, null, powers


@eqx.filter_jit
def _draw_samples(detector, key, rates, plan, offset, variance, draw_count):
    keys = jax.random.split(key, draw_count)
    return jax.vmap(
        lambda subkey: detector.draw(
            subkey, rates, plan, offset=offset, variance=variance
        )
    )(keys).reshape(-1)


def check_draw_moments(
    detector,
    rates,
    plan,
    *,
    key,
    draw_count,
    mean_tail_level,
    variance_tail_level,
    fourth_cumulant=None,
    offset=None,
    variance=None,
    binomial_frames=None,
    label="draw moments",
) -> tuple[dict[str, float], float]:
    """Compare independent single-pixel draws with the detector's moments.

    Count draws use exact Poisson or binomial tails and paired differences.
    Continuous draws use normal intervals with the supplied fourth cumulant.
    The power checks use a mean translation of 0.1 population standard
    deviations and variance gain factors of 0.5 and 2.

    Args:
        detector: Detector instance for a single-pixel exposure.
        rates: Band-integrated electron rates for the one pixel.
        plan: Integration plan for the draw and moments.
        key: JAX random key for the independent draws.
        draw_count: Number of independent samples in the case.
        mean_tail_level: Error probability allocated to each mean tail.
        variance_tail_level: Error probability allocated to each variance tail.
        fourth_cumulant: Fourth cumulant of the drawing law. Required for
            continuous draws. Computed from the predicted moments for counts.
        offset: Optional electronic offset in the observable unit.
        variance: Optional delivered variance plane for the detector.
        binomial_frames: Trials per binomial draw, or None for other laws.
        label: Name of the case for assertion messages.

    Returns:
        Absolute standardized errors for mean and variance, and the minimum power.

    Raises:
        AssertionError: If an interval or power check fails or the draw fixture
            lacks usable moments.
    """
    if offset is not None:
        # Count laws need a concrete pedestal, so a scalar array becomes a float.
        offset = float(offset)
    moments = detector.mean_and_variance(rates, plan, offset=offset, variance=variance)
    mean, predicted = (float(value.item()) for value in moments)
    _require(
        np.isfinite(mean) and np.isfinite(predicted) and predicted > 0,
        f"{label}: mean and variance must be finite, with positive variance",
    )
    samples = np.asarray(
        _draw_samples(detector, key, rates, plan, offset, variance, draw_count),
        dtype=np.float64,
    )
    _require(samples.size == draw_count, f"{label}: expected one pixel per draw")
    pedestal = offset or 0.0
    if binomial_frames is not None:
        probability = (mean - pedestal) / binomial_frames
        fourth_cumulant = predicted * (1 - 6 * probability * (1 - probability))
    elif detector.count_law and fourth_cumulant is None:
        fourth_cumulant = predicted
    _require(fourth_cumulant is not None, f"{label}: supply a fourth cumulant")
    variance_se = np.sqrt(
        fourth_cumulant / draw_count + 2 * predicted**2 / (draw_count - 1)
    )
    errors = {
        "mean": float(abs(samples.mean() - mean) / np.sqrt(predicted / draw_count)),
        "variance": float(abs(samples.var(ddof=1) - predicted) / variance_se),
    }
    if detector.count_law:
        mean_critical = check_count_draw_mean(
            samples,
            mean,
            pedestal,
            tail_level=mean_tail_level,
            binomial_frames=binomial_frames,
            label=label,
        )
        pairs, rank, lower, upper, _, powers = count_draw_variance_interval(
            predicted, binomial_frames, variance_tail_level, draw_count=draw_count
        )
        differences = samples[::2] - samples[1::2]
        blocks = (differences**2).reshape(-1, pairs).sum(axis=1)
        observed = np.partition(blocks, rank - 1)[rank - 1]
        _require(
            lower <= observed <= upper,
            f"{label}: block variance {observed} outside [{lower}, {upper}]",
        )
        variance_power = min(powers)
    else:
        mean_critical = norm.isf(mean_tail_level)
        variance_critical = norm.isf(variance_tail_level)
        _require(errors["mean"] < mean_critical, f"{label}: mean outside interval")
        _require(
            errors["variance"] < variance_critical,
            f"{label}: variance outside interval",
        )
        variance_gap = min(
            (abs(factor - 1) * predicted / variance_se - variance_critical) / factor
            for factor in (0.5, 2.0)
        )
        variance_power = _cantelli_power(variance_gap)
    mean_power = _cantelli_power(0.1 * np.sqrt(draw_count) - mean_critical)
    power = float(min(mean_power, variance_power))
    _require(power >= 0.99, f"{label}: insufficient moment power {power:.6g}")
    return errors, power


def _cantelli_power(gap):
    return 1 - 1 / (1 + max(gap, 0.0) ** 2)
