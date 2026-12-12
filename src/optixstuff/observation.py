"""Host binding of measured detector data for traced likelihood evaluations."""

from collections.abc import Sequence
from dataclasses import replace
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import is_concrete
from hwoutils.precision import require_float64
from hwoutils.provenance import Stamps, build_stamps, check_stamps, stamp_tree
from jaxtyping import Array

from optixstuff.data import ELECTRON_COUNT_QUANTITIES
from optixstuff.exposure import FramePlan, RampPlan
from optixstuff.grids import PLANE_QUANTITIES, plane_unit
from optixstuff.zero_point import ZeroPoint

_IMAGE, _VARIANCE, _ = PLANE_QUANTITIES


class Observation(eqx.Module):
    """One exposure in the detector observable, with sanitized invalid pixels.

    Attributes:
        observed: Float64 band image, shape (W, ny, nx).
        valid: Boolean usability mask with the same shape.
        variance: Delivered variance in the squared observable unit, if used.
        plan: Frame or ramp integration plan.
        observable: Static name of the stored quantity.
        variance_source: Static choice of detector or delivered variance.
        built_at: Static data, detector and optional zero-point stamps.
        bands: Static commanded bands, in the order of the rate band axis.
        pedestal: Bound electronic pedestal of a count law, in the observable
            unit and the shape of ``observed``, or None for no pedestal. Data,
            never a fit leaf: ``observed`` holds the lattice values without it.
    """

    observed: Array
    valid: Array
    variance: Array | None
    plan: FramePlan | RampPlan
    observable: str = eqx.field(static=True)
    variance_source: Literal["model", "delivered"] = eqx.field(static=True)
    built_at: Stamps = eqx.field(static=True)
    bands: tuple = eqx.field(static=True)
    pedestal: Array | None = None

    def check_zero_point(self, zero_point: ZeroPoint) -> tuple[str, ...]:
        """Check that a zero point is the one this exposure was converted with.

        The comparison covers the stamps of the zero point (band, nodes and
        reference path), the digest of its conversion value and the source
        quantity, so two zero points that differ only in gain are told apart.

        Args:
            zero_point: The calibration the consuming term renders with.

        Returns:
            Stamp labels that could not be verified, such as every label when
            the exposure was bound without a conversion or when it is a stack
            from ``stack_observations``, which keeps the exposures' stamps
            nested: check each exposure before stacking.

        Raises:
            StampMismatchError: If a recorded fact differs from the zero point's.
            ValueError: If ``zero_point`` has no data calibration.
        """
        if zero_point.data_unit is None:
            raise ValueError("zero point has no data calibration")
        current = build_stamps(**_zero_point_facts(zero_point))
        return check_stamps(
            self.built_at, current, what="observation zero point", labels=dict(current)
        )


def stack_observations(observations: Sequence[Observation]) -> Observation:
    """Stack separately bound exposures for a mapped likelihood.

    The resulting static stamps store the ordered provenance of all exposures.
    Each slice has the shape of an individual observation under vmap.

    Args:
        observations: Nonempty sequence with aligned array and plan layouts.

    Returns:
        Observation PyTree with a leading exposure axis on each array leaf.

    Raises:
        ValueError: If the sequence is empty or layouts differ.
    """
    if not observations:
        raise ValueError("observations must be nonempty")
    detector_class = dict(observations[0].built_at).get("detector_class")
    if any(
        dict(item.built_at).get("detector_class") != detector_class
        for item in observations[1:]
    ):
        raise ValueError("observations must be bound to the same detector class")
    stamps = build_stamps(observations=tuple(item.built_at for item in observations))
    aligned = [replace(item, built_at=stamps) for item in observations]
    first = aligned[0]
    structure = jax.tree.structure(first)
    shapes = tuple(leaf.shape for leaf in jax.tree.leaves(first))
    if first.observed.ndim != 3 or any(
        jax.tree.structure(item) != structure
        or tuple(leaf.shape for leaf in jax.tree.leaves(item)) != shapes
        for item in aligned[1:]
    ):
        raise ValueError(
            "observations must have matching observable, variance source "
            "and plan layout"
        )
    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *aligned)


def _observable_quantity(quantity):
    """Normalize the two existing spellings of integrated electron counts."""
    return "electron" if quantity in ELECTRON_COUNT_QUANTITIES else quantity


def _zero_point_facts(zero_point):
    """Stamps of a conversion: the zero point's own, its value and the source."""
    return {
        "zero_point_stamps": stamp_tree(zero_point.built_at, label="zero_point"),
        "zero_point_conversion": zero_point.conversion_digest(),
        "zero_point_source": zero_point.data_unit.removesuffix("/sr"),
    }


def _convert_plane(zero_point, image, values, plane, valid, fill):
    """Convert one plane of the data through the zero point, on the host."""
    safe_values = jnp.where(valid, values, jnp.full_like(values, fill, shape=()))
    plane_image = replace(
        image,
        data=safe_values,
        quantity=plane_unit(zero_point.data_unit.removesuffix("/sr"), plane)
        if plane != _IMAGE
        else image.quantity,
    )
    converted = np.asarray(zero_point.from_data(plane_image, plane).data, np.float64)
    return np.where(valid, converted, fill)


def _binding_plan(plan, bands):
    """Check the plan's host shape and require at least one integration."""
    if isinstance(plan, FramePlan):
        time_name, count_name = "frame_time_s", "n_frames"
    else:
        time_name, count_name = "group_time_s", "n_integrations"
    for name in (time_name, count_name):
        value = np.asarray(getattr(plan, name))
        if value.shape not in ((), (bands,)):
            raise ValueError(f"plan.{name} must be scalar or match the image band axis")
        if name == count_name and not np.all(
            np.isfinite(value) & (value >= 1) & (value == np.floor(value))
        ):
            raise ValueError(f"plan.{name} must be finite, whole and at least one")
        if name == time_name and not np.all(np.isfinite(value) & (value > 0)):
            raise ValueError(f"plan.{name} must be finite and positive")


def _remove_pedestal(detector, observed, valid, pedestal, datum_dtype):
    """Move a count pedestal from the data onto the lattice it came from."""
    if not detector.count_law:
        raise ValueError(
            f"{type(detector).__name__} scores a continuous law: give the "
            "pedestal as offset to the score, not as bind(pedestal=...)"
        )
    if not is_concrete(pedestal):
        raise ValueError("bind requires a concrete pedestal")
    pedestal = np.asarray(pedestal, dtype=np.float64)
    if pedestal.ndim == 1:
        raise ValueError("pedestal must be a scalar or a (band, ny, nx) plane")
    try:
        pedestal = np.broadcast_to(pedestal, observed.shape)
    except ValueError:
        raise ValueError(
            f"pedestal of shape {pedestal.shape} does not fit the image of shape "
            f"{observed.shape}"
        ) from None
    if not np.all(np.isfinite(pedestal)):
        raise ValueError("pedestal must be finite")
    shifted = observed - pedestal
    lattice = np.rint(shifted)
    # Four units in the last place of the datum, in the precision it was stored.
    slack = 4.0 * np.spacing(np.abs(observed).astype(datum_dtype))
    if not np.all(~valid | (np.abs(shifted - lattice) <= slack)):
        raise ValueError(
            "pedestal leaves a valid datum off the count lattice: data minus "
            "pedestal must be an integer"
        )
    return np.where(valid, lattice, 0.0), pedestal


def _bind(detector, data, plan, variance_source, zero_point, pedestal=None):
    """Validate and convert one concrete exposure before tracing."""
    if not isinstance(plan, detector.plan_type):
        raise ValueError(f"plan must be a {detector.plan_type.__name__}")
    if variance_source not in detector.variance_sources:
        raise ValueError(
            f"unsupported variance_source {variance_source!r} "
            f"for {type(detector).__name__}"
        )
    if not is_concrete((data, plan, zero_point)):
        raise ValueError("bind requires concrete data, plan and zero_point")
    require_float64("Observation binding")
    if (
        data.image.leading_axes != ("band",)
        or data.image.data.shape[1:] != detector.shape
    ):
        raise ValueError("image shape must be (band, ny, nx) on the detector")
    bands = data.image.data.shape[0]
    _binding_plan(plan, bands)
    recorded = data.exposure.plan
    if recorded is not None and (
        jax.tree.structure(recorded) != jax.tree.structure(plan)
        or not jax.tree.all(jax.tree.map(np.array_equal, recorded, plan))
    ):
        raise ValueError("plan must match the exposure's recorded plan")
    quantity = _observable_quantity(data.image.quantity)
    observable = _observable_quantity(detector.observable)
    if quantity == observable and data.image.measure.kind != "integral":
        raise ValueError("image.measure must be integral per detector pixel")
    valid = np.asarray(data.valid)
    observed = np.where(valid, np.asarray(data.image.data, dtype=np.float64), 0.0)
    facts = {
        "data": stamp_tree(data, label="data"),
        "detector_class": f"{type(detector).__module__}.{type(detector).__qualname__}",
    }
    if any(label == "variance_derived_from" for label, _ in data.built_at):
        facts["variance_derived_from"] = "standard_deviation"
    converting = quantity != observable
    if converting:
        if not isinstance(zero_point, ZeroPoint):
            raise ValueError(
                f"image.quantity {quantity!r} cannot convert to {observable!r}: "
                "give an optixstuff.ZeroPoint as zero_point"
            )
        if bands != 1:
            raise ValueError(
                "a ZeroPoint calibrates one band: bind one exposure per band, "
                f"not {bands} bands"
            )
        if data.exposure.bands[0] != zero_point.band:
            raise ValueError("ZeroPoint band must match the exposure band")
        if observable != "electron/s":
            raise ValueError(
                f"image.quantity {quantity!r} cannot convert to {observable!r}: "
                "a zero point converts to electron/s"
            )
        with np.errstate(over="ignore", invalid="ignore"):
            observed = _convert_plane(
                zero_point, data.image, data.image.data, _IMAGE, valid, 0.0
            )
        facts.update(_zero_point_facts(zero_point))
    if not np.all(np.isfinite(observed)):
        raise ValueError("observed values must be finite on valid pixels")
    if pedestal is not None:
        stored = np.asarray(data.image.data).dtype
        datum_dtype = stored if not converting and stored.kind == "f" else np.float64
        observed, pedestal = _remove_pedestal(
            detector, observed, valid, pedestal, datum_dtype
        )
        facts["pedestal"] = stamp_tree(pedestal, label="pedestal")
    try:
        detector._check_observed(observed, valid, plan)
    except ValueError as error:
        if pedestal is None:
            raise
        raise ValueError(f"after removing the pedestal, {error}") from error
    variance = None
    if variance_source == "delivered":
        if data.variance is None:
            raise ValueError("variance_source='delivered' requires a variance plane")
        variance = np.where(valid, np.asarray(data.variance, dtype=np.float64), 1.0)
        if converting:
            with np.errstate(over="ignore", invalid="ignore"):
                variance = _convert_plane(
                    zero_point, data.image, data.variance, _VARIANCE, valid, 1.0
                )
        if not np.all(np.isfinite(variance) & (variance > 0)):
            raise ValueError("variance must be finite and positive on valid pixels")
        variance = jnp.asarray(variance)
    return Observation(
        jnp.asarray(observed),
        jnp.asarray(valid),
        variance,
        plan,
        detector.observable,
        variance_source,
        build_stamps(**facts),
        tuple(data.exposure.bands),
        None if pedestal is None else jnp.asarray(pedestal),
    )
