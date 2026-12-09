"""Records of one thermal epoch and one stop state, bound to a model by key.

A fitted telescope model keeps a fixed baseline wavefront on the ``Telescope``
and one residual per thermal epoch on a ``TelescopeEpoch``. The instrument adds
a stop ``InstrumentState`` (placement and edge offset, shared by a group of
exposures) and one ``InstrumentEpoch`` of science-instrument residual
coefficients per thermal epoch. The detector registration stays on
``Detector.registration_mas``: no record here holds a second one.

The records carry only names. A table of integer keys, built by the caller,
picks them; ``check_epoch_records`` validates the assembled set.
"""

from __future__ import annotations

import jax
import numpy as np
from equinox import Module, field
from hwoutils.leaves import as_float_leaf, is_traced
from jaxtyping import Array

from optixstuff.instrument import Instrument
from optixstuff.observatory import Telescope
from optixstuff.optical_elements import check_name
from optixstuff.placement import Outline, Placement
from optixstuff.surface import AbstractSurface

__all__ = [
    "InstrumentEpoch",
    "InstrumentState",
    "TelescopeEpoch",
    "check_epoch_records",
]


class TelescopeEpoch(Module):
    """The OTE wavefront residual of one thermal epoch.

    Attributes:
        surface: The residual, an ``AbstractSurface``. It adds to the fixed
            ``Telescope.surface``; the keyed forward binds each once.
        name: Key name, unique among the telescope epochs of a model.
    """

    surface: AbstractSurface
    name: str = field(static=True, kw_only=True)

    def __check_init__(self):
        """Require a surface and a valid name."""
        if not isinstance(self.surface, AbstractSurface):
            raise TypeError("surface must be an AbstractSurface")
        check_name(self.name, "TelescopeEpoch")


class InstrumentState(Module):
    """The fitted stop state of one instrument for one sharing group.

    The record holds no detector registration: an instrument configuration has
    one, on its detector.

    Attributes:
        placement: Pupil-plane placement of the stop outline, in meters.
        edge_offset_m: Signed normal displacement of every outline loop, in
            meters, positive outward from the transmitting region, applied
            before the placement. A scalar.
        instrument: Name of the instrument configuration this state belongs to.
        outline_digest: ``Outline.digest`` of the stop outline it places.
        name: Key name, unique among the states of a model.
    """

    placement: Placement
    edge_offset_m: Array = field(default=0.0, converter=as_float_leaf, kw_only=True)
    instrument: str = field(static=True, kw_only=True)
    outline_digest: str = field(static=True, kw_only=True)
    name: str = field(static=True, kw_only=True)

    def __check_init__(self):
        """Require a pupil-plane placement, a scalar offset and valid names."""
        _require_pupil_placement(self.placement)
        if self.edge_offset_m.ndim != 0:
            raise ValueError("edge_offset_m must be a scalar")
        check_name(self.instrument, "InstrumentState instrument")
        check_name(self.name, "InstrumentState")
        if not isinstance(self.outline_digest, str) or not self.outline_digest:
            raise ValueError("outline_digest must be a nonempty string")


class InstrumentEpoch(Module):
    """The science-instrument wavefront residual of one thermal epoch.

    Attributes:
        si_coeffs: Coefficients on the instrument's tilt-free basis, shape
            (n,), zero for no residual.
        instrument: Name of the instrument configuration it belongs to.
        name: Key name, unique among the instrument epochs of a model.
    """

    si_coeffs: Array = field(converter=as_float_leaf)
    instrument: str = field(static=True, kw_only=True)
    name: str = field(static=True, kw_only=True)

    def __check_init__(self):
        """Require one-dimensional coefficients and valid names."""
        if self.si_coeffs.ndim != 1:
            raise ValueError(
                f"si_coeffs must have shape (n,), got {self.si_coeffs.shape}"
            )
        check_name(self.instrument, "InstrumentEpoch instrument")
        check_name(self.name, "InstrumentEpoch")


def _require_pupil_placement(placement) -> None:
    # A focal placement is a second image-displacement owner, not a stop state.
    if not isinstance(placement, Placement):
        raise TypeError(
            f"placement must be a pupil-plane Placement, got "
            f"{type(placement).__name__}; the image registration lives on "
            "the detector, not in a state"
        )


def _check_unique(records, what) -> None:
    names = [record.name for record in records]
    duplicated = sorted({n for n in names if names.count(n) > 1})
    if duplicated:
        raise ValueError(f"duplicate {what} names {duplicated}")


def _check_no_element_offsets(instrument: Instrument, telescope: Telescope) -> None:
    owners = [
        element.name or type(element).__name__
        for element in (
            *telescope.attenuating_elements,
            *instrument.attenuating_elements,
        )
        if element.image_offset_mas is not None
    ]
    if owners:
        raise ValueError(
            f"elements {owners} set image_offset_mas; a fitted model keeps one "
            "displacement owner per instrument, the detector registration"
        )


def _check_baseline_fixed(telescope: Telescope, telescope_epochs) -> None:
    if not telescope_epochs or telescope.surface is None:
        return
    if any(is_traced(x) for x in jax.tree_util.tree_leaves(telescope.surface)):
        raise ValueError(
            "Telescope.surface has free leaves while telescope epochs are "
            "present; the baseline is fixed and the epoch records hold the residual"
        )


def _check_states(instrument: Instrument, outline: Outline, states) -> None:
    for state in states:
        if state.instrument != instrument.name:
            raise ValueError(
                f"state {state.name!r} belongs to instrument "
                f"{state.instrument!r}, not {instrument.name!r}"
            )
        if state.outline_digest != outline.digest:
            raise ValueError(f"state {state.name!r} was made for another outline")
        if state.placement.frame != outline.frame or outline.unit != Placement.unit:
            raise ValueError(
                f"state {state.name!r} placement frame {state.placement.frame!r} "
                f"does not match outline frame {outline.frame!r} in meters"
            )


def _check_epochs(instrument: Instrument, instrument_epochs) -> None:
    sizes = {int(e.si_coeffs.shape[0]) for e in instrument_epochs}
    for epoch in instrument_epochs:
        if epoch.instrument != instrument.name:
            raise ValueError(
                f"instrument epoch {epoch.name!r} belongs to instrument "
                f"{epoch.instrument!r}, not {instrument.name!r}"
            )
    if len(sizes) > 1:
        raise ValueError(f"instrument epochs disagree on coefficient count {sizes}")
    if any(
        not np.all(np.isfinite(np.asarray(e.si_coeffs)))
        for e in instrument_epochs
        if not is_traced(e.si_coeffs)
    ):
        raise ValueError("si_coeffs must be finite")


def check_epoch_records(
    telescope: Telescope,
    instrument: Instrument,
    outline: Outline,
    *,
    telescope_epochs=(),
    states=(),
    instrument_epochs=(),
) -> None:
    """Validate the epoch and state records of a fitted model.

    Args:
        telescope: The telescope with the fixed baseline surface.
        instrument: The instrument configuration the records belong to.
        outline: The instrument's stop outline.
        telescope_epochs: ``TelescopeEpoch`` records.
        states: ``InstrumentState`` records.
        instrument_epochs: ``InstrumentEpoch`` records.

    Raises:
        ValueError: On duplicate names within a record kind, an image offset on
            any attenuating element, a free baseline surface beside epoch
            records, a state or epoch of another instrument, a state made for
            another outline or frame, or epochs that disagree on size.
    """
    telescope_epochs = tuple(telescope_epochs)
    states = tuple(states)
    instrument_epochs = tuple(instrument_epochs)
    _check_unique(telescope_epochs, "telescope epoch")
    _check_unique(states, "instrument state")
    _check_unique(instrument_epochs, "instrument epoch")
    _check_no_element_offsets(instrument, telescope)
    _check_baseline_fixed(telescope, telescope_epochs)
    _check_states(instrument, outline, states)
    _check_epochs(instrument, instrument_epochs)
