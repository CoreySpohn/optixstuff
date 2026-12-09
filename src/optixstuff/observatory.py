"""Observatory: one telescope, named instrument configurations, selected view."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import arcsec2mas
from hwoutils.provenance import build_stamps, compare_stamps
from jax import lax
from jax.typing import ArrayLike
from jaxtyping import Array
from orbix.observatory import AbstractObserver

from optixstuff.coronagraph import AbstractCoronagraph
from optixstuff.detector import (
    AbstractDetector,
    _align_band,
)
from optixstuff.discrepancy import FieldDiscrepancy, PixelDiscrepancy
from optixstuff.disperser import AbstractDisperser
from optixstuff.exposure import Exposure, FramePlan, Pointing
from optixstuff.instrument import Instrument, WarmEmission, train_throughput
from optixstuff.optical_elements import AbstractOpticalElement, check_element_names
from optixstuff.pupil import AbstractPupil, check_pupil_matches_frame
from optixstuff.rates import Rates, _component_shape, _in_frame
from optixstuff.speckle import AbstractSpeckleField
from optixstuff.spectral import Band
from optixstuff.status import (
    INFEASIBLE_RATE,
    NONFINITE,
    OUT_OF_CALIBRATION_DOMAIN,
    merge_status,
)
from optixstuff.surface import AbstractSurface
from optixstuff.zero_point import ZeroPoint

__all__ = [
    "Observatory",
    "SelectedInstrument",
    "Telescope",
    "require_selected",
]


def require_selected(selected) -> None:
    """Refuse an object that is not the view returned by ``Observatory.select``.

    A wrong object is a caller error, not an unknown fact, so every producer
    and reader that takes the view uses this one refusal.

    Args:
        selected: The candidate view.

    Raises:
        TypeError: If ``selected`` is not a ``SelectedInstrument``.
    """
    if not isinstance(selected, SelectedInstrument):
        raise TypeError(
            "expected the view returned by Observatory.select(name), got "
            f"{type(selected).__name__}; pass observatory.select(name)"
        )


def _refuse_telescope_offsets(elements):
    """Refuse an image offset on a telescope-train element, naming it."""
    offset_owners = [
        element.name or type(element).__name__
        for element in elements
        if element.image_offset_mas is not None
    ]
    if offset_owners:
        raise ValueError(
            f"telescope elements {offset_owners} set image_offset_mas; an offset "
            "upstream of the coronagraph is a pointing error on the mask, not an "
            "image offset, so only configuration elements and the detector may "
            "declare one"
        )


class Telescope(eqx.Module):
    """The collecting geometry and the throughput every configuration shares.

    The pupil holds the one copy of the collecting area (a leaf) and the
    diameters (static host floats that set the lambda/D frame) in the model,
    and the identifier of the prescription it declares, so replacing the pupil
    replaces the identity in the same write. A diameter changes only with a
    new pupil. The attenuating elements are the throughput all configurations
    share, such as mirror coatings.

    Attributes:
        pupil: The collecting geometry.
        attenuating_elements: Ordered throughput elements shared by every
            configuration.
        surface: The one wavefront the telescope imposes on every configuration
            (an ``AbstractSurface`` that a relay coronagraph prepends to its
            path), or None for an ideal surface. Its array leaves are
            differentiable. Setting a surface on a telescope that holds None
            changes the pytree structure, so a surface cannot be freed from
            None by ``eqx.tree_at``; build the telescope with one. Every
            coronagraph of the observatory must consume it.
    """

    pupil: AbstractPupil
    attenuating_elements: tuple[AbstractOpticalElement, ...] = eqx.field(
        default=(), converter=tuple, kw_only=True
    )
    surface: AbstractSurface | None = eqx.field(default=None, kw_only=True)

    def __check_init__(self):
        """Require a pupil, unique valid element names and no image offset."""
        if not isinstance(self.pupil, AbstractPupil):
            raise TypeError("pupil must be an AbstractPupil")
        check_element_names(self.attenuating_elements)
        if self.surface is not None and not isinstance(self.surface, AbstractSurface):
            raise TypeError("surface must be an AbstractSurface or None")
        _refuse_telescope_offsets(self.attenuating_elements)

    def throughput(self, wavelength_nm):
        """Product of the shared elements' throughputs.

        Args:
            wavelength_nm: Wavelength in nanometers, scalar or an array.

        Returns:
            The product, shaped like ``wavelength_nm``; ones of the wavelength's
            dtype for an empty train.
        """
        return train_throughput(self.attenuating_elements, wavelength_nm)

    def spectral_breaks_nm(self) -> np.ndarray:
        """Sorted unique union of the shared elements' break wavelengths.

        Returns:
            Break wavelengths in nm, a float64 array (empty for no breaks).
        """
        breaks = [
            np.asarray(element.spectral_breaks_nm(), dtype=np.float64).ravel()
            for element in self.attenuating_elements
        ]
        if not breaks:
            return np.empty(0, dtype=np.float64)
        return np.unique(np.concatenate(breaks))


def _coronagraph_children(coronagraph):
    if coronagraph is None:
        return ()
    return tuple(getattr(coronagraph, "coronagraphs", None) or (coronagraph,))


def _bind(instrument, telescope):
    """Bind the coronagraph to the telescope, naming the owner on a refusal."""
    if instrument.coronagraph is None:
        return None
    try:
        return instrument.coronagraph.for_telescope(telescope)
    except ValueError as error:
        owner = f"instruments[{instrument.name}].coronagraph"
        raise type(error)(f"{owner}: {error}") from error


def _check_configuration(instrument, telescope):
    for child in _coronagraph_children(instrument.coronagraph):
        check_pupil_matches_frame(
            telescope.pupil,
            child.frame,
            source=f"instrument '{instrument.name}' coronagraph",
        )
        if telescope.surface is not None and not child.consumes_telescope_surface:
            raise ValueError(
                f"instrument '{instrument.name}' coronagraph "
                f"{type(child).__name__} does not consume the telescope surface; "
                "use a coronagraph that takes its wavefront from the telescope "
                "or leave the surface unset"
            )
    _bind(instrument, telescope)


def _instruments(value):
    if isinstance(value, Instrument):
        raise TypeError(
            "instruments must be a tuple of Instrument; pass (instrument,) "
            "for a single configuration"
        )
    return tuple(value)


class Observatory(eqx.Module):
    """One telescope and the named instrument configurations behind it.

    Every configuration shares the telescope's pupil and its throughput train,
    so a leaf of the pupil exists once and a gradient with respect to the
    observatory reaches it from every configuration. Two configurations built
    from one detector or coronagraph object hold independent copies of its
    leaves. Select a configuration with :meth:`select`; a raw assignment into
    the tree is not revalidated until the next ``select``.

    The observer is the trajectory of the telescope
    (``orbix.observatory.AbstractObserver``), which the parallax of field
    sources is measured from. It belongs here: swapping the telescope or an
    instrument leaves it unchanged. ``None`` means not stated; a renderer that
    needs the observer (a scene with field sources) refuses it.

    Attributes:
        telescope: The shared telescope.
        instruments: The configurations, with unique names.
        observer: Trajectory of the telescope, or None when not stated.
    """

    telescope: Telescope
    instruments: tuple[Instrument, ...] = eqx.field(converter=_instruments)
    observer: AbstractObserver | None = None

    def __check_init__(self):
        """Require types, a configuration, unique names, a pupil match, an observer.

        Every coronagraph (every child of a multiband product) must carry a
        lambda/D frame of the telescope's diameter, and two known, different
        pupil identifiers refuse the pairing here, at construction.
        """
        if not isinstance(self.telescope, Telescope):
            raise TypeError("telescope must be a Telescope")
        if not self.instruments:
            raise ValueError("an Observatory needs at least one instrument")
        for instrument in self.instruments:
            if not isinstance(instrument, Instrument):
                raise TypeError("instruments must hold Instrument configurations")
        names = [instrument.name for instrument in self.instruments]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(f"instrument names repeat: {repeated}")
        for instrument in self.instruments:
            _check_configuration(instrument, self.telescope)
        if self.observer is not None and not isinstance(
            self.observer, AbstractObserver
        ):
            raise TypeError(
                "observer must be an orbix.observatory.AbstractObserver (for "
                "example L2HaloObserver.from_default()) or None; got "
                f"{type(self.observer).__name__}"
            )

    @property
    def names(self) -> tuple[str, ...]:
        """The configuration names, in stored order."""
        return tuple(instrument.name for instrument in self.instruments)

    def select(self, name: str) -> SelectedInstrument:
        """Return the derived view of one configuration on this telescope.

        The lookup is on static names, so it is legal under ``jit``, ``vmap``
        and ``grad``. The checks of construction run again, so an edit made by
        ``eqx.tree_at`` is validated here. The view is new on every call and
        owns no leaf.

        Args:
            name: The configuration name.

        Returns:
            The :class:`SelectedInstrument` for ``name``.

        Raises:
            ValueError: If ``name`` is not a configuration, or the coronagraph
                cannot serve the telescope.
        """
        for instrument in self.instruments:
            if instrument.name == name:
                _check_configuration(instrument, self.telescope)
                return SelectedInstrument(self.telescope, instrument)
        raise ValueError(f"no instrument named {name!r}; names are {list(self.names)}")

    def exposure(
        self,
        name: str,
        time_d,
        pointing: Pointing,
        plan: FramePlan | None = None,
        *,
        epoch,
    ) -> Exposure:
        """Build the event of one configuration over its declared passband.

        The commanded band is the intersection of the passbands the
        configuration and the telescope declare, so a filter imager needs to
        state its window once, on the filter. An integral-field or split
        observation builds its own bands and calls ``Exposure`` directly.

        Args:
            name: The configuration name.
            time_d: Start of collection in days from ``epoch``.
            pointing: Commanded roll and optional offset.
            plan: Whole-frame integration plan, or None.
            epoch: Day zero of ``time_d``.

        Returns:
            An :class:`Exposure` with the one band of the shared passband.

        Raises:
            ValueError: If ``name`` is not a configuration, no element declares a
                passband, or the declared passbands do not overlap.
        """
        view = self.select(name)
        passbands = view.passbands
        if not passbands:
            raise ValueError(
                f"no element of instrument {name!r} declares a passband; "
                "build the Exposure with explicit bands"
            )
        low = max(band.low_nm for band in passbands)
        high = min(band.high_nm for band in passbands)
        if not low < high:
            raise ValueError(
                f"the declared passbands of instrument {name!r} do not overlap"
            )
        return Exposure(
            time_d,
            pointing,
            plan,
            epoch=epoch,
            instrument=name,
            bands=(Band(low, high),),
        )


class SelectedInstrument(eqx.Module):
    """A derived view of one configuration on the shared telescope.

    The view holds exactly two references, so every leaf appears once and a
    gradient with respect to the observatory reaches the owner. It has the read
    signatures of a single instrument and is the object a simulation or an
    exposure-time calculation takes. It is built on use by
    :meth:`Observatory.select` and is not stored in a model.

    Attributes:
        telescope: The shared telescope.
        instrument: The selected configuration.
    """

    telescope: Telescope
    instrument: Instrument

    def __check_init__(self):
        """Require the two field types."""
        if not isinstance(self.telescope, Telescope):
            raise TypeError("telescope must be a Telescope")
        if not isinstance(self.instrument, Instrument):
            raise TypeError("instrument must be an Instrument")
        # Also checked here: eqx.tree_at can set an offset without __check_init__.
        _refuse_telescope_offsets(self.telescope.attenuating_elements)

    @property
    def name(self) -> str:
        """Name of the selected configuration."""
        return self.instrument.name

    @property
    def pupil(self) -> AbstractPupil:
        """The telescope pupil."""
        return self.telescope.pupil

    @property
    def coronagraph(self) -> AbstractCoronagraph | None:
        """The coronagraph bound to the telescope, or None; bound on each access."""
        return _bind(self.instrument, self.telescope)

    @property
    def detector(self) -> AbstractDetector:
        """The detector of the configuration, the one route to it in library code."""
        return self.instrument.detector

    @property
    def disperser(self) -> AbstractDisperser | None:
        """The disperser of the configuration, or None."""
        return self.instrument.disperser

    @property
    def speckle(self) -> AbstractSpeckleField | None:
        """The speckle field of the configuration, or None."""
        return self.instrument.speckle

    @property
    def attenuating_elements(self) -> tuple[AbstractOpticalElement, ...]:
        """The configuration's own train of attenuating elements."""
        return self.instrument.attenuating_elements

    def image_offset_arcsec(self):
        """Displacement of the image on the detector from the hardware, in arcsec.

        The sum of the ``image_offset_mas`` of the configuration's train of
        attenuating elements and the ``registration_mas`` of its detector. The
        offset is in the detector frame: it does not turn with the roll. Convert
        it once with ``grid.shift_to_pixels`` for the ``shift_pix`` reads.

        Returns:
            An (x, y) array in arcsec, or None when no part declares an offset
            (so a render without any offset is the render without the argument).
        """
        owners = (
            *(element.image_offset_mas for element in self.attenuating_elements),
            self.detector.registration_mas,
        )
        declared = [offset for offset in owners if offset is not None]
        if not declared:
            return None
        return sum(declared[1:], declared[0]) / arcsec2mas

    @property
    def passbands(self) -> tuple[Band, ...]:
        """Passbands declared by the elements of the telescope and the configuration."""
        elements = (*self.telescope.attenuating_elements, *self.attenuating_elements)
        declared = (getattr(element, "passband", None) for element in elements)
        return tuple(band for band in declared if band is not None)

    def check_passbands(self, bands) -> None:
        """Refuse a commanded band that misses a declared passband.

        A band overlaps a passband when they share an interval of positive
        width. Elements that declare no passband make no claim.

        Args:
            bands: The commanded bands.

        Raises:
            ValueError: If a band has no overlap with a declared passband.
        """
        for passband in self.passbands:
            for band in bands:
                if min(band.high_nm, passband.high_nm) <= max(
                    band.low_nm, passband.low_nm
                ):
                    raise ValueError(
                        f"the commanded band {band!r} does not overlap the "
                        f"declared passband {passband!r} of instrument "
                        f"{self.name!r}"
                    )

    @property
    def warm_emission(self) -> WarmEmission | None:
        """The warm emission of the configuration, or None."""
        return self.instrument.warm_emission

    @property
    def flux_scale(self) -> Array:
        """The flux scale of the configuration."""
        return self.instrument.flux_scale

    def zero_point(self, band: Band) -> ZeroPoint:
        """Read the calibration for an observing band.

        Args:
            band: Wavelength band to calibrate.

        Returns:
            Zero point installed for the band.

        Raises:
            ValueError: If the selected configuration has no record for the band.
        """
        for record in self.instrument.zero_points:
            if record.band == band:
                return record
        raise ValueError(f"instrument {self.name!r} has no zero point for {band!r}")

    def calibrated_electrons(
        self,
        node_images: Mapping[str, Array],
        node_flux_density: Mapping[str, Array],
        *,
        band: Band,
        thermal_electrons: Array | float | None = None,
        conditions: Mapping[str, ArrayLike] | None = None,
        status: ArrayLike = 0,
    ) -> Rates:
        """Apply the band calibration to the unweighted images of sky sources.

        Args:
            node_images: Fractions of entrance-pupil photons in each pixel at
                each node, shape ``(Q, *spatial)``, keyed by sky component.
            node_flux_density: Photon/s/m^2/nm at the nodes, shape (Q,), keyed
                by the same components. Values may be signed.
            band: Band whose zero point supplies the gains.
            thermal_electrons: Optional electron/s per pixel, scalar or
                broadcastable to the output shape. For a thermal-only image,
                the spatial shape is the detector shape.
            conditions: Exposure coordinates for installed pixel records.
            status: Upstream field status word to merge with the detector-frame
                status. Defaults to zero.

        Returns:
            Band-integrated electron/s in Rates with a leading band axis.

        Raises:
            ValueError: If calibration is missing, keys differ or are invalid,
                component shapes are incompatible, or the detector frame
                rejects the rates or conditions.
        """
        keys = node_images.keys() | node_flux_density.keys()
        if "thermal" in keys:
            raise ValueError("thermal emission is not calibrated by the zero point")
        unknown = keys.difference(Rates.component_names())
        if unknown:
            raise ValueError(f"unknown sky components: {sorted(unknown)}")
        if node_images.keys() != node_flux_density.keys():
            raise ValueError(
                "node_images and node_flux_density must have the same keys"
            )
        node_gain = self.zero_point(band).node_gain
        components = {}
        for name, image in node_images.items():
            flux = node_flux_density[name]
            if image.shape[:1] != node_gain.shape or flux.shape != node_gain.shape:
                raise ValueError(
                    f"{name} needs {node_gain.size} nodes in both image "
                    "and flux density"
                )
            rate = self.flux_scale * jnp.tensordot(node_gain * flux, image, axes=1)
            components[name] = rate[None, ...]
        if thermal_electrons is not None and (
            not components or jnp.ndim(thermal_electrons)
        ):
            shape = (
                jnp.broadcast_shapes(*(value.shape for value in components.values()))
                if components
                else (1, *self.detector.shape)
            )
            thermal_electrons = jnp.broadcast_to(thermal_electrons, shape)
        return self.detector_frame(
            Rates(
                (band,),
                "electron",
                thermal=thermal_electrons,
                status=status,
                **components,
            ),
            conditions=conditions,
        )

    def detector_frame(
        self,
        electron_rates: Rates,
        *,
        conditions: Mapping[str, ArrayLike] | None = None,
    ) -> Rates:
        """Apply pixel gain followed by inter-pixel coupling in each band.

        For each source, output (y, x) sums tap (i, j) times the gain-scaled
        rate at (y + i - 1, x + j - 1). The central tap is (1, 1). Rates
        outside the frame are zero, so charge can leave through the edges.
        Independent input variances acquire the squared gain followed by
        correlation with the elementwise squared taps, which is exact for each
        output pixel's marginal variance. The covariance coupling creates between
        neighbouring pixels is not represented, and heads score pixels as
        independent. When variance is absent, the detector computes its model
        variance from the coupled mean.
        Electronic offsets are available separately through detector_offset.

        Args:
            electron_rates: Band-integrated Rates in electron/s.
            conditions: Exposure coordinates in raw units, one scalar per
                coordinate in the installed pixel record domains.

        Returns:
            Gain-scaled and coupled electron rates for each source, tagged as
            the detector frame even when nothing is installed.
            The trial word merges mean and variance status, both kinds of
            pixel record domain, invalid gains, nonfinite variance and nonfinite or
            negative coupled values. Delivered variance receives the squared gain and
            the squared taps of the pixel response, which give the exact marginal
            variance for independent input pixels. The neighbour correlation that the
            coupling creates is not represented.

        Raises:
            ValueError: If the input is not band-integrated raw electron rates, a
                pixel record does not fit, required conditions are missing,
                a response is applied to incompatible rate geometry, or an
                offset is installed with a count-law detector.
            NotImplementedError: If conditions are given with no installed
                pixel records, or a record carries a hierarchical certificate.
        """
        if (
            not isinstance(electron_rates, Rates)
            or electron_rates.carrier != "electron"
            or electron_rates.spectral
        ):
            raise ValueError(
                "detector_frame requires band-integrated electron Rates; "
                "the photon route must go through detector.electrons first"
            )
        if electron_rates.frame == "detector":
            raise ValueError(
                "electron rates are already in the detector frame; "
                "detector_frame applies the pixel records once"
            )
        records = _pixel_records(self.instrument)
        detector = self.detector
        response = detector.pixel_response
        kernel = None if response is None else response.ipc_kernel
        variance = electron_rates.variance
        if not records:
            if conditions is not None:
                raise NotImplementedError(
                    "no detector response records are installed yet"
                )
            if variance is None and kernel is None:
                return _in_frame(electron_rates, "detector")
        elif conditions is not None and not isinstance(conditions, Mapping):
            raise ValueError("conditions must be a coordinate mapping")

        if any(record.kind == "offset" for record in records):
            _check_offset_law(detector)
        shape = detector.shape
        status = electron_rates.status
        if variance is not None:
            status = merge_status(status, variance.status)
        gain = None
        for record in records:
            _check_pixel_placement(record, shape)
            if record.domain.names:
                if conditions is None:
                    raise ValueError(
                        "conditions are required for named calibration domains"
                    )
                inside = record.covers(conditions)
                if inside.shape != ():
                    raise ValueError("conditions must describe one exposure")
                # An undefined coordinate is a broken trial, not an
                # extrapolation, so a forward caller cannot allow it.
                finite = jnp.all(
                    jnp.stack(
                        [
                            jnp.isfinite(jnp.asarray(conditions[name]))
                            for name in record.domain.names
                        ]
                    )
                )
                status = merge_status(
                    status,
                    jnp.where(inside, 0, OUT_OF_CALIBRATION_DOMAIN),
                    jnp.where(finite, 0, NONFINITE),
                )
            if record.kind == "response":
                local = 1 + record.map
                status = merge_status(
                    status, jnp.where(jnp.all(local > 0), 0, INFEASIBLE_RATE)
                )
                placed = lax.dynamic_update_slice(
                    jnp.ones(shape, dtype=local.dtype), local, record.origin_yx
                )
                gain = placed if gain is None else gain * placed

        if gain is None and kernel is None:
            result = eqx.tree_at(lambda rates: rates.status, electron_rates, status)
            return _in_frame(result, "detector")
        if gain is not None:
            usable = jnp.all(jnp.isfinite(gain) & (gain > 0))
            status = merge_status(status, jnp.where(usable, 0, INFEASIBLE_RATE))
        result, word = _apply_pixel_response(electron_rates, shape, gain, kernel)
        status = merge_status(status, word)
        if variance is not None:
            propagated, word = _apply_pixel_response(
                variance, shape, gain, kernel, variance=True
            )
            result = eqx.tree_at(lambda rates: rates.variance, result, propagated)
            status = merge_status(status, word)
        if kernel is not None:
            result = _couple_support(result, shape, kernel)
        result = eqx.tree_at(lambda rates: rates.status, result, status)
        return _in_frame(result, "detector")

    def detector_offset(
        self,
        *,
        conditions: Mapping[str, ArrayLike] | None = None,
        live_time_s: ArrayLike | None = None,
    ) -> Array | None:
        """Sum the installed electronic offset maps on detector pixels.

        Pass ``live_time_s`` for detector scores, which take offsets in electrons.

        Args:
            conditions: Exposure coordinates accepted by detector_frame, which
                handles the domain status for the same trial.
            live_time_s: Exposure live time in seconds (frame time times frame
                count), scalar or shape (W,) with one value per band. None
                returns the offset rate.

        Returns:
            Offset in electrons per pixel when live time is given, or electron/s
            per pixel otherwise. Shape (W, ny, nx) for per-band times and
            (ny, nx) otherwise. None when no offsets are installed.

        Raises:
            ValueError: If an offset record does not fit the detector or the
                detector uses a count law.
        """
        offset = None
        for record in _pixel_records(self.instrument):
            if record.kind == "offset":
                detector = self.detector
                _check_offset_law(detector)
                shape = detector.shape
                _check_pixel_placement(record, shape)
                local = record.map
                placed = lax.dynamic_update_slice(
                    jnp.zeros(shape, dtype=local.dtype), local, record.origin_yx
                )
                offset = placed if offset is None else offset + placed
        if offset is None or live_time_s is None:
            return offset
        return offset * jnp.asarray(live_time_s)[..., None, None]

    @property
    def pupil_match(self) -> str:
        """``"matched"`` or ``"unverified"``, a display verdict only.

        ``"matched"`` when the pupil identifier is known and every coronagraph
        child declares the same identifier; ``"unverified"`` otherwise,
        including no coronagraph. Two unknown identifiers are never a match.
        """
        children = _coronagraph_children(self.instrument.coronagraph)
        if not children:
            return "unverified"
        pupil = build_stamps(pupil_id=self.telescope.pupil.pupil_id)
        for child in children:
            result = compare_stamps(build_stamps(pupil_id=child.pupil_id), pupil)
            if result.matched != ("pupil_id",):
                return "unverified"
        return "matched"

    def check_bands(self, bands, *, allow_wide_bands=False) -> None:
        """Check the observing bands against the coronagraph product.

        Args:
            bands: Concrete observing bands.
            allow_wide_bands: Accept the product's blur for wider observing bands.
        """
        self.instrument.check_bands(
            bands, selected=self, allow_wide_bands=allow_wide_bands
        )

    def spectral_breaks_nm(self) -> np.ndarray:
        """Union of the telescope's breaks and the configuration's.

        Returns:
            Sorted unique break wavelengths in nm.
        """
        own = self.instrument.spectral_breaks_nm(selected=self)
        shared = np.asarray(self.telescope.spectral_breaks_nm(), dtype=float)
        return np.unique(np.concatenate([shared, np.asarray(own, dtype=float)]))

    def spectral_field_lod(self, band) -> float:
        """Field radius the detector spans, in lambda/D at the center of ``band``.

        Args:
            band: The wavelength band whose center sets the lambda/D scale.

        Returns:
            The value of the configuration's own hook for this telescope.
        """
        return self.instrument.spectral_field_lod(band, selected=self)

    def system_throughput(self, wavelength_nm):
        """Total throughput: the telescope's train times the configuration's.

        Args:
            wavelength_nm: Wavelength in nanometers, scalar or an array.

        Returns:
            Fractional throughput, shaped like ``wavelength_nm``.
        """
        return self.telescope.throughput(wavelength_nm) * self.instrument.throughput(
            wavelength_nm
        )

    def effective_area_m2(self, wavelength_nm):
        """Collecting area times both trains times the flux scale.

        Args:
            wavelength_nm: Wavelength in nanometers, scalar or an array.

        Returns:
            Effective area in square meters, shaped like ``wavelength_nm``.
        """
        return self.instrument.effective_area_m2(wavelength_nm, selected=self)

    def thermal_photon_rate_per_sr(self, wavelength_nm):
        """Photon rate of the warm telescope's emission per steradian.

        Args:
            wavelength_nm: Wavelength in nanometers, scalar or an array.

        Returns:
            Photons/s/nm/sr, shaped like ``wavelength_nm``.
        """
        return self.instrument.thermal_photon_rate_per_sr(wavelength_nm, selected=self)

    def owner_path(self, attribute: str = "") -> str:
        """Path from the observatory to what an accessor reads, in name-key form.

        Args:
            attribute: ``""`` for the configuration, or one of ``"detector"``,
                ``"coronagraph"``, ``"disperser"``, ``"speckle"``,
                ``"warm_emission"``, ``"flux_scale"``, ``"attenuating_elements"``
                (the configuration's own train), ``"pupil"`` or ``"telescope"``.

        Returns:
            The path, for example ``instruments[imager].detector``.

        Raises:
            ValueError: If ``attribute`` is not one of those.
        """
        if attribute == "telescope":
            return "telescope"
        if attribute == "pupil":
            return "telescope.pupil"
        base = f"instruments[{self.instrument.name}]"
        if attribute == "":
            return base
        if attribute in _CONFIGURATION_ATTRIBUTES:
            return f"{base}.{attribute}"
        raise ValueError(f"unknown attribute {attribute!r} for owner_path")

    def image_reads(self) -> tuple[str, ...]:
        """Every hardware path of the selected view an image depends on.

        The list covers the selected view only: the telescope and the
        configuration. An image of a scene with field sources also reads
        ``observatory.observer``, the telescope trajectory the parallax is
        measured from, which the view does not hold and this list does not name.

        The set follows the structure of the telescope and the configuration:
        each of their non-static fields is one read, so a field added to either
        (or to a subclass) is listed without any consumer being edited. A part
        is read as a whole, so a leaf added to a detector, an element or any
        other part lies under a listed path. The coronagraph is left to the
        product, because the children it reads
        depend on the quadrature it is built for. A disperser the
        configuration lacks forms no dispersed image and reads nothing; the
        other optional parts are listed even when empty, because setting one
        later changes the image. An unset telescope surface is not listed either.
        Zero points and pixel records act after node image formation; field
        records change the optical path and read as one ``discrepancies`` entry.

        Returns:
            Paths from the observatory, in name-key form, in field order:
            the telescope's parts, then the configuration's.
        """
        telescope = self.owner_path("telescope")
        reads = [f"{telescope}.{name}" for name in _read_fields(self.telescope)]
        discrepancies = self.instrument.discrepancies
        reads += [
            f"{self.owner_path()}.{name}"
            for name in _read_fields(self.instrument)
            if name not in ("coronagraph", "zero_points", "discrepancies")
        ]
        if any(isinstance(item, FieldDiscrepancy) for item in discrepancies):
            reads.append(f"{self.owner_path()}.discrepancies")
        return tuple(reads)


def _pixel_records(instrument: Instrument) -> tuple[PixelDiscrepancy, ...]:
    """Installed pixel records, refusing any certificate that is not executable."""
    records = tuple(
        record
        for record in instrument.discrepancies
        if isinstance(record, PixelDiscrepancy)
    )
    for record in records:
        if record.certificate is not None and record.certificate.mode != "disjoint":
            raise NotImplementedError("hierarchical calibration is reserved")
    return records


def _check_offset_law(detector: AbstractDetector) -> None:
    """Require a continuous detector law for electronic offsets."""
    if detector.count_law:
        raise ValueError(f"pixel offset is unsupported for {type(detector).__name__}")


def _apply_pixel_response(
    rates: Rates,
    shape: tuple[int, int],
    gain: Array | None,
    kernel: Array | None,
    *,
    variance: bool = False,
) -> tuple[Rates, Array]:
    """Transform each component on the detector grid and flag invalid output.

    Args:
        rates: Per-pixel source components.
        shape: Detector dimensions (ny, nx).
        gain: Combined response map, or None for unit gain.
        kernel: Correlation taps, or None for independent pixels.
        variance: Apply squared gains and taps for independent input variances.

    Returns:
        Transformed rates and a trial word flagging a nonfinite output, or a
        nonfinite coupled value, or a coupling kernel with a negative, nonfinite
        or non-unit-sum tap.

    Raises:
        ValueError: If rates describe an aperture or incompatible spatial axes.
    """
    if rates.n_pix is not None:
        raise ValueError("pixel responses require per-pixel rates")
    spatial = _component_shape(rates)[1:]
    if spatial and (
        len(spatial) != len(shape)
        or any(
            size not in (1, limit) for size, limit in zip(spatial, shape, strict=True)
        )
    ):
        raise ValueError("rate spatial axes must match the detector shape")
    names = rates.component_names()
    image_shape = (len(rates.bands), *shape)
    components = tuple(
        jnp.broadcast_to(_align_band(getattr(rates, name), 3), image_shape)
        for name in names
    )
    if kernel is not None:
        # One working dtype before any product, so gain and squared taps keep
        # the precision of the widest operand.
        dtype = jnp.result_type(*components, kernel, *(() if gain is None else (gain,)))
        components = tuple(image.astype(dtype) for image in components)
        if gain is not None:
            gain = gain.astype(dtype)
        kernel = kernel.astype(dtype)
    if gain is not None:
        gain = jnp.broadcast_to(gain, image_shape)
        components = tuple(image * gain for image in components)
        if variance:
            # Two products keep small variances finite when gain squared overflows.
            components = tuple(image * gain for image in components)
    if kernel is not None:
        # Batch all sources and bands as independent, single-channel images.
        images = jnp.stack(components)
        taps = kernel**2 if variance else kernel
        coupled = lax.conv_general_dilated(
            images.reshape(len(names) * len(rates.bands), 1, *shape),
            taps[None, None, :, :],
            window_strides=(1, 1),
            padding="SAME",
            precision=lax.Precision.HIGHEST,
        )
        components = tuple(coupled.reshape(images.shape))
    if kernel is not None or variance:
        usable = jnp.all(jnp.stack([jnp.all(jnp.isfinite(c)) for c in components]))
    else:
        usable = jnp.asarray(True)
    if kernel is not None:
        # A traced kernel is unchecked at construction, so its taps are judged
        # here, independent of the image: signed sources stay valid.
        tol = 2 * kernel.size * jnp.finfo(kernel.dtype).eps
        taps_ok = jnp.all(jnp.isfinite(kernel) & (kernel >= 0))
        taps_ok = taps_ok & (jnp.abs(jnp.sum(kernel) - 1) <= tol)
        usable = usable & taps_ok
    result = eqx.tree_at(
        lambda item: tuple(getattr(item, name) for name in names),
        rates,
        components,
    )
    return result, jnp.where(usable, 0, INFEASIBLE_RATE)


def _couple_support(rates: Rates, shape: tuple[int, int], kernel: Array) -> Rates:
    """Mark every output that reads an unsupported neighbour as unsupported.

    An unsupported read holds a placeholder zero, so a coupled output with a
    nonzero tap onto it is incomplete. Reads beyond the frame are not flagged.

    Args:
        rates: Coupled rates carrying optional support flags.
        shape: Detector dimensions (ny, nx).
        kernel: Correlation taps of the coupling.

    Returns:
        The rates with the support flags widened by the taps.
    """
    flags = {
        name: getattr(rates, name)
        for name in ("supported", "static_supported")
        if getattr(rates, name) is not None
    }
    if not flags:
        return rates
    reads = (kernel != 0).astype(jnp.float32)[None, None, :, :]

    def dilate(flag: Array) -> Array:
        bad = ~jnp.broadcast_to(flag, (len(rates.bands), *shape))
        count = lax.conv_general_dilated(
            bad.astype(jnp.float32)[:, None],
            reads,
            window_strides=(1, 1),
            padding="SAME",
            precision=lax.Precision.HIGHEST,
        )[:, 0]
        return count == 0

    return eqx.tree_at(
        lambda item: tuple(getattr(item, name) for name in flags),
        rates,
        tuple(dilate(flag) for flag in flags.values()),
    )


def _check_pixel_placement(record: PixelDiscrepancy, shape: tuple[int, int]) -> None:
    """Refuse a correction grid that extends beyond the detector bounds."""
    if any(
        start < 0 or start + size > limit
        for start, size, limit in zip(
            record.origin_yx, record.grid.shape, shape, strict=True
        )
    ):
        raise ValueError(
            "pixel discrepancy grid does not fit the detector at origin_yx"
        )


def _read_fields(module) -> tuple[str, ...]:
    """Names of the non-static fields of a module, in declaration order.

    A part in ``_UNLISTED_WHEN_ABSENT`` is left out while the module lacks it.
    """
    return tuple(
        field.name
        for field in dataclasses.fields(module)
        if not field.metadata.get("static", False)
        and not (
            field.name in _UNLISTED_WHEN_ABSENT and getattr(module, field.name) is None
        )
    )


# Parts that read nothing while the configuration lacks them.
_UNLISTED_WHEN_ABSENT = ("disperser", "surface")

_CONFIGURATION_ATTRIBUTES = (
    "detector",
    "coronagraph",
    "disperser",
    "speckle",
    "warm_emission",
    "flux_scale",
    "attenuating_elements",
)
