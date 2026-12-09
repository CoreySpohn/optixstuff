"""Band calibration from a flat-F_nu reference in a declared aperture."""

from __future__ import annotations

from dataclasses import replace
from math import isfinite
from typing import Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.conversions import jy_to_photons_per_nm_per_m2, mjy_per_sr_to_jy
from hwoutils.leaves import as_float_leaf, is_traced, require_range
from hwoutils.provenance import (
    Digest,
    StampMismatchError,
    Stamps,
    build_stamps,
    check_stamps,
    stamp_tree,
)
from jax.typing import ArrayLike
from jaxtyping import Array

from optixstuff.grids import Image, Measure, plane_power, plane_unit
from optixstuff.spectral import Band, Quadrature

_JY_IN_MJY = 1.0 / mjy_per_sr_to_jy(1.0, 1.0)
REFERENCE_FRACTION_ULPS = (
    16  # tol: roundoff, a reference fraction summed over many nodes
)


class ReferenceAperture(eqx.Module):
    """Geometry and configuration of the aperture used to quote a zero point.

    Attributes:
        kind: Infinite or circular aperture.
        radius_arcsec: Circle radius in arcsec, or None for an infinite aperture.
        annulus_arcsec: Optional inner and outer radii of a background annulus.
        configuration: Name of the configuration used for the measurement.
    """

    kind: Literal["infinite", "circular"] = eqx.field(static=True)
    radius_arcsec: float | None = eqx.field(static=True)
    annulus_arcsec: tuple[float, float] | None = eqx.field(static=True)
    configuration: str = eqx.field(static=True)

    def __check_init__(self):
        """Require a valid aperture and background annulus geometry."""
        radius = self.radius_arcsec
        if self.kind == "infinite":
            if radius is not None:
                raise ValueError("an infinite aperture requires radius_arcsec=None")
        elif self.kind == "circular":
            if radius is None or not (0 < radius < float("inf")):
                raise ValueError(
                    "a circular aperture requires a positive finite radius_arcsec"
                )
        else:
            raise ValueError("aperture kind must be 'infinite' or 'circular'")
        if self.annulus_arcsec is not None:
            inner, outer = self.annulus_arcsec
            if not 0 < inner < outer:
                raise ValueError("annulus_arcsec must satisfy 0 < inner < outer")
            if radius is not None and inner < radius:
                raise ValueError(
                    "the annulus inner radius must be at least radius_arcsec"
                )
        if not self.configuration:
            raise ValueError("aperture configuration must be nonempty")


def _zero_point_stamps(band: Band, nodes_nm: Array, path: str | Digest) -> Stamps:
    return build_stamps(
        band_low=band.low_nm, band_high=band.high_nm, nodes=nodes_nm, path=path or None
    )


def _require_scalar(name: str, value: ArrayLike) -> None:
    if jnp.ndim(value) != 0:
        raise ValueError(
            f"{name} must be a scalar; spatially varying calibration is unsupported"
        )


class ZeroPoint(eqx.Module):
    """Per-band conversion from entrance-pupil photon density to electron rates.

    The aperture scale divides by the aperture fraction of the flat-F_nu
    reference, so the same node gains apply to each pixel of any source.

    Attributes:
        band: Wavelength band of the calibration.
        aperture: Aperture in which the reference rate was measured.
        electron_rate_per_jy: Reference electron/s per Jy in that aperture.
        encircled_fraction: Reference rate in the aperture as a fraction of
            the infinite-aperture rate.
        reference_node_rates: Response-weighted photon rates of the 1 Jy
            reference, one per node, before applying the aperture fraction.
        reference_fraction: Reference-spectrum-weighted fraction of photons
            in the aperture.
        node_gain: Per-node gain in electron m^2 nm / photon.
        pixel_solid_angle_sr: Solid angle of a detector pixel in steradians.
        data_unit: Surface-brightness unit, such as "MJy/sr", if calibrated.
        data_per_electron_rate: Surface brightness per electron/s per pixel.
        provenance: Free-text calibration metadata as key-value pairs.
        built_at: Build stamps for the band, nodes and reference path.
        reference_spectrum: Spectral convention of the reference source.
        gain_e_per_dn: Electrons per data count of the header calibration, or
            None when the zero point was built from an electron rate alone.
        readout: Readout configuration the gain was measured for, or ``""``
            when it was not recorded.
    """

    band: Band = eqx.field(static=True)
    aperture: ReferenceAperture = eqx.field(static=True)
    electron_rate_per_jy: Array = eqx.field(converter=as_float_leaf)
    encircled_fraction: Array = eqx.field(converter=as_float_leaf)
    reference_node_rates: Array = eqx.field(converter=as_float_leaf)
    reference_fraction: Array = eqx.field(converter=as_float_leaf)
    node_gain: Array = eqx.field(converter=as_float_leaf)
    pixel_solid_angle_sr: Array = eqx.field(converter=as_float_leaf)
    data_unit: str | None = eqx.field(static=True)
    data_per_electron_rate: Array | None = eqx.field(
        converter=lambda value: None if value is None else as_float_leaf(value)
    )
    provenance: tuple[tuple[str, str], ...] = eqx.field(static=True)
    built_at: Stamps = eqx.field(static=True)
    reference_spectrum: Literal["flat_fnu"] = eqx.field(static=True, default="flat_fnu")
    gain_e_per_dn: Array | None = eqx.field(
        converter=lambda value: None if value is None else as_float_leaf(value),
        default=None,
    )
    readout: str = eqx.field(static=True, default="")

    def __check_init__(self):
        """Check calibration shapes and concrete values."""
        if (
            self.node_gain.ndim != 1
            or self.node_gain.shape != self.reference_node_rates.shape
        ):
            raise ValueError(
                "node_gain and reference_node_rates must have the same shape (Q,)"
            )
        if not self.node_gain.size:
            raise ValueError("a zero point requires at least one node")
        k = self.data_per_electron_rate
        if (self.data_unit is None) != (k is None):
            raise ValueError(
                "data_unit and data_per_electron_rate must be supplied together"
            )
        scalar_fields = (
            ("electron_rate_per_jy", self.electron_rate_per_jy),
            ("encircled_fraction", self.encircled_fraction),
            ("reference_fraction", self.reference_fraction),
            ("pixel_solid_angle_sr", self.pixel_solid_angle_sr),
        )
        if k is not None:
            scalar_fields += (("data_per_electron_rate", k),)
        for name, value in scalar_fields:
            _require_scalar(name, value)
            upper = 1.0 if name == "encircled_fraction" else np.inf
            require_range(name, value, 0.0, upper, open_low=True)
        require_range("node_gain", self.node_gain, 0.0, open_low=True)
        require_range(
            "reference_node_rates", self.reference_node_rates, 0.0, open_low=True
        )
        encircled = self.encircled_fraction
        if self.aperture.kind == "infinite" and not is_traced(encircled):
            if float(encircled) != 1.0:
                raise ValueError("an infinite aperture requires encircled_fraction=1")
        if k is not None:
            self._check_data_scale(k)

    def _check_data_scale(self, k: Array) -> None:
        rate, area, fraction = (
            self.electron_rate_per_jy,
            self.pixel_solid_angle_sr,
            self.encircled_fraction,
        )
        if any(is_traced(value) for value in (rate, area, fraction, k)):
            return
        actual = float(rate) * float(k) * float(area)
        expected = float(fraction) * _JY_IN_MJY
        if not np.isclose(actual, expected, rtol=64 * np.finfo(rate.dtype).eps, atol=0):
            raise ValueError(
                "zero point and aperture fraction are inconsistent with the data "
                "calibration; check for an infinite-aperture calibration paired "
                "with a finite-aperture fraction or the reverse"
            )

    @classmethod
    def build(
        cls,
        *,
        band: Band,
        aperture: ReferenceAperture,
        nodes_nm: ArrayLike,
        weights_nm: ArrayLike,
        response: ArrayLike,
        reference_node_fractions: ArrayLike,
        pixel_solid_angle_sr: ArrayLike,
        electron_rate_per_jy_infinite: ArrayLike | None = None,
        photmjsr: ArrayLike | None = None,
        gain: ArrayLike | None = None,
        encircled_fraction: ArrayLike = 1.0,
        data_unit: str = "MJy/sr",
        provenance: tuple[tuple[str, str], ...] = (),
        path: str | Digest = "",
        readout: str = "",
    ) -> ZeroPoint:
        """Build a calibration on the host at the wavelength nodes' precision.

        Args:
            band: Wavelength band of the calibration.
            aperture: Aperture in which the zero point is quoted.
            nodes_nm: Wavelengths of the quadrature nodes, shape (Q,).
            weights_nm: Quadrature weights in nm, shape (Q,).
            response: Relative response at the nodes, shape (Q,).
            reference_node_fractions: Fraction of the reference source in the
                declared aperture at each node, shape (Q,).
            pixel_solid_angle_sr: Scalar detector pixel solid angle in sr.
            electron_rate_per_jy_infinite: Infinite-aperture electron/s per Jy.
                May also be supplied with both header values to check consistency.
            photmjsr: Header conversion from data count rate to MJy/sr.
            gain: Electrons per data count.
            encircled_fraction: Aperture rate divided by the infinite-aperture rate.
            data_unit: Surface-brightness unit when header calibration is supplied.
            provenance: Free-text calibration metadata as key-value pairs.
            path: Reference optical path identifier or digest. Empty means unknown.
            readout: Readout configuration the gain was measured for; stamped
                with the gain value so a live gain can be checked against it.

        Returns:
            Zero point with the reference rates, gains and build stamps.

        Raises:
            ValueError: If the node arrays, aperture or calibration are invalid.
        """
        stamp_nodes = jnp.asarray(nodes_nm)
        nodes = as_float_leaf(nodes_nm)
        dtype = nodes.dtype
        weights = jnp.asarray(as_float_leaf(weights_nm), dtype=dtype)
        response = jnp.asarray(as_float_leaf(response), dtype=dtype)
        host_fractions = np.asarray(reference_node_fractions, dtype=np.float64)
        if nodes.ndim != 1 or any(
            value.shape != nodes.shape for value in (weights, response, host_fractions)
        ):
            raise ValueError(
                "nodes, weights, response and fractions must all have shape (Q,)"
            )
        require_range("nodes_nm", nodes, 0.0, open_low=True)
        require_range("reference_node_fractions", host_fractions, 0.0, 1.0)
        require_range(
            "sum of weights_nm", np.asarray(weights).sum(), 0.0, open_low=True
        )

        if (photmjsr is None) != (gain is None):
            raise ValueError("photmjsr and gain must be supplied together")
        if photmjsr is None and electron_rate_per_jy_infinite is None:
            raise ValueError(
                "supply electron_rate_per_jy_infinite or both photmjsr and gain"
            )
        _require_scalar("pixel_solid_angle_sr", pixel_solid_angle_sr)
        _require_scalar("encircled_fraction", encircled_fraction)
        host_encircled = np.asarray(encircled_fraction, dtype=np.float64)
        require_range("encircled_fraction", host_encircled, 0.0, 1.0, open_low=True)
        if aperture.kind == "infinite" and host_encircled != 1.0:
            raise ValueError("an infinite aperture requires encircled_fraction=1")
        if electron_rate_per_jy_infinite is not None:
            _require_scalar(
                "electron_rate_per_jy_infinite", electron_rate_per_jy_infinite
            )
        area = jnp.asarray(as_float_leaf(pixel_solid_angle_sr), dtype=dtype)
        fractions = jnp.asarray(as_float_leaf(reference_node_fractions), dtype=dtype)
        encircled = jnp.asarray(as_float_leaf(encircled_fraction), dtype=dtype)
        k = None
        if photmjsr is not None:
            _require_scalar("photmjsr", photmjsr)
            _require_scalar("gain", gain)
            require_range("photmjsr", photmjsr, 0.0, open_low=True)
            require_range("gain", gain, 0.0, open_low=True)
            k = jnp.asarray(as_float_leaf(photmjsr), dtype=dtype) / jnp.asarray(
                as_float_leaf(gain), dtype=dtype
            )
        infinite_rate = (
            _JY_IN_MJY / (k * area)
            if electron_rate_per_jy_infinite is None
            else jnp.asarray(as_float_leaf(electron_rate_per_jy_infinite), dtype=dtype)
        )

        weighted_response = response * weights
        node_rates = jy_to_photons_per_nm_per_m2(1.0, nodes) * weighted_response
        # Sum and divide on rates relative to the largest, so a response near the
        # top of the range keeps a finite fraction and gain.
        peak = jnp.max(node_rates)
        exponent = jnp.where(peak > 0, jnp.frexp(jnp.where(peak > 0, peak, 1))[1], 0)
        relative = jnp.ldexp(node_rates, -exponent)
        total = jnp.sum(relative)
        in_aperture = jnp.sum(relative * fractions)
        rate = encircled * infinite_rate
        return cls(
            band=band,
            aperture=aperture,
            electron_rate_per_jy=rate,
            encircled_fraction=encircled,
            reference_node_rates=node_rates,
            reference_fraction=in_aperture / total,
            node_gain=rate * (jnp.ldexp(weighted_response, -exponent) / in_aperture),
            pixel_solid_angle_sr=area,
            data_unit=None if k is None else data_unit,
            data_per_electron_rate=k,
            provenance=tuple(provenance),
            built_at=_zero_point_stamps(band, stamp_nodes, path),
            gain_e_per_dn=None
            if gain is None
            else jnp.asarray(as_float_leaf(gain), dtype=dtype),
            readout=readout,
        )

    def require_gain(self, gain: ArrayLike, readout: str | None = None) -> None:
        """Refuse a live gain or readout that differs from the stamped one.

        The data conversion holds the header gain. Electrons per data count
        that changed since the calibration would leave the electron yield of
        a data image stale, so a caller that uses a live gain checks it here.

        Args:
            gain: Live electrons per data count, a concrete scalar.
            readout: Live readout configuration; not compared when None.

        Raises:
            ValueError: If the zero point stamps no gain, or the gain is not a
                concrete scalar.
            StampMismatchError: If the gain or the readout differs.
        """
        if self.gain_e_per_dn is None:
            raise ValueError("zero point stamps no gain: it has no header calibration")
        _require_scalar("gain", gain)
        if is_traced(gain) or is_traced(self.gain_e_per_dn):
            raise ValueError("the gain check needs concrete values")
        stamped = float(self.gain_e_per_dn)
        if not np.isclose(
            float(gain),
            stamped,
            rtol=64 * np.finfo(self.gain_e_per_dn.dtype).eps,
            atol=0,
        ):
            raise StampMismatchError(
                f"live gain {float(gain)} e/DN differs from the zero point's "
                f"{stamped} e/DN"
            )
        if readout is not None and readout != self.readout:
            raise StampMismatchError(
                f"live readout {readout!r} differs from the zero point's "
                f"{self.readout!r}"
            )

    def with_reference_fraction(self, reference_fraction: ArrayLike) -> ZeroPoint:
        """Re-express the node gains for a live reference fraction.

        The build divides the throughput of its own reference fractions out of
        the gains. This divides that factor back out and the throughput of a
        live configuration in instead:
        ``G_k = node_gain_k * reference_fraction / t_ref``. The nominal
        fraction cancels, so ``t_ref`` may be traced (for example a
        differentiable stop placement) and the throughput is divided out
        exactly once. Applying it twice is the same as applying the last
        value alone.

        Args:
            reference_fraction: Reference-spectrum-weighted fraction of the
                reference photons that survive the optical path of the
                configuration, a scalar in (0, 1]. A value above one by no more
                than the rounding of a sum of fractions is clipped to one.

        Returns:
            Zero point with rescaled node gains whose ``reference_fraction``
            is the supplied value. Every other field is unchanged.

        Raises:
            ValueError: If the calibration aperture is not infinite, or the
                value is not a scalar in (0, 1].
        """
        if self.aperture.kind != "infinite":
            raise ValueError(
                "a live reference fraction replaces the throughput of the whole "
                "pupil, so it needs an infinite-aperture calibration; a "
                f"{self.aperture.kind} aperture of encircled fraction "
                "would leave the prediction low by that fraction"
            )
        _require_scalar("reference_fraction", reference_fraction)
        fraction = jnp.asarray(
            as_float_leaf(reference_fraction), dtype=self.node_gain.dtype
        )
        tol = REFERENCE_FRACTION_ULPS * float(np.finfo(fraction.dtype).eps)
        require_range("reference_fraction", fraction, 0.0, 1.0 + tol, open_low=True)
        fraction = jnp.minimum(fraction, 1.0)
        return replace(
            self,
            node_gain=self.node_gain * (self.reference_fraction / fraction),
            reference_fraction=fraction,
        )

    def from_data(self, image: Image, plane: str = "image") -> Image:
        """Convert a surface-brightness image or its uncertainty to electron rates.

        The power of the conversion factor is chosen from ``plane``; the unit
        string of ``image`` is checked against the unit derived from it and is
        never parsed.

        Args:
            image: Image with density measure per steradian, holding the data
                quantity, its variance or its standard deviation.
            plane: What the values are, a member of
                ``optixstuff.PLANE_QUANTITIES``.

        Returns:
            Image of electron rates per pixel or their corresponding uncertainty.

        Raises:
            ValueError: If the data calibration, image measure, plane or unit
                is missing or incompatible.
        """
        k = self.data_per_electron_rate
        if self.data_unit is None:
            raise ValueError("zero point has no data calibration")
        if image.measure != Measure.density("sr"):
            raise ValueError("data image must have measure Measure.density('sr')")
        power = plane_power(plane)
        unit = self.data_unit.removesuffix("/sr")
        expected = plane_unit(unit, plane)
        if image.quantity != expected:
            raise ValueError(
                f"data image quantity must be {expected!r} for plane {plane!r}"
            )
        return replace(
            image,
            data=image.data / k**power,
            measure=Measure.integral(),
            quantity=plane_unit("electron/s", plane),
        )

    def conversion_digest(self) -> str:
        """Digest the value of the data conversion, which ``built_at`` omits.

        Two zero points built from one reference with different gains carry
        the same ``built_at``; this digest tells them apart.

        Returns:
            A typed digest of ``data_unit``, ``data_per_electron_rate`` and the
            stamped gain and readout, or ``UNKNOWN`` when a value is traced.
        """
        return stamp_tree(
            (
                self.data_unit,
                self.data_per_electron_rate,
                self.gain_e_per_dn,
                self.readout,
            ),
            label="conversion",
        )

    def to_data(self, rate_e_per_s: ArrayLike) -> Array:
        """Convert electron/s per pixel to surface brightness for reports and figures.

        Args:
            rate_e_per_s: Electron rate per pixel.

        Returns:
            Surface brightness in the stored data unit.

        Raises:
            ValueError: If the record has no data calibration.
        """
        if self.data_per_electron_rate is None:
            raise ValueError("zero point has no data calibration")
        return jnp.asarray(rate_e_per_s) * self.data_per_electron_rate


def check_zero_point(
    zero_point: ZeroPoint,
    quadrature: Quadrature,
    response: ArrayLike,
    path: str | Digest,
    *,
    path_weights: ArrayLike | None = None,
) -> tuple[str, ...]:
    """Check that the band, nodes, relative response and path share a calibration.

    Args:
        zero_point: Calibration built for the reference path.
        quadrature: Current plain quadrature containing the calibrated band.
        response: Relative response of the current band at its nodes, shape (Q,).
        path: Current optical path identifier or digest. Empty means unknown.
        path_weights: Optional weights currently used by the path, shape (Q,).

    Returns:
        Build stamp labels that could not be verified.

    Raises:
        ValueError: If the calibrated band is absent from the quadrature.
        StampMismatchError: If a known stamp, relative response or path weight differs.
    """
    band = zero_point.band
    if band not in quadrature.bands:
        raise ValueError(f"zero point band {band!r} is absent from the quadrature")
    row = quadrature.bands.index(band)
    nodes = quadrature.nodes_nm[row]
    weights = np.asarray(quadrature.weights_nm[row])
    unverified = check_stamps(
        zero_point.built_at, _zero_point_stamps(band, nodes, path), what="zero point"
    )
    rtol = 64 * np.finfo(zero_point.reference_node_rates.dtype).eps
    stored = np.asarray(zero_point.reference_node_rates, dtype=np.float64)
    response = np.asarray(response, dtype=np.float64)
    if response.shape != nodes.shape or response.shape != stored.shape:
        raise StampMismatchError(f"zero point response must have shape {stored.shape}")
    if not np.all(np.isfinite(response) & (response > 0)):
        raise StampMismatchError("zero point response must be positive and finite")
    current = jy_to_photons_per_nm_per_m2(1.0, np.asarray(nodes, dtype=np.float64)) * (
        (response / response.max()) * weights
    )
    stored = stored / stored.max()
    total = current.sum()
    if (
        not isfinite(total)
        or total <= 0
        or not np.allclose(current / total, stored / stored.sum(), rtol=rtol, atol=0)
    ):
        raise StampMismatchError("relative response does not match the zero point")
    if path_weights is not None:
        path_weights = np.asarray(path_weights)
        if path_weights.shape != weights.shape or not np.allclose(
            path_weights, weights, rtol=rtol, atol=0
        ):
            raise StampMismatchError(
                "path weights differ from the plain quadrature weights; path weights "
                "that hold a source spectrum would count the colour twice"
            )
    return unverified
