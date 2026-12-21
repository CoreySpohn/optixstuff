"""Named source contributions, as photons or electrons, per pixel or per aperture."""

from collections.abc import Sequence
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_leaf, is_traced
from hwoutils.precision import like, promoted_dtype
from jax.typing import ArrayLike
from jaxtyping import Array

from optixstuff._offset import align_band
from optixstuff.spectral import Band, Quadrature
from optixstuff.status import INFEASIBLE_RATE

_COMPONENTS = (
    "planet",
    "star_leakage",
    "local_zodi",
    "exozodi",
    "thermal",
    "field_sources",
)
_CARRIERS = ("photon", "electron")
_FRAMES = ("raw", "detector")


def _strong_rate(value, dtype):
    """Return a strong leaf: floats in the record precision, other kinds kept."""
    kind = jnp.result_type(value)
    if jnp.issubdtype(kind, jnp.inexact):
        return jnp.asarray(value, dtype=dtype)
    return as_leaf(value)


class Rates(eqx.Module):
    """Rates of the additive sources, with their carrier and sampling tagged.

    Four things tell records apart, and all four are read off the record:

    - ``carrier`` (static) is ``"photon"`` before detector yield and
      ``"electron"`` after it.
    - ``frame`` (static) is ``"detector"`` for band-integrated electrons that
      ``SelectedInstrument.detector_frame`` has passed through the installed
      pixel records and pixel response, and ``"raw"`` for every other record,
      including the output of ``AbstractDetector.electrons``. The calculator and
      the detector scores refuse raw electrons when a pixel record or a pixel
      response is installed, which they would otherwise skip. The tag does not
      name the instrument that framed the record: give framed electrons only to
      the instrument that framed them.
    - ``quadrature`` is set for spectral integrands, per nm at its nodes, with
      fields shaped ``(W, Q, *spatial)``. It is None once the bands are
      integrated, and the fields are then shaped ``(W, *spatial)``.
    - ``n_pix`` is None for per-pixel values, where ``spatial`` is ``(ny, nx)``
      or empty for a single pixel. For a weighted aperture it is the sum of the
      weights in detector pixels, scalar or one value per band, and each field
      is the weighted sum over the aperture, usually with empty ``spatial``.

    ``unit`` spells out the result: ``photon/s/nm``, ``photon/s``,
    ``electron/s/nm`` or ``electron/s``, per pixel or per aperture.

    ``variance``, when set, is a second record of the same kind summed with
    the squared weights; its ``n_pix`` is the sum of squared weights. Poisson
    variance of a weighted aperture follows it instead of the mean record.

    ``supported``, when set, is a boolean beside the values with shape
    ``(W, *spatial)``: False marks a read the coronagraph data do not cover.
    The values there are finite zeros, not NaN, so sums and gradients stay
    intact; ``optixstuff.snr`` and ``optixstuff.exposure_time`` turn the flag
    into NaN. None means every read is supported. ``integrate`` and the
    detector's ``electrons`` carry the flag through unchanged.

    ``static_supported``, when set, is the same kind of flag for every product
    except a speckle field: True where the static coronagraph products cover
    the read, whether or not the drift model does. ``supported`` is the strict
    one, so ``supported`` True implies ``static_supported`` True, and a read
    that lacks only the speckle field is ``static_supported & ~supported``.
    None means "not distinguished; read ``supported``". Terminal statistics
    read only ``supported``. The constructor checks the implication on
    concrete arrays (traced arrays are not checked) and refuses
    ``supported=None`` beside a ``static_supported`` with a False entry.

    Scalar sources apply everywhere. Nonscalar sources share the same rank and
    leading axes. A spatial axis may be singleton to repeat along that axis.
    ``bands`` (static) names the leading axis and equals ``quadrature.bands`` for
    spectral records.

    Attributes:
        planet: Planet rate, photon or electron per second (per nm while spectral).
        star_leakage: Residual starlight rate, in the same unit.
        local_zodi: Local zodiacal light rate, in the same unit.
        exozodi: Exozodiacal light rate, in the same unit.
        thermal: Warm-optics thermal emission rate, in the same unit.
        field_sources: Rate of the unbound point sources and the resolved
            galaxies in the field, in the same unit.
        bands: Wavelength bands naming the leading axis.
        carrier: ``"photon"`` before detector yield, ``"electron"`` after it.
        quadrature: Wavelength nodes and weights of spectral records, or None once
            the bands are integrated.
        n_pix: Sum of aperture weights in detector pixels, or None for per-pixel
            values.
        variance: Record summed with squared weights, or None.
        supported: Boolean flag, shape ``(W, *spatial)``, False where the
            coronagraph data do not cover the read, or None when all reads are
            supported.
        static_supported: Boolean flag of the same shape for every product but
            the speckle field, or None when the record does not distinguish.
        status: Int32 scalar with upstream trial status bits.
        frame: ``"detector"`` once the detector frame is applied, else ``"raw"``.

    Every operation that builds a Rates from Rates carries the bitwise or of
    their status words, the nested ``variance`` record included; the
    constructor itself folds the nested word into the outer one. The word is
    an integer leaf: differentiate with ``eqx.filter_grad`` or
    ``eqx.filter_jvp``, which skip it. ``jax.grad`` over a Rates raises
    because an integer leaf cannot be differentiated.

    A Rates describes one trial. Use :class:`optixstuff.Trials` to map its
    construction and reads over named hypotheses. Each call receives one
    scalar status word. Trailing dimensions are intrinsic to that call.
    """

    planet: Array
    star_leakage: Array
    local_zodi: Array
    exozodi: Array
    thermal: Array
    field_sources: Array
    bands: tuple[Band, ...] = eqx.field(static=True)
    carrier: Literal["photon", "electron"] = eqx.field(static=True)
    quadrature: Quadrature | None
    n_pix: Array | None
    variance: "Rates | None"
    supported: Array | None
    static_supported: Array | None
    status: Array
    frame: Literal["raw", "detector"] = eqx.field(static=True)

    def __init__(
        self,
        sampling: Quadrature | Sequence[Band],
        carrier: Literal["photon", "electron"],
        *,
        planet: ArrayLike | None = None,
        star_leakage: ArrayLike | None = None,
        local_zodi: ArrayLike | None = None,
        exozodi: ArrayLike | None = None,
        thermal: ArrayLike | None = None,
        field_sources: ArrayLike | None = None,
        n_pix: ArrayLike | None = None,
        variance: "Rates | None" = None,
        supported: ArrayLike | None = None,
        static_supported: ArrayLike | None = None,
        status: ArrayLike = 0,
        frame: Literal["raw", "detector"] = "raw",
    ):
        """Store rates sampled on a Quadrature (per nm) or integrated over bands.

        Pass the Quadrature for spectral integrands or the bands for
        band-integrated rates; the carrier is always named.

        Args:
            sampling: Quadrature for spectral integrands (per nm at its nodes) or the
                bands of band-integrated rates.
            carrier: ``"photon"`` or ``"electron"``.
            planet: Planet rate in the record's unit; scalar zero when absent.
            star_leakage: Residual starlight rate; scalar zero when absent.
            local_zodi: Local zodiacal light rate; scalar zero when absent.
            exozodi: Exozodiacal light rate; scalar zero when absent.
            thermal: Warm-optics thermal emission rate; scalar zero when absent.
            field_sources: Rate of the unbound point sources and the resolved
                galaxies in the field; scalar zero when absent.
            n_pix: Sum of aperture weights in detector pixels, scalar or one value per
                band; None for per-pixel values.
            variance: Rates of the same kind summed with squared weights; its ``n_pix``
                is the sum of squared weights.
            supported: Boolean flag, False where the coronagraph data do not cover the
                read; None means all reads are supported.
            static_supported: Boolean flag, False where the products other than the
                speckle field do not cover the read; None means not distinguished.
            status: Upstream int32 status word for this trial.
            frame: ``"detector"`` for band-integrated electrons that went through
                ``SelectedInstrument.detector_frame``; ``"raw"`` otherwise.
        """
        if isinstance(sampling, Quadrature):
            self.quadrature = sampling
            self.bands = sampling.bands
        else:
            self.quadrature = None
            self.bands = tuple(sampling)
        self.carrier = carrier
        self.frame = frame
        components = tuple(
            jnp.asarray(value) if isinstance(value, (tuple, list)) else value
            for value in (
                planet,
                star_leakage,
                local_zodi,
                exozodi,
                thermal,
                field_sources,
            )
        )
        refs = components if n_pix is None else (*components, n_pix)
        if self.quadrature is not None:
            refs = (*refs, self.quadrature.weights_nm)
        dtype = promoted_dtype(*refs)
        for name, value in zip(_COMPONENTS, components, strict=True):
            setattr(
                self,
                name,
                jnp.zeros((), dtype) if value is None else _strong_rate(value, dtype),
            )
        self.n_pix = None if n_pix is None else _strong_rate(n_pix, dtype)
        self.variance = variance
        self.status = jnp.asarray(status, dtype=jnp.int32)
        if variance is not None:
            self.status = self.status | variance.status
        self.supported = None if supported is None else jnp.asarray(supported, bool)
        self.static_supported = (
            None if static_supported is None else jnp.asarray(static_supported, bool)
        )

    def __check_init__(self):
        """Require a known carrier, aligned components and a like variance."""
        if self.carrier not in _CARRIERS:
            raise ValueError(f"carrier must be one of {_CARRIERS}")
        if self.frame not in _FRAMES:
            raise ValueError(f"frame must be one of {_FRAMES}")
        if self.frame == "detector" and (self.carrier != "electron" or self.spectral):
            raise ValueError(
                "only band-integrated electron rates can be in the detector frame"
            )
        if self.quadrature is not None and self.quadrature.bands != self.bands:
            raise ValueError("bands must be the quadrature's bands")
        _component_shape(self)
        for name in ("supported", "static_supported"):
            flag = getattr(self, name)
            if flag is not None and flag.ndim and flag.shape[0] != len(self.bands):
                raise ValueError(
                    f"{name} must have one leading entry per band, got {flag.shape}"
                )
        self._check_flags()
        other = self.variance
        if other is not None:
            if other.bands != self.bands:
                raise ValueError("mean and variance rates must have the same bands")
            if other.carrier != self.carrier or other.spectral != self.spectral:
                raise ValueError("mean and variance rates must have the same unit")
            if other.variance is not None:
                raise ValueError("variance rates cannot carry their own variance")
            if other.frame != self.frame:
                raise ValueError("mean and variance rates must share their frame")

    def _check_flags(self):
        """Require ``supported`` to imply ``static_supported`` on concrete flags."""
        strict, static = self.supported, self.static_supported
        if static is None or is_traced(static):
            return
        if strict is None:
            if not np.all(np.asarray(static)):
                raise ValueError(
                    "supported=None beside a static_supported with a False entry"
                )
            return
        if is_traced(strict):
            return
        if np.any(np.asarray(strict) & ~np.asarray(static)):
            raise ValueError("supported is True where static_supported is False")

    def _check_status(self):
        """Refuse mapped records before treating any axis as intrinsic."""
        if self.status.shape != ():
            raise ValueError("status must be a scalar trial word; use Trials.map")

    @staticmethod
    def component_names() -> tuple[str, ...]:
        """Names of additive source terms, in their declared order.

        Returns:
            The source names.
        """
        return _COMPONENTS

    @property
    def spectral(self) -> bool:
        """Whether fields are per-nm integrands at quadrature nodes."""
        return self.quadrature is not None

    @property
    def batch_shape(self) -> tuple[int, ...]:
        """Shape of the status array after a direct ``jax.vmap``.

        This compatibility view cannot identify the axes of any other
        leaf. Use ``Trials.layout`` for mapping.
        """
        return self.status.shape

    @property
    def unit(self) -> str:
        """Unit of every field: carrier per second, per nm while spectral."""
        return f"{self.carrier}/s/nm" if self.spectral else f"{self.carrier}/s"

    @property
    def _leading_shape(self) -> tuple[int, ...]:
        if self.quadrature is None:
            return (len(self.bands),)
        return self.quadrature.nodes_nm.shape

    def total(self) -> Array:
        """Sum the sources, keeping the leading axes if all are scalar.

        Returns:
            Sum over the sources, in the record's unit.

        Raises:
            ValueError: If any component has incompatible axes.
        """
        shape = _component_shape(self)
        return sum(jnp.broadcast_to(getattr(self, name), shape) for name in _COMPONENTS)

    def integrate(self) -> "Rates":
        """Integrate spectral fields over each band, to shape ``(W, *spatial)``.

        Dimensional weights are in nm, so photon/s/nm becomes photon/s.
        Scalar absent terms broadcast to the shape shared by the sources.
        The carrier, frame, ``n_pix`` and both support flags are kept;
        ``variance`` is integrated too.

        Returns:
            Band-integrated Rates of the same carrier.

        Raises:
            ValueError: If the rates are already integrated or components have
                incompatible axes.
        """
        shape = _component_shape(self)
        if self.quadrature is None:
            raise ValueError("rates are already integrated over their bands")
        return Rates(
            self.bands,
            self.carrier,
            n_pix=self.n_pix,
            variance=None if self.variance is None else self.variance.integrate(),
            supported=self.supported,
            static_supported=self.static_supported,
            status=self.status,
            frame=self.frame,
            **_band_components(self, shape),
        )

    def floor(self) -> tuple["Rates", Array]:
        """Floor the total rate of each aperture moment.

        The total is clipped at zero as ``floor_rate`` does, against the frame
        peak of the summed absolute component rates over the spatial axes of
        each band. The result keeps the sampling, carrier, frame, ``n_pix`` and
        support flags. The floored total is a single rate, so it sits in
        ``planet`` and the other sources are absent.

        Returns:
            Rates holding the floored total in ``planet`` (with its variance
            floored the same way), and a boolean that is True where a total is
            below the allowed floor in either moment.

        Raises:
            ValueError: If source components have incompatible axes.
        """
        prepared = prepare_rates(self)
        total, bad = prepared.total, prepared.status != 0
        variance = self.variance
        if variance is not None:
            variance, bad_variance = variance.floor()
            bad = bad | bad_variance
        floored = Rates(
            self.quadrature if self.spectral else self.bands,
            self.carrier,
            planet=total,
            n_pix=self.n_pix,
            variance=variance,
            supported=self.supported,
            static_supported=self.static_supported,
            status=self.status,
            frame=self.frame,
        )
        return floored, bad

    @classmethod
    def zeros(
        cls,
        sampling: Quadrature | Sequence[Band],
        carrier: Literal["photon", "electron"],
        spatial_shape: tuple[int, ...] = (),
        *,
        dtype=None,
    ) -> "Rates":
        """Create zero fields with full shape, leading axes then spatial.

        Args:
            sampling: Quadrature or bands, as for the constructor.
            carrier: ``"photon"`` or ``"electron"``.
            spatial_shape: Trailing spatial shape; empty for a single pixel or aperture.
            dtype: Dtype of the zero fields. Defaults to the quadrature's dtype
                for spectral rates and construction precision for integrated rates.

        Returns:
            Rates with zero fields of shape ``(*leading, *spatial_shape)``.
        """
        empty = cls(sampling, carrier)
        if dtype is None and empty.quadrature is not None:
            dtype = empty.quadrature.weights_nm.dtype
        zero = jnp.zeros((*empty._leading_shape, *spatial_shape), dtype=dtype)
        return cls(sampling, carrier, **dict.fromkeys(_COMPONENTS, zero))


def _in_frame(rates: Rates, frame: Literal["raw", "detector"]) -> Rates:
    """Rebuild a record and its variance record with a new frame tag.

    The tag is static, so it cannot be replaced as a leaf. The constructor
    builds the new structure, and the original leaves are put back in it, so
    no value or dtype changes.

    Args:
        rates: Record to retag.
        frame: The new frame.

    Returns:
        The same values under the new tag.
    """
    rates._check_status()
    retagged = Rates(
        rates.quadrature if rates.spectral else rates.bands,
        rates.carrier,
        n_pix=rates.n_pix,
        variance=None if rates.variance is None else _in_frame(rates.variance, frame),
        supported=rates.supported,
        static_supported=rates.static_supported,
        status=rates.status,
        frame=frame,
        **{name: getattr(rates, name) for name in _COMPONENTS},
    )
    return jax.tree_util.tree_unflatten(
        jax.tree_util.tree_structure(retagged), jax.tree_util.tree_leaves(rates)
    )


def _component_shape(rates: Rates) -> tuple[int, ...]:
    """Return the common shape for a record's named sources.

    Args:
        rates: Record whose components may be scalar or spatially aligned.

    Returns:
        Leading sampling axes followed by the largest size on each spatial axis.

    Raises:
        ValueError: If a nonscalar component omits an axis, differs from the
            leading shape, or has a spatial size other than one or the largest.
    """
    rates._check_status()
    leading = rates._leading_shape
    shapes = {name: jnp.shape(getattr(rates, name)) for name in _COMPONENTS}
    rank = max(len(leading), *(len(shape) for shape in shapes.values()))
    full_shapes = [shape for shape in shapes.values() if len(shape) == rank]
    # A length of one broadcasts, so it never sets the axis length; an empty
    # axis (length zero) does.
    spatial = tuple(
        max({shape[axis] for shape in full_shapes} - {1}, default=1)
        for axis in range(len(leading), rank)
    )

    for name, shape in shapes.items():
        if not shape:
            continue
        if len(shape) != rank or shape[: len(leading)] != leading:
            raise ValueError(
                f"{name} has shape {shape}, expected rank {rank} "
                f"with leading shape {leading}"
            )
        tail = shape[len(leading) :]
        if any(n not in (1, size) for n, size in zip(tail, spatial, strict=True)):
            raise ValueError(
                f"{name} has shape {shape}, expected spatial axes "
                f"of length one or the matching length in {spatial}"
            )
    return leading + spatial


def _band_components(rates: Rates, shape, node_yield=None):
    """Integrate at each source's spatial size before broadcasting to the band image."""
    w, q, *spatial = shape
    compact = (w, q) + (1,) * len(spatial)
    if node_yield is not None:
        node_yield = jnp.reshape(node_yield, compact)
    components = {}
    for name in _COMPONENTS:
        value = getattr(rates, name)
        if jnp.ndim(value) == 0:
            value = jnp.broadcast_to(value, compact)
        if node_yield is not None:
            value = node_yield * value
        band = rates.quadrature.integrate(value)
        components[name] = jnp.broadcast_to(band, (w, *spatial))
    return components


RATE_FLOOR_RTOL = 1e-4
"""Largest negative rate, relative to the frame peak, that is drawn as zero."""


def rate_below_floor(rate: ArrayLike, scale: ArrayLike) -> Array:
    """Test the detector's negative-rate domain in the operands' precision.

    Args:
        rate: Total rate, any shape.
        scale: Frame peak of the summed absolute component rates, broadcast
            against the rate.

    Returns:
        True where the rate is more negative than the allowed fraction of the peak.
    """
    rate, scale = jnp.asarray(rate), jnp.asarray(scale)
    dtype = jnp.promote_types(jnp.result_type(rate, scale), jnp.float32)
    rate, scale = rate.astype(dtype), scale.astype(dtype)
    return rate < -RATE_FLOOR_RTOL * scale


def floor_rate(rate: ArrayLike, scale: ArrayLike) -> tuple[Array, Array]:
    """Clip a rate at zero and flag a value too negative to be integration error.

    A band rate is a sum of node values, and a node value may be negative
    without harm: a reconstruction or a source reduction rings, and the total
    of a well-resolved band stays within its integration error of the truth. A
    negative total within ``RATE_FLOOR_RTOL`` of ``scale`` is that error and is
    returned as zero. A more negative total means the band rule under-resolves
    the scene; it is flagged, and also returned as zero.

    ``scale`` is the largest summed absolute component rate of the frame (for a
    scalar read, that read's own sum), so the tolerance is the per-pixel
    accuracy the stack claims, 1e-4 of the frame peak. The detector draws raise
    on a flagged rate and ``log_prob`` scores it as ``-inf``.

    Args:
        rate: Total rate, any shape.
        scale: Frame peak of the summed absolute component rates, broadcast
            against ``rate``.

    Returns:
        The rate clipped at zero, and a boolean that is True where the rate is
        below ``-RATE_FLOOR_RTOL * scale``.
    """
    rate = jnp.asarray(rate)
    bad = rate_below_floor(rate, scale)
    # A where, not a maximum: the gradient at a rate of exactly zero is one.
    return jnp.where(rate < 0, jnp.zeros_like(rate), rate), bad


def _rate_status(bad):
    """Encode an infeasible-rate predicate as int32."""
    return jnp.where(bad, jnp.int32(INFEASIBLE_RATE), jnp.int32(0))


class PreparedRates(eqx.Module):
    """Detector inputs before charge transport, in the units of the rates.

    Attributes:
        total: Safe nonnegative sum, zero outside input support.
        raw_total: Unclipped sum for algebraic moments.
        scale: Peak absolute component sum per band, with singleton spatial axes.
        active: Required inputs with unit clipping derivative.
        status: Per-input int32 failure bits before transport.
    """

    total: Array
    raw_total: Array
    scale: Array
    active: Array
    status: Array


def prepare_rates(
    rates: Rates, *, scored=None, input_support=None, dtype=None
) -> PreparedRates:
    """Sum components and apply the relative floor on required inputs.

    Args:
        rates: Source contributions with band first.
        scored: Boolean output mask defining the target shape, default all.
        input_support: Boolean required inputs, default the scored pixels.
            Coupled detectors supply the inverse footprint of the output mask.
        dtype: Minimum precision of the sum, default float32.

    Returns:
        Prepared sums and input status. Unused components are masked before
        summation. Missing model coverage fails a hidden required input.
    """
    shape = _component_shape(rates)
    if scored is not None:
        scored = jnp.asarray(scored)
        if scored.dtype != jnp.bool_ or scored.shape[:1] != shape[:1]:
            raise ValueError("scored must be a boolean mask with one entry per band")
        shape = scored.shape
    required = scored if input_support is None else jnp.asarray(input_support)
    if required is not None and (
        required.shape != shape or required.dtype != jnp.bool_
    ):
        raise ValueError("input_support must be boolean and match the target shape")
    components = tuple(getattr(rates, name) for name in _COMPONENTS)
    dtype = jnp.result_type(*components, jnp.float32 if dtype is None else dtype)
    covered = rates.supported if input_support is not None else None
    return _prepare_components(
        components,
        shape,
        dtype,
        required,
        scored if covered is not None else None,
        covered,
    )


@eqx.filter_jit
def _prepare_components(values, shape, dtype, required, scored, covered):
    """Fuse the per-image operations without specializing on band metadata."""
    ndim = len(shape)
    components = []
    precision = jnp.zeros((), dtype=dtype)
    for value in values:
        value = align_band(like(value, precision), ndim)
        value = jnp.broadcast_to(value, shape)
        components.append(
            value
            if required is None
            else jnp.where(required, value, jnp.zeros_like(value))
        )
    total = sum(components)
    magnitude = sum(jnp.abs(component) for component in components)
    finite = jnp.isfinite(total) & jnp.isfinite(magnitude)
    magnitude = jnp.where(finite, magnitude, jnp.zeros_like(magnitude))
    spatial = tuple(range(1, ndim))
    scale = jnp.max(magnitude, axis=spatial, keepdims=True, initial=0)
    safe = jnp.where(finite, total, jnp.zeros_like(total))
    clipped, below = floor_rate(safe, scale)
    bad = below | ~finite
    active = finite & (safe >= 0)
    if required is not None:
        active &= required
        # The image likelihood checks coverage at the scored pixels under
        # its declared speckle policy. It cannot see hidden charge inputs.
        if covered is not None:
            covered = align_band(covered, ndim)
            missing = required & ~jnp.broadcast_to(covered, shape)
            if scored is not None:
                missing &= ~scored
            bad |= missing
            active &= ~missing
            clipped = jnp.where(missing, 0.0, clipped)
    return PreparedRates(clipped, total, scale, active, _rate_status(bad))


def finish_status(prepared, law_status, scored, upstream) -> tuple[Array, Array]:
    """Combine rate and law failures for one scored experiment.

    Args:
        prepared: PreparedRates for pointwise inputs, or rate bits already
            transported to output pixels by a coupled detector.
        law_status: Int32 failure bits at the output pixels.
        scored: Boolean output mask.
        upstream: Scalar trial status before detector evaluation.

    Returns:
        Usable output mask (empty on any failure) and scalar int32 status.
    """
    bits = prepared.status if isinstance(prepared, PreparedRates) else prepared
    return _finish_status(bits, law_status, scored, upstream)


@jax.jit
def _finish_status(bits, law_status, scored, upstream):
    """Reduce only the status arrays, independent of rate and moment layouts."""
    failures = jnp.where(scored, bits | law_status, 0).astype(jnp.int32)
    word = jnp.asarray(upstream, jnp.int32) | jnp.bitwise_or.reduce(failures, axis=None)
    return scored & (word == 0), word


def diagonal_slopes(moments, rate: Array, *, has_aux: bool = False):
    """Evaluate pointwise moments and their per-input derivatives together.

    Args:
        moments: Pointwise law. For coupled pixels pass the charge law before
            transport, since an all-ones tangent sums off-diagonal terms.
        rate: Input intensity in the units expected by the law.
        has_aux: Whether the law also returns nondifferentiated diagnostics.

    Returns:
        Values and slopes, followed by diagnostics when requested.
    """
    return jax.jvp(moments, (rate,), (jnp.ones_like(rate),), has_aux=has_aux)
