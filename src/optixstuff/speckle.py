"""Time-varying stellar leakage excess on explicit focal-plane grids.

The deterministic coronagraph supplies the nominal leakage floor. Speckle
Images contain only the excess over that floor, as per-pixel fractions of
unocculted stellar flux; coherent interference can make the excess negative.
"""

import abc
import math
from dataclasses import replace
from typing import ClassVar, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from equinox import AbstractVar
from hwoutils.epoch import Epoch, elapsed_seconds
from hwoutils.interpolation import interp_linear
from hwoutils.leaves import (
    as_complex_leaf,
    as_float_leaf,
    is_concrete,
    optional,
    require_range,
)
from hwoutils.precision import like, promoted_dtype
from jax.typing import ArrayLike
from jaxtyping import Array

from optixstuff.grids import Image, Measure, PixelGrid
from optixstuff.linear_remainder import LinearRemainder, _command
from optixstuff.spectral import Quadrature, same_wavelength, within_band
from optixstuff.status import NO_LINEAR_BOUND, NONFINITE, OUT_OF_LINEAR_RANGE


def spectral_axis_names(ndim: int) -> tuple[str, ...]:
    """Name wavelength dimensions preceding time, row and column.

    Args:
        ndim: Rank of the wavelength array.

    Returns:
        Wavelength, band and quadrature, or indexed wavelength labels.
    """
    if ndim < 0:
        raise ValueError("wavelength rank cannot be negative")
    if ndim == 2:
        return ("band", "quadrature")
    if ndim == 1:
        return ("wavelength",)
    return tuple(f"wavelength_{i}" for i in range(ndim))


class FocalResponse(eqx.Module):
    """Complex amplitude densities and their certified linear response.

    Attributes:
        e_nom: Nominal amplitude (L, Y, X) in sqrt(photons / grid area).
        G: Derivatives (L, M, Y, X) per physical command unit.
        grid: Sampling geometry of the amplitude densities.
        input_energy: Incident photon counts (L,).
        wavelengths_nm: Wavelengths of the L planes, in increasing order.
        wavelength_law: One plane with OPD or amplitude scaling, or None
            for a table certified only at its own nodes.
        remainder: Analytic proof, or None for an unverified prediction.
        tolerance: Maximum relative field error, default zero.
        exact_node: Whether a table slice was evaluated at an original node.
        source_nodes_nm: Original wavelengths retained by a table slice.
    """

    e_nom: Array = eqx.field(converter=as_complex_leaf)
    G: Array = eqx.field(converter=as_complex_leaf)
    grid: PixelGrid
    input_energy: Array = eqx.field(converter=as_float_leaf)
    wavelengths_nm: Array | None = eqx.field(converter=optional(as_float_leaf))
    wavelength_law: Literal["opd", "amplitude"] | None = eqx.field(
        static=True, kw_only=True
    )
    remainder: LinearRemainder | None = eqx.field(default=None, kw_only=True)
    tolerance: Array | None = eqx.field(
        default=None, kw_only=True, converter=optional(as_float_leaf)
    )
    exact_node: Array = eqx.field(default=True, kw_only=True, converter=jnp.asarray)
    _legacy_layout: bool = eqx.field(static=True, kw_only=True, default=False)
    source_nodes_nm: Array | None = eqx.field(
        default=None, kw_only=True, converter=optional(as_float_leaf)
    )

    def __init__(
        self,
        e_nom,
        G,
        grid,
        input_energy,
        reference_wavelength_nm=None,
        *,
        wavelength_law,
        wavelengths_nm=None,
        remainder=None,
        tolerance=None,
        exact_node=True,
        source_nodes_nm=None,
        wavelength_nodes_nm=None,
        sampled_wavelength_nm=None,
        _legacy_layout=False,
    ):
        """Build a response with one leading plane per wavelength.

        Args:
            e_nom: Complex nominal density (L, Y, X).
            G: Complex sensitivities (L, M, Y, X).
            grid: Focal sampling geometry.
            input_energy: Positive reference energy per plane.
            reference_wavelength_nm: Legacy scalar reference or wavelength vector.
            wavelength_law: OPD, amplitude, or None for measured nodes.
            wavelengths_nm: Increasing wavelength vector (L,).
            remainder: Optional certificate for the command basis.
            tolerance: Allowed normalized field error.
            exact_node: Scalar flag certifying a slice at a stored node.
            source_nodes_nm: Original table nodes for a slice.
            wavelength_nodes_nm: Legacy spelling of the table nodes.
            sampled_wavelength_nm: Legacy table slice selector.
            _legacy_layout: Preserve the original layout on record replacement.
        """
        self.e_nom = e_nom
        self.G = G
        self.grid = grid
        self.wavelength_law = wavelength_law
        self.remainder = remainder
        self.tolerance = tolerance
        if reference_wavelength_nm is not None and np.ndim(reference_wavelength_nm):
            if wavelengths_nm is not None:
                raise ValueError("give wavelengths_nm once")
            wavelengths_nm, reference_wavelength_nm = reference_wavelength_nm, None
        # The old scalar-reference constructor has two consumers that inspect
        # ranks. Only that spelling may omit the plane axis or table labels.
        legacy = _legacy_layout or reference_wavelength_nm is not None
        self._legacy_layout = legacy
        if reference_wavelength_nm is not None:
            if grid.frame is not None and is_concrete(reference_wavelength_nm):
                if float(reference_wavelength_nm) != grid.frame.reference_wavelength_nm:
                    raise ValueError("reference_wavelength_nm must match grid.frame")
            if wavelengths_nm is None and wavelength_law is not None:
                wavelengths_nm = jnp.atleast_1d(
                    like(reference_wavelength_nm, as_complex_leaf(e_nom))
                )
        if wavelength_nodes_nm is not None:
            if np.ndim(e_nom) == 2:
                source_nodes_nm = wavelength_nodes_nm
                if sampled_wavelength_nm is None and np.size(wavelength_nodes_nm) > 1:
                    raise ValueError("a table slice requires a sampled wavelength")
            else:
                wavelengths_nm = wavelength_nodes_nm
        if sampled_wavelength_nm is not None:
            if not legacy or np.ndim(sampled_wavelength_nm) or np.ndim(e_nom) != 2:
                raise ValueError("sampled_wavelength_nm requires a single plane")
            exact_node = jnp.asarray(
                jnp.isfinite(sampled_wavelength_nm), dtype=jnp.bool_
            )
            if source_nodes_nm is None:
                source_nodes_nm = wavelengths_nm
            # A legacy non-node carries no query. Its finite placeholder
            # cannot certify a sample because exact_node is false.
            fallback = grid.frame.reference_wavelength_nm if grid.frame else 1.0
            wavelengths_nm = jnp.atleast_1d(
                jnp.where(exact_node, sampled_wavelength_nm, fallback)
            )
        if (
            legacy
            and wavelengths_nm is not None
            and np.ndim(e_nom) == 3
            and np.ndim(input_energy) == 0
        ):
            input_energy = jnp.broadcast_to(
                as_float_leaf(input_energy), np.shape(e_nom)[:1]
            )
        self.input_energy = input_energy
        self.wavelengths_nm = wavelengths_nm
        self.source_nodes_nm = source_nodes_nm
        self.exact_node = exact_node

    @property
    def reference_wavelength_nm(self):
        """Use wavelengths_nm[0] for the analytic reference."""
        if self.wavelength_law is not None:
            return self.wavelengths_nm[0]
        return self.grid.frame.reference_wavelength_nm

    @property
    def wavelength_nodes_nm(self):
        """Use wavelengths_nm for a table and source_nodes_nm for a slice."""
        if self.source_nodes_nm is not None:
            return self.source_nodes_nm
        return self.wavelengths_nm if self.wavelength_law is None else None

    def __check_init__(self):
        """Validate spatial, spectral and mode axes before tracing."""
        ranks = (2, 3) if self._legacy_layout else (3,)
        if self.e_nom.ndim not in ranks or self.e_nom.shape[-2:] != self.grid.shape:
            raise ValueError("e_nom must have shape (L, Y, X) on grid")
        planes = self.e_nom.shape[:-2]
        if (
            self.G.ndim != self.e_nom.ndim + 1
            or self.G.shape[:-3] != planes
            or self.G.shape[-2:] != self.grid.shape
        ):
            raise ValueError("G must have shape (L, M, Y, X) on grid")
        require_range("input_energy", self.input_energy, 0.0, open_low=True)
        if self.input_energy.shape != planes and (
            self.wavelengths_nm is not None or self.input_energy.ndim
        ):
            raise ValueError("input_energy must match the wavelength axis")
        law = self.wavelength_law
        if law not in (None, "opd", "amplitude") or (not planes and law is None):
            raise ValueError(
                'pass wavelength_law="opd" or "amplitude" for an analytic response'
            )
        if law is not None and planes and planes != (1,):
            raise ValueError("pass wavelength_law=None for a table")
        nodes = self.wavelengths_nm
        if nodes is None:
            if not self._legacy_layout or law is not None or self.remainder is not None:
                raise ValueError("wavelengths_nm required for a certified response")
        else:
            if nodes.shape != (planes or (1,)) or not nodes.size:
                raise ValueError("wavelengths_nm must have one entry per plane")
            require_range("wavelengths_nm", nodes, 0, open_low=True)
            if is_concrete(nodes) and np.any(np.diff(np.asarray(nodes)) <= 0):
                raise ValueError("wavelengths_nm must increase strictly")
            if (
                law is not None
                and not self._legacy_layout
                and self.source_nodes_nm is None
                and self.grid.frame is not None
                and is_concrete(nodes)
            ):
                reference = np.asarray(
                    self.grid.frame.reference_wavelength_nm, dtype=nodes.dtype
                )
                if np.asarray(nodes)[0] != reference:
                    raise ValueError("analytic reference must match grid.frame")
        if self.exact_node.shape or self.exact_node.dtype != jnp.bool_:
            raise ValueError("exact_node must be a scalar boolean")
        if self.source_nodes_nm is not None:
            if self.source_nodes_nm.ndim != 1 or not self.source_nodes_nm.size:
                raise ValueError("source_nodes_nm must be a nonempty vector")
            require_range("source_nodes_nm", self.source_nodes_nm, 0, open_low=True)
        if self.remainder is not None:
            if not isinstance(self.remainder, LinearRemainder):
                raise TypeError("remainder must be a LinearRemainder or None")
            if self.remainder.scale.shape != (self.G.shape[-3],):
                raise ValueError("remainder scale must match G modes")
        if self.tolerance is not None:
            if self.tolerance.ndim:
                raise ValueError("tolerance must be scalar")
            require_range("tolerance", self.tolerance, 0)

    def wavelength_status(self, wavelength_nm: ArrayLike) -> Array:
        """Check the wavelengths of use against the range of the record.

        A wavelength must lie inside the record's domain, match a node if
        nodes are present, and match the sampled wavelength for a slice.
        An interpolated slice is never certified. Nodes, samples, and domain
        endpoints match at separations below the spectral merge tolerance
        (four float32 ULPs at the larger magnitude, floored at 1e-9 nm).
        Domain edges use float32 coordinates. Nodes and slices retain the
        promoted precision of the two operands. An OPD
        law also requires its reference wavelength to lie inside the domain.

        Args:
            wavelength_nm: Requested wavelengths in nm, with any shape.

        Returns:
            Int32 word per wavelength: zero in range, NONFINITE for a
            nonfinite wavelength, NO_LINEAR_BOUND everywhere for a response
            with no record or with a record that is neither exact nor
            bounded, else OUT_OF_LINEAR_RANGE outside the record.
        """
        wavelength = as_float_leaf(jnp.asarray(wavelength_nm))
        finite = jnp.isfinite(wavelength)
        if self.remainder is None or not (
            self.remainder.exact or self.remainder.bounded
        ):
            return jnp.where(finite, jnp.int32(NO_LINEAR_BOUND), jnp.int32(NONFINITE))
        low, high = self.remainder.wavelength_domain_nm
        inside = within_band(wavelength, low, high, xp=jnp)
        if self.wavelength_nodes_nm is not None:
            inside &= jnp.any(
                same_wavelength(
                    wavelength[..., None], self.wavelength_nodes_nm, xp=jnp
                ),
                axis=-1,
            )
        if self.wavelength_law == "opd":
            inside &= within_band(self.reference_wavelength_nm, low, high, xp=jnp)
        if self.source_nodes_nm is not None:
            inside &= same_wavelength(wavelength, self.wavelengths_nm[0], xp=jnp)
        inside &= self.exact_node
        word = jnp.where(inside, jnp.int32(0), jnp.int32(OUT_OF_LINEAR_RANGE))
        return jnp.where(finite, word, jnp.int32(NONFINITE))

    def command_status(self, eps: ArrayLike) -> Array:
        """Check command displacements against the record and the tolerance.

        Args:
            eps: Physical coefficients of ``G``, shape ``(..., m)``.

        Returns:
            Int32 word per displacement, shape ``(...)``: NONFINITE where a
            coefficient or the tolerance is not finite; else NO_LINEAR_BOUND
            with no record or with a record that is neither exact nor
            bounded; else OUT_OF_LINEAR_RANGE for excessive error.
        """
        eps = _command(eps, self.G.shape[-3])
        if self.remainder is None:
            finite = jnp.all(jnp.isfinite(eps), axis=-1)
            return jnp.where(finite, jnp.int32(NO_LINEAR_BOUND), jnp.int32(NONFINITE))
        return self.remainder.status(
            eps, 0 if self.tolerance is None else self.tolerance
        )

    def increment(self, eps: ArrayLike) -> Array:
        """Contract real commands into unchecked amplitude increments.

        Args:
            eps: Real deviations (..., M) from the command center.

        Returns:
            Complex amplitude density increments (..., L, Y, X).
        """
        eps = _command(eps, self.G.shape[-3])
        modes = self.G if self.G.ndim == 4 else self.G[None]
        return jnp.einsum("...m,lmyx->...lyx", eps, modes)

    def at_wavelength(self, wavelength_nm: ArrayLike) -> "FocalResponse":
        """Interpolate complex table densities and energy at one wavelength.

        Args:
            wavelength_nm: Scalar query in nm. Numerical endpoints clamp.

        Returns:
            One plane retaining the original node identity. Only an exact hit
            on the input table retains certification.
        """
        if self.wavelength_law is not None or self.wavelengths_nm is None:
            raise ValueError("require a table with wavelength nodes")
        wave = as_float_leaf(wavelength_nm)
        if wave.ndim:
            raise ValueError("select one wavelength")
        nodes = self.wavelengths_nm
        # Test before narrowing: a midpoint can round onto a stored node.
        matches = wave == nodes
        hit = jnp.any(matches)
        index = jnp.argmax(matches)

        def read(values):
            interpolated = interp_linear(
                wave[None], nodes, values, axis=0, tail="clamp"
            ).astype(values.dtype)
            return jnp.where(hit, values[index][None], interpolated)

        return replace(
            self,
            e_nom=read(self.e_nom),
            G=read(self.G),
            input_energy=read(self.input_energy),
            wavelengths_nm=wave[None].astype(nodes.dtype),
            source_nodes_nm=self.wavelength_nodes_nm,
            exact_node=self.exact_node & hit,
        )

    def field(self, eps: ArrayLike, *, wavelength_nm=None) -> tuple[Array, Array]:
        """Return the predicted density and validity word per command and plane.

        Args:
            eps: Real floating deviations (..., M) from the expansion center.
            wavelength_nm: Optional scalar query. Omit to read all stored planes.

        Returns:
            Complex field (..., L, Y, X) and int32 status (..., L).
        """
        eps = _command(eps, self.G.shape[-3])
        if self.wavelengths_nm is None:
            raise ValueError("field requires recorded wavelengths_nm")
        wave = self.wavelengths_nm
        response = self
        if wavelength_nm is not None:
            query = as_float_leaf(wavelength_nm)
            if query.ndim:
                raise ValueError("select one wavelength")
            wave = query[None]
            if self.wavelength_law is None:
                response = self.at_wavelength(
                    jnp.where(
                        jnp.isfinite(query) & (query > 0), query, wave.dtype.type(1)
                    )
                )
        nominal = response.e_nom.reshape((-1, *self.grid.shape))
        modes = response.G if response.G.ndim == 4 else response.G[None]
        valid = jnp.isfinite(nominal) & jnp.all(jnp.isfinite(modes), axis=1)
        energy = jnp.atleast_1d(response.input_energy)
        valid &= (jnp.isfinite(energy) & (energy > 0))[:, None, None]
        finite = jnp.all(jnp.isfinite(eps), axis=-1)
        clean = eqx.tree_at(
            lambda r: r.G, response, jnp.where(jnp.isfinite(response.G), response.G, 0)
        )
        delta = clean.increment(jnp.where(finite[..., None], eps, 0))
        if self.wavelength_law == "opd":
            scale = _sensitivity_scale(self, jnp.where(wave > 0, wave, 1))
            delta *= scale[:, None, None]
        value = jnp.where(valid, nominal, 0) + delta
        valid &= (
            jnp.isfinite(value)
            & finite[..., None, None, None]
            & (jnp.isfinite(wave) & (wave > 0))[:, None, None]
        )
        status = response.wavelength_status(wave) | self.command_status(eps)[..., None]
        status |= jnp.where(
            jnp.all(valid, axis=(-2, -1)), jnp.int32(0), jnp.int32(NONFINITE)
        )
        return jnp.where(valid, value, 0), status

    def rescaled(
        self, *, grid=None, input_energy=None, tolerance=None
    ) -> "FocalResponse":
        """Change the pixel or energy reference without spatial resampling.

        Args:
            grid: Same samples and frame, with an optional uniform pitch change.
            input_energy: New positive incident energies per plane.
            tolerance: Fresh relative amplitude tolerance, default zero.

        Returns:
            A response with an upward-rounded path gain and cleared probes.
        """
        grid = self.grid if grid is None else grid
        if not is_concrete(self, input_energy):
            raise ValueError("rescaling a proof requires concrete references")
        ratio = math.sqrt(grid.pixel_area) / math.sqrt(self.grid.pixel_area)
        if replace(grid, basis=self.grid.basis) != self.grid or not np.allclose(
            grid.basis,
            np.asarray(self.grid.basis) * ratio,
            rtol=8 * np.finfo(float).eps,
            atol=0,
        ):
            raise ValueError("a spatial remap requires a new response")
        energy = (
            self.input_energy
            if input_energy is None
            else like(input_energy, self.input_energy)
        )
        if energy.ndim == 0 and self.input_energy.ndim:
            energy = jnp.broadcast_to(energy, self.input_energy.shape)
        if grid == self.grid and np.array_equal(energy, self.input_energy):
            return self if tolerance is None else replace(self, tolerance=tolerance)
        result = replace(self, grid=grid, input_energy=energy, tolerance=tolerance)
        record = self.remainder
        if record is None:
            return result
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            scale = ratio * (
                np.sqrt(np.asarray(self.input_energy, np.float64))
                / np.sqrt(np.asarray(result.input_energy, np.float64))
            )
        valid = bool(np.all(np.isfinite(scale) & (scale > 0)))
        dtype = record.path_gain.dtype
        gain = float(record.path_gain) * float(np.max(scale)) if valid else np.inf
        if valid and float(record.path_gain) > 0:
            gain = max(gain, float(np.finfo(dtype).tiny))
        if gain > float(np.finfo(dtype).max):
            gain = np.inf
        rounded = np.asarray(gain, dtype=dtype)
        if float(rounded) < gain:
            rounded = np.nextafter(rounded, np.asarray(np.inf, dtype=dtype))
        updated = replace(
            record,
            bounded=record.bounded and math.isfinite(gain),
            is_exact=record.exact and valid,
            path_gain=rounded,
            probe_radii=record.probe_radii[:0, :0],
            probe_errors=record.probe_errors[:0, :0],
            suggested_radius=jnp.zeros_like(record.suggested_radius),
            exceedance_upper=jnp.ones_like(record.exceedance_upper),
            probe_status=jnp.zeros_like(record.probe_status),
        )
        return replace(result, remainder=updated)

    def per_pixel(self, *, pixels=None) -> tuple[Array, Array]:
        """Return (e_nom, G) in sqrt(photons) per pixel and per command unit.

        If given, pixels is a (rows, columns) index pair on the grid.

        Args:
            pixels: Optional (rows, columns) index pair on the grid selecting pixels.

        Returns:
            The pair ``(e_nom, G)`` in sqrt(photons) per pixel and per command unit,
            at the selected pixels if given.
        """
        e_nom, G = self.e_nom, self.G
        if pixels is not None:
            rows, cols = pixels
            e_nom, G = e_nom[..., rows, cols], G[..., rows, cols]
        scale = self._pixel_amplitude_scale()
        return e_nom * scale, G * scale

    def _pixel_amplitude_scale(self) -> Array:
        return jnp.sqrt(like(self.grid.pixel_area, self.e_nom))


def _sensitivity_scale(response, wavelengths):
    """Scale a single-plane sensitivity on its native lambda/D grid."""
    if response.wavelength_law == "opd":
        return response.reference_wavelength_nm / wavelengths
    if response.wavelength_law == "amplitude":
        return jnp.ones_like(wavelengths)
    raise ValueError("a tabulated response must be read at its wavelength nodes")


@jax.custom_jvp
def _intensity(field):
    """Take the magnitude first so the component squares cannot underflow separately."""
    return jnp.abs(field) ** 2


@_intensity.defjvp
def _intensity_jvp(primals, tangents):
    """Differentiate the quadratic directly to retain curvature at a field null."""
    (field,), (d_field,) = primals, tangents
    return _intensity(field), 2 * jnp.real(jnp.conj(field) * d_field)


class SpeckleRealization(eqx.Module):
    """A realized speckle image and the status word of each of its planes.

    Attributes:
        image: Stellar flux fraction excess per cell on the field's grid.
        status: Int32 word with one entry per leading index of the image
            (its wavelength and time axes). Zero means the plane is valid;
            the bits are those of ``optixstuff.status``. Construction adds
            NONFINITE to each plane holding a nonfinite pixel.
    """

    image: Image
    status: Array

    def __init__(self, image: Image, status: ArrayLike):
        """Store the image and its words, flagging nonfinite planes.

        Args:
            image: The realized image.
            status: Int32 word per leading index of the image, or a word that
                broadcasts to that shape.
        """
        finite = jnp.all(jnp.isfinite(image.data), axis=(-2, -1))
        word = jnp.broadcast_to(jnp.asarray(status, dtype=jnp.int32), finite.shape)
        self.image = image
        self.status = word | jnp.where(finite, jnp.int32(0), jnp.int32(NONFINITE))


class AbstractSpeckleField(eqx.Module):
    """Interface for deterministic time-driven speckles, including replayed cubes.

    A field runs on its own clock. Every method takes ``elapsed_s``: seconds
    since the field's clock origin, keyword-only, converted to the active
    dtype and used as given. Implementations never read ``epoch_d`` and never
    subtract a time origin.

    ``epoch`` is the field's own day zero, static host metadata: the field is
    hardware, so its clock never reads a scene epoch. ``epoch_d`` places the
    clock origin in days from ``epoch``. It is a static host binary64 float
    (``eqx.field(static=True, converter=float)``), never a leaf, and finite.
    A caller states an event time on the field's epoch with
    ``exposure.on_epoch(field.epoch).time_d``. In the float32 lane that call
    refuses a nonzero shift, so use the event epoch as the field epoch (with a
    zero ``epoch_d``) or run the float64 lane.

    ``elapsed_s(time_d)`` is the only conversion from a time on ``epoch`` and is
    not overridden. With ``epoch_d == 0`` it returns ``time_d * d2s`` in the
    input precision. With a nonzero ``epoch_d`` it subtracts in binary64 and
    requires ``time_d`` to be binary64: a Python number, a NumPy float64 or
    integer array (subtracted on the host), or a JAX float64 array
    (subtracted on the device when x64 is enabled). A concrete float64
    JAX array can also be subtracted on the host when x64 is off.
    A reduced-precision floating input raises ``PrecisionError``, at trace
    time under ``jit``. Use the original times to form ``elapsed_s`` on the
    host or to reconstruct the binary64 input. A traced float64 time
    requires x64 execution.

    A NumPy array of either byte order is accepted in a concrete (eager)
    call, where the subtraction runs on the host. Under ``jit`` JAX itself
    misreads a non-native byte-order array as it enters the compiled
    function, before ``elapsed_s`` runs, so pass native float64 there (for
    example ``time_d.astype(np.float64)``) or form ``elapsed_s`` on the host.

    The resolution of ``elapsed_s`` itself is the caller's: float32 seconds
    resolve ``elapsed_s * 2**-24``.

    All wavelengths are nm. Implementations own their native lod grid and its
    diameter/wavelength Frame. They return Images, leaving detector
    resampling to the consumer. The realization is fixed at construction,
    preserving temporal correlation across exposures without a per-call
    random key.

    Attributes:
        grid: Native lambda/D sampling, including center, basis and Frame.
        epoch: Day zero of the field's clock; static host metadata. In the
            float32 lane, use the event epoch.
        epoch_d: Clock origin in days from ``epoch``; static host
            metadata, read only by ``elapsed_s``.
    """

    grid: AbstractVar[PixelGrid]
    epoch: AbstractVar[Epoch]
    epoch_d: AbstractVar[float]

    def __check_init__(self):
        """Require an ``Epoch`` and a finite clock origin in every subclass."""
        if not isinstance(self.epoch, Epoch):
            raise TypeError(f"epoch must be an Epoch, got {type(self.epoch).__name__}")
        if not math.isfinite(self.epoch_d):
            raise ValueError("epoch_d must be finite")

    def _working_dtype(self, *values):
        """Type weak observation inputs from the field and explicit inputs."""
        return jnp.finfo(promoted_dtype(self, *values)).dtype

    def elapsed_s(self, time_d: ArrayLike) -> Array:
        """Convert a time stated on ``epoch`` to seconds on this field's clock.

        The refusal is decided from static facts (the dtype of ``time_d`` and
        the host value of ``epoch_d``), so it holds at trace time inside
        ``jit``, ``vmap`` and ``grad``.

        Args:
            time_d: Time in days from ``epoch``, scalar or array.
                Binary64 (a Python number, a NumPy float64 or integer array, or
                a JAX float64 array) when ``epoch_d`` is
                nonzero. Either byte order in a concrete call; native float64
                under ``jit``, where JAX misreads a byte-swapped array before
                this method runs.

        Returns:
            Seconds since the field's clock origin. Explicit float32 and
            float64 relative times keep their available precision. Weak
            relative times use the field's precision. Host absolute epoch
            subtraction uses the construction dtype for the returned offset.

        Raises:
            TypeError: If ``epoch_d`` is not a static host float.
            ValueError: If a nonzero epoch receives an unsupported time type.
            PrecisionError: If a nonzero epoch receives a reduced-precision
                floating time, or a traced float64 time cannot run in float64.
        """
        return elapsed_seconds(
            time_d, origin_d=self.epoch_d, reference=self, what="elapsed_s"
        )

    def data_mask(self) -> Array | None:
        """Cells of ``grid`` that hold data, or None when every cell does.

        A field whose array is wider than its data (data on a list of pixels,
        scattered into a zero array) returns a boolean of ``grid.shape``,
        True where it holds data; its ``realize`` is 0.0 where the mask is
        False. The mask may be a JAX array. A consumer passes it to
        ``optixstuff.grids.coverage`` as ``valid``, so the pixels whose read
        reaches a cell without data are not supported.

        Returns:
            None by default: every cell of ``grid`` holds data.
        """
        return None

    @abc.abstractmethod
    def spectral_breaks_nm(self) -> np.ndarray:
        """Return the host wavelength breaks [nm] for this model.

        Returns:
            Break wavelengths in nm as a 1D array; empty when the model declares none.
        """

    @abc.abstractmethod
    def realize(
        self, *, wavelength_nm: ArrayLike, elapsed_s: ArrayLike = 0.0
    ) -> SpeckleRealization:
        """Return cell-integrated stellar_flux_fraction excess on the field's grid.

        The nominal coronagraph leakage must not be included again. Concrete
        implementations document their wavelength geometry and leading axes.
        The status word has one entry per leading index of the image. A
        model with a linear range sets OUT_OF_LINEAR_RANGE where a plane
        leaves it, and a linear model with no bound sets NO_LINEAR_BOUND; a
        model that is exact at every input, such as a replayed table of
        images, sets zero. A consumer merges the word into the
        status of whatever it builds from the image.

        Args:
            wavelength_nm: Wavelength in nm, scalar or array.
            elapsed_s: Seconds since the field's clock origin.

        Returns:
            Stellar flux fraction excess per cell on the field's grid, with
            its status word.
        """

    def realize_average(
        self,
        *,
        wavelength_nm: ArrayLike,
        exposure_s: ArrayLike,
        start_elapsed_s: ArrayLike = 0.0,
        n_sub: int = 8,
    ) -> SpeckleRealization:
        """Time-average realized Images at n_sub exposure midpoints.

        Samples ``realize`` at ``start_elapsed_s + (index + 0.5) * step_s``
        with ``step_s = exposure_s / n_sub``, all in seconds on the field's
        clock. This second-order midpoint rule averages intensities, not
        coefficients. Only one image accumulator is held, irrespective of
        n_sub. All image metadata and wavelength leading axes are retained.
        The status word is the bitwise or of the words of every sample.

        Args:
            wavelength_nm: Wavelength in nm, scalar or array.
            exposure_s: Exposure duration in seconds.
            start_elapsed_s: Start of the exposure in seconds since the field's
                clock origin.
            n_sub: Number of exposure midpoints averaged.

        Returns:
            Time-averaged stellar flux fraction excess per cell on the field's
            grid, with the combined status word.

        Raises:
            ValueError: If n_sub is not a positive integer.
        """
        if int(n_sub) < 1 or int(n_sub) != n_sub:
            raise ValueError(f"n_sub must be a positive integer, got {n_sub}")
        n_sub = int(n_sub)
        dtype = self._working_dtype(wavelength_nm, exposure_s, start_elapsed_s)
        wavelength = jnp.asarray(wavelength_nm, dtype=dtype)
        start = jnp.asarray(start_elapsed_s, dtype=dtype)
        step = jnp.asarray(exposure_s, dtype=dtype) / n_sub

        def sample(index):
            return self.realize(
                wavelength_nm=wavelength,
                elapsed_s=start + (jnp.asarray(index, dtype=dtype) + 0.5) * step,
            )

        def accumulate(index, carry):
            total, status = carry
            realization = sample(index)
            return total + realization.image.data, status | realization.status

        first = sample(0)
        total, status = jax.lax.fori_loop(
            1, n_sub, accumulate, (first.image.data, first.status)
        )
        return SpeckleRealization(replace(first.image, data=total / n_sub), status)


class LinearSpeckleField(AbstractSpeckleField):
    """Abstract coefficient-driven family with one linear field law.

    The response holds the nominal focal amplitude and its sensitivity in
    density units. Squared per-pixel amplitudes divided by the response's
    input energy (unocculted photon count) are per-pixel stellar flux fractions.

    The response's ``wavelength_law`` sets the sensitivity at wavelength lambda.
    A single-plane response holds e_nom fixed. Native coordinates
    u = basis @ (pixel - center) describe lambda/D AT THE NODE wavelength,
    with angular coordinates u * grid.frame.lod_to_arcsec(lambda). The same
    native pixel spans lambda/lambda_ref times its reference angular size.
    Geometric dilation alone preserves its per-pixel flux fraction. The returned
    grid remains self.grid: a wavelength stack has one static lod grid, not one
    static angular grid. For each concrete node, attach grid.to_arcsec(node)
    before shared resample. This uses the same Frame conversion as native
    coronagraph products; their stored reference grid is not itself a request
    to rescale a monochromatic coronagraph table.

    ``epoch`` is a required static keyword. ``epoch_d`` is placement metadata,
    a static host binary64 float counted from ``epoch``, keyword-only, default
    zero. ``coefficients(*, elapsed_s)`` is a function
    of the field's own clock and does not read ``epoch_d``. Deep-contrast
    accuracy also requires x64 arrays; this class does not change global JAX
    precision.

    Attributes:
        response: Focal amplitudes and their photometric reference.
        epoch: Day zero of the field's clock; static, keyword-only, required.
        epoch_d: Clock origin in days from ``epoch``; static host
            metadata, keyword-only, default zero.
    """

    response: FocalResponse
    epoch: Epoch = eqx.field(static=True, kw_only=True)
    epoch_d: float = eqx.field(static=True, converter=float, default=0.0, kw_only=True)
    _response_ndim: ClassVar[int] = 2

    def spectral_breaks_nm(self) -> np.ndarray:
        """The wavelength dependence is smooth throughout the band.

        Returns:
            An empty array.
        """
        return np.empty(0)

    @property
    def grid(self) -> PixelGrid:
        """The native focal grid of the response."""
        return self.response.grid

    def __check_init__(self):
        """Validate native geometry and photometric ingredient shapes eagerly."""
        if self.grid.unit != "lod":
            raise ValueError("grid must use lod with its own Frame")
        rank = 3 if self.response.wavelength_law is None else 2
        if rank != self._response_ndim:
            raise ValueError("response has the wrong number of wavelength axes")

    @abc.abstractmethod
    def coefficients(self, *, elapsed_s: ArrayLike) -> Array:
        """Return eps, shape ``(*time_shape, n_modes)``, at ``elapsed_s``.

        ``elapsed_s`` is seconds since the clock origin. Coefficient units are
        those used to define G (for example nm of wavefront error). The
        implementation reads elapsed seconds at the working precision.

        Args:
            elapsed_s: Seconds since the field's clock origin, any shape.

        Returns:
            Coefficients eps of shape ``(*time_shape, n_modes)``.
        """

    def realize(
        self, *, wavelength_nm: ArrayLike, elapsed_s: ArrayLike = 0.0
    ) -> SpeckleRealization:
        """Evaluate ``[2 Re(conj(e_nom) G eps) + |G eps|^2] / input_energy``.

        Positive wavelength_nm may be scalar or an array, including (W, Q)
        quadrature nodes. Output shape is
        ``(*wavelength_shape, *time_shape, ny, nx)``: wavelength and time
        arrays form an outer product. Leading axes are ('band', 'quadrature')
        for (W, Q), ('wavelength',) for a vector, otherwise wavelength_0, ...;
        times use time_0, ... .
        The cross-term form avoids cancellation of nearly equal intensities.

        The status word, shape ``(*wavelength_shape, *time_shape)``, is the
        bitwise or of the response's ``wavelength_status`` at each wavelength
        and ``command_status`` at each time. A response with no remainder
        record therefore reports NO_LINEAR_BOUND everywhere.

        Args:
            wavelength_nm: Positive wavelength in nm, scalar or array, including (W, Q)
                quadrature nodes.
            elapsed_s: Seconds since the field's clock origin, scalar or array.

        Returns:
            Stellar flux fraction excess per cell, shape
            ``(*wavelength_shape, *time_shape, ny, nx)``, with its status word.
        """
        dtype = self._working_dtype(wavelength_nm, elapsed_s)
        wavelengths = jnp.asarray(wavelength_nm, dtype=dtype)
        times = jnp.asarray(elapsed_s, dtype=dtype)
        eps = self.coefficients(elapsed_s=times)
        # Contract densities first to avoid a per-realization copy of G.
        pixel_scale = self.response._pixel_amplitude_scale()
        e_nom = self.response.e_nom.reshape(self.grid.shape) * pixel_scale
        delta_e = self.response.increment(eps)[..., 0, :, :] * pixel_scale
        scale = _sensitivity_scale(self.response, wavelengths)
        delta_e = scale.reshape((*scale.shape, *((1,) * delta_e.ndim))) * delta_e
        delta = 2 * jnp.real(jnp.conj(e_nom) * delta_e) + _intensity(delta_e)
        wave_axes = spectral_axis_names(wavelengths.ndim)
        time_axes = tuple(f"time_{i}" for i in range(eps.ndim - 1))
        image = Image(
            delta / self.response.input_energy.reshape(()),
            self.grid,
            wave_axes + time_axes,
            Measure.integral(),
            "stellar_flux_fraction",
            reconstruction="band_limited",
        )
        domain = self.response.wavelength_status(wavelengths)
        # A trajectory can map a nonfinite time to finite coefficients.
        timing = jnp.where(jnp.isfinite(times), jnp.int32(0), jnp.int32(NONFINITE))
        command = self.response.command_status(eps) | timing
        status = domain.reshape(domain.shape + (1,) * command.ndim) | command
        return SpeckleRealization(image, status)

    def broadened(
        self, *, quadrature: Quadrature, elapsed_s: ArrayLike = 0.0
    ) -> SpeckleRealization:
        """Integrate realized nodes with unit-sum weights in each band.

        The response weights sum to the represented band width in nm.
        Dividing by that nonzero sum gives a uniform-wavelength band mean,
        in per-pixel stellar flux fractions, shape ``(W, *time_shape, ny, nx)``.
        Every node is evaluated; a quadratic law at one band-center
        wavelength cannot replace this integral.

        This mean is at fixed native lambda/D coordinates. For a fixed
        angular detector, resample EACH node using its wavelength first,
        then integrate with the stellar spectrum and throughput at the nodes.
        This helper neither applies a spectrum nor produces Rates. The word of
        a band is the bitwise or of the words of its active nodes.

        Args:
            quadrature: Wavelength nodes and weights of the bands.
            elapsed_s: Seconds since the field's clock origin, scalar or array.

        Returns:
            Band-mean stellar flux fraction excess per cell, shape
            ``(W, *time_shape, ny, nx)``, with its status word.
        """
        nodes = self.realize(wavelength_nm=quadrature.nodes_nm, elapsed_s=elapsed_s)
        image = nodes.image
        mean = replace(
            image,
            data=quadrature.mean(image.data),
            leading_axes=("band", *image.leading_axes[2:]),
        )
        active = quadrature.active.reshape(
            quadrature.nodes_nm.shape + (1,) * (nodes.status.ndim - 2)
        )
        words = jnp.where(active, nodes.status, 0)
        return SpeckleRealization(mean, jnp.bitwise_or.reduce(words, axis=1))
