"""How the field of a star behind an optic answers its modes, one line for each.

:func:`~optixstuff.delivered_star.star_of` makes the star of a camera from it.
"""

import math
from dataclasses import replace
from typing import Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.interpolation import interp_linear
from hwoutils.leaves import (
    as_complex_leaf,
    as_float_leaf,
    is_concrete,
    optional,
    require_range,
)
from hwoutils.precision import like
from jax.typing import ArrayLike
from jaxtyping import Array

from optixstuff.grids import PixelGrid
from optixstuff.linear_remainder import LinearRemainder, _command
from optixstuff.spectral import same_wavelength, within_band
from optixstuff.status import NO_LINEAR_BOUND, NONFINITE, OUT_OF_LINEAR_RANGE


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
        names: Names of the M modes, by which a wavefront finds them. Without any
            given they are ``"mode 0"``, ``"mode 1"`` and so on.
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
    names: tuple[str, ...] = eqx.field(static=True, kw_only=True, default=())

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
        names=None,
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
            names: Names of the modes, or None for ``"mode 0"`` and so on.
            _legacy_layout: Preserve the original layout on record replacement.
        """
        if names is None:
            count = np.shape(G)[-3] if np.ndim(G) > 2 else 0
            names = (f"mode {i}" for i in range(count))
        self.names = tuple(names)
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
        if not len(set(self.names)) == len(self.names) == self.G.shape[-3]:
            raise ValueError(
                f"G has {self.G.shape[-3]} modes, and they need a name each: got "
                f"{self.names}"
            )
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
