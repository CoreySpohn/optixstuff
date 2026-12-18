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
from hwoutils.leaves import as_complex_leaf, as_float_leaf, require_range
from hwoutils.numerics import ulp
from hwoutils.precision import like
from jax.typing import ArrayLike
from jaxtyping import Array

from optixstuff.grids import Image, Measure, PixelGrid
from optixstuff.linear_remainder import LinearRemainder
from optixstuff.spectral import MERGE_TOLERANCE_ULPS, Quadrature
from optixstuff.status import NO_LINEAR_BOUND, NONFINITE, OUT_OF_LINEAR_RANGE


def _optional_float_leaf(value):
    """Convert an optional physical quantity to a float leaf, keeping None."""
    return None if value is None else as_float_leaf(value)


def _wavelengths_match(a, b):
    """Compare wavelengths in their promoted precision with the merge tolerance."""
    dtype = jnp.result_type(a, b)
    a, b = jnp.asarray(a, dtype=dtype), jnp.asarray(b, dtype=dtype)
    magnitude = jnp.maximum(jnp.abs(a), jnp.abs(b))
    spacing = ulp(magnitude, dtype=jnp.float32).astype(dtype)
    tolerance = jnp.maximum(MERGE_TOLERANCE_ULPS * spacing, 1e-9)
    return (a == b) | (jnp.abs(a - b) < tolerance)


def _dtype_probe(value):
    """Stand in for a nested list or tuple when inferring a working dtype.

    A sequence of Python numbers is typed weakly, like a Python scalar; any
    other sequence is typed by its NumPy array.

    Args:
        value: An observation input as supplied by the caller.

    Returns:
        The value itself, or a weak Python scalar or NumPy array of the
        sequence's dtype.
    """
    if not isinstance(value, (list, tuple)):
        return value
    flat = np.ravel(np.asarray(value, dtype=object))
    if all(type(x) in (bool, int, float, complex) for x in flat):
        if any(type(x) is complex for x in flat):
            return 0j
        if any(type(x) is float for x in flat):
            return 0.0
        return 0
    return np.asarray(value)


class FocalResponse(eqx.Module):
    """Complex focal amplitudes and their photometric reference.

    e_nom is in sqrt(photons) per sqrt(grid unit area), e.g.
    sqrt(photons) / (lambda/D) on a lod grid. G has the same units
    per unit of its corresponding command or mode coefficient. Their shapes
    are (y, x) and (m, y, x), or (w, y, x) and (w, m, y, x) for a table
    of wavelength nodes. input_energy is the total incident photon
    count, scalar or one count per wavelength node.
    Passing ``wavelength_law="opd"`` reproduces the earlier behavior.

    Attributes:
        e_nom: Nominal complex focal amplitude, shape (y, x) or (w, y, x), in
            sqrt(photons) per sqrt(grid unit area).
        G: Complex sensitivity per command or mode coefficient, shape (m, y, x) or
            (w, m, y, x), in the units of ``e_nom`` per coefficient unit.
        grid: PixelGrid the amplitudes are sampled on.
        input_energy: Total incident photon count, scalar or one per wavelength
            node; positive and finite.
        reference_wavelength_nm: Grid frame's reference wavelength in nm.
            For an OPD response, ``G`` is specified at this wavelength.
        wavelength_law: For ``"opd"``, G is the sensitivity to an optical path
            difference. The phase sensitivity at wavelength lambda is
            ``G * reference_wavelength_nm / lambda``. For ``"amplitude"``, G is
            achromatic and used as given at every wavelength. With ``None``,
            the consumer reads the tabulated arrays at their wavelength nodes
            without scaling.
        remainder: Record bounding the field error of the linear law in the
            physical command coordinates of ``G``, keyword-only. None means
            the law has no bound: every use of the response reports
            NO_LINEAR_BOUND.
        tolerance: Scalar maximum normalized field remainder allowed for each
            command displacement, keyword-only. None allows none, so only an
            exact law is in range.
        wavelength_nodes_nm: Tabulated wavelengths in nm covered by the
            record, keyword-only; None for a response linearized at one
            wavelength. A single-plane slice of a table keeps the nodes.
        sampled_wavelength_nm: For a single-plane slice of a tabulated
            response, the node it was taken at, or NaN for a slice
            interpolated between nodes; keyword-only. None otherwise.

    The four record fields set the status word of a realization: see
    ``wavelength_status`` and ``command_status``.
    """

    e_nom: Array = eqx.field(converter=as_complex_leaf)
    G: Array = eqx.field(converter=as_complex_leaf)
    grid: PixelGrid
    input_energy: Array = eqx.field(converter=as_float_leaf)
    reference_wavelength_nm: float = eqx.field(static=True, converter=float)
    wavelength_law: Literal["opd", "amplitude"] | None = eqx.field(
        static=True, kw_only=True
    )
    remainder: LinearRemainder | None = eqx.field(default=None, kw_only=True)
    tolerance: Array | None = eqx.field(
        default=None, kw_only=True, converter=_optional_float_leaf
    )
    wavelength_nodes_nm: Array | None = eqx.field(
        default=None, kw_only=True, converter=_optional_float_leaf
    )
    sampled_wavelength_nm: Array | None = eqx.field(
        default=None, kw_only=True, converter=_optional_float_leaf
    )

    def __check_init__(self):
        """Validate the sampled arrays, their reference and the range record."""
        if self.e_nom.ndim not in (2, 3) or self.e_nom.shape[-2:] != self.grid.shape:
            raise ValueError("e_nom must have shape (y, x) or (w, y, x) on grid")
        if (
            self.G.ndim != self.e_nom.ndim + 1
            or self.G.shape[:-3] != self.e_nom.shape[:-2]
            or self.G.shape[-2:] != self.grid.shape
        ):
            raise ValueError("G must have shape (m, y, x) or (w, m, y, x) on grid")
        if self.e_nom.ndim == 3:
            if self.wavelength_law is not None:
                raise ValueError("pass wavelength_law=None for a tabulated response")
        elif not isinstance(self.wavelength_law, str) or self.wavelength_law not in (
            "opd",
            "amplitude",
        ):
            raise ValueError(
                'pass wavelength_law="opd" or "amplitude" for a single-plane response'
            )
        if self.input_energy.shape not in ((), self.e_nom.shape[:-2]):
            raise ValueError("input_energy must be scalar or match the wavelength axis")
        require_range("input_energy", self.input_energy, 0.0, open_low=True)
        if (
            self.grid.frame is not None
            and self.reference_wavelength_nm != self.grid.frame.reference_wavelength_nm
        ):
            raise ValueError("reference_wavelength_nm must match grid.frame")
        self._check_record()

    def _check_record(self):
        """Validate the linear-range record against the sampled arrays."""
        if self.remainder is not None:
            if not isinstance(self.remainder, LinearRemainder):
                raise TypeError("remainder must be a LinearRemainder or None")
            n_modes = self.G.shape[-3]
            if self.remainder.scale.shape != (n_modes,):
                raise ValueError(
                    f"remainder covers {self.remainder.scale.shape} modes; "
                    f"G has {n_modes}"
                )
            if self.remainder.wavelength_domain_nm.shape != (2,):
                raise ValueError("remainder wavelength_domain_nm must be (low, high)")
            require_range("remainder scale", self.remainder.scale, 0, open_low=True)
        if self.tolerance is not None:
            if self.tolerance.ndim:
                raise ValueError("tolerance must be scalar")
            require_range("tolerance", self.tolerance, 0)
        nodes = self.wavelength_nodes_nm
        if nodes is not None:
            if nodes.ndim != 1 or (
                self.e_nom.ndim == 3 and nodes.shape != self.e_nom.shape[:1]
            ):
                raise ValueError(
                    "wavelength_nodes_nm must be one node per wavelength of the table"
                )
            require_range("wavelength_nodes_nm", nodes, 0, open_low=True)
            if (
                self.e_nom.ndim == 2
                and nodes.size > 1
                and self.sampled_wavelength_nm is None
            ):
                raise ValueError(
                    "a single-plane slice of a table needs sampled_wavelength_nm"
                )
        if self.sampled_wavelength_nm is not None and (
            self.sampled_wavelength_nm.ndim or self.e_nom.ndim != 2
        ):
            raise ValueError(
                "sampled_wavelength_nm is one wavelength of a single-plane slice"
            )

    def wavelength_status(self, wavelength_nm: ArrayLike) -> Array:
        """Check the wavelengths of use against the range of the record.

        A wavelength must lie inside the record's domain, match a node if
        nodes are present, and match the sampled wavelength for a slice.
        A NaN sampled wavelength matches nothing. Nodes, samples, and domain
        endpoints match at separations below the spectral merge tolerance
        (four float32 ULPs at the larger magnitude, floored at 1e-9 nm).
        Comparisons use the promoted precision of the two operands. An OPD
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
        inside = ((low <= wavelength) | _wavelengths_match(wavelength, low)) & (
            (wavelength <= high) | _wavelengths_match(wavelength, high)
        )
        if self.wavelength_nodes_nm is not None:
            inside &= jnp.any(
                _wavelengths_match(wavelength[..., None], self.wavelength_nodes_nm),
                axis=-1,
            )
        if self.wavelength_law == "opd":
            inside &= (low <= self.reference_wavelength_nm) & (
                self.reference_wavelength_nm <= high
            )
        if self.sampled_wavelength_nm is not None:
            inside &= _wavelengths_match(wavelength, self.sampled_wavelength_nm)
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
            bounded; else OUT_OF_LINEAR_RANGE for a complex coefficient or
            where the record's bound exceeds the tolerance; else zero.
        """
        eps = jnp.asarray(eps)
        finite = jnp.all(jnp.isfinite(eps), axis=-1)
        if self.remainder is None:
            return jnp.where(finite, jnp.int32(NO_LINEAR_BOUND), jnp.int32(NONFINITE))
        tolerance = 0 if self.tolerance is None else self.tolerance
        finite &= jnp.isfinite(tolerance)
        real = jnp.all(jnp.imag(eps) == 0, axis=-1) & (tolerance >= 0)
        word = jnp.where(
            real,
            self.remainder.status(jnp.real(eps), tolerance),
            jnp.int32(OUT_OF_LINEAR_RANGE),
        )
        return jnp.where(finite, word, jnp.int32(NONFINITE))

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
        leaves = (
            leaf
            for leaf in jax.tree.leaves(self)
            if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.inexact)
        )
        values = tuple(_dtype_probe(value) for value in values)
        dtype = jnp.finfo(jnp.result_type(*leaves, *values, 1.0)).dtype
        return jax.dtypes.canonicalize_dtype(dtype)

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
        if self.response.e_nom.ndim != self._response_ndim:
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
        e_nom = self.response.e_nom * pixel_scale
        delta_e = jnp.einsum("...m,myx->...yx", eps, self.response.G) * pixel_scale
        scale = _sensitivity_scale(self.response, wavelengths)
        delta_e = scale.reshape((*scale.shape, *((1,) * delta_e.ndim))) * delta_e
        delta = 2 * jnp.real(jnp.conj(e_nom) * delta_e) + _intensity(delta_e)
        if wavelengths.ndim == 2:
            wave_axes = ("band", "quadrature")
        elif wavelengths.ndim == 1:
            wave_axes = ("wavelength",)
        else:
            wave_axes = tuple(f"wavelength_{i}" for i in range(wavelengths.ndim))
        time_axes = tuple(f"time_{i}" for i in range(eps.ndim - 1))
        image = Image(
            delta / self.response.input_energy,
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
        a band is the bitwise or of the words of its nodes.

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
        return SpeckleRealization(mean, jnp.bitwise_or.reduce(nodes.status, axis=1))
