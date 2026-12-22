"""One photon-to-electron contract for detector statistics and sampling."""

import abc
from dataclasses import replace
from functools import partial
from math import isfinite, log
from typing import ClassVar, Literal, final

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.special as jsp
import numpy as np
from hwoutils.constants import two_pi
from hwoutils.leaves import as_float_leaf, is_concrete, require_range
from hwoutils.precision import float_dtype, require_float64
from jax.typing import ArrayLike
from jaxtyping import Array

from optixstuff._offset import align_band, align_offset, as_offset_mas_leaf
from optixstuff.exposure import FramePlan
from optixstuff.grids import (
    Image,
    PixelGrid,
    footprint_overlap,
    integrate_footprints,
)
from optixstuff.information import (
    AbstractInformation,
    _CoupledGaussianInformation,
    _DiagonalInformation,
)
from optixstuff.observation import Observation, _bind
from optixstuff.rates import (
    RATE_FLOOR_RTOL,
    Rates,
    _band_components,
    _component_shape,
    _rate_status,
    diagonal_slopes,
    finish_status,
    prepare_rates,
)
from optixstuff.spectral import SpectralResponse
from optixstuff.zero_point import ZeroPoint


@jax.jit
def _dilate(mask, footprint):
    """Select pixels with a marked neighbour at any forward tap, band by band."""
    # Cross-correlation pulls the output mask back to contributing inputs.
    hits = jax.lax.conv_general_dilated(
        mask[:, None].astype(jnp.int32),
        footprint[None, None].astype(jnp.int32),
        window_strides=(1, 1),
        padding="SAME",
    )
    return hits[:, 0] > 0


def _per_band_pixels(n_pix, rate):
    """Align a scalar or (W,) pixel count with ndim-dimensional rates, band first."""
    if n_pix is None:
        return 1.0
    return (
        n_pix.reshape(n_pix.shape + (1,) * (rate.ndim - n_pix.ndim))
        if n_pix.ndim
        else n_pix
    )


def check_electrons(rates):
    """Require the units used for detector statistics.

    Args:
        rates: Input rate record.

    Raises:
        ValueError: If the carrier is not electron or band integration is missing.
    """
    if rates.carrier != "electron" or rates.spectral:
        raise ValueError(
            f"rates must be band-integrated and in electron/s, got {rates.unit}"
        )


def per_pixel_rate(rates: Rates, dtype=None) -> Array:
    """Total electron/s of per-pixel rates, the only kind draw can sample.

    The total is floored at zero; a total below the floor raises, because a
    Poisson draw of a negative mean returns -1 without notice.

    Args:
        rates: Band-integrated electron rates per pixel.
        dtype: Optional minimum floating precision of the sum.

    Returns:
        Nonnegative total rate in electron/s per pixel.

    Raises:
        ValueError: If the rates have incompatible units or aperture weights.
        equinox.EquinoxRuntimeError: If a total is nonfinite or below the floor.
    """
    check_electrons(rates)
    if rates.n_pix is not None or rates.variance is not None:
        raise ValueError("draw samples per-pixel rates, not a weighted aperture")
    prepared = prepare_rates(rates, dtype=dtype)
    return eqx.error_if(
        prepared.total,
        prepared.status != 0,
        f"a band rate is negative by more than {RATE_FLOOR_RTOL:g} of the frame "
        "peak: the band rule under-resolves the scene. Declare a break at the "
        "edge with breaks_nm, or raise order.",
    )


def moment_rate(rates: Rates, dtype=None) -> Array:
    """Sum rate components for moments, widening to the requested precision.

    Moments describe the rates as given. Scoring and sampling floor a total
    that rounding left slightly negative, and refuse one beyond the floor.

    Args:
        rates: Band-integrated electron rates per pixel or weighted aperture.
        dtype: Optional minimum floating precision of the sum.

    Returns:
        Unfloored total rate in electron/s.
    """
    return prepare_rates(rates, dtype=dtype).raw_total


class DetectorResidual(eqx.Module):
    """Whitened diagnostics for one exposure, all shaped (W, ny, nx).

    Attributes:
        residual: Dimensionless residual, NaN with zero derivative where undefined.
        defined: True where the pixel has a usable residual.
        status: Per-pixel trial bits, zero outside the scored mask.
    """

    residual: Array
    defined: Array
    status: Array


class AbstractDetector(eqx.Module):
    """Photon conversion and the scoring law for one detector exposure.

    Geometry is static because resampling operators and the bound image use
    that geometry. The law consumes band-integrated electron/s per pixel.
    Rate and electronic-offset tangents have the shape of the bound image.

    Attributes:
        pixel_scale_arcsec: Detector pixel size in arcsec.
        shape: Detector pixel shape (ny, nx).
        survival_fraction: Fraction of photons surviving the detector window.
            Keyword-only.
        registration_mas: Optional (x, y) image displacement in mas.
        observable: Unit of the detector's data.
        law: Relationship of the scoring law to its sampler.
        pixels_independent: Whether the joint law factors over output pixels
            conditional on the input rates.
        plan_type: Integration plan accepted by the detector.
        variance_sources: Variance sources supported by the scoring law.
        aperture_reducible: Whether the calculator can use aperture-summed rates.
        has_information: Whether expected information is available.
        has_factor: Whether the information operator exposes a factor.
        count_law: Whether the observable lives on a lattice of counts, which
            has no free offset.
    """

    pixel_scale_arcsec: float = eqx.field(static=True, converter=float)
    shape: tuple[int, int] = eqx.field(static=True)
    survival_fraction: Array = eqx.field(
        default=1.0, converter=as_float_leaf, kw_only=True
    )
    registration_mas: Array | None = eqx.field(
        default=None, kw_only=True, converter=as_offset_mas_leaf
    )

    observable: eqx.AbstractClassVar[str]
    law: eqx.AbstractClassVar[Literal["exact", "moment_matched"]]
    pixels_independent: eqx.AbstractClassVar[bool]
    plan_type: eqx.AbstractClassVar[type]
    variance_sources: eqx.AbstractClassVar[tuple[str, ...]]
    aperture_reducible: eqx.AbstractClassVar[bool]
    has_information: ClassVar[bool] = False
    has_factor: ClassVar[bool] = False
    count_law: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs):
        """Require a class that defines the score to declare its information.

        A subclass that changes the law must not inherit the parent's
        expected-information operator, so the class that defines any scoring
        method states ``has_information`` and ``has_factor`` itself.

        Args:
            **kwargs: Class keywords, passed to the parent.

        Raises:
            TypeError: If the class overrides the score without declaring both.
        """
        super().__init_subclass__(**kwargs)
        scoring = (
            "score",
            "log_prob",
            "pixel_log_prob",
            "_pixel_score",
            "_score_terms",
            "_joint_score",
        )
        defined = [name for name in scoring if name in cls.__dict__]
        missing = [
            flag
            for flag in ("has_information", "has_factor")
            if defined and flag not in cls.__dict__
        ]
        if missing:
            raise TypeError(
                f"{cls.__name__} defines {', '.join(defined)} and must declare "
                f"{' and '.join(missing)} in its own class body: the inherited "
                "expected information belongs to the parent's law"
            )

    def __check_init__(self):
        """Validate host geometry and detector window transmission."""
        if not isfinite(self.pixel_scale_arcsec) or self.pixel_scale_arcsec <= 0:
            raise ValueError("pixel_scale_arcsec must be finite and positive")
        require_range("survival_fraction", self.survival_fraction, 0.0, 1.0)

    @property
    def grid(self) -> PixelGrid:
        """Centered detector pixel grid in arcsec, without a sky orientation."""
        return PixelGrid.regular(self.shape, self.pixel_scale_arcsec, "arcsec")

    @abc.abstractmethod
    def quantum_efficiency(self, wavelength_nm: ArrayLike) -> Array:
        """Return QE in [0, 1], with the same shape as ``wavelength_nm``.

        Args:
            wavelength_nm: Wavelengths in nm.

        Returns:
            Quantum efficiency in [0, 1], shaped like ``wavelength_nm``.
        """
        ...

    @abc.abstractmethod
    def spectral_breaks_nm(self) -> np.ndarray:
        """Wavelength breaks of the detector's quantum efficiency [nm].

        Returns:
            Wavelengths in nm where the quantum efficiency has a kink or a jump.
        """

    @property
    def effective_time_fraction(self) -> float:
        """Fraction of the plan's live time represented by accumulated electrons."""
        return 1.0

    def collect(self, image: Image, grid: PixelGrid) -> Image:
        """Integrate a continuous irradiance over the pixels of ``grid``.

        This is the optical pixel integration and nothing else: no flat, no
        coupling, no time (see ``charge_rate`` and the detector statistics).
        The default is an ideal pixel, the exact overlap of every source cell
        with every target pixel, which treats each source cell as uniform.
        A subclass with a spatial response overrides it.

        An image already tagged ``footprint="box"`` is a true cell integral. On
        ``grid`` it passes through unchanged; on any other grid it is refused,
        because its pixel box cannot be re-integrated.

        Args:
            image: Integral or density image of any leading axes, in a frame
                common with ``grid``. An intensive image is refused.
            grid: Native target pixel grid, in a fit the crop of the exposure.

        Returns:
            Integral image on exactly ``grid``, tagged ``footprint="box"``.

        Raises:
            ValueError: If the image is intensive, or a box image is on another
                grid.
        """
        if image.measure.kind == "intensive":
            raise ValueError("an intensive image has no pixel integral to collect")
        if image.footprint == "box":
            if image.grid != grid:
                raise ValueError(
                    "an image tagged footprint='box' is already a cell integral on "
                    "its own grid and cannot be collected onto another"
                )
            return image
        dtype = jnp.result_type(image.data, 1.0)
        collected = integrate_footprints(
            image, footprint_overlap(image.grid, grid, dtype=dtype)
        )
        return replace(collected, footprint="box")

    def margin_px(self) -> int:
        """Native pixels of real field the detector needs beyond a crop.

        Static, from declared bounds and never from a traced leaf, so it can
        size a grid under ``jit`` and ``grad``. The optics build their fine grid
        as ``grid.refined(q, margin_px())``. Zero here: area overlap needs no
        field beyond the crop.

        Returns:
            Non-negative number of native pixels on every side.
        """
        return 0

    def native_rate(
        self, image: Image, grid: PixelGrid, *, origin_yx: tuple[int, int] = (0, 0)
    ) -> Image:
        """Return the charge rate on the crop ``grid`` from a fine rate image.

        The one call the forward makes: ``collect`` then ``charge_rate``, with
        the crop's neighbours supplied, so that a pixel at the crop edge holds
        what a full-frame computation holds. The default collects onto ``grid``
        and applies ``charge_rate``; a detector whose steps reach beyond a pixel
        overrides it.

        Args:
            image: Integral or density rate image on ``grid.refined(q,
                margin_px())`` for an integer ``q >= 1``.
            grid: Native target grid, the crop of the exposure.
            origin_yx: Static ``(row, column)`` of the crop's first pixel on
                the detector; ignored by a detector with no per-pixel state.

        Returns:
            Integral image of the charge rate on exactly ``grid``.
        """
        return self.charge_rate(self.collect(image, grid))

    def check_zero_point(self, zero_point: ZeroPoint) -> None:
        """Refuse a zero point whose stamps disagree with this detector.

        A detector with no gain or readout state of its own has nothing to
        disagree with; one that holds them overrides this and compares its own
        ``gain_stamps`` with the zero point's ``built_at``.

        Args:
            zero_point: Calibration to pair with this detector.
        """

    def charge_rate(self, image: Image) -> Image:
        """Return the charge rate the pixels hold for a collected mean rate.

        The identity for a detector with no flat and no inter-pixel coupling.
        A detector with either applies them to the expected photocharge here,
        so the mean it reports equals the mean of ``mean_and_variance`` without
        dark current and clock-induced charge.

        Args:
            image: Collected integral image on the native pixel grid.

        Returns:
            Integral image of the charge rate on the same grid.
        """
        return image

    def electrons(self, rates: Rates) -> Rates:
        """Integrate survival * QE * photon/s/nm into electron/s per field.

        This is the only place detector yield is applied anywhere in the
        library. Inputs have shape ``(W, Q, *spatial)``; outputs have shape
        ``(W, *spatial)``, including scalar-zero absent contributions.
        QE is evaluated at every node before dimensional integration.
        An aperture's ``n_pix`` and both support flags are kept and its
        ``variance`` rates are converted the same way.

        Args:
            rates: Spectral Rates in photon/s/nm.

        Returns:
            Band-integrated Rates in electron/s.

        Raises:
            ValueError: If the input is not spectral photon rates or its
                components have incompatible axes.
        """
        shape = _component_shape(rates)
        if rates.carrier != "photon" or not rates.spectral:
            raise ValueError(f"rates must be in photon/s/nm; got {rates.unit}")
        quadrature = rates.quadrature
        yield_fraction = self.survival_fraction * self.quantum_efficiency(
            quadrature.nodes_nm
        )
        return Rates(
            quadrature.bands,
            "electron",
            n_pix=rates.n_pix,
            variance=None if rates.variance is None else self.electrons(rates.variance),
            supported=rates.supported,
            static_supported=rates.static_supported,
            status=rates.status,
            **_band_components(rates, shape, yield_fraction),
        )

    def bind(
        self, data, plan, *, variance_source="model", zero_point=None, pedestal=None
    ) -> Observation:
        """Validate and bind concrete data for one exposure.

        Args:
            data: Measured exposure with a band image and validity mask.
            plan: Integration plan of the detector's declared type.
            variance_source: Model variance or a delivered uncertainty plane.
            zero_point: Optional ``optixstuff.ZeroPoint`` for data delivered
                as a surface brightness per steradian. The planes convert
                through ``ZeroPoint.from_data`` to electron/s, and the
                observation records the zero point's stamps and a digest of
                its conversion value. Nothing else is accepted.
            pedestal: Concrete electronic pedestal, a scalar or a (W, ny, nx)
                plane in the observable unit, for a count law. The data minus
                the pedestal must lie on the count lattice. A continuous law
                refuses it: give that pedestal as ``offset`` to the score.

        Returns:
            Bound observation in the detector observable.

        Raises:
            ValueError: If the quantity, shape, plan or uncertainty is incompatible.
            PrecisionError: If float64 is unavailable.
        """
        return _bind(self, data, plan, variance_source, zero_point, pedestal)

    def _check_observed(self, observed, valid, plan):
        """Validate the support that can be checked before the trial offset."""
        if self.observable == "counted frame":
            frames = np.asarray(plan.n_frames).reshape((-1, 1, 1))
            in_support = (
                (observed >= 0)
                & (observed == np.floor(observed))
                & (observed <= frames)
            )
            if not np.all(~valid | in_support):
                raise ValueError(
                    "observed counted frames must be integers between zero and n_frames"
                )

    @abc.abstractmethod
    def mean_and_variance(
        self, rates: Rates, plan, *, offset=None, variance=None, sum_bands: bool = False
    ) -> tuple[Array, Array]:
        """Return moments in the observable and its square.

        Args:
            rates: Band-integrated Rates in electron/s.
            plan: Integration plan for these moments.
            offset: Electronic offset per pixel for the exposure, in electrons
                (counted frames for a count law).
            variance: Delivered variance when the law requires it.
            sum_bands: Whether to sum the independent band moments on axis zero.

        Returns:
            Observable mean and variance.
        """
        raise NotImplementedError("a detector must implement mean_and_variance")

    @abc.abstractmethod
    def draw(
        self, key: Array, rates: Rates, plan, *, offset=None, variance=None
    ) -> Array:
        """Sample one exposure in the observable unit.

        Args:
            key: JAX PRNG key.
            rates: Per-pixel Rates in electron/s.
            plan: Integration plan for the draw.
            offset: Electronic offset per pixel for the exposure, in electrons
                (counted frames for a count law).
            variance: Delivered variance when the law requires it.

        Returns:
            Sampled band image.
        """
        raise NotImplementedError("a detector must implement draw")

    @property
    def rate_footprint(self) -> Array | None:
        """Return the odd-by-odd boolean footprint of the forward coupling.

        A true tap marks an output offset reached by one input pixel, relative
        to the centre. Override for rate mixing other than IPC. Correlated
        read noise alone needs no footprint.
        """
        ipc = getattr(self, "ipc", None)
        return None if ipc is None else ipc.kernel != 0

    def input_support(self, scored: Array) -> Array:
        """Pull a scored output mask back through the forward charge footprint.

        Args:
            scored: Boolean (band, y, x) mask on detector outputs.

        Returns:
            Required inputs clipped to the detector. Pointwise laws, including
            additive read modes, need exactly the scored pixels. A fitted law
            can override rate_footprint with the union of its possible taps.
        """
        footprint = self.rate_footprint
        return scored if footprint is None else _dilate(scored, footprint)

    def _scoring_inputs(self, observation, rates, offset, *, diagnostic=False):
        """Prepare rates on input support and data on the scored pixels.

        The last result selects rate tangents before the detector law. A
        masked input can contribute to a scored neighbour, but a nonfinite
        or clipped rate has no tangent. Offsets act after charge mixing.
        """
        check_electrons(rates)
        if not diagnostic:
            require_float64("Detector log density")
        observation._check_binding()
        if rates.n_pix is not None or rates.variance is not None:
            raise ValueError("an observation requires per-pixel rates")
        if observation.observable != self.observable:
            raise ValueError(
                f"observation holds {observation.observable!r} but "
                f"{type(self).__name__} scores {self.observable!r}"
            )
        if observation.variance_source not in self.variance_sources:
            raise ValueError(
                f"observation variance_source {observation.variance_source!r} is "
                f"not accepted by {type(self).__name__}"
            )
        if tuple(rates.bands) != tuple(observation.bands):
            raise ValueError("rates bands must be the observation's bands")
        valid = observation.valid
        if len(rates.bands) != valid.shape[0]:
            raise ValueError("rates band axis must match the observation")
        spatial_shape = _component_shape(rates)[1:]
        if spatial_shape and (
            len(spatial_shape) != valid.ndim - 1
            or any(
                n not in (1, size)
                for n, size in zip(spatial_shape, valid.shape[1:], strict=True)
            )
        ):
            raise ValueError("rates spatial shape must match the observation")
        if self.count_law:
            _check_count_offset(observation, offset)
            offset = None
        elif observation.pedestal is not None:
            raise ValueError(
                f"{type(self).__name__} scores a continuous law but the "
                "observation was bound with a count pedestal"
            )
        dtype = float_dtype()
        if diagnostic:
            dtype = jnp.result_type(observation.observed, jnp.float32)
            if offset is not None:
                dtype = jnp.result_type(dtype, jnp.asarray(offset))
        footprint = self.rate_footprint
        support = self.input_support(valid)
        # Preserve native moments until subtraction from a wide observation.
        rate_dtype = None if diagnostic and footprint is None else dtype
        inputs = prepare_rates(
            rates, scored=valid, input_support=support, dtype=rate_dtype
        )
        observed = jnp.where(valid, observation.observed.astype(dtype), 0.0)
        offset = jnp.asarray(0.0 if offset is None else offset, dtype=dtype)
        offset = jnp.where(valid, align_offset(offset, valid.shape), 0.0)
        bad_rate = inputs.status != 0
        if footprint is not None:
            # Forward transport reverses the correlation used in input_support.
            bad_rate = valid & _dilate(bad_rate, jnp.flip(footprint))
        bad = bad_rate | ~jnp.isfinite(offset) | ~jnp.isfinite(observed)
        active_rate = inputs.active if footprint is not None else inputs.active & ~bad
        return (
            Rates(
                rates.bands,
                "electron",
                planet=inputs.total,
                status=rates.status,
                frame=rates.frame,
            ),
            jnp.where(bad, 0.0, observed),
            jnp.where(bad, 0.0, offset),
            _rate_status(bad),
            active_rate,
        )

    def _pixel_score(self, observation, rates, observed, offset):
        """Return safe log terms and per-pixel status bits for an independent law."""
        raise NotImplementedError("an independent detector must implement _pixel_score")

    def _score_terms(self, observation, rates, offset):
        """Sanitize inputs, then mask the law's terms and status."""
        if not self.pixels_independent:
            raise NotImplementedError("this detector has a joint pixel law")
        prepared, observed, offset, status, _ = self._scoring_inputs(
            observation, rates, offset
        )
        density, law_status = self._pixel_score(observation, prepared, observed, offset)
        valid = observation.valid
        return jnp.where(valid, density, 0.0), jnp.where(valid, status | law_status, 0)

    def _joint_score(self, observation, rates, offset):
        """Reduce the valid pixel scores and their status into one trial."""
        density, status = self._score_terms(observation, rates, offset)
        total = jnp.where(jnp.any(observation.valid), jnp.sum(density), 0.0)
        _, word = finish_status(status, 0, observation.valid, rates.status)
        return total, word

    def score(self, observation, rates, *, offset=None) -> tuple[Array, Array]:
        """Evaluate the joint score and trial status in one detector call.

        Args:
            observation: A bound exposure.
            rates: Band-integrated electron rates per pixel.
            offset: Optional electronic offset in the observable unit.

        Returns:
            Joint log density or mass (negative infinity on failure) and
            scalar int32 status.
        """
        total, status = self._joint_score(observation, rates, offset)
        return jnp.where(status == 0, total, -jnp.inf), status

    def log_prob(self, observation, rates, *, offset=None) -> Array:
        """Return the float64 joint log density or mass of the valid pixels.

        Args:
            observation: Bound exposure.
            rates: Band-integrated Rates in electron/s per pixel.
            offset: Electronic offset per pixel for the exposure, in electrons
                (counted frames for a count law).
                A count law accepts only the concrete
                pedestal given to ``bind`` or None.

        Returns:
            Scalar joint score, or negative infinity at a trial wall.

        Raises:
            NotImplementedError: If a joint-pixel subclass omits its own score.
        """
        return self.score(observation, rates, offset=offset)[0]

    def pixel_log_prob(self, observation, rates, *, offset=None) -> Array:
        """Return one log density or mass per pixel for an independent law.

        The detector judges its own status bits per pixel, while an upstream
        status word, a per-proposal scalar, applies to every pixel.

        Args:
            observation: Bound exposure.
            rates: Band-integrated Rates in electron/s per pixel.
            offset: Electronic term in the observable unit (electrons or counted
                frames). A count law accepts only a concrete value equal to the
                pedestal given to ``bind``, or None.

        Returns:
            Pixel scores with zero at masked pixels.

        Raises:
            NotImplementedError: If the law couples pixels.
        """
        density, status = self._score_terms(observation, rates, offset)
        return jnp.where(
            observation.valid & ((status | rates.status) != 0), -jnp.inf, density
        )

    def status(self, observation, rates, *, offset=None) -> Array:
        """Return the trial word combining upstream and detector status bits.

        Args:
            observation: Bound exposure.
            rates: Band-integrated Rates in electron/s per pixel.
            offset: Electronic term in the observable unit (electrons or counted
                frames). A count law accepts only a concrete value equal to the
                pedestal given to ``bind``, or None.

        Returns:
            Int32 scalar, zero for a trial within the scoring domain.
        """
        return self.score(observation, rates, offset=offset)[1]

    def residual(self, observation, rates, *, offset=None) -> DetectorResidual:
        """Whiten the observed minus expected image on the scoring support.

        Independent pixels use their marginal standard deviation, including
        for count laws (Pearson residuals). These diagnostics can run at
        native precision when the law supports it. Joint laws use their own
        whitener and share the trial status across all scored pixels.

        Args:
            observation: One exposure in the detector observable.
            rates: Band-integrated electron/s per pixel, including every input
                that contributes to a scored pixel.
            offset: Electronic offset in the observable unit. A count law
                accepts only its bound pedestal or None.

        Returns:
            Residual, defined mask and status. Unscored pixels, rejected
            trials, unsupported observations and zero variance give NaN
            with zero derivative.
        """
        prepared, observed, pedestal, bits, _ = self._scoring_inputs(
            observation, rates, offset, diagnostic=self.pixels_independent
        )
        mean, variance = self.mean_and_variance(
            prepared, observation.plan, variance=observation.variance
        )
        dtype = jnp.result_type(observed, mean, variance)
        delta = observed.astype(dtype) - (mean.astype(dtype) + pedestal)
        variance = variance.astype(dtype)
        defined = jnp.isfinite(delta) & jnp.isfinite(variance) & (variance > 0)
        if self.pixels_independent:
            # A custom pixel mass can restrict support beyond the moment law.
            if type(self).pixel_log_prob is not AbstractDetector.pixel_log_prob:
                density = self.pixel_log_prob(observation, rates, offset=offset)
            else:
                density, law_bits = self._pixel_score(
                    observation, prepared, observed.astype(dtype), pedestal
                )
                bits = bits | law_bits
            defined &= jnp.isfinite(density)
        else:
            bits = bits | self.status(observation, rates, offset=offset)

        status = jnp.where(observation.valid, bits | rates.status, 0)
        defined &= observation.valid & (status == 0)
        delta = jnp.where(defined, delta, 0.0)
        if self.pixels_independent:
            value = delta / jnp.sqrt(jnp.where(defined, variance, 1.0))
        else:
            value = self.whiten(observation, delta, rates, offset=offset)
        return DetectorResidual(jnp.where(defined, value, jnp.nan), defined, status)

    def information(self, observation, rates, *, offset=None) -> AbstractInformation:
        """Return the local expected-information operator, where supported.

        Args:
            observation: Bound exposure.
            rates: Band-integrated Rates in electron/s per pixel.
            offset: Base electronic term in the observable unit.

        Returns:
            Expected information at the base, acting on rate and offset tangents.

        Raises:
            NotImplementedError: If the detector has no expected information.
        """
        raise NotImplementedError("this detector has no expected-information operator")

    def whiten(self, observation, residual, rates, *, offset=None) -> Array:
        """Whiten an observable residual for a Gaussian-family scoring law.

        Args:
            observation: Bound exposure.
            residual: Residual image in the observable unit.
            rates: Band-integrated Rates in electron/s per pixel.
            offset: Base electronic term in the observable unit.

        Returns:
            Residual whitened at the stated base.

        Raises:
            NotImplementedError: If the detector has no Gaussian whitener.
        """
        raise NotImplementedError("this detector has no Gaussian whitener")


def _check_count_offset(observation, offset):
    """Require a concrete offset equal to the pedestal the binding recorded."""
    if offset is None:
        return
    if not is_concrete(offset):
        raise ValueError(
            "a count law takes no traced offset: its pedestal is fixed by "
            "bind(pedestal=...)"
        )
    given = np.asarray(offset, dtype=np.float64)
    given = align_offset(given, observation.observed.shape, xp=np)
    if observation.pedestal is not None and not is_concrete(observation.pedestal):
        # The bound pedestal is a traced argument of the caller's jit, so only
        # the shape and concreteness of the offset can be checked here.
        return
    bound = (
        np.zeros(())
        if observation.pedestal is None
        else np.asarray(observation.pedestal, dtype=np.float64)
    )
    try:
        same = np.array_equal(*np.broadcast_arrays(given, bound))
    except ValueError:
        same = False
    if not same:
        raise ValueError(
            f"offset {offset!r} differs from the bound pedestal "
            f"{None if observation.pedestal is None else bound!r}: a count law "
            "is scored at the pedestal given to bind"
        )


def require_concrete_offset(detector, offset):
    """Refuse a traced offset on a count law.

    Args:
        detector: Detector whose ``count_law`` decides.
        offset: Electronic pedestal, or None.

    Raises:
        ValueError: If the detector is a count law and the offset is traced.
    """
    if detector.count_law and offset is not None and not is_concrete(offset):
        raise ValueError(
            f"{type(detector).__name__} is a count law: its offset must be concrete"
        )


def offset_mean(mean, offset):
    """Apply an electronic term without promoting a no-offset draw.

    Args:
        mean: Mean image.
        offset: Electronic pedestal, or None.

    Returns:
        ``mean`` plus the offset, broadcast; ``mean`` itself for no offset.
    """
    if offset is None:
        return mean
    return mean + align_offset(offset, mean.shape)


def coadded_moments(
    rates: Rates,
    plan: FramePlan,
    *,
    dark,
    cic,
    read,
    excess,
    offset=None,
    sum_bands: bool = False,
) -> tuple[Array, Array]:
    """Mean and variance of the electron count of a coadded frame stack.

    The law behind ``AbstractFrameDetector.mean_and_variance``, free of any
    detector so another detector can reuse it with its own terms (read noise
    zero for the charge alone).

    Args:
        rates: Band-integrated Rates in electron/s.
        plan: Frame time and frame count per band.
        dark: Dark current in electrons per pixel per second.
        cic: Clock-induced charge in electrons per pixel per frame.
        read: Read noise in electrons rms per frame.
        excess: Excess noise factor squared, at least one.
        offset: Electronic pedestal added to the mean in electrons.
        sum_bands: Whether to sum over the band axis.

    Returns:
        Mean and variance, each of shape ``(W, *spatial)`` (``spatial`` only
        when ``sum_bands`` is True).

    Raises:
        ValueError: If variance rates have no ``n_pix``.
    """
    check_electrons(rates)
    if rates.variance is not None and rates.n_pix is None:
        raise ValueError(
            "variance rates describe a weighted aperture and need n_pix; "
            "per-pixel rates carry no separate variance record"
        )

    valid_charge = jnp.isfinite(dark) & jnp.isfinite(cic)
    valid_variance = jnp.isfinite(read**2) & jnp.isfinite(excess)
    # Keep the transpose of moment arithmetic finite on rejected trials.
    dark = jnp.where(valid_charge, dark, jnp.zeros_like(dark))
    cic = jnp.where(valid_charge, cic, jnp.zeros_like(cic))
    read = jnp.where(valid_variance, read, jnp.zeros_like(read))
    excess = jnp.where(valid_variance, excess, jnp.ones_like(excess))

    def poisson_counts(rate, pixels):
        live_time, frames = plan._for_bands(
            rates.bands,
            rate.ndim,
            rate,
            pixels,
            dark,
            cic,
        )
        pixels = jnp.asarray(pixels, dtype=live_time.dtype)
        counts = (rate + pixels * dark) * live_time + (pixels * cic * frames)
        return counts

    total = moment_rate(rates)
    n_pix = _per_band_pixels(rates.n_pix, total)
    mean = poisson_counts(total, n_pix)
    variance_pixels = n_pix
    shot_variance = mean
    if rates.variance is not None:
        shot_total = moment_rate(rates.variance, dtype=mean.dtype)
        if rates.variance.n_pix is not None:
            variance_pixels = _per_band_pixels(rates.variance.n_pix, shot_total)
        shot_variance = poisson_counts(shot_total, variance_pixels)
    _, frames = plan._for_bands(
        rates.bands,
        shot_variance.ndim,
        shot_variance,
        variance_pixels,
        excess,
        read,
    )
    variance_pixels = jnp.asarray(variance_pixels, dtype=frames.dtype)
    variance = excess * shot_variance + (variance_pixels * read**2 * frames)
    mean = jnp.where(valid_charge, mean, mean.dtype.type(jnp.nan))
    variance = jnp.where(
        valid_charge & valid_variance, variance, variance.dtype.type(jnp.nan)
    )
    if offset is not None:
        mean = offset_mean(mean, offset)
        variance = jnp.broadcast_to(align_band(variance, mean.ndim), mean.shape)
    if sum_bands:
        return jnp.sum(mean, axis=0), jnp.sum(variance, axis=0)
    return mean, variance


def coadded_draw(
    key: Array, rates: Rates, plan: FramePlan, *, dark, cic, read, excess, offset=None
) -> Array:
    """Sample the analog electron count of a coadded frame stack.

    The draw behind ``Detector.draw``, free of any detector so another detector
    can reuse it with its own terms (read noise zero for the charge alone).

    Args:
        key: JAX PRNG key.
        rates: Per-pixel Rates in electron/s.
        plan: Frame time and frame count per band.
        dark: Dark current in electrons per pixel per second.
        cic: Clock-induced charge in electrons per pixel per frame.
        read: Read noise in electrons rms per frame.
        excess: Excess noise factor squared, at least one.
        offset: Electronic pedestal in electrons.

    Returns:
        Sampled electron counts, shape ``(W, *spatial)``.
    """
    rate = per_pixel_rate(rates)
    excess = jnp.asarray(excess)
    live_time, frames = plan._for_bands(
        rates.bands, rate.ndim, rate, dark, cic, excess, read
    )
    key_source, key_cic, key_gain, key_read = jax.random.split(key, 4)
    source_mean = (rate + dark) * live_time
    # JAX's default float32 rejection test distorts variance at high counts.
    source = jax.random.poisson(key_source, source_mean, method="approximate")
    cic_counts = jax.random.poisson(
        key_cic, cic * frames, shape=source.shape, method="approximate"
    )
    counts = (source + cic_counts).astype(source_mean.dtype)

    def amplified(counts):
        # Guarded so the unused branch stays finite when a batched
        # ``cond`` evaluates both sides at F2 = 1.
        theta_raw = excess - 1.0
        theta = jnp.where(theta_raw > 0, theta_raw, theta_raw.dtype.type(1))
        gain = jax.random.gamma(
            key_gain, jnp.maximum(counts, 1.0) / theta, dtype=counts.dtype
        )
        return jnp.where(counts > 0, theta * gain, counts.dtype.type(0))

    signal = jax.lax.cond(excess > 1.0, amplified, lambda n: n, counts)
    noise = (
        read
        * jnp.sqrt(frames)
        * jax.random.normal(key_read, shape=source.shape, dtype=source_mean.dtype)
    )
    return offset_mean(signal + noise, offset)


class AbstractFrameDetector(AbstractDetector):
    """Shared frame timing, QE and compound-count moments.

    Attributes:
        pixels_independent: These frame laws treat pixels independently.
        plan_type: Frame integration plan.
        variance_sources: Modeled variance for the default frame law.
        aperture_reducible: Whether frame moments can serve the calculator.
        has_information: Whether the frame law supplies expected information.
        has_factor: Whether the frame law supplies an information factor.
        dark_current_e_per_pixel_s: Dark current in electrons per pixel per second.
        clock_induced_charge_e_per_pixel_frame: Spurious electrons per pixel per frame.
        read_noise_e_rms: Read noise in electrons rms per pixel per frame.
        excess_noise_factor_sq: Gain variance multiplier, at least one.
        read_time_s: Seconds spent reading a frame.
        overlaps_read: Whether collection continues during the read.
    """

    pixels_independent: ClassVar[bool] = True
    plan_type: ClassVar[type] = FramePlan
    variance_sources: ClassVar[tuple[str, ...]] = ("model",)
    aperture_reducible: ClassVar[bool] = True
    has_information: ClassVar[bool] = True
    has_factor: ClassVar[bool] = True

    dark_current_e_per_pixel_s: Array
    clock_induced_charge_e_per_pixel_frame: Array
    read_noise_e_rms: Array
    excess_noise_factor_sq: Array
    read_time_s: Array
    overlaps_read: bool = eqx.field(static=True)
    _qe: Array | None
    _qe_curve: SpectralResponse | None

    def __init__(
        self,
        *,
        pixel_scale_arcsec: float,
        shape: tuple[int, int],
        qe: ArrayLike | None = 1.0,
        qe_curve: tuple[ArrayLike, ArrayLike] | None = None,
        survival_fraction: ArrayLike = 1.0,
        dark_current_e_per_pixel_s: ArrayLike = 0.0,
        clock_induced_charge_e_per_pixel_frame: ArrayLike = 0.0,
        read_noise_e_rms: ArrayLike = 0.0,
        excess_noise_factor_sq: ArrayLike = 1.0,
        read_time_s: ArrayLike = 0.0,
        overlaps_read: bool = False,
        registration_mas: ArrayLike | None = None,
    ):
        """Create hardware with constant ``qe`` or a measured ``qe_curve``.

        ``qe_curve=(wavelengths_nm, efficiencies)`` overrides ``qe``.
        Interpolation is linear and QE is zero outside the measured range.
        Concrete QE and survival outside [0, 1] raise at construction;
        traced values must satisfy the same contract.

        Args:
            pixel_scale_arcsec: Detector pixel size in arcsec.
            shape: Detector pixel shape (ny, nx).
            qe: Constant quantum efficiency in [0, 1]. None gives fixed unit QE.
            qe_curve: Measured QE as (wavelengths in nm, efficiencies), overriding
                ``qe``.
            survival_fraction: Fraction of photons surviving the detector window.
            dark_current_e_per_pixel_s: Dark current in electrons per pixel per second.
            clock_induced_charge_e_per_pixel_frame: Clock-induced charge in electrons
                per pixel per frame.
            read_noise_e_rms: Read noise in electrons rms per pixel per frame.
            excess_noise_factor_sq: Variance multiplier F2 of the gain, at least one.
            read_time_s: Seconds spent reading a frame.
            overlaps_read: Whether collection continues during the read.
            registration_mas: Optional (x, y) displacement of the image on the
                detector in mas, (columns, rows), positive toward increasing
                pixel index.
        """
        self._qe = None if qe is None else as_float_leaf(qe)
        self._qe_curve = (
            None if qe_curve is None else SpectralResponse(*qe_curve, "qe", "zero")
        )
        super().__init__(
            pixel_scale_arcsec=pixel_scale_arcsec,
            shape=shape,
            survival_fraction=survival_fraction,
            registration_mas=registration_mas,
        )
        self.dark_current_e_per_pixel_s = as_float_leaf(dark_current_e_per_pixel_s)
        self.clock_induced_charge_e_per_pixel_frame = as_float_leaf(
            clock_induced_charge_e_per_pixel_frame
        )
        self.read_noise_e_rms = as_float_leaf(read_noise_e_rms)
        self.excess_noise_factor_sq = as_float_leaf(excess_noise_factor_sq)
        self.read_time_s = as_float_leaf(read_time_s)
        self.overlaps_read = overlaps_read

    def __check_init__(self):
        """Validate concrete QE values and measured wavelength samples."""
        for name in (
            "dark_current_e_per_pixel_s",
            "clock_induced_charge_e_per_pixel_frame",
            "read_noise_e_rms",
            "read_time_s",
        ):
            require_range(name, getattr(self, name), 0.0)
        require_range("excess_noise_factor_sq", self.excess_noise_factor_sq, 1.0)
        if self._qe is not None:
            require_range("QE", self._qe, 0.0, 1.0)
            if self._qe.ndim != 0:
                raise ValueError("constant QE must be scalar")

    @property
    def _qe_values(self):
        """Use _qe_curve.values for the measured powers."""
        return None if self._qe_curve is None else self._qe_curve.values

    def quantum_efficiency(self, wavelength_nm: ArrayLike) -> Array:
        """Return constant or linearly interpolated QE at every input wavelength.

        Args:
            wavelength_nm: Wavelengths in nm.

        Returns:
            Quantum efficiency in [0, 1], shaped like ``wavelength_nm``.
        """
        if self._qe_curve is None:
            qe = 1.0 if self._qe is None else self._qe
            return jnp.broadcast_to(qe, jnp.asarray(wavelength_nm).shape)
        return self._qe_curve(wavelength_nm)

    def spectral_breaks_nm(self) -> np.ndarray:
        """Tabulated QE wavelengths [nm]; empty for a constant QE.

        The linear interpolant has a kink at every table point, and the zero
        extension outside the table has a jump at both ends.

        Returns:
            Tabulated QE wavelengths in nm, or an empty array for a constant QE.
        """
        if self._qe_curve is None:
            return np.empty(0)
        return self._qe_curve.spectral_breaks_nm()

    def mean_and_variance(
        self,
        rates: Rates,
        plan: FramePlan,
        *,
        offset=None,
        variance=None,
        sum_bands: bool = False,
    ) -> tuple[Array, Array]:
        """Return electron count mean and variance, each ``(W, *spatial)``.

        Rates are in electron/s. A scalar plan applies to all
        bands. A (W,) field applies along axis zero and must match that axis.
        Dark current, CIC and read noise are paid once per pixel:
        ``rates.n_pix`` pixels, or one when it is None (per-pixel rates).
        For a weighted aperture, the rates are summed with w and
        ``rates.variance`` with w**2, each with its own sum of weights in
        ``n_pix``. Without variance rates the variance follows the mean
        rates; variance rates require ``n_pix``.
        F2 scales source, dark and CIC variance. Read noise adds independent
        per-frame variance. With ``sum_bands=True``, sum axis
        zero only, returning ``spatial`` (a scalar for aperture rates).
        Bands and pixels are independent in this model.

        Args:
            rates: Band-integrated Rates in electron/s.
            plan: Frame time and frame count per band.
            offset: Electronic pedestal added to the mean in electrons.
            variance: Reserved for laws using delivered variance.
            sum_bands: Whether to sum over the band axis.

        Returns:
            Mean and variance of the electron count, each of shape ``(W, *spatial)``
            (``spatial`` only when ``sum_bands`` is True).
        """
        require_concrete_offset(self, offset)
        if variance is not None:
            raise ValueError("variance is supplied by this detector's model")
        if offset is not None and jnp.ndim(offset) >= 2:
            rates = self._pixel_rates(rates)
        return coadded_moments(
            rates,
            plan,
            dark=self.dark_current_e_per_pixel_s,
            cic=self.clock_induced_charge_e_per_pixel_frame,
            read=self.read_noise_e_rms,
            excess=self.excess_noise_factor_sq,
            offset=offset,
            sum_bands=sum_bands,
        )

    def _fisher_moments(self, rates, plan):
        """Check legacy root inputs and preserve its closed-form-law guard."""
        cls = type(self)
        if cls.log_prob is not AbstractDetector.log_prob:
            raise NotImplementedError(
                f"{cls.__name__} overrides log_prob; its law has no closed-form "
                "Fisher root here. Override fisher_root with the root of that law."
            )
        check_electrons(rates)
        require_float64("Detector Fisher information", self, rates, plan)
        return self.mean_and_variance(rates, plan)

    def _pixel_rates(self, rates):
        """Expand uniform band rates on the declared grid before drawing pixels."""
        if rates.n_pix is not None or rates.variance is not None or rates.spectral:
            return rates
        if len(_component_shape(rates)) != 1:
            return rates
        shape = (len(rates.bands), *self.shape)
        return eqx.tree_at(
            lambda r: tuple(getattr(r, name) for name in r.component_names()),
            rates,
            tuple(
                jnp.broadcast_to(align_band(getattr(rates, name), 3), shape)
                for name in rates.component_names()
            ),
        )

    def _draw_rates(self, rates):
        """Floor raw per-pixel rates for samplers that use the moment path."""
        return Rates(
            rates.bands,
            "electron",
            planet=per_pixel_rate(self._pixel_rates(rates)),
            status=rates.status,
            frame=rates.frame,
        )


_LOG_TWO_PI = log(two_pi)
_STIRLING = (
    1.0 / 12.0,
    -1.0 / 360.0,
    1.0 / 1260.0,
    -1.0 / 1680.0,
    1.0 / 1188.0,
)


def _stirling_error(n):
    """Log n! - log(sqrt(2 pi n) (n / e)^n), by series above 15 and exactly below."""
    small = n <= 15.0
    safe = jnp.where(small, 15.5, n)
    inverse = 1.0 / safe
    square = inverse * inverse
    series = inverse * sum(
        coefficient * square**power for power, coefficient in enumerate(_STIRLING)
    )
    exact_n = jnp.where(small, n, 1.0)
    exact = (
        jsp.gammaln(exact_n + 1.0)
        - (exact_n + 0.5) * jnp.log(exact_n)
        + exact_n
        - 0.5 * _LOG_TWO_PI
    )
    return jnp.where(small, exact, series)


def _deviance(x, mean, log_mean):
    """X log(x / mean) + mean - x, by series where the two are close.

    The far branch takes ``log_mean`` so that a mean far below the count never
    forms the quotient, whose derivative overflows.
    """
    close = jnp.abs(x - mean) < 0.1 * (x + mean)
    safe_x = jnp.where(close, x, 1.0)
    safe_mean = jnp.where(close, mean, 1.0)
    v = (safe_x - safe_mean) / (safe_x + safe_mean)
    square = v * v
    series = (safe_x - safe_mean) * v
    term = 2.0 * safe_x * v
    for j in range(1, 14):
        term = term * square
        series = series + term / (2 * j + 1)
    far_x = jnp.where(close, 1.0, x)
    far_mean = jnp.where(close, 1.0, mean)
    far_log_mean = jnp.where(close, 0.0, log_mean)
    far = far_x * (jnp.log(far_x) - far_log_mean) + far_mean - far_x
    return jnp.where(close, series, far)


@jax.jit
def _poisson_log_mass(observed, intensity, offset):
    """Evaluate the translated count lattice and its intensity status together."""
    count = observed - offset
    # Subtracting a nonintegral pedestal can lose an ulp at an integer.
    nearest = jnp.rint(count)
    on_lattice = (observed == nearest + offset) & (nearest >= 0.0)
    bad = ~jnp.isfinite(intensity) | (intensity < 0)
    positive = (intensity > 0) & ~bad
    safe = jnp.where(positive, intensity, 1.0)
    # Loader (2000) avoids subtracting terms of order count * log(count).
    # Keep both logarithms benign in the unused zero-count branch under AD.
    nonzero = on_lattice & (nearest > 0)
    count = jnp.where(nonzero, nearest, 1.0)
    mean = jnp.where(nonzero, safe, 1.0)
    saddle = (
        -_deviance(count, mean, jnp.log(mean))
        - 0.5 * (_LOG_TWO_PI + jnp.log(count))
        - _stirling_error(count)
    )
    interior = jnp.where(nonzero, saddle, -safe)
    boundary = jnp.where(nearest == 0, -jnp.where(bad, 0.0, intensity), -jnp.inf)
    return jnp.where(
        on_lattice, jnp.where(positive, interior, boundary), -jnp.inf
    ), _rate_status(bad)


class AbstractPoissonDetector(AbstractFrameDetector):
    """Poisson count law shared by ideal and dark-current detectors.

    Attributes:
        observable: Integrated electron count.
        law: Exact Poisson law.
        count_law: Electron counts live on a lattice.
        has_information: The Poisson law supplies expected information.
        has_factor: The Poisson law supplies an information factor.
    """

    observable: ClassVar[str] = "electron"
    law: ClassVar[Literal["exact"]] = "exact"
    count_law: ClassVar[bool] = True
    has_information: ClassVar[bool] = True
    has_factor: ClassVar[bool] = True

    def __check_init__(self):
        """Reject noise terms outside the Poisson law."""
        require_range("read_noise_e_rms", self.read_noise_e_rms, 0.0, 0.0)
        require_range("excess_noise_factor_sq", self.excess_noise_factor_sq, 1.0, 1.0)

    def _check_observed(self, observed, valid, plan):
        """Check raw electron count values, which have no frame-count ceiling."""
        if not np.all(~valid | ((observed >= 0) & (observed == np.floor(observed)))):
            raise ValueError("observed electrons must be nonnegative integer counts")

    def _pixel_score(self, observation, rates, observed, offset):
        """Score the Poisson mass on the lattice translated by the pedestal."""
        intensity, _ = self.mean_and_variance(rates, observation.plan)
        intensity = intensity.astype(observed.dtype)
        return _poisson_log_mass(observed, intensity, offset)

    def information(self, observation, rates, *, offset=None) -> AbstractInformation:
        """Return Poisson information on rate tangents at a fixed pedestal.

        A translation moves the support of the mass function, so this
        information applies with the electronic offset held fixed. At a
        zero intensity the operator's status sets INFEASIBLE_RATE.

        Args:
            observation: Bound exposure.
            rates: Band-integrated Rates in electron/s per pixel.
            offset: Fixed pedestal in electrons.

        Returns:
            Local Fisher factor of the Poisson intensity.
        """
        rates, observed, _, bits, active_rate = self._scoring_inputs(
            observation, rates, offset
        )
        intensity, _ = self.mean_and_variance(rates, observation.plan)
        intensity = intensity.astype(observed.dtype)
        use, status = finish_status(
            bits,
            _rate_status((intensity <= 0) | ~jnp.isfinite(intensity)),
            observation.valid,
            rates.status,
        )
        live_time, _ = observation.plan._for_bands(
            rates.bands, intensity.ndim, intensity
        )
        rate_weight = jnp.where(
            use & active_rate, live_time / jnp.sqrt(jnp.where(use, intensity, 1.0)), 0.0
        )
        return _DiagonalInformation(
            rate_weight, None, None, status=status, count_law=True
        )

    def fisher_root(self, rates: Rates, plan: FramePlan) -> Array:
        """Return the legacy Poisson Fisher root 2 sqrt(mean).

        Args:
            rates: Band-integrated Rates in electron/s.
            plan: Frame time and frame count per band.

        Returns:
            Pixel roots, zero at nonpositive means.
        """
        mean, _ = self._fisher_moments(rates, plan)
        positive = mean > 0
        root = 2.0 * jnp.sqrt(jnp.where(positive, mean, 1.0))
        return jnp.where(positive, root, 0.0)


@partial(jax.jit, static_argnames=("model_variance",))
def _gaussian_value_and_slopes(observed, mean, variance, model_variance):
    """Evaluate the log density and its local mean and variance derivatives."""
    sigma = jnp.sqrt(variance)
    residual = observed - mean
    # Opposite-sign observations and means can overflow before scaling.
    z = jnp.where(
        jnp.isfinite(residual), residual / sigma, observed / sigma - mean / sigma
    )
    penalty = (0.5 * z) * z
    term = -penalty - 0.5 * (jnp.log(2.0 * jnp.pi) + jnp.log(variance))
    mean_slope = z / sigma
    variance_slope = (penalty - 0.5) / variance
    bad = ~jnp.isfinite(term) | ~jnp.isfinite(mean_slope)
    # A delivered variance is fixed while fitting rates and offsets.
    if model_variance:
        bad |= ~jnp.isfinite(variance_slope)
    return (
        jnp.where(bad, -jnp.inf, term),
        jnp.where(bad, 0.0, mean_slope),
        jnp.where(bad | ~jnp.isfinite(variance_slope), 0.0, variance_slope),
    )


@partial(jax.custom_jvp, nondiff_argnums=(3,))
def _gaussian_log_density(observed, mean, variance, model_variance):
    """Return the pixel value, with negative infinity marking a numerical wall."""
    return _gaussian_value_and_slopes(observed, mean, variance, model_variance)[0]


@_gaussian_log_density.defjvp
def _gaussian_log_density_jvp(model_variance, primals, tangents):
    """Use finite local coefficients before applying a tangent or cotangent."""
    term, mean_slope, variance_slope = _gaussian_value_and_slopes(
        *primals, model_variance
    )
    d_observed, d_mean, d_variance = tangents
    return term, mean_slope * (d_mean - d_observed) + variance_slope * d_variance


class AbstractGaussianDetector(AbstractFrameDetector):
    """Independent Gaussian scoring shared by modeled and delivered laws.

    Attributes:
        observable: Integrated electrons for the modeled frame law.
        count_law: The Gaussian law is continuous, so its offset is free.
        has_information: The Gaussian law supplies expected information.
        has_factor: The Gaussian law supplies an information factor.
    """

    observable: ClassVar[str] = "electron"
    count_law: ClassVar[bool] = False
    has_information: ClassVar[bool] = True
    has_factor: ClassVar[bool] = True

    def _gaussian_moments(self, observation, rates, observed, offset):
        """Get the scoring mean, safe variance and a variance/mean wall.

        Discarded pixels get a unit variance so that no operand of the score,
        or of its transpose, is formed from their placeholder values.
        """
        mean, variance = self.mean_and_variance(
            rates, observation.plan, variance=observation.variance
        )
        mean = mean.astype(observed.dtype) + offset
        variance = variance.astype(observed.dtype)
        bad = ~jnp.isfinite(mean) | ~jnp.isfinite(variance) | (variance <= 0)
        keep = observation.valid & ~bad
        return (
            jnp.where(keep, mean, 0.0),
            jnp.where(keep, variance, 1.0),
            _rate_status(bad & observation.valid),
        )

    def _pixel_score(self, observation, rates, observed, offset):
        """Score normalized Gaussian terms using safe operands at walls."""
        mean, variance, status = self._gaussian_moments(
            observation, rates, observed, offset
        )
        term = _gaussian_log_density(
            observed, mean, variance, observation.variance_source == "model"
        )
        bad = ~jnp.isfinite(term)
        return jnp.where(bad, 0.0, term), status | _rate_status(bad)

    def _joint_score(self, observation, rates, offset):
        """Flag sums beyond the finite range while preserving each pixel score."""
        total, status = super()._joint_score(observation, rates, offset)
        return total, status | _rate_status(~jnp.isfinite(total))

    def information(self, observation, rates, *, offset=None) -> AbstractInformation:
        """Return information including the covariance derivative of the law.

        Args:
            observation: Bound exposure.
            rates: Band-integrated Rates in electron/s per pixel.
            offset: Base electronic term in the observable unit.

        Returns:
            A factor on rate and offset tangents at the fixed base.
        """
        prepared, observed, offset, rate_status, active_rate = self._scoring_inputs(
            observation, rates, offset
        )

        def moments(rate):
            inputs = eqx.tree_at(lambda record: record.planet, prepared, rate)
            return self.mean_and_variance(
                inputs, observation.plan, variance=observation.variance
            )

        coupled = self.rate_footprint is not None
        if coupled:
            # An all-ones direction loses the individual off-diagonal slopes.
            (mean, variance), pushforward = jax.linearize(moments, prepared.planet)
        else:
            (mean, variance), (d_mean, d_variance) = diagonal_slopes(
                moments, prepared.planet
            )
        mean = mean.astype(observed.dtype) + offset
        variance = variance.astype(observed.dtype)
        bad = ~jnp.isfinite(mean) | ~jnp.isfinite(variance) | (variance <= 0)
        use, status = finish_status(
            rate_status, _rate_status(bad), observation.valid, rates.status
        )
        safe_variance = jnp.where(use, variance, 1.0)
        inverse_sigma = jnp.where(use, jax.lax.rsqrt(safe_variance), 0.0)
        if coupled:
            variance_weight = None
            if observation.variance_source == "model":
                variance_weight = jnp.where(
                    use, 1.0 / (jnp.sqrt(2.0) * safe_variance), 0.0
                )
            return _CoupledGaussianInformation(
                pushforward,
                active_rate & (status == 0),
                inverse_sigma,
                variance_weight,
                status=status,
            )
        use_rate = use & active_rate
        variance_rate = None
        if observation.variance_source == "model":
            variance_rate = jnp.where(
                use_rate, d_variance / (jnp.sqrt(2.0) * safe_variance), 0.0
            )
        return _DiagonalInformation(
            jnp.where(use_rate, d_mean * inverse_sigma, 0.0),
            inverse_sigma,
            variance_rate,
            status=status,
        )

    def whiten(self, observation, residual, rates, *, offset=None) -> Array:
        """Divide the valid residual by the standard deviation at this base.

        Args:
            observation: Bound exposure.
            residual: Residual in the observable unit.
            rates: Band-integrated Rates in electron/s per pixel.
            offset: Base electronic term in the observable unit.

        Returns:
            Dimensionless residual with zeros at masked pixels.
        """
        prepared, observed, offset, rate_status, _ = self._scoring_inputs(
            observation, rates, offset
        )
        _, variance, law_status = self._gaussian_moments(
            observation, prepared, observed, offset
        )
        use = observation.valid & ((rate_status | law_status | rates.status) == 0)
        return jnp.where(use, residual, 0.0) / jnp.sqrt(variance)

    def fisher_root(self, rates: Rates, plan: FramePlan) -> Array:
        """Return the legacy Gaussian root with mean and variance components.

        Args:
            rates: Band-integrated Rates in electron/s.
            plan: Frame time and frame count per band.

        Returns:
            Stacked root components, zero at nonpositive variances.
        """
        mean, variance = self._fisher_moments(rates, plan)
        positive = variance > 0
        safe_variance = jnp.where(positive, variance, 1.0)
        mean_part = mean / jnp.sqrt(jax.lax.stop_gradient(safe_variance))
        variance_part = jnp.log(safe_variance) / jnp.sqrt(2.0)
        return jnp.where(positive, jnp.stack([mean_part, variance_part]), 0.0)

    def _draw_gaussian(self, key, rates, plan, offset, variance):
        """Draw from the independent Gaussian moments."""
        mean, variance = self.mean_and_variance(
            self._draw_rates(rates), plan, offset=offset, variance=variance
        )
        return mean + jnp.sqrt(variance) * jax.random.normal(
            key, shape=mean.shape, dtype=variance.dtype
        )


@final
class IdealDetector(AbstractPoissonDetector):
    """QE-one detector with no dark, CIC, read, or excess noise."""

    def __init__(
        self,
        *,
        pixel_scale_arcsec: float,
        shape: tuple[int, int],
        survival_fraction: ArrayLike = 1.0,
        read_time_s: ArrayLike = 0.0,
        overlaps_read: bool = False,
        registration_mas: ArrayLike | None = None,
    ):
        """Create ideal hardware; survival and read overhead remain configurable.

        Args:
            pixel_scale_arcsec: Detector pixel size in arcsec.
            shape: Detector pixel shape (ny, nx).
            survival_fraction: Fraction of photons surviving the detector window.
            read_time_s: Seconds spent reading a frame.
            overlaps_read: Whether collection continues during the read.
            registration_mas: Optional (x, y) displacement of the image on the
                detector in mas, (columns, rows), positive toward increasing
                pixel index.
        """
        super().__init__(
            pixel_scale_arcsec=pixel_scale_arcsec,
            shape=shape,
            qe=None,
            survival_fraction=survival_fraction,
            read_time_s=read_time_s,
            overlaps_read=overlaps_read,
            registration_mas=registration_mas,
        )

    def spectral_breaks_nm(self) -> np.ndarray:
        """Unit QE has no wavelength breaks.

        Returns:
            An empty array.
        """
        return np.empty(0)

    def quantum_efficiency(self, wavelength_nm: ArrayLike) -> Array:
        """Return ones with the input wavelength shape.

        Args:
            wavelength_nm: Wavelengths in nm.

        Returns:
            Ones, shaped like ``wavelength_nm``.
        """
        wavelength_nm = jnp.asarray(wavelength_nm)
        return jnp.ones_like(wavelength_nm, dtype=jnp.result_type(wavelength_nm, 1.0))

    def draw(
        self, key: Array, rates: Rates, plan: FramePlan, *, offset=None, variance=None
    ) -> Array:
        """Draw Poisson source electrons and add the offset when given.

        The total rate is floored as in ``AbstractDetector.draw``, and a total
        below the floor raises.

        Args:
            key: JAX PRNG key.
            rates: Per-pixel Rates in electron/s.
            plan: Frame time and frame count per band.
            offset: Electronic pedestal in electrons.
            variance: Reserved for laws using delivered variance.

        Returns:
            Poisson electron counts with any supplied offset added, shape
            ``(W, *spatial)``.
        """
        require_concrete_offset(self, offset)
        if variance is not None:
            raise ValueError("variance is supplied by this detector's model")
        rate = per_pixel_rate(self._pixel_rates(rates))
        live_time, _ = plan._for_bands(rates.bands, rate.ndim, rate)
        counts = jax.random.poisson(key, rate * live_time, method="approximate")
        return offset_mean(counts, offset)

    def __repr__(self) -> str:
        """Summarize detector geometry and ideal yield.

        Returns:
            One-line summary string.
        """
        ny, nx = self.shape
        return (
            f"IdealDetector({ny}x{nx} @ {self.pixel_scale_arcsec:.3g} arcsec/px, "
            f"QE=1.00, survival={self.survival_fraction:.3g})"
        )


class Detector(AbstractGaussianDetector):
    """Analog Poisson, gamma gain and Gaussian read noise.

    The Gaussian score matches the analog draw's first two moments. At
    low occupancy the analog draw can differ markedly from a Gaussian.
    For example, at a mean of two electrons and zero read noise, the draw
    has an atom at zero with probability exp(-2).

    Empirical variance of the rate score divided by model information, from
    131,072 independent draws per cell in one 1 s frame. Columns give source
    electrons per pixel. The base setup uses 0.2 dark electrons/s, 0.3 CIC
    electrons/frame, 1.5 electrons rms read noise and F squared of 1.4.

    ==============  ======  ======  ======
    Noise setting     0.01       1     100
    ==============  ======  ======  ======
    Base             1.200   1.254   1.016
    Zero dark        1.171   1.244   1.016
    Zero CIC         1.126   1.257   1.009
    No read noise    3.984   2.143   1.016
    F squared = 1    1.062   1.097   1.012
    ==============  ======  ======  ======

    Attributes:
        law: Gaussian approximation matched to the analog moments.
    """

    law: ClassVar[Literal["moment_matched"]] = "moment_matched"

    def draw(
        self, key: Array, rates: Rates, plan: FramePlan, *, offset=None, variance=None
    ) -> Array:
        """Sample independent pixels/bands, shape ``(W, *spatial)``, n_pix=1.

        A (W,) plan field must match the leading axis of the rates.
        Draw source plus dark as Poisson, and CIC as an independent Poisson.
        Their sum N has mean and variance lambda. For F2=1 return N plus
        independent Gaussian read noise with variance sigma_r^2*n_frames.
        For F2>1 set theta=F2-1 and draw G|N ~ Gamma(N/theta, scale=theta);
        G=0 exactly when N=0. This sums independent unit-mean electron gains.
        E[G|N]=N, Var(G|N)=N*theta, so E[G]=lambda and
        Var(G)=E[N*theta]+Var(N)=lambda*(theta+1)=F2*lambda.
        Independent read noise adds sigma_r^2*n_frames to the variance.

        This continuous gain model matches the specified first two moments;
        it omits saturation, thresholds, gain-register location effects,
        interpixel correlations, and digitization. It is not a full sensor
        response model. Yield has already been applied by ``electrons``.

        The total source rate passes through ``floor_rate``: a negative total
        within ``RATE_FLOOR_RTOL`` of the frame peak is drawn as zero, and a
        more negative one raises, also under ``jit``, ``vmap`` and ``grad``.

        Args:
            key: JAX PRNG key.
            rates: Per-pixel Rates in electron/s.
            plan: Frame time and frame count per band.
            offset: Electronic pedestal in electrons.
            variance: Reserved for laws using delivered variance.

        Returns:
            Sampled electron counts, shape ``(W, *spatial)``.
        """
        if variance is not None:
            raise ValueError("variance is supplied by this detector's model")
        return coadded_draw(
            key,
            self._pixel_rates(rates),
            plan,
            dark=self.dark_current_e_per_pixel_s,
            cic=self.clock_induced_charge_e_per_pixel_frame,
            read=self.read_noise_e_rms,
            excess=self.excess_noise_factor_sq,
            offset=offset,
        )

    def __repr__(self) -> str:
        """Summarize geometry, yield, and noise parameters.

        Returns:
            One-line summary string.
        """
        ny, nx = self.shape
        qe = 1.0 if self._qe is None else self._qe
        qe_str = "spectral" if self._qe_curve is not None else f"{qe:.2f}"
        return (
            f"Detector({ny}x{nx} @ {self.pixel_scale_arcsec:.3g} arcsec/px, "
            f"QE={qe_str}, survival={self.survival_fraction:.3g}, "
            f"dark={self.dark_current_e_per_pixel_s:.2g} e-/s/px, "
            f"RN={self.read_noise_e_rms:.2g} e-/read, "
            f"CIC={self.clock_induced_charge_e_per_pixel_frame:.2g} e-/frame, "
            f"F2={self.excess_noise_factor_sq:.3g})"
        )


@final
class PoissonDetector(AbstractPoissonDetector):
    """Poisson electron counts with independent dark current and CIC."""

    def draw(
        self, key: Array, rates: Rates, plan: FramePlan, *, offset=None, variance=None
    ) -> Array:
        """Sample Poisson counts with a translated pedestal.

        Args:
            key: JAX PRNG key.
            rates: Per-pixel Rates in electron/s.
            plan: Frame time and frame count per band.
            offset: Electronic pedestal in electrons.
            variance: Reserved for laws using delivered variance.

        Returns:
            Sampled band image in electrons.
        """
        require_concrete_offset(self, offset)
        mean, _ = self.mean_and_variance(
            self._draw_rates(rates), plan, variance=variance
        )
        return offset_mean(jax.random.poisson(key, mean, method="approximate"), offset)


@final
class GaussianDetector(AbstractGaussianDetector):
    """Independent Gaussian draw with the analog detector's count moments.

    Empirical variance of the rate score divided by model information, from
    131,072 independent draws per cell in one 1 s frame. Columns give source
    electrons per pixel. The base setup uses 0.2 dark electrons/s, 0.3 CIC
    electrons/frame, 1.5 electrons rms read noise and F squared of 1.4.

    ==============  ======  ======  ======
    Noise setting     0.01       1     100
    ==============  ======  ======  ======
    Base             0.997   1.004   0.997
    Zero dark        1.000   1.005   0.999
    Zero CIC         0.993   1.000   0.994
    No read noise    1.011   0.997   1.006
    F squared = 1    0.996   0.983   1.003
    ==============  ======  ======  ======

    Attributes:
        law: Exact for the Gaussian draw.
    """

    law: ClassVar[Literal["exact"]] = "exact"

    def draw(
        self, key: Array, rates: Rates, plan: FramePlan, *, offset=None, variance=None
    ) -> Array:
        """Sample the same Gaussian law used for scoring.

        Args:
            key: JAX PRNG key.
            rates: Per-pixel Rates in electron/s.
            plan: Frame time and frame count per band.
            offset: Electronic pedestal in electrons.
            variance: Reserved for laws using delivered variance.

        Returns:
            Sampled band image in electrons.
        """
        return self._draw_gaussian(key, rates, plan, offset, variance)


@final
class DeliveredVarianceDetector(AbstractGaussianDetector):
    """Independent Gaussian conditional on a supplied variance plane.

    Conditioning treats the variance as fixed. This is an approximation
    when the pipeline estimates the variance from the measured counts.
    Given electron rates and delivered variance, the score is independent of
    QE, survival fraction, registration, read time, dark current, clock-induced
    charge, read noise and excess noise factor.

    Attributes:
        observable: Static choice of electron/s (default) or electron.
        law: Exact for the draw conditional on delivered variance.
        variance_sources: Only delivered variance is accepted.
        aperture_reducible: The likelihood needs a pixel variance plane.
    """

    observable: str = eqx.field(default="electron/s", static=True)
    law: ClassVar[Literal["exact"]] = "exact"
    variance_sources: ClassVar[tuple[str, ...]] = ("delivered",)
    aperture_reducible: ClassVar[bool] = False

    def __init__(
        self,
        *,
        pixel_scale_arcsec: float,
        shape: tuple[int, int],
        observable: str = "electron/s",
        qe: ArrayLike = 1.0,
        qe_curve: tuple[ArrayLike, ArrayLike] | None = None,
        survival_fraction: ArrayLike = 1.0,
        read_time_s: ArrayLike = 0.0,
        overlaps_read: bool = False,
        registration_mas: ArrayLike | None = None,
    ):
        """Set the observable and photon conversion for delivered data.

        Args:
            pixel_scale_arcsec: Detector pixel size in arcsec.
            shape: Detector pixel shape (ny, nx).
            observable: Quantity represented by the data and its variance.
            qe: Constant quantum efficiency.
            qe_curve: Optional measured wavelengths and quantum efficiencies.
            survival_fraction: Transmission of the detector window.
            read_time_s: Seconds spent reading a frame.
            overlaps_read: Whether collection continues during the read.
            registration_mas: Optional (x, y) image displacement in mas.
        """
        self.observable = observable
        super().__init__(
            pixel_scale_arcsec=pixel_scale_arcsec,
            shape=shape,
            qe=qe,
            qe_curve=qe_curve,
            survival_fraction=survival_fraction,
            read_time_s=read_time_s,
            overlaps_read=overlaps_read,
            registration_mas=registration_mas,
        )

    def __check_init__(self):
        """Restrict observables to units derived from electron rates."""
        if self.observable not in ("electron/s", "electron"):
            raise ValueError("observable must be 'electron/s' or 'electron'")

    def mean_and_variance(
        self,
        rates: Rates,
        plan: FramePlan,
        *,
        offset=None,
        variance=None,
        sum_bands: bool = False,
    ) -> tuple[Array, Array]:
        """Use either the rate or integrated counts and the supplied variance.

        Args:
            rates: Band-integrated Rates in electron/s per pixel.
            plan: Frame integration plan.
            offset: Electronic pedestal in the observable unit.
            variance: Delivered variance in the squared observable unit.
            sum_bands: Whether to sum independent band moments along axis zero.

        Returns:
            Model mean and supplied variance.

        Raises:
            ValueError: If variance or band-integrated electron rates are missing.
        """
        check_electrons(rates)
        if variance is None:
            raise ValueError("DeliveredVarianceDetector requires variance")
        mean = moment_rate(rates)
        if self.observable == "electron":
            live_time, _ = plan._for_bands(rates.bands, mean.ndim, mean)
            mean = mean * live_time
        variance = jnp.asarray(variance)
        ndim = max(mean.ndim, 3 if variance.ndim == 2 else variance.ndim)
        mean, variance = jnp.broadcast_arrays(
            align_band(mean, ndim), align_band(variance, ndim)
        )
        mean = offset_mean(mean, offset)
        if sum_bands:
            return jnp.sum(mean, axis=0), jnp.sum(variance, axis=0)
        return mean, variance

    def draw(
        self, key: Array, rates: Rates, plan: FramePlan, *, offset=None, variance=None
    ) -> Array:
        """Sample the Gaussian law conditional on the delivered variance.

        Args:
            key: JAX PRNG key.
            rates: Per-pixel Rates in electron/s.
            plan: Frame integration plan.
            offset: Electronic pedestal in the observable unit.
            variance: Delivered variance in the squared observable unit.

        Returns:
            Sampled band image in the observable unit.
        """
        return self._draw_gaussian(key, rates, plan, offset, variance)
