"""One photon-to-electron contract for detector statistics and sampling."""

import abc
from dataclasses import replace
from functools import partial
from math import isfinite
from typing import ClassVar, Literal, final

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.special as jsp
import numpy as np
from hwoutils.interpolation import interp_linear
from hwoutils.leaves import as_float_leaf, is_concrete, require_range
from hwoutils.precision import float_dtype, require_float64
from jax.typing import ArrayLike
from jaxtyping import Array

from optixstuff._emccd import _subnormal, binomial_log_mass, count_logs
from optixstuff._offset import as_offset_mas_leaf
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
    _floored_total,
)
from optixstuff.spectral import Knots, as_knots
from optixstuff.status import HEAD_ACCURACY, INFEASIBLE_RATE
from optixstuff.zero_point import ZeroPoint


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
    rate, bad, _ = _floored_total(rates, dtype=dtype)
    return eqx.error_if(
        rate,
        bad,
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
    return _floored_total(rates, dtype=dtype)[2]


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
                ``SelectedInstrument.detector_offset(live_time_s=...)`` returns
                the offset in electrons.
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
                ``SelectedInstrument.detector_offset(live_time_s=...)`` returns
                the offset in electrons.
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

    def _scoring_inputs(self, observation, rates, offset, *, diagnostic=False):
        """Prepare rates on input support and data on the scored pixels.

        The last result selects rate tangents before the detector law. A
        masked input can contribute to a scored neighbour, but a nonfinite
        or clipped rate has no tangent. Offsets act after charge mixing.
        """
        check_electrons(rates)
        if not diagnostic:
            require_float64("Detector log density")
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
        support = None if footprint is None else _dilate(valid, footprint)
        # Preserve native moments until subtraction from a wide observation.
        # IPC mixes the supported rates at the observation precision.
        rate_dtype = None if diagnostic and footprint is None else dtype
        floored, below, total = _floored_total(
            rates, valid, rate_dtype, support=support
        )
        observed = jnp.where(valid, observation.observed.astype(dtype), 0.0)
        offset = jnp.asarray(0.0 if offset is None else offset, dtype=dtype)
        offset = align_band(offset, valid.ndim)
        if jnp.broadcast_shapes(offset.shape, valid.shape) != valid.shape:
            raise ValueError(
                f"offset of shape {offset.shape} would enlarge the observation of "
                f"shape {valid.shape}; give a scalar, band or image offset"
            )
        offset = jnp.where(valid, offset, 0.0)
        bad_rate = below
        if footprint is not None:
            # Push invalid inputs forward to the outputs that need them.
            # Downstream scores and information only inspect scored bits.
            bad_rate = valid & _dilate(below, jnp.flip(footprint))
        bad = bad_rate | ~jnp.isfinite(offset) | ~jnp.isfinite(observed)
        active_rate = (
            valid & ~bad & (total >= 0)
            if support is None
            else support & ~below & (total >= 0)
        )
        return (
            Rates(
                rates.bands,
                "electron",
                planet=floored,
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
        return total, rates.status | jnp.bitwise_or.reduce(status, axis=None)

    def log_prob(self, observation, rates, *, offset=None) -> Array:
        """Return the float64 joint log density or mass of the valid pixels.

        Args:
            observation: Bound exposure.
            rates: Band-integrated Rates in electron/s per pixel.
            offset: Electronic offset per pixel for the exposure, in electrons
                (counted frames for a count law).
                ``SelectedInstrument.detector_offset(live_time_s=...)`` returns
                the offset in electrons. A count law accepts only the concrete
                pedestal given to ``bind`` or None.

        Returns:
            Scalar joint score, or negative infinity at a trial wall.

        Raises:
            NotImplementedError: If a joint-pixel subclass omits its own score.
        """
        total, status = self._joint_score(observation, rates, offset)
        return jnp.where(status == 0, total, -jnp.inf)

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
        _, status = self._joint_score(observation, rates, offset)
        return status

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
    ndim = observation.observed.ndim
    if given.ndim == 1 and ndim > 1:
        given = given.reshape(given.shape + (1,) * (ndim - 1))
    if np.broadcast_shapes(given.shape, observation.observed.shape) != (
        observation.observed.shape
    ):
        raise ValueError(
            f"offset of shape {given.shape} would enlarge the observation of "
            f"shape {observation.observed.shape}; give a scalar, band or image offset"
        )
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


def _rate_status(bad):
    """Encode an infeasible-rate predicate as int32."""
    return jnp.where(bad, jnp.int32(INFEASIBLE_RATE), jnp.int32(0))


def align_band(value, ndim):
    """Align a band vector with an image while leaving scalar values alone.

    Args:
        value: Array, a ``(W,)`` band vector or anything else.
        ndim: Number of dimensions of the image it is aligned with.

    Returns:
        ``value`` with trailing unit axes added when it is a band vector.
    """
    if value.ndim == 1 and ndim > 1:
        return value.reshape(value.shape + (1,) * (ndim - 1))
    return value


def _broadcast_offset(image, offset):
    """Expand a band image and pedestal to their shared shape."""
    offset = jnp.asarray(offset)
    ndim = max(image.ndim, 3 if offset.ndim == 2 else offset.ndim)
    return jnp.broadcast_arrays(align_band(image, ndim), align_band(offset, ndim))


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
    mean, offset = _broadcast_offset(mean, offset)
    return mean + offset


def _draw_rate(rates, offset, dtype=None):
    """Repeat a rate where an offset image is specified per pixel."""
    rate = per_pixel_rate(rates, dtype=dtype)
    return rate if offset is None else _broadcast_offset(rate, offset)[0]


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
    rate = _draw_rate(rates, offset)
    excess = jnp.asarray(excess)
    live_time, frames = plan._for_bands(
        rates.bands, rate.ndim, rate, dark, cic, excess, read
    )
    key_source, key_cic, key_gain, key_read = jax.random.split(key, 4)
    source_mean = (rate + dark) * live_time
    source = jax.random.poisson(key_source, source_mean)
    cic_counts = jax.random.poisson(key_cic, cic * frames, shape=source.shape)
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
    _qe_knots: Knots | None = eqx.field(static=True)
    _qe_values: Array | None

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
        if qe_curve is None:
            self._qe_knots, self._qe_values = None, None
        else:
            wavelengths_nm, efficiencies = qe_curve
            self._qe_knots = as_knots(wavelengths_nm)
            self._qe_values = as_float_leaf(efficiencies)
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
        if self._qe_knots is not None:
            qe = self._qe_values
            if qe.shape != (len(self._qe_knots),):
                raise ValueError(
                    "QE curve requires matching 1D arrays with >=2 samples"
                )
            require_range("QE", qe, 0.0, 1.0)

    def quantum_efficiency(self, wavelength_nm: ArrayLike) -> Array:
        """Return constant or linearly interpolated QE at every input wavelength.

        Args:
            wavelength_nm: Wavelengths in nm.

        Returns:
            Quantum efficiency in [0, 1], shaped like ``wavelength_nm``.
        """
        if self._qe_knots is None:
            qe = 1.0 if self._qe is None else self._qe
            return jnp.broadcast_to(qe, jnp.asarray(wavelength_nm).shape)
        return interp_linear(
            wavelength_nm, self._qe_knots, self._qe_values, left=0, right=0
        )

    def spectral_breaks_nm(self) -> np.ndarray:
        """Tabulated QE wavelengths [nm]; empty for a constant QE.

        The linear interpolant has a kink at every table point, and the zero
        extension outside the table has a jump at both ends.

        Returns:
            Tabulated QE wavelengths in nm, or an empty array for a constant QE.
        """
        if self._qe_knots is None:
            return np.empty(0)
        return self._qe_knots.nm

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

    def _draw_rates(self, rates, offset):
        """Floor raw per-pixel rates for samplers that use the moment path."""
        return Rates(
            rates.bands,
            "electron",
            planet=_draw_rate(rates, offset),
            status=rates.status,
            frame=rates.frame,
        )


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
        count = observed - offset
        # Subtracting a nonintegral pedestal can lose an ulp at an integer.
        nearest = jnp.rint(count)
        on_lattice = (observed == nearest + offset) & (nearest >= 0.0)
        bad = ~jnp.isfinite(intensity) | (intensity < 0)
        positive = (intensity > 0) & ~bad
        safe = jnp.where(positive, intensity, 1.0)
        count = jnp.where(on_lattice, nearest, 0.0)
        interior = count * jnp.log(safe) - safe - jsp.gammaln(count + 1.0)
        boundary = jnp.where(nearest == 0, -jnp.where(bad, 0.0, intensity), -jnp.inf)
        return jnp.where(
            on_lattice, jnp.where(positive, interior, boundary), -jnp.inf
        ), _rate_status(bad)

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
        bad = bits | _rate_status((intensity <= 0) | ~jnp.isfinite(intensity))
        status = rates.status | jnp.bitwise_or.reduce(
            jnp.where(observation.valid, bad, 0), axis=None
        )
        use = observation.valid & (status == 0)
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
            (mean, variance), (d_mean, d_variance) = jax.jvp(
                moments, (prepared.planet,), (jnp.ones_like(prepared.planet),)
            )
        mean = mean.astype(observed.dtype) + offset
        variance = variance.astype(observed.dtype)
        bad = ~jnp.isfinite(mean) | ~jnp.isfinite(variance) | (variance <= 0)
        bits = rate_status | _rate_status(bad)
        status = rates.status | jnp.bitwise_or.reduce(
            jnp.where(observation.valid, bits, 0), axis=None
        )
        use = observation.valid & (status == 0)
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
            self._draw_rates(rates, offset), plan, offset=offset, variance=variance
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
        rate = _draw_rate(rates, offset)
        live_time, _ = plan._for_bands(rates.bands, rate.ndim, rate)
        return offset_mean(jax.random.poisson(key, rate * live_time), offset)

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
            rates,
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
        qe_str = "spectral" if self._qe_knots is not None else f"{qe:.2f}"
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
            self._draw_rates(rates, offset), plan, variance=variance
        )
        return offset_mean(jax.random.poisson(key, mean), offset)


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
        mean = offset_mean(align_band(mean, ndim), offset)
        ndim = max(mean.ndim, ndim)
        mean, variance = jnp.broadcast_arrays(mean, align_band(variance, ndim))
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


@final
class EMCCDDetector(AbstractFrameDetector):
    """Count frames whose amplified charge plus read noise exceeds a threshold.

    Frames are independent with identical illumination. Rates must be constant
    over the frames of one Observation. Bind each constant segment separately
    for time-varying illumination. Input electrons are Poisson with mean
    (rate + dark) * frame_time + CIC, with CIC referred to the register input.
    An ideal high-gain register produces Gamma(n, scale=em_gain) output for
    n electrons and exactly zero for an empty register. Independent Gaussian
    output read noise precedes strict thresholding. The model excludes charge
    generated partway through the multiplication register. See Basden, Haniff
    and Mackay (2003) and Hirsch et al. (2013).

    The default float64 rule covers 0.01 to 2 input electrons per frame,
    thresholds from 0 to 50 gains and read noise from 0 to 1 gain rms. Other
    settings are accepted when the probability and rate-derivative bounds
    meet accuracy. These include the remaining Poisson tail, Gaussian read
    tails, Gauss-Legendre remainder and floating-point summation allowance.
    HEAD_ACCURACY marks an unresolved probability or rate derivative.
    A deterministic count has a point mass and undefined Fisher information.
    An electronic pedestal translates the count lattice and is held fixed
    for information.

    Attributes:
        observable: Number of frames counted at each pixel.
        law: Exact binomial within the probability accuracy domain.
        aperture_reducible: Thresholding acts on each pixel before summation.
        count_law: Frame counts live on a lattice.
        has_information: The count law supplies expected information.
        has_factor: The count law supplies an information factor.
        em_gain: Mean output electrons per input electron.
        threshold_e: Strict count threshold in output electrons.
        accuracy: Static relative error budget for both frame probabilities.
        max_electrons: Last input electron count retained explicitly.
        quadrature_order: Static Gauss-Legendre order on each read-noise panel.
    """

    observable: ClassVar[str] = "counted frame"
    law: ClassVar[Literal["exact"]] = "exact"
    aperture_reducible: ClassVar[bool] = False
    count_law: ClassVar[bool] = True
    has_information: ClassVar[bool] = True
    has_factor: ClassVar[bool] = True
    em_gain: Array
    threshold_e: Array
    accuracy: float = eqx.field(static=True)
    max_electrons: int = eqx.field(static=True)
    quadrature_order: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        pixel_scale_arcsec,
        shape,
        em_gain=1000.0,
        threshold_e=100.0,
        accuracy=1e-9,
        max_electrons=64,
        quadrature_order=48,
        **hardware,
    ):
        """Set the register properties and the numerical accuracy domain.

        Args:
            pixel_scale_arcsec: Pixel size in arcsec.
            shape: Pixel dimensions (ny, nx).
            em_gain: Positive register multiplication gain.
            threshold_e: Count threshold in output electrons.
            accuracy: Relative budget for the hit and miss probabilities.
            max_electrons: Positive integer cutoff of the Poisson mixture.
            quadrature_order: Positive integer order of the read integral.
            **hardware: Frame detector QE, registration, timing,
                dark current, input CIC and output read noise settings.
        """
        if "excess_noise_factor_sq" in hardware:
            raise TypeError(
                "EMCCDDetector fixes excess_noise_factor_sq at 2, the ideal "
                "register value, and does not accept it"
            )
        super().__init__(
            pixel_scale_arcsec=pixel_scale_arcsec,
            shape=shape,
            excess_noise_factor_sq=2.0,
            **hardware,
        )
        self.em_gain = as_float_leaf(em_gain)
        self.threshold_e = as_float_leaf(threshold_e)
        require_range("em_gain", self.em_gain, 0.0, open_low=True)
        require_range("threshold_e", self.threshold_e)
        require_range("accuracy", accuracy, 0.0, 1.0, open_low=True, open_high=True)
        for name, value in (
            ("max_electrons", max_electrons),
            ("quadrature_order", quadrature_order),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer")
        self.accuracy = float(accuracy)
        self.max_electrons = int(max_electrons)
        self.quadrature_order = int(quadrature_order)

    def count_log_probabilities(self, lam):
        """Compute log hit and miss probabilities for a single frame per pixel.

        Args:
            lam: Expected input electrons per frame, including dark and CIC.

        Returns:
            Log hit probability, log miss probability and an accuracy-failure
            mask, broadcast to the common pixel shape.
        """
        require_float64("EMCCD probability")
        dtype = float_dtype()
        lam = jnp.asarray(lam, dtype=dtype)
        gain = self.em_gain.astype(dtype)
        noise = self.read_noise_e_rms.astype(dtype)
        threshold = self.threshold_e.astype(dtype)
        hardware_ok = (
            jnp.isfinite(gain)
            & (gain > 0)
            & jnp.isfinite(noise)
            & (noise >= 0)
            & jnp.isfinite(threshold)
        )
        ok = jnp.isfinite(lam) & (lam >= 0)
        gain = jnp.where(hardware_ok, gain, 1.0)
        log_p, log_q, failed = count_logs(
            jnp.where(ok, lam, 0.0),
            jnp.where(hardware_ok, threshold, 0.0) / gain,
            jnp.where(hardware_ok, noise, 0.0) / gain,
            self.max_electrons,
            self.quadrature_order,
            self.accuracy,
        )
        return log_p, log_q, failed | ~ok | ~hardware_ok

    def _unresolved_source(self, rates, total):
        """Detect a tiny source whose lost components may exceed its budget."""
        subnormal = jnp.asarray(False)
        for name in rates.component_names():
            component = getattr(rates, name)
            if component.dtype == float_dtype():
                subnormal |= align_band(_subnormal(component), total.ndim)
        # Each flushed component can lose up to the smallest normal rate.
        # A source safely larger than that combined error remains resolved.
        bound = len(rates.component_names()) * jnp.finfo(total.dtype).tiny
        return subnormal & (jnp.abs(total) * self.accuracy <= bound)

    def _scoring_inputs(self, observation, rates, offset, *, diagnostic=False):
        """Check the raw source bits before the scoring total loses subnormals."""
        # Even diagnostic moments require float64. Widen before summation so
        # a representable float32 subnormal survives the count law.
        prepared, observed, offset, bits, active = super()._scoring_inputs(
            observation, rates, offset
        )
        unresolved = self._unresolved_source(rates, prepared.planet)
        bits = bits | jnp.where(unresolved, jnp.int32(HEAD_ACCURACY), jnp.int32(0))
        return prepared, observed, offset, bits, active

    def _frame_input(self, rates, plan, *, sampling=False, offset=None):
        """Apply dark current during collection and input CIC once per frame."""
        check_electrons(rates)
        require_float64("EMCCD count law")
        if rates.n_pix is not None or rates.variance is not None:
            raise ValueError("EMCCD thresholding requires per-pixel rates")
        dtype = float_dtype()
        rate = (
            _draw_rate(rates, offset, dtype=dtype)
            if sampling
            else moment_rate(rates, dtype=dtype)
        )
        _, frames = plan._for_bands(rates.bands, rate.ndim, rate)
        time = align_band(plan.frame_time_s.astype(rate.dtype), rate.ndim)
        lam = (
            rate + self.dark_current_e_per_pixel_s
        ) * time + self.clock_induced_charge_e_per_pixel_frame
        lam = jnp.where(self._unresolved_source(rates, rate), jnp.nan, lam)
        return lam, time, frames

    def _pixel_score(self, observation, rates, observed, offset):
        """Score the binomial count on its translated finite support."""
        lam, _, frames = self._frame_input(rates, observation.plan)
        log_p, log_q, failed = self.count_log_probabilities(lam)
        count = jnp.rint(observed - offset)
        support = (observed == count + offset) & (count >= 0) & (count <= frames)
        count = jnp.where(support, count, 0.0)
        misses = frames - count
        # C(N, k) = 1 / [r B(r, N-r+1)], r=min(k,N-k), for the cases where a
        # probability is too small for the saddle-point form, which needs
        # both frame probabilities as numbers.
        r = jnp.minimum(count, misses)
        safe_r = jnp.where(r > 0, r, 1.0)
        log_choose = jnp.where(
            frames < 4096,
            jsp.gammaln(frames + 1) - jsp.gammaln(count + 1) - jsp.gammaln(misses + 1),
            -jnp.log(safe_r) - jsp.betaln(safe_r, jnp.maximum(count, misses) + 1),
        )
        log_choose = jnp.where(
            r == 0, 0.0, jnp.where(r == 1, jnp.log(frames), log_choose)
        )
        direct = (
            log_choose
            + count * jnp.where(count > 0, log_p, 0.0)
            + misses * jnp.where(misses > 0, log_q, 0.0)
        )
        # Away from the end counts the saddle-point mass has no cancellation.
        # Either probability near the underflow threshold keeps the direct sum,
        # which has none to lose there.
        interior = (r >= 2) & (log_p > -690.0) & (log_q > -690.0)
        safe_count = jnp.where(interior, count, 2.0)
        safe_frames = jnp.where(interior, frames, 4.0)
        saddle = binomial_log_mass(
            safe_count,
            safe_frames,
            jnp.where(interior, log_p, -1.0),
            jnp.where(interior, log_q, -1.0),
        )
        value = jnp.where(interior, saddle, direct)
        return jnp.where(support, value, -jnp.inf), jnp.where(
            failed, jnp.int32(HEAD_ACCURACY), jnp.int32(0)
        )

    def mean_and_variance(
        self, rates, plan, *, offset=None, variance=None, sum_bands=False
    ):
        """Return the moments of the translated number of counted frames.

        Args:
            rates: Input electron/s per pixel.
            plan: Frame integration plan.
            offset: Additive pedestal in counted frames.
            variance: Reserved for delivered-variance laws.
            sum_bands: Sum independent band moments along the leading axis.

        Returns:
            Counted-frame mean and variance.
        """
        require_concrete_offset(self, offset)
        if variance is not None:
            raise ValueError("variance is supplied by this detector's model")
        lam, _, frames = self._frame_input(rates, plan)
        log_p, log_q, failed = self.count_log_probabilities(lam)
        # exp(log_p) alone loses the right derivative at the empty-register
        # atom. The miss log resolves small hit probabilities down to zero.
        p = jnp.where(log_p < log_q, -jnp.expm1(log_q), jnp.exp(log_p))
        # Where scoring sets HEAD_ACCURACY the probabilities are unresolved, so
        # the moments are undefined rather than an ordinary-looking number.
        mean = offset_mean(jnp.where(failed, jnp.nan, frames * p), offset)
        variance = jnp.where(failed, jnp.nan, frames * p * jnp.exp(log_q))
        variance = jnp.broadcast_to(align_band(variance, mean.ndim), mean.shape)
        if sum_bands:
            return mean.sum(axis=0), variance.sum(axis=0)
        return mean, variance

    def draw(self, key, rates, plan, *, offset=None, variance=None):
        """Draw a binomial count at each pixel from the threshold probability.

        Args:
            key: JAX random key.
            rates: Input electron/s per pixel.
            plan: Frame integration plan.
            offset: Electronic pedestal in counted frames.
            variance: Reserved for delivered-variance laws.

        Returns:
            Sampled counts plus the pedestal.
        """
        require_concrete_offset(self, offset)
        if variance is not None:
            raise ValueError("variance is supplied by this detector's model")
        lam, _, frames = self._frame_input(rates, plan, sampling=True, offset=offset)
        log_p, log_q, failed = self.count_log_probabilities(lam)
        # Sample the rarer outcome to retain misses even when exp(log_p)
        # rounds to unity. Unresolved probabilities draw NaN, as the moments
        # are NaN there and scoring reports HEAD_ACCURACY.
        misses = log_q < log_p
        rare_p = jnp.where(failed, 0.5, jnp.exp(jnp.minimum(log_q, log_p)))
        rare = jax.random.binomial(key, frames, rare_p, dtype=float_dtype())
        count = jnp.where(misses, frames - rare, rare)
        return offset_mean(jnp.where(failed, jnp.nan, count), offset)

    def simulate_frames(self, key, lam):
        """Simulate physical register outputs and threshold one frame per entry.

        Args:
            key: JAX random key.
            lam: Expected input electron counts including dark and CIC.

        Returns:
            Boolean hit for each independently realized frame.
        """
        require_float64("EMCCD frame simulation")
        lam, gain, noise, threshold = jnp.broadcast_arrays(
            jnp.asarray(lam, dtype=float_dtype()),
            self.em_gain,
            self.read_noise_e_rms,
            self.threshold_e,
        )
        input_key, gain_key, read_key = jax.random.split(key, 3)
        electrons = jax.random.poisson(input_key, lam)
        output = (
            jax.random.gamma(gain_key, jnp.maximum(electrons, 1), dtype=lam.dtype)
            * gain
        )
        read = noise * jax.random.normal(read_key, shape=lam.shape, dtype=lam.dtype)
        return jnp.where(electrons > 0, output, 0.0) + read > threshold

    def information(self, observation, rates, *, offset=None):
        """Return the binomial information factor with the pedestal held fixed.

        Args:
            observation: Bound counted-frame exposure.
            rates: Input electron/s per pixel.
            offset: Fixed count pedestal.

        Returns:
            Rate information with a status bit at deterministic probabilities.
        """
        prepared, _, _, bits, active = self._scoring_inputs(observation, rates, offset)
        lam, time, frames = self._frame_input(prepared, observation.plan)

        def logs(value):
            log_p, log_q, failed = self.count_log_probabilities(value)
            return (log_p, log_q), failed

        (log_p, log_q), (dlog_p, dlog_q), failed = jax.jvp(
            logs, (lam,), (jnp.ones_like(lam),), has_aux=True
        )
        interior = jnp.isfinite(log_p) & jnp.isfinite(log_q)
        bits = (
            bits
            | _rate_status(~interior)
            | jnp.where(failed, jnp.int32(HEAD_ACCURACY), jnp.int32(0))
        )
        status = rates.status | jnp.bitwise_or.reduce(
            jnp.where(observation.valid, bits, 0), axis=None
        )
        # Differentiate the smaller probability to avoid loss of significance
        # at either end of the binomial parameter interval.
        delta = jnp.where(interior, log_p - log_q, 0.0)
        slope = jnp.where(delta <= 0, dlog_p, -dlog_q) * jnp.exp(-0.5 * jnp.abs(delta))
        weight = jnp.where(
            observation.valid & active & (status == 0),
            jnp.sqrt(frames) * time * slope,
            0.0,
        )
        return _DiagonalInformation(weight, None, None, status=status, count_law=True)
