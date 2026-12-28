"""Errors of a wavefront that nobody names, stated where they arise.

A telescope has thousands of small errors in its mirrors that no list holds. What people
know of them is how strong they are at each scale and how long they last. That is
:class:`WavefrontError`: a power spectrum on the entrance pupil, with a memory. No stop,
no mask and no wavelength is in it, so all cameras of a telescope can share it, and the
optics of each turn it into speckles.

People quote other things. Three ways lead here::

    WavefrontError.from_rms(8.0, 2.5, (0.15, 3.0), tau_s, amplitude_rms=0.0)
    error, made = fit_contrast(curve, optics, 4440.0, tau_s, separation_arcsec)
    fit_contrast(changing_light(change, light, lag_s, tau_s), optics, 4440.0, tau_s)

:class:`PowerLawWavefrontError` says the same with one strength and one slope, which is
little enough for frames to tell. These are statistics, which many mirrors share. The
errors of one mirror are in :mod:`optixstuff.wavefront_error_map`.
"""

from abc import abstractmethod
from dataclasses import replace
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.leaves import (
    as_float_leaf,
    is_concrete,
    optional,
    require_increasing,
    require_range,
)
from jaxtyping import Array, ArrayLike
from priorities import forgotten

from optixstuff.optics import AbstractOptics
from optixstuff.starlight import Ripples, spread_power, turned_grid, wave_axis

__all__ = [
    "AbstractWavefrontError",
    "PowerLawWavefrontError",
    "WavefrontError",
    "changing_light",
    "fit_contrast",
]

_EDGE = 1e-6  # tol: algorithm, width of the end of a range, several float32 spacings


class AbstractWavefrontError(eqx.Module):
    """How strong the errors on an entrance pupil are at each scale, and how long.

    Attributes:
        tau_s: Memory in seconds: an error forgets as ``exp(-lag / tau_s)``. Infinite
            for errors that stay.
        settle_s: Time in seconds in which an error follows what drives it, or None for
            one that follows at once.
    """

    numbers: ClassVar[tuple[str, ...]] = ("path", "amplitude")
    """What the light of one mirror can tell of it: the arguments of :meth:`moved`."""

    tau_s: eqx.AbstractVar[Array]
    settle_s: eqx.AbstractVar[Array | None]

    @abstractmethod
    def at(self, cycles_per_m: Array) -> tuple[Array, Array]:
        """Return the power of path and of amplitude at some frequencies.

        Path is in nm^2 and the logarithm of the amplitude has no unit, both per square
        of a cycle per meter over the whole plane of frequencies.
        """

    @abstractmethod
    def moved(self, path: ArrayLike = 0.0, amplitude: ArrayLike = 0.0):
        """Return errors of another size.

        Args:
            path: Natural logarithm of a factor on the rms of the optical path.
            amplitude: The same for the amplitude.
        """


def _check_times(tau_s, settle_s) -> None:
    """Refuse a memory or a settling time that cannot be."""
    if tau_s.shape or (settle_s is not None and settle_s.shape):
        raise ValueError("expected one memory, and one settling time or None")
    # As NumPy arrays, which stay numbers inside a compiled function.
    if settle_s is not None and is_concrete(settle_s):
        if not 0 < np.asarray(settle_s) < np.inf:
            raise ValueError(f"settle_s must be above 0 and finite, got {settle_s}")
    if is_concrete(tau_s) and not np.asarray(tau_s) > 0:
        raise ValueError(f"tau_s must be above 0, got {tau_s}")


class WavefrontError(AbstractWavefrontError):
    """A power spectrum of errors on the entrance pupil, and how long they last.

    A ripple of ``f`` cycles per meter sends light to an angle of ``f`` wavelengths per
    meter, whatever the diameter that an optic is drawn for. So frequencies are counted
    per meter of the pupil.

    **Path and amplitude.** An error of path fades with the wavelength. An error of
    amplitude, such as a coating that is uneven, does not. Behind a pupil and a mask
    that are real, as a Lyot spot is, either of them alone puts the same light on both
    sides of the star, and both together need not. A law that takes all of it as path
    cleans one side of an image with the other. If half of the light is amplitude, that
    quotes errors 5 to 18 times too small for a planet, where the errors change between
    two rolls 180 degrees apart. Equal light from both quotes what is there to 1
    percent, and too much by up to 16 percent if one of them is alone. Errors that stay
    are compared at one place of the pupil's image in both rolls, so there the share
    does not matter.

    **How long.** Errors that stay and errors that change are two of these.

    Attributes:
        path_nm2: Power of the optical path in nm^2 per square of a cycle per meter, a
            number for all frequencies or one for each of ``cycles_per_m``.
        amplitude: Power of the logarithm of the amplitude, in the same way.
        tau_s: Memory in seconds: an error forgets as ``exp(-lag / tau_s)``. Infinite
            for errors that stay.
        settle_s: Time in seconds in which an error follows what drives it, or None for
            one that follows at once. With it the memory is that of the drive, and the
            error moves smoothly over short times, as ``priorities.correlation`` says.
        cycles_per_m: Frequencies of the values, increasing, shape ``(R,)``, or None.
            The spectrum is straight between them, and the first and the last value go
            on.
    """

    path_nm2: Array = eqx.field(converter=as_float_leaf)
    amplitude: Array = eqx.field(converter=as_float_leaf)
    tau_s: Array = eqx.field(converter=as_float_leaf)
    cycles_per_m: Array | None = eqx.field(
        default=None, converter=optional(as_float_leaf)
    )
    settle_s: Array | None = eqx.field(
        default=None, converter=optional(as_float_leaf), kw_only=True
    )

    def __check_init__(self):
        """Refuse negative power and values that do not fit their frequencies."""
        require_range("path_nm2", self.path_nm2, 0.0)
        require_range("amplitude", self.amplitude, 0.0)
        places = self.cycles_per_m
        wanted = () if places is None else places.shape
        if self.path_nm2.shape != wanted or self.amplitude.shape != wanted:
            raise ValueError("expected one power, or one for each frequency")
        _check_times(self.tau_s, self.settle_s)
        if places is not None:
            require_increasing("cycles_per_m", places)
            require_range("cycles_per_m", places, 0.0)

    def at(self, cycles_per_m: Array) -> tuple[Array, Array]:
        """Return the power of path and of amplitude at some frequencies."""
        if self.cycles_per_m is None:
            shape = cycles_per_m.shape
            return (
                jnp.broadcast_to(self.path_nm2, shape),
                jnp.broadcast_to(self.amplitude, shape),
            )
        return tuple(
            jnp.interp(cycles_per_m, self.cycles_per_m, power)
            for power in (self.path_nm2, self.amplitude)
        )

    def moved(self, path=0.0, amplitude=0.0) -> "WavefrontError":
        """Return the same spectrum with a factor ``exp(path)`` on the rms."""
        path_nm2 = self.path_nm2 * jnp.exp(2 * path)
        factor = jnp.exp(2 * amplitude)
        return replace(self, path_nm2=path_nm2, amplitude=self.amplitude * factor)

    @classmethod
    def from_rms(
        cls,
        path_rms_nm: ArrayLike,
        slope: float,
        cycles_per_m: tuple[float, float],
        tau_s: ArrayLike,
        *,
        amplitude_rms: ArrayLike,
        settle_s: ArrayLike | None = None,
    ) -> "WavefrontError":
        """State an rms with a power law, as a polishing or a stability budget does.

        Args:
            path_rms_nm: Optical path, rms over a large sheet. An error of a mirror's
                surface counts twice.
            slope: The power falls as the frequency to minus this, 2.5 for example.
            cycles_per_m: Lowest and highest frequency. There is no power beyond them.
                Leave out what the named modes of a drift hold already.
            tau_s: Memory of these errors.
            amplitude_rms: Rms of the logarithm of the amplitude with the same slope. No
                number in nm says it, so it has no default. The light is even between
                the two where it is ``2 * pi * path_rms_nm / wavelength_nm``.
            settle_s: Settling time of these errors, or None.
        """
        low, high = _check_ends(cycles_per_m)
        inside = np.geomspace(low, high, 65)
        f = np.concatenate(([low * (1 - _EDGE)], inside, [high * (1 + _EDGE)]))
        power = np.concatenate(([0.0], (inside / low) ** -float(slope), [0.0]))
        # The square of the rms is the integral of the power over the plane.
        step, here, there = np.diff(f), f[:-1], f[1:]
        mean = here * (2 * power[:-1] + power[1:]) + there * (
            power[:-1] + 2 * power[1:]
        )
        power = power / (2 * np.pi * np.sum(step * mean) / 6)
        path, log_amplitude = (
            as_float_leaf(x) ** 2 for x in (path_rms_nm, amplitude_rms)
        )
        return cls(path * power, log_amplitude * power, tau_s, f, settle_s=settle_s)


class PowerLawWavefrontError(AbstractWavefrontError):
    """Errors on the entrance pupil whose power falls as a power of the frequency.

    It has few enough numbers that the frames of a star can tell them. Where a budget
    or a measurement gives the power at many frequencies, take :class:`WavefrontError`.

    Below the lowest frequency the power is as large as there, and above the highest
    there is none.

    Attributes:
        path_nm2: Power of the optical path in nm^2 per square of a cycle per meter, at
            the frequency ``at_cycles_per_m``.
        amplitude: Power of the logarithm of the amplitude there.
        slope: The power falls as the frequency to minus this.
        tau_s: Memory in seconds, as for :class:`WavefrontError`.
        cycles_per_m: Lowest and highest frequency of the power law.
        settle_s: Settling time in seconds, or None.
    """

    numbers: ClassVar[tuple[str, ...]] = ("path", "amplitude", "slope")

    path_nm2: Array = eqx.field(converter=as_float_leaf)
    amplitude: Array = eqx.field(converter=as_float_leaf)
    slope: Array = eqx.field(converter=as_float_leaf)
    tau_s: Array = eqx.field(converter=as_float_leaf)
    cycles_per_m: tuple[float, float] = eqx.field(
        static=True, converter=lambda ends: tuple(map(float, ends))
    )
    settle_s: Array | None = eqx.field(
        default=None, converter=optional(as_float_leaf), kw_only=True
    )

    def __check_init__(self):
        """Refuse negative power and frequencies in the wrong order."""
        require_range("path_nm2", self.path_nm2, 0.0)
        require_range("amplitude", self.amplitude, 0.0)
        if self.path_nm2.shape or self.amplitude.shape or self.slope.shape:
            raise ValueError("a power law has one number for each power and one slope")
        _check_ends(self.cycles_per_m)
        _check_times(self.tau_s, self.settle_s)

    @property
    def at_cycles_per_m(self) -> float:
        """Frequency at which the powers are stated: the geometric mean of the ends.

        There a power and the slope hardly depend on each other.
        """
        low, high = self.cycles_per_m
        return (low * high) ** 0.5

    def at(self, cycles_per_m: Array) -> tuple[Array, Array]:
        """Return the power of path and of amplitude at some frequencies."""
        low, high = self.cycles_per_m
        f = jnp.asarray(cycles_per_m)
        held = jnp.clip(f, low, high) / self.at_cycles_per_m
        shape = jnp.where(f <= high, held**-self.slope, 0.0)
        return self.path_nm2 * shape, self.amplitude * shape

    def moved(self, path=0.0, amplitude=0.0, slope=0.0) -> "PowerLawWavefrontError":
        """Return a power law with other numbers.

        Args:
            path: Natural logarithm of a factor on the rms of the path at the frequency
                ``at_cycles_per_m``.
            amplitude: The same for the amplitude.
            slope: What is added to the slope.
        """
        return replace(
            self,
            path_nm2=self.path_nm2 * jnp.exp(2 * path),
            amplitude=self.amplitude * jnp.exp(2 * amplitude),
            slope=self.slope + slope,
        )

    @classmethod
    def from_rms(
        cls,
        path_rms_nm: ArrayLike,
        slope: float,
        cycles_per_m: tuple[float, float],
        tau_s: ArrayLike,
        *,
        amplitude_rms: ArrayLike,
        settle_s: ArrayLike | None = None,
    ) -> "PowerLawWavefrontError":
        """State the rms of the errors instead of their power at one frequency.

        Below the lowest frequency the power stays as it is there, and that part is in
        the rms. A table of :meth:`WavefrontError.from_rms` has nothing there. So of
        the same numbers this one puts less beyond the lowest frequency.

        Args:
            path_rms_nm: Optical path, rms over a large sheet. An error of a mirror's
                surface counts twice.
            slope: The power falls as the frequency to minus this, 2.5 for example.
            cycles_per_m: Lowest and highest frequency.
            tau_s: Memory of these errors.
            amplitude_rms: Rms of the logarithm of the amplitude. The light is even
                between the two where it is ``2 * pi * path_rms_nm / wavelength_nm``.
            settle_s: Settling time of these errors, or None.
        """
        low, high = _check_ends(cycles_per_m)
        span, slope = np.log(high / low), as_float_leaf(slope)
        # Under a power law of one at the middle: the flat part, and the ring beyond it.
        ring = 2 * np.pi * low * high * span * _sinhc((1 - slope / 2) * span)
        whole = np.pi * low**2 * jnp.exp(slope * span / 2) + ring
        path, log_amplitude = (
            as_float_leaf(x) ** 2 / whole for x in (path_rms_nm, amplitude_rms)
        )
        return cls(path, log_amplitude, slope, tau_s, (low, high), settle_s=settle_s)


def _sinhc(x: Array) -> Array:
    """Return ``sinh(x) / x``, with its slopes at 0 too."""
    small = jnp.abs(x) < 0.03  # tol: algorithm, where the next term is 1e-13
    away = jnp.where(small, 1.0, x)
    return jnp.where(small, 1 + x**2 / 6 + x**4 / 120, jnp.sinh(away) / away)


def _check_ends(cycles_per_m) -> tuple[float, float]:
    """Return the ends of a range of frequencies, or refuse them."""
    low, high = map(float, cycles_per_m)
    if not 0 < low < high:
        raise ValueError("expected two frequencies above 0, the lower one first")
    return low, high


def changing_light(
    change: ArrayLike,
    light: ArrayLike,
    lag_s: ArrayLike,
    tau_s: ArrayLike,
    settle_s: ArrayLike | None = None,
) -> Array:
    """Return the light of changing errors from how much two images differ.

    A small field that changes interferes with all the light that is there, so the light
    of what changes is much less than the change. In one color, a pixel with the light
    ``L``, of which ``c`` changes and forgets the share ``g`` between two images, has a
    difference with the variance ``4 * L * c * g - 2 * (c * g)**2``. This is the
    smaller ``c`` that gives it. A band blurs speckles, so there it gives too little.

    Args:
        change: Standard deviation of the difference of two images of the star, pixel by
            pixel, photon noise taken off. A number or a curve.
        light: All the light of the star there, known or not, in the same unit.
        lag_s: Time between the two images.
        tau_s: Memory of the changing errors.
        settle_s: Their settling time, or None.

    Returns:
        Light in the same unit, such as a contrast for :func:`fit_contrast`.
    """
    change, light = as_float_leaf(change), as_float_leaf(light)
    lost = forgotten(lag_s, tau_s, settle_s)
    left = light**2 - change**2 / 2
    slack = 1e-9 * light  # tol: roundoff, where all of the light changes
    least = light * (1 - lost) - slack
    left = eqx.error_if(
        left,
        (left < -slack * light) | (jnp.sqrt(jnp.maximum(left, 0.0)) < least),
        "images differ by more than the light that is there can change in this time",
    )
    both = light + jnp.sqrt(jnp.maximum(left, 0.0))
    dark = both == 0  # where no light is, none changes
    return change**2 / 2 / jnp.where(dark, 1.0, both) / jnp.where(dark, 1.0, lost)


def fit_contrast(
    contrast: ArrayLike,
    optics: AbstractOptics,
    wavelength_nm: float,
    tau_s: ArrayLike,
    separation_arcsec: ArrayLike | None = None,
    *,
    masked: bool = False,
    amplitude_share: float = 0.5,
    rounds: int = 30,
    settle_s: ArrayLike | None = None,
) -> tuple[WavefrontError, Array]:
    """Find the errors on the pupil that make a contrast in an image.

    Every ripple of the pupil makes an image of the star at its angle, wings included.
    Behind a stop with holes, most of the light far out is wings of the bright ripples
    near the star. The fit takes them out: it starts from the even spectrum that each
    separation asks for by itself, and multiplies each frequency by what the image lacks
    there (Richardson 1972, Lucy 1974). So the spectrum stays positive, and is as smooth
    as the curve lets it be.

    Args:
        contrast: Mean light of the unknown errors over the peak of the star without the
            mask, by separation or one number. It is the light that is left once a model
            has done its best. Without a model it is all of the star's light.
            Average many wavefronts: with the curve of a single image the error that a
            law then states for a planet is up to 20 percent off, either way.
        optics: The optic of the image, with ``pupil_response`` and ``without_mask``.
        wavelength_nm: Wavelength of the image, in the band of the optic.
        tau_s: Memory of these errors.
        separation_arcsec: Separations of the curve, increasing. Between them it is
            taken as a power of the separation, so a few are enough. One number with one
            contrast: the place where it holds, for an even spectrum. It needs none if
            the image is without the mask.
        masked: Whether the mask was in when the light was measured. The peak that it is
            counted from is always that without the mask.
        amplitude_share: Share of the light that comes from errors of amplitude, at this
            wavelength. A half is the safe one.
        rounds: Steps of the fit.
        settle_s: Settling time of these errors, or None.

    Returns:
        The errors, and the contrast that they make at each separation. Where that
        differs from the curve, no spectrum on this pupil makes the curve.
    """
    curve = as_float_leaf(contrast)
    require_range("contrast", curve, 0.0, 1.0, open_low=True)
    even = separation_arcsec is None or not np.ndim(separation_arcsec)
    if even and masked and separation_arcsec is None:
        raise ValueError("behind a mask a contrast needs its separation")
    width = float(lambda_d_to_arcsec(1.0, wavelength_nm, optics.diameter_m))
    places = np.atleast_1d(
        5 * width if separation_arcsec is None else separation_arcsec
    )
    if curve.shape != (() if even else places.shape):
        raise ValueError("expected one contrast, or one for each separation")
    require_increasing("separation_arcsec", places)
    require_range("separation_arcsec", places, 0.0, open_low=True)

    # A steep curve needs frequencies closer than its own points.
    if not even:
        asked, gaps = places, np.ceil(np.diff(places) / width - 1e-6).astype(int)
        inner = [
            np.linspace(low, high, n, endpoint=False)
            for low, high, n in zip(places[:-1], places[1:], gaps, strict=True)
        ]
        places = np.concatenate((*inner, places[-1:]))
        curve = jnp.exp(jnp.interp(np.log(places), np.log(asked), jnp.log(curve)))

    # Points before and behind each separation, in eight directions from the star.
    step = 0.3 * width
    ways = np.array([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y])
    reach = places[:, None] / step / np.hypot(*ways.T)
    before = np.floor(reach).astype(int)
    at = np.stack([before[..., None] * ways, (before[..., None] + 1) * ways])
    most = np.abs(at).max()
    clock = float(optics.clock_rad)
    grid = turned_grid((2 * most + 1,) * 2, (most, most), step, clock)
    part = np.stack([1 - reach + before, reach - before]) / len(ways)
    x, y = (at + most).reshape(-1, 2).T

    clear, nodes = optics.without_mask(), as_float_leaf([wavelength_nm])
    seen = optics if masked else clear
    pupil = optics.pupil_axes_m()
    axis = jnp.asarray(wave_axis([pupil]))
    answer = seen.pupil_response(nodes, grid, y, x)
    ripples = Ripples.across(answer, pupil, axis)
    dense = turned_grid((41, 41), (20, 20), width / 10, clock)
    star = clear.fields(jnp.zeros(2), None, nodes, dense)
    peak = jnp.max(jnp.sum(jnp.abs(star) ** 2, axis=(0, 1)))

    knots = places / lambda_d_to_arcsec(1.0, wavelength_nm, 1.0)
    hats = spread_power(
        lambda f: jnp.stack([jnp.interp(f, knots, one) for one in np.eye(len(knots))]),
        axis,
    )

    def shine(answer):
        """Return the light of all ripples in one point, for each knot."""
        return jnp.einsum("kyx,yx->k", hats, jnp.abs(ripples.waves(answer)) ** 2)

    points = ripples.answer.reshape(-1, *ripples.answer.shape[2:])
    light = jax.lax.map(shine, points, batch_size=16) / peak
    light = light.reshape(-1, *part.shape, len(knots)).sum(axis=0)
    makes = jnp.einsum("arw,arwk->rk", part, light) / jnp.atleast_1d(curve)[:, None]
    # Each frequency starts from its own separation, as if the spectrum were even.
    power = 1 / jnp.sum(makes, axis=1)
    for _ in range(0 if even else rounds):
        power = power * (makes.T @ (1 / (makes @ power))) / jnp.sum(makes, axis=0)
    made = (makes @ power).reshape(curve.shape) * curve
    if not even:
        made = made[np.searchsorted(places, asked)]
    power = power.reshape(curve.shape)
    path = power * (1 - amplitude_share) * (wavelength_nm / (2 * jnp.pi)) ** 2
    amplitude = power * amplitude_share
    knots = None if even else knots
    return WavefrontError(path, amplitude, tau_s, knots, settle_s=settle_s), made
