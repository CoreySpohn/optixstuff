"""The errors on the entrance pupil of one mirror, as ripples.

A :class:`~optixstuff.wavefront_error.WavefrontError` is a statistic: how large the
errors of such a mirror are at each frequency. :class:`WavefrontErrorMap` holds the
errors of this one mirror under that statistic: a cosine and a sine for each frequency
and direction, for the optical path and for the amplitude. Each counts in units of its
own standard deviation, so before any data all of them are independent standard normals.
That is what a fit frees::

    from hwoutils.precision import enable_x64
    from optixstuff.wavefront_error import PowerLawWavefrontError

    enable_x64()
    errors = PowerLawWavefrontError.from_rms(
        1.0, 2.0, (0.1, 5.0), jnp.inf, amplitude_rms=0.01
    )
    unknown = WavefrontErrorMap.zeros(errors, diameter_m=6.0, waves=16)
    truth = unknown.draw(jax.random.key(0))  # one mirror of this kind

**Path and amplitude.** An error of path fades with the wavelength, and one of the
amplitude does not. Behind a pupil that is real, either of them alone puts the same
light on both sides of the star. Both together can put it on one side, as a planet does.
"""

from dataclasses import replace
from functools import lru_cache

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, is_concrete
from hwoutils.numerics import safe_sqrt
from hwoutils.precision import like
from jaxtyping import Array
from scipy.special import j1

from optixstuff.wavefront_error import AbstractWavefrontError

__all__ = ["WavefrontErrorMap", "ripple_maps"]

_CLOSE = 4
"""Waves over the pupil up to which ripples lie half a wave apart."""
_ASKED = 8  # tol: algorithm, frequencies along each side of a cell that are asked


def ripple_maps(axes_m, cycles_per_m, cosine, sine) -> Array:
    """Sum real ripples on a rectangular pupil grid.

    Args:
        axes_m: Column and row coordinates in meters, vectors of lengths nx and ny.
        cycles_per_m: Signed (x, y) frequencies, shape (F, 2). Supply a fixed
            NumPy array to share factors along each axis of a frequency grid.
        cosine: Real coefficients of shape (..., F), in the desired map units.
        sine: Coefficients of the positive sine, same shape and units as cosine.

    Returns:
        Maps of shape (..., ny, nx). Each phase is 2 pi times the dot product
        of frequency and position. Repeated frequencies add.
    """
    cosine, sine = as_float_leaf(cosine), as_float_leaf(sine)
    if cosine.ndim == 0 or cosine.shape != sine.shape:
        raise ValueError("cosine and sine must have matching shape (..., F)")
    if np.shape(cycles_per_m) != (cosine.shape[-1], 2):
        raise ValueError("cycles_per_m must have shape (F, 2)")
    x, y = axes_m
    if any(jnp.ndim(a) != 1 or jnp.iscomplexobj(a) for a in (x, y)):
        raise ValueError("axes_m must contain two real vectors")
    if jnp.iscomplexobj(cycles_per_m):
        raise ValueError("cycles_per_m must be real")
    waves = cosine - 1j * sine

    def turns(axis, frequency):
        return jnp.exp(
            2j * jnp.pi * like(frequency, waves)[:, None] * like(axis, waves)
        )

    if is_concrete(cycles_per_m):
        frequencies = np.asarray(cycles_per_m)
        if not np.isfinite(frequencies).all():
            raise ValueError("cycles_per_m must be finite")
        (fx, ix), (fy, iy) = (np.unique(f, return_inverse=True) for f in frequencies.T)
        # Avoid a quadratic table when the frequencies have no common grid.
        if len(fx) * len(fy) <= len(frequencies) * (len(x) + len(y)):
            table = jnp.zeros((*waves.shape[:-1], len(fy), len(fx)), waves.dtype)
            table = table.at[..., iy, ix].add(waves)
            return (turns(y, fy).T @ table @ turns(x, fx)).real

    fx, fy = like(cycles_per_m, waves).T
    return (turns(y, fy).T @ (waves[..., None] * turns(x, fx))).real


class WavefrontErrorMap(eqx.Module):
    """Ripples of path and amplitude on an entrance pupil, in their standard deviations.

    **How far.** A ripple of ``n`` waves over the pupil makes speckles ``n`` lambda/D
    from the star. Those of a window need the ripples that reach a little beyond it: in
    a window of 6 lambda/D to each side, light at 2 to 4 lambda/D was the same to 0.04
    of its quoted error with 16 waves as with all that the pupil could show, and with 10
    waves it was off by 0.2 to 0.3 of that error.

    **How close.** Errors are strongest at long scales, and whole waves over the pupil
    would tie one edge of it to the other. So up to 4 waves the ripples lie half a wave
    apart in each direction, and one wave apart beyond. A ripple stands for all errors
    of the cell of frequencies around it, each by what a round pupil sees of it. That is
    little for one much longer than the pupil, which is a piston and a tilt there.

    **They hold still.** The errors of a mirror that moves are a drift, or a statistic
    with a memory. So the statistic of a map has an infinite one.

    Attributes:
        statistic: How large such errors are.
        ripples: The ripples in units of their standard deviations, shape ``(2, 2, F)``:
            path and amplitude, then cosine and sine, for ``F`` frequencies. With shape
            ``(1, 2, F)`` all errors are of the path.
        diameter_m: Width of the pupil that the frequencies are laid for.
        waves: Highest number of waves over that width, along each axis of the pupil.
        learned_from: Identities of the exposures whose frames gave the numbers of the
            statistic. Empty for numbers that somebody stated.
        left_out: Places whose light did not count in that, as ``(east, north, radius)``
            from the star in arcsec. A law refuses a planet of the same exposures
            elsewhere, because its light would be in the numbers that are to judge it.
    """

    statistic: AbstractWavefrontError
    ripples: Array = eqx.field(converter=as_float_leaf)
    diameter_m: float = eqx.field(static=True, converter=float)
    waves: int = eqx.field(static=True)
    learned_from: tuple[str, ...] = eqx.field(
        static=True, default=(), kw_only=True, converter=tuple
    )
    left_out: tuple[tuple[float, float, float], ...] = eqx.field(
        static=True, default=(), kw_only=True, converter=tuple
    )

    def __check_init__(self):
        """Refuse a shape that does not belong to the frequencies."""
        if type(self.waves) is not int or self.waves < _CLOSE:
            raise ValueError(f"waves must be an integer of at least {_CLOSE}")
        if not 0 < self.diameter_m < np.inf:
            raise ValueError("diameter_m must be positive and finite")
        tau_s = self.statistic.tau_s
        if is_concrete(tau_s) and np.isfinite(np.asarray(tau_s)):
            raise ValueError(
                "a map holds errors that stay, so its statistic needs tau_s=jnp.inf"
            )
        count, shape = len(self._waves[0]), self.ripples.shape
        if shape not in ((1, 2, count), (2, 2, count)):
            raise ValueError(
                f"{self.waves} waves have ripples of shape (2, 2, {count}), or "
                f"(1, 2, {count}) for errors of the path alone, and not {shape}"
            )

    @classmethod
    def zeros(
        cls,
        statistic: AbstractWavefrontError,
        diameter_m: float,
        waves: int,
        *,
        path_only: bool = False,
    ) -> "WavefrontErrorMap":
        """Return a mirror without errors, to start a fit from or to draw one.

        Args:
            statistic: How large the errors are thought to be.
            diameter_m: Width of the pupil of the optics.
            waves: Highest number of waves along each axis of the pupil: half the width
                of the window in lambda/D and 10 more.
            path_only: Whether to leave out errors of the amplitude. That is for a
                mirror which is known to have none. Where they are left out and there
                are some, errors of a planet can come out too small, and the frames need
                not show it.
        """
        count = len(_lay(waves)[0])
        blank = jnp.zeros((2 - path_only, 2, count))
        errors = cls(statistic, blank, diameter_m, waves)
        sizes = errors.deviations
        if is_concrete(sizes) and not np.any(np.asarray(sizes)):
            raise ValueError(
                f"no ripple of up to {waves} waves over {diameter_m:g} m has any power "
                "under this statistic, so the mirror would have no errors whatever the "
                "frames say. Look at its powers and at its cycles_per_m"
            )
        return errors

    @property
    def numbers(self) -> tuple[str, ...]:
        """Which numbers of the statistic these errors depend on, by name."""
        both = len(self.ripples) == 2
        return tuple(x for x in self.statistic.numbers if both or x != "amplitude")

    def under(self, statistic: AbstractWavefrontError) -> "WavefrontErrorMap":
        """Return the same mirror as one of another kind.

        Its path and amplitude stay, and the ripples count them in other units. One
        whose standard deviation is zero under either kind becomes zero.
        """
        there = replace(self, statistic=statistic)
        old, new = self.deviations, there.deviations
        some = new > 0
        ratio = jnp.where(some, old / jnp.where(some, new, 1.0), 0.0)
        return replace(there, ripples=self.ripples * ratio[:, None])

    def draw(self, key: Array) -> "WavefrontErrorMap":
        """Return a mirror of this kind, drawn at random."""
        return replace(self, ripples=jax.random.normal(key, self.ripples.shape))

    @property
    def _waves(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return _lay(self.waves)

    @property
    def cycles_per_m(self) -> np.ndarray:
        """Frequency (x, y) of each ripple in cycles per meter, shape ``(F, 2)``."""
        return self._waves[0] / self.diameter_m

    @property
    def deviations(self) -> Array:
        """Standard deviation of each ripple before any data, shape ``(1 or 2, F)``.

        First that of the path in nm, and then that of the logarithm of the amplitude.
        Cosine and sine have the same.
        """
        _, asked, cell = self._waves
        power = self.statistic.at(jnp.asarray(asked / self.diameter_m))
        power = jnp.stack(power[: len(self.ripples)])
        # A ripple holds the power of its own frequencies and of the opposite ones.
        return safe_sqrt(jnp.sum(2 * cell / self.diameter_m**2 * power, axis=-1))

    def on(self, axes_m) -> tuple[Array, Array]:
        """Return the errors at each sample of a pupil.

        Args:
            axes_m: Places of its columns and rows in meters, ``(x_m, y_m)``, as
                :meth:`~optixstuff.optics.AbstractOptics.pupil_axes_m` gives them.

        Returns:
            The optical path in nm and the logarithm of the amplitude, ``(ny, nx)``.
        """
        sizes = self.ripples * self.deviations[:, None]
        maps = ripple_maps(axes_m, self.cycles_per_m, sizes[:, 0], sizes[:, 1])
        return maps[0], maps[1] if len(maps) == 2 else jnp.zeros_like(maps[0])


@lru_cache(maxsize=16)
def _lay(waves: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the ripples in half a plane, and the errors that each of them stands for.

    Returns:
        Waves over the pupil along x and y, ``(F, 2)``, and for each ripple waves over
        the pupil at which its cell is asked, with the part of the cell that each of
        them stands for, both ``(F, K)``.
    """
    inside = (np.arange(_ASKED) + 0.5) / _ASKED - 0.5
    inside = np.stack(np.meshgrid(inside, inside), axis=-1).reshape(-1, 2)
    parts = []
    for most, step in ((_CLOSE, 0.5), (waves, 1.0)):
        count = round(most / step)
        along = (np.arange(-count, count) + 0.5) * step
        x, y = (part.ravel() for part in np.meshgrid(along, along))
        kept = (y > 0) & ((step < 1) | (np.maximum(abs(x), abs(y)) > _CLOSE))
        middle = np.stack((x, y), axis=-1)[kept]
        asked = np.hypot(*np.moveaxis(middle[:, None] + step * inside, -1, 0))
        # A long wave counts by the light that it makes, not by its height.
        seen = _seen(asked) / _seen(np.hypot(*middle.T))[:, None]
        parts.append((middle, asked, step**2 / len(inside) * seen))
    return tuple(np.concatenate(each) for each in zip(*parts, strict=True))


def _seen(waves: np.ndarray) -> np.ndarray:
    """Return the share of the power of a wave that a round pupil sees.

    Its mean over the pupil is a piston, which makes no light.
    """
    x = np.pi * waves
    return 1 - (2 * j1(x) / x) ** 2
