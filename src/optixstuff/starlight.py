"""The light of a star behind a coronagraph, from the complex fields that make it.

In a pixel it is ``|F + J @ w + d|**2``: the field ``F`` that the optics predict, the
answer ``J`` to a wavefront ``w`` that drifts in named modes, and a field ``d`` that
nobody predicts. ``Starlight`` holds these three around some pixels, and gives the mean
and the covariance of the light, exact for normal ``w`` and ``d``.

**What ``d`` is.** Errors of the wavefront that nobody names are ripples of all
directions across the entrance pupil, each one a small mode of its own.
:class:`~optixstuff.wavefront_error.WavefrontError` says how strong they are. The optics
carry them to the pixels like any other mode, so how wide a speckle is, how it moves
with the wavelength, what the mask takes from it, its twin across the star and how it
looks in a second camera all follow, and nobody states them.

**Few points are enough.** The field behind a pupil of finite size is as smooth as that
size allows. ``Starlight`` holds it in the points of an
:class:`~optixstuff.light.Lattice`, whose weights read it at any place between them.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_complex_leaf, as_float_leaf, optional
from hwoutils.numerics import safe_sqrt
from jaxtyping import Array

from optixstuff.grids import PixelGrid

__all__ = ["Ripples", "Starlight", "spread_power", "wave_axis"]

_AT_ONCE = 32
"""Answers whose errors are in memory at one time."""


def turned_grid(shape, center_xy, step_arcsec: float, clock_rad: float) -> PixelGrid:
    """Return a square grid whose axes are turned like the pupil of an optic."""
    c, s = step_arcsec * np.cos(clock_rad), step_arcsec * np.sin(clock_rad)
    x, y = map(float, center_xy)
    return PixelGrid(tuple(map(int, shape)), x, y, ((c, -s), (s, c)), "arcsec")


def wave_axis(pupils) -> np.ndarray:
    """Return the frequencies along one axis on which the ripples of a pupil lie.

    They are half a cycle across the pupil apart. Whole cycles would tie one edge of the
    pupil to the other, which is wrong for errors that are strongest at long scales.

    Args:
        pupils: Places in meters of the columns and rows of each pupil, ``(x_m, y_m)``.
            Cameras of one telescope need one axis: it reaches as far as the pupil with
            the coarsest samples can show.

    Returns:
        Cycles per meter, shape ``(F,)``, the same on both sides of 0.
    """
    axes = [np.asarray(axis, float) for pupil in pupils for axis in pupil]
    step = 0.5 / max(len(axis) * (axis[1] - axis[0]) for axis in axes)
    most = min(0.5 / (axis[1] - axis[0]) for axis in axes)
    count = int(np.ceil(most / step - 1e-6)) - 1
    return step * np.arange(-count, count + 1)


class Ripples(eqx.Module):
    """The answer of a field to errors on the pupil, taken apart into ripples.

    A pupil of ``N`` samples across has ``4 * N**2`` ripples, and their answers fill the
    memory of a machine where the pupil is finely drawn. So this holds the answer to
    each sample. What errors of some power tie together is a product over the samples of
    the pupil, :meth:`tie`, and asks for the ripples of one answer after the other.

    Attributes:
        answer: The change of the field in ``J`` points for a relative error of one of
            the entrance field in one sample of the pupil, shape ``(S, J, ny, nx)``. The
            ``S`` samples add as light.
        turn_x: Phase of each frequency at each column of the pupil, ``(F, nx)``.
        turn_y: Phase of each frequency at each row, ``(F, ny)``.
    """

    answer: Array = eqx.field(converter=as_complex_leaf)
    turn_x: Array = eqx.field(converter=as_complex_leaf)
    turn_y: Array = eqx.field(converter=as_complex_leaf)

    @classmethod
    def across(cls, answer, pupil, axis) -> "Ripples":
        """Take what an optic gives.

        Args:
            answer: From :meth:`AbstractOptics.pupil_response`, ``(Q, C, J, ny, nx)``.
            pupil: Places in meters of its columns and rows, ``(x_m, y_m)``.
            axis: Cycles per meter along each axis, from :func:`wave_axis`.
        """
        turn_x, turn_y = (
            jnp.exp(2j * jnp.pi * axis[:, None] * jnp.asarray(at)) for at in pupil
        )
        return cls(answer.reshape(-1, *answer.shape[2:]), turn_x, turn_y)

    @classmethod
    def none(cls, samples: int, points: int) -> "Ripples":
        """Return no ripple at all, for optics of which every error has a name.

        No pupil is asked for. It is one ripple that changes nothing, so the powers that
        go with it have the shape ``(0, 1, 1)``.
        """
        one = jnp.ones((1, 1))
        return cls(jnp.zeros((samples, points, 1, 1)), one, one)

    def waves(self, answer) -> Array:
        """Return the change of the field for each ripple ``exp(2 pi i f x)``.

        Args:
            answer: That for each sample of the pupil, shape ``(ny, nx)``.

        Returns:
            Shape ``(F, F)``, the frequencies along y first.
        """
        return self.turn_y @ answer @ self.turn_x.T

    def tie(self, other: "Ripples", mine, its, powers) -> Array:
        """Return how errors on the pupil tie some answers to others.

        Args:
            other: The ripples of the other view.
            mine: Answers of this view, shape ``(M, ny, nx)``.
            its: Answers of the other one, shape ``(M', ny', nx')``.
            powers: Variances of the ripples, shape ``(K, F, F)``, from
                :func:`spread_power`.

        Returns:
            Shape ``(K, 2, 2, M, M')``: the real and imaginary parts of the first
            answers with those of the second.
        """
        mine = jnp.stack((mine.real, mine.imag)).reshape(2, *mine.shape[:1], -1)
        layout = jax.ShapeDtypeStruct(self.answer.shape[2:], self.answer.dtype)
        gather = jax.linear_transpose(self.waves, layout)

        @jax.checkpoint
        def one(answer):
            # The covariance of the errors at two samples depends on their distance.
            waves = other.waves(answer)[::-1, ::-1]
            errors = jax.lax.map(lambda power: gather(power * waves)[0], powers)
            errors = jnp.stack((errors.real, errors.imag), axis=1)
            errors = errors.reshape(len(powers), 2, mine.shape[-1])
            return jnp.einsum("amp,kbp->kabm", mine, errors)

        return jnp.moveaxis(jax.lax.map(one, its, batch_size=_AT_ONCE), 0, -1)


def spread_power(power, axis) -> Array:
    """Return the variance that a spectrum gives to each of two opposite frequencies.

    A ripple and its opposite are one cosine and one sine, and each of these has the sum
    of the two. The error that is even over the pupil is none.

    Args:
        power: Takes cycles per meter, and returns the power per square of them with
            these axes last.
        axis: Cycles per meter along each axis.

    Returns:
        Shape ``(..., F, F)``, in the order of :class:`Ripples`.
    """
    cycles = jnp.hypot(axis[:, None], axis)
    cell = (axis[1] - axis[0]) ** 2
    return jnp.where(cycles > 0, cell * power(cycles), 0.0)


class Starlight(eqx.Module):
    """The star's light in some pixels, as one kind of exposure sees it.

    Exposures of one star through one instrument at one command share it. It counts
    electrons per second, so that an exposure of any length can use it.

    The light in a pixel is a sum over ``S`` samples, wavelengths and polarizations, and
    over ``G`` places in the pixel. The coefficients of the errors are the same in all
    of them, and in every other ``Starlight`` with the same modes and ripples: an error
    is in the wavefront, and not in an image.

    Attributes:
        known: Field that the optics predict in the points, in roots of electrons per
            second, shape ``(S, J)``.
        modes: Its change for one standard deviation of each drifting mode, shape
            ``(M, S, J)``.
        ripples: Its change for each ripple of a relative error.
        path_nm2: Variance of the path in each ripple for each unknown error, in nm^2,
            shape ``(U, F, F)``. Zeros where an error does not reach the instrument.
        amplitude: Variance of the logarithm of the amplitude, same shape.
        wavelength_nm: Wavelength of each sample, shape ``(S,)``.
        read: Reads the points at each place in each pixel, shape ``(G, P, J)``.
        tau_s: Memory of each mode and then of each unknown, shape ``(M + U,)``.
        settle_s: Settling time of each, zero for one that follows at once, shape
            ``(M + U,)``, or None where all of them do.
    """

    known: Array = eqx.field(converter=as_complex_leaf)
    modes: Array = eqx.field(converter=as_complex_leaf)
    ripples: Ripples
    path_nm2: Array = eqx.field(converter=as_float_leaf)
    amplitude: Array = eqx.field(converter=as_float_leaf)
    wavelength_nm: Array = eqx.field(converter=as_float_leaf)
    read: Array = eqx.field(converter=as_float_leaf)
    tau_s: Array = eqx.field(converter=as_float_leaf)
    settle_s: Array | None = eqx.field(default=None, converter=optional(as_float_leaf))

    def __check_init__(self):
        """Refuse shapes that do not belong together."""
        samples = self.known.shape
        if (
            self.modes.shape[1:] != samples
            or self.ripples.answer.shape[:2] != samples
            or self.path_nm2.shape != self.amplitude.shape
            or self.path_nm2.shape[1:]
            != (len(self.ripples.turn_y), len(self.ripples.turn_x))
            or self.wavelength_nm.shape != samples[:1]
            or self.read.shape[2:] != samples[1:]
            or self.tau_s.shape != (len(self.modes) + len(self.path_nm2),)
            or (self.settle_s is not None and self.settle_s.shape != self.tau_s.shape)
        ):
            raise ValueError("fields, powers and memories do not fit together")

    def unknown(self) -> Array:
        """Return the mean light of each unknown error in each pixel, ``(U, P)``."""
        fade = (2 * jnp.pi / self.wavelength_nm) ** 2

        def of_sample(sample):
            answer, fade = sample
            powers = fade * self.path_nm2 + self.amplitude
            parts = self.ripples.tie(self.ripples, answer, answer, powers)
            return parts[:, 0, 0] + parts[:, 1, 1]

        among = jax.lax.map(of_sample, (self.ripples.answer, fade))
        near = jnp.sum(among, axis=0)[:, None]
        return jnp.sum((self.read @ near) * self.read, axis=(1, 3))

    def covariance(self, other: "Starlight") -> tuple[Array, Array, Array]:
        """Return how the light here varies together with the light of another view.

        The covariance of the mean light of two exposures is the sum of ``T`` parts,
        each a matrix over pixels times how alike the two windows are for the times of
        two histories::

            memories_s, settle_s, parts = here.covariance(there)
            alike = [average(a, b) for a, b in zip(memories_s, settle_s)]  # (E, E)
            covariance = jnp.einsum("tef,tpq->epfq", jnp.stack(alike), parts)

        Here ``average`` is that of the product of the two correlations over two
        windows, ``priorities.product_correlation``: a part where two errors meet varies
        with both histories. Every term is there with its sign.

        Each error is a set of modes with real coefficients, whether they have names or
        not. So between two samples it has two covariances, of a field with another
        and of a field with the conjugate of another. The second one ties a speckle to
        its twin across the star.

        Args:
            other: The view of the other exposure, or this one. It has the same modes,
                ripples and unknown errors, in the same order.

        Returns:
            The memories of the two histories of each part, shape ``(T, 2)``, the second
            infinite where there is one only. Their settling times in the same way,
            zero for a history that follows at once or where there is none. And the
            part in squared electrons per second, shape ``(T, P, P')``.
        """
        if any(
            len(here) != len(there)
            for here, there in (
                (self.modes, other.modes),
                (self.ripples.turn_y, other.ripples.turn_y),
                (self.path_nm2, other.path_nm2),
            )
        ):
            raise ValueError("two views need the same modes, ripples and errors")
        if not len(self.tau_s):  # nothing is unknown, so no light varies
            times = jnp.zeros((0, 2))
            return times, times, jnp.zeros((0, self.read.shape[1], other.read.shape[1]))
        return _covariance(self, other)

    def _covariance(self, other):
        known, modes = (
            jnp.einsum("...tl,hql->...thq", x, other.read)
            for x in (other.known, other.modes)
        )
        i, j = np.triu_indices(len(self.tau_s))
        twice = jnp.where(i == j, 1.0, 2.0)[:, None, None]

        def of_sample(sample):
            points, slopes, *unnamed = sample

            def of_place(read):
                field = read @ points
                mode = (slopes @ read.T)[:, :, None, None, None]
                named = mode * modes.conj()[:, None], mode * modes[:, None]
                # The covariance of the fields, and that with the conjugate, for each
                # error: (M + U, P, S', G', P').
                pairs = [
                    jnp.concatenate((a, jnp.einsum("pj,ujthq->upthq", read, b)))
                    for a, b in zip(named, unnamed, strict=True)
                ]
                beats = sum(
                    jnp.einsum("p,thq,apthq->apq", field.conj(), there, pair).real
                    for there, pair in zip((known, known.conj()), pairs, strict=True)
                )

                def together(at):
                    return sum(
                        jnp.sum((x[at[0]] * x[at[1]].conj()).real, axis=(1, 2))
                        for x in pairs
                    )

                products = jax.lax.map(together, (jnp.asarray(i), jnp.asarray(j)))
                return jnp.concatenate((2 * beats, twice * products))

            return jnp.sum(jax.lax.map(of_place, self.read), axis=0)

        each = self.known, jnp.moveaxis(self.modes, 1, 0), *self._unnamed(other)

        def times(one, absent):
            alone = jnp.stack((one, jnp.full(one.shape, absent)), axis=1)
            return jnp.concatenate((alone, jnp.stack((one[i], one[j]), axis=1)))

        settle_s = self.settle_s
        if settle_s is None:
            settle_s = jnp.zeros_like(self.tau_s)
        return (
            times(self.tau_s, jnp.inf),
            times(settle_s, 0.0),
            jnp.sum(jax.lax.map(of_sample, each), axis=0),
        )

    def _unnamed(self, other):
        """Pair the unknown field in the points here with that at the places there.

        Returns:
            Its covariance and that with the conjugate, each ``(S, U, J, S', G', P')``.
        """
        (samples, points), (others, far) = self.known.shape, other.known.shape
        fade = jnp.outer(
            jnp.repeat(2 * jnp.pi / self.wavelength_nm, points),
            jnp.repeat(2 * jnp.pi / other.wavelength_nm, far),
        )
        # One power for each error and kind, of what reaches both views.
        kinds = (self.path_nm2 * other.path_nm2, self.amplitude * other.amplitude)
        powers = safe_sqrt(jnp.maximum(jnp.stack(kinds, axis=1), 0))
        mine, its = (
            x.ripples.answer.reshape(-1, *x.ripples.answer.shape[2:])
            for x in (self, other)
        )
        sums = self.ripples.tie(
            other.ripples, mine, its, powers.reshape(-1, *powers.shape[2:])
        )
        sums = sums.reshape(-1, 2, *sums.shape[1:])

        def of_error(both):
            # An error of path turns the field by a quarter, one of amplitude does not.
            path, amplitude = both
            same, twin = amplitude + fade * path, amplitude - fade * path
            field = jax.lax.complex(same[0, 0] + same[1, 1], same[1, 0] - same[0, 1])
            conjugate = jax.lax.complex(
                twin[0, 0] - twin[1, 1], twin[1, 0] + twin[0, 1]
            )
            return tuple(
                jnp.einsum(
                    "sjtl,hql->sjthq",
                    pair.reshape(samples, points, others, far),
                    other.read,
                )
                for pair in (field, conjugate)
            )

        pairs = jax.lax.map(of_error, sums)
        return tuple(jnp.moveaxis(pair, 0, 1) for pair in pairs)


# A loop with a function made inside of the call is a new program at each call by hand.
# Inside of another program nothing changes.
_covariance = eqx.filter_jit(Starlight._covariance, inline=jax.Inline.JAX_EARLY)
