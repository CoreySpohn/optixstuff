"""How the wavefront of a telescope answers to the way that it is turned.

Sunlight comes from one direction, and the roll says where that lies in the frame of the
telescope. So heat bends it in one way at one roll and in another way at the next, and
in the same way at each return. ``AttitudeResponse`` says which modes of the wavefront
do this, and how large the answer may be::

    answer = AttitudeResponse(("focus", "trefoil"), [[0.02, 0.01]], center_deg=90.0)

Here each mode moves by ``a * u + b * u**2``, with ``u`` the roll from 90 degrees over
``unit_deg``. The numbers ``a`` and ``b`` are unknown, and one draw holds for all
exposures. So more exposures at the same rolls do not average it, unlike a drift.

Two other ways to answer have numbers of their own. The pitch against the Sun is that of
the target, so it tells a star from its reference::

    answer = AttitudeResponse(("focus",), [[0.02, 0.05]], (1,), pitch_powers=(1,))

And what comes back at a roll without a law that joins one roll to the next, such as
heaters that switch or a joint that slips, is an own change of each roll::

    answer = AttitudeResponse(("focus",), 0.03, (), own_deg=(-22.5, 0.0, 22.5))

``Telescope.attitude_response`` of ``coronagraphoto`` is where a camera reads it. What
moves by itself is another fact, a ``priorities.Process``, and what is known to have
happened is a :class:`~optixstuff.history.WavefrontHistory`.
"""

from collections.abc import Iterable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils import linalg
from hwoutils.leaves import as_float_leaf, optional, refuse_if, require_range
from hwoutils.precision import require_float64
from jaxtyping import Array, ArrayLike
from priorities import Gaussian

from optixstuff.exposure import Pointing
from optixstuff.light import Wavefront

__all__ = ["AttitudeResponse"]

_STEPS = 32  # parts of an exposure in which a roll that changes holds still for a lag
_SAME_ROLL_DEG = 0.5  # tol: physical, a return to a roll this near is the same roll


class AttitudeResponse(eqx.Module):
    """Modes of a wavefront that follow the attitude, each by an unknown amount.

    Mode ``m`` has ``sum_t c[m, t] * f_t``, with three kinds of terms ``f_t`` in this
    order:

    - ``u**p`` for the ``powers``, with ``u = (roll - center_deg) / unit_deg``
    - ``v**p`` for the ``pitch_powers``, with ``v = (pitch - pitch_center_deg) /
      unit_deg``
    - for each roll of ``own_deg``, 1 at this roll and 0 at the others

    Each ``c[m, t]`` is a normal number about zero with the standard deviation
    ``sigma_nm[m, t]``, independent of the others. They are numbers of the telescope,
    and not of an exposure. No term is a product of roll and pitch.

    **Odd and even.** A telescope with a plane of symmetry has the Sun on one side at a
    roll of ``u`` and on the other side at ``-u``. Then a shape that is its own mirror
    image goes with the even powers, and one that changes its sign with the odd ones.
    Set the other width to zero. The difference of two rolls at ``u`` and ``-u`` holds
    the odd part alone.

    **An own change** is known at its roll only. So an exposure at another roll, or one
    that turns, is refused, since nobody can say what lies between. It belongs to the
    roll, at any pitch. More returns do not average it, and more rolls do.

    **The numbers are states**, in nm, with the names of :attr:`states`. What draws or
    estimates them deals with these, and :meth:`modes` gives what the optics see. One
    state never changes, so ``priorities.Process`` holds it as a mode of endless memory.

    **With a lag** each term follows the value of its attitude as ``1 - exp(-t /
    lag_s)``. What the exposures before it left is then needed, which :meth:`after`
    carries.

    Attributes:
        names: Names of the modes, as the optics have them. Parts of a telescope that
            answer together are one mode.
        sigma_nm: Standard deviation of each number, which is how far the mode moves for
            a roll or a pitch of ``unit_deg``, or at a roll of its own, shape ``(M,
            T)`` for ``T`` terms, or broadcast to it.
        powers: Powers of the roll, 1 or more: a constant is no answer.
        pitch_powers: Powers of ``Pointing.pitch_deg``, which every exposure then needs.
        own_deg: Rolls that each have a change of their own. A roll within half a degree
            is the same.
        center_deg: Roll at which the powers add nothing, such as that with the Sun in
            the plane of symmetry. It hangs on target and date.
        pitch_center_deg: Pitch at which its powers add nothing.
        unit_deg: Angle from there at which a mode has moved by ``sigma_nm``.
        lag_s: Time in which the wavefront follows the roll, or None for at once.
    """

    names: tuple[str, ...] = eqx.field(static=True)
    sigma_nm: Array
    powers: tuple[int, ...] = eqx.field(static=True)
    pitch_powers: tuple[int, ...] = eqx.field(static=True)
    own_deg: tuple[float, ...] = eqx.field(static=True)
    center_deg: Array
    pitch_center_deg: Array
    unit_deg: Array
    lag_s: Array | None

    def __init__(
        self,
        names: Iterable[str],
        sigma_nm: ArrayLike,
        powers: Iterable[int] = (1, 2),
        *,
        pitch_powers: Iterable[int] = (),
        own_deg: Iterable[float] = (),
        center_deg: ArrayLike = 0.0,
        pitch_center_deg: ArrayLike = 0.0,
        unit_deg: ArrayLike = 22.5,
        lag_s: ArrayLike | None = None,
    ):
        """Store the widths.

        Args:
            names: Names of the modes.
            sigma_nm: Width of each number, broadcast to ``(modes, terms)``.
            powers: Powers of the roll.
            pitch_powers: Powers of the pitch against the Sun.
            own_deg: Rolls that each have a change of their own.
            center_deg: Roll at which its powers add nothing.
            pitch_center_deg: Pitch at which its powers add nothing.
            unit_deg: Angle from there to which the widths belong.
            lag_s: Time in which the wavefront follows, or None.
        """
        self.names, self.powers = tuple(names), tuple(powers)
        self.pitch_powers = tuple(pitch_powers)
        self.own_deg = tuple(float(roll) for roll in own_deg)
        shape = len(self.names), len(self._terms)
        self.sigma_nm = jnp.broadcast_to(as_float_leaf(sigma_nm), shape)
        self.center_deg, self.unit_deg = map(as_float_leaf, (center_deg, unit_deg))
        self.pitch_center_deg = as_float_leaf(pitch_center_deg)
        self.lag_s = optional(as_float_leaf)(lag_s)

    def __check_init__(self):
        """Refuse names that repeat, powers that are none, and widths below zero."""
        for what, each in (("names", self.names), ("terms", self._terms)):
            if not each or len(set(each)) < len(each):
                raise ValueError(f"the {what} {each} are none, or repeat")
        powers = *self.powers, *self.pitch_powers
        if not all(isinstance(p, int) and p >= 1 for p in powers):
            raise ValueError(f"the powers are whole numbers from 1, got {powers}")
        for i, roll in enumerate(self.own_deg):
            others = np.array(self.own_deg[:i])
            if not np.all(np.abs(_turned(roll - others)) > 2 * _SAME_ROLL_DEG):
                raise ValueError(f"two rolls of own_deg {self.own_deg} are one roll")
        numbers = self.center_deg, self.pitch_center_deg, self.unit_deg, self.lag_s
        if any(x is not None and x.shape != () for x in numbers):
            raise ValueError("the centers, unit_deg and lag_s are one number each")
        require_float64("an attitude response", self)
        require_range("sigma_nm", self.sigma_nm, 0.0)
        require_range("center_deg", self.center_deg)
        require_range("pitch_center_deg", self.pitch_center_deg)
        require_range("unit_deg", self.unit_deg, 0.0, open_low=True)
        if self.lag_s is not None:
            require_range("lag_s", self.lag_s, 0.0, open_low=True)

    @property
    def _terms(self) -> tuple[str, ...]:
        """Names of what a mode answers to."""
        powers = [("roll", p) for p in self.powers]
        powers += [("pitch", p) for p in self.pitch_powers]
        own = (f"own@{roll:g}" for roll in self.own_deg)
        return (*(a if p == 1 else f"{a}^{p}" for a, p in powers), *own)

    @property
    def states(self) -> tuple[str, ...]:
        """Names of the unknown numbers, by mode and then by term."""
        return tuple(f"{name}:{term}" for name in self.names for term in self._terms)

    def settled(self, pointing: Pointing) -> Array:
        """Return the terms ``(T,)`` of an attitude that has been held for a long time.

        Args:
            pointing: The attitude. Of a roll that changes it is the one at the start.
        """
        start = Pointing(pointing.roll_deg, pitch_deg=pointing.pitch_deg)
        return self._raise(self._from_center(start.roll_deg), start)

    def after(self, pointing: Pointing, time_s: ArrayLike, before: Array) -> Array:
        """Return the terms ``(T,)`` at the end of some time, for an answer that lags.

        Args:
            pointing: The attitude in this time, whose roll may change.
            time_s: Length of it.
            before: The terms when it begins.
        """
        return self._follow(pointing, as_float_leaf(time_s), before)[0]

    def modes(
        self,
        states: Wavefront,
        pointing: Pointing,
        length_s: ArrayLike,
        before: Array | None = None,
    ) -> Wavefront:
        """Return the modes of an exposure, for a wavefront that holds the states.

        A mode that is no state here, such as one that drifts, stays as it is, and the
        answer to the attitude adds to a mode of its own name. Where the roll changes,
        or the answer lags, it scatters inside the exposure and that is in the result.
        The other modes are taken at their mean for this.

        Args:
            states: Values of all :attr:`states`, and of any other modes.
            pointing: Attitude of the exposure, whose roll may change.
            length_s: Length of the exposure.
            before: The terms at its start. Only an answer that lags needs it.
        """
        missing = [name for name in self.states if name not in states.names]
        if missing:
            raise ValueError(
                f"the telescope answers to its attitude, and the wavefront "
                f"{states.names} does not say how much: it lacks {missing}"
            )
        mean, around = self._over(pointing, as_float_leaf(length_s), before)
        others = [name for name in states.names if name not in self.states]
        names = tuple(dict.fromkeys((*others, *self.names)))
        rows = [
            np.array([at.index(name) for name in names_], np.int32)
            for at, names_ in (
                (names, others),
                (states.names, others),
                (names, [name for name in self.names for _ in self._terms]),
                (states.names, self.states),
            )
        ]

        def read(values, powers, rest):
            """Read the modes from columns of states, each power times a number."""
            out = jnp.zeros((len(names), *values.shape[1:]))
            out = out.at[rows[0]].add(rest * values[rows[1]])
            moved = jnp.tile(powers, len(self.names))
            moved = moved.reshape(-1, *(1,) * (values.ndim - 1)) * values[rows[3]]
            return out.at[rows[2]].add(moved)

        nm, root = read(states.mean_nm, mean, 1.0), None
        columns = []
        if states.spread_nm is not None:
            columns.append(read(states.spread_nm, mean, 1.0))
        if around is not None:
            for away in around.T:
                columns.append(read(states.mean_nm[:, None], away, 0.0))
                if states.spread_nm is not None:
                    columns.append(read(states.spread_nm, away, 0.0))
        if columns:
            root = jnp.concatenate(columns, axis=1)
        # An optic pays for each column. Without a spread of the states the columns are
        # linear in them, and a factorization would lose the slopes at zero.
        if states.spread_nm is not None and root.shape[1] > len(names):
            root = Gaussian(names, nm, root).select(names).root
        return Wavefront(names, nm, root)

    def _from_center(self, roll_deg):
        """Return the roll from the center in units, within half a turn."""
        return _turned(roll_deg - self.center_deg) / self.unit_deg

    def _raise(self, u, pointing):
        """Return the terms at rolls ``u`` of a pointing, shape ``(T, *u.shape)``."""
        u = jnp.asarray(u)
        rows = [u**p for p in self.powers]
        if self.pitch_powers:
            if pointing.pitch_deg is None:
                raise ValueError(
                    "the telescope answers to its pitch against the Sun, and an "
                    "exposure does not state it: give its Pointing a pitch_deg"
                )
            v = (pointing.pitch_deg - self.pitch_center_deg) / self.unit_deg
            rows += [jnp.broadcast_to(v**p, u.shape) for p in self.pitch_powers]
        if self.own_deg:
            if pointing.roll_stop_deg is not None:
                raise ValueError(
                    "the telescope turns in an exposure, and has a change of its own "
                    f"at the rolls {self.own_deg} only: what lies between is not known"
                )
            away = _turned(pointing.roll_deg - jnp.array(self.own_deg))
            here = jnp.abs(away) <= _SAME_ROLL_DEG
            here = refuse_if(
                ~jnp.any(here),
                here.astype(u.dtype),
                "an exposure has a roll for which the telescope has no change of its "
                f"own, only for {self.own_deg}: name this roll in own_deg",
            )
            rows += [jnp.broadcast_to(one, u.shape) for one in here]
        return jnp.stack(rows)

    def _path(self, pointing):
        """Return the roll at the start and how far it turns, both in units."""
        first, stop_deg = self._from_center(pointing.roll_deg), pointing.roll_stop_deg
        if stop_deg is None:
            return first, None
        return first, (stop_deg - pointing.roll_deg) / self.unit_deg

    def _over(self, pointing, length_s, before):
        """Return the mean of each term, and a root ``(T, R)`` of its scatter or None.

        The scatter is that in time over the exposure.
        """
        if self.lag_s is not None:
            if before is None:
                raise ValueError("an answer that lags needs what was there before")
            return self._follow(pointing, length_s, before)[1:]
        first, turned = self._path(pointing)
        if turned is None:
            return self._raise(first, pointing), None
        # Powers up to the largest are sums of as many polynomials of Legendre.
        most = max(self.powers, default=0)
        places, weights = np.polynomial.legendre.leggauss(most + 1)
        waves = np.polynomial.legendre.legvander(places, most)
        waves = waves * np.sqrt(2 * np.arange(most + 1) + 1)
        values = self._raise(first + turned * (places + 1) / 2, pointing)
        shares = values @ (weights[:, None] / 2 * waves)
        return shares[:, 0], shares[:, 1:]

    def _follow(self, pointing, length_s, before):
        """Return the terms at the end, their mean and a root of their scatter.

        A term settles toward that of the attitude. This is exact for a roll that holds,
        and one that changes does so in steps.
        """
        first, turned = self._path(pointing)
        steps = 1 if turned is None else _STEPS
        middle = (jnp.arange(steps) + 0.5) / steps
        goals = first + (0.0 if turned is None else turned) * middle
        goals = self._raise(goals, pointing)
        pace = length_s / steps / self.lag_s

        def fade(x):
            """Return the mean of ``exp(-x * s)`` for s from 0 to 1."""
            small = x == 0
            return jnp.where(small, 1.0, -jnp.expm1(-x) / jnp.where(small, 1.0, x))

        def step(now, goal):
            after = goal + (now - goal) * jnp.exp(-pace)
            return after, now

        end, starts = jax.lax.scan(step, before, goals.T)
        away = starts.T - goals
        mean = (goals + away * fade(pace)).mean(axis=1)
        goals = goals - mean[:, None]
        cross = goals @ away.T * fade(pace)
        square = goals @ goals.T + cross + cross.T + away @ away.T * fade(2 * pace)
        sizes, axes = linalg.eigh(square / steps)
        return end, mean, axes * jnp.sqrt(jnp.clip(sizes, 0.0))


def _turned(angle_deg):
    """Return an angle within half a turn."""
    return (angle_deg + 180.0) % 360.0 - 180.0
