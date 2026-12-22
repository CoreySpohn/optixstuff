"""The star's complex field on a detector, and how it answers a wavefront.

``AbstractOptics`` gives images, the squares of a field. Two readers need the field
itself: a loop that takes starlight away with a mirror, and a joint law of frames in
which starlight that nobody modeled interferes with a drift. ``StarField`` is what they
share. It may come from an optic, from a delivered table, or from probe images.
"""

from collections.abc import Callable, Iterable
from typing import Self

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.leaves import as_complex_leaf, as_float_leaf, optional
from hwoutils.precision import require_float64
from jaxtyping import Array, ArrayLike

from optixstuff.light import Wavefront

__all__ = ["StarField"]


def _contract(response, nm):
    return jnp.tensordot(nm, response, axes=1)


class StarField(eqx.Module):
    """The star's field on the detector, linear in the whole wavefront of named modes.

    Its unit is the root of electrons per second, so that frames of any length can use
    it: whoever has a frame multiplies by the root of its time.

    **Coefficients are totals:** what a mirror holds, what a loop adds and what has
    drifted, all in one. The point is where the line touches the curve and says nothing
    else. No command is stored here, because the exposure has it.

    **A field that was sensed** is a measurement and comes with its error. Give the best
    guess, which is not the raw estimate of each pixel, and in ``error`` a root of what
    is left: the rest is that root times independent complex normal numbers. A law that
    takes a raw estimate for the truth gave errors 3 to 5 times too small.

    Attributes:
        names: The modes that it answers, those of mirrors and of a drift alike.
        point_nm: Total coefficients at which the line touches, shape ``(M,)``.
        field: Field there, shape ``(C, ny, nx)``. Copies along the first axis do not
            interfere: the light is the sum of their squares. They are wavelengths,
            points on the star, polarizations, or places inside a pixel.
        slope: Linear map from a step ``(M,)`` in nm to the change of the field.
        error: Root of the covariance of its error, shape ``(K, C, ny, nx)``, or None
            for a field that comes from a design.
        sensed_on: Identities of the exposures that it was sensed on. It holds their
            light already, so it must not serve as prior knowledge for them.
    """

    names: tuple[str, ...] = eqx.field(static=True, converter=tuple)
    point_nm: Array = eqx.field(converter=as_float_leaf)
    field: Array = eqx.field(converter=as_complex_leaf)
    slope: Callable[[Array], Array]
    error: Array | None = eqx.field(default=None, converter=optional(as_complex_leaf))
    sensed_on: tuple[str, ...] = eqx.field(default=(), static=True, converter=tuple)

    def __check_init__(self):
        """Refuse shapes that do not fit, and single precision."""
        require_float64("StarField", self)
        if len(set(self.names)) < len(self.names):
            raise ValueError(f"the mode names {self.names} repeat")
        if self.point_nm.shape != (len(self.names),) or self.field.ndim != 3:
            raise ValueError("expected one coefficient per name and a field (C, y, x)")
        if self.error is not None and self.error.shape[1:] != self.field.shape:
            raise ValueError(
                "expected an error (K, C, y, x) on the samples of the field"
            )

    @classmethod
    def linearize(
        cls,
        field_of: Callable[[Array], Array],
        names: Iterable[str],
        point_nm: ArrayLike,
    ) -> Self:
        """Take the field and its products from a function of the coefficients.

        Args:
            field_of: Function from ``(M,)`` nm to the field ``(C, ny, nx)``.
            names: Names of the coefficients.
            point_nm: Where to linearize, such as the command that is held.
        """
        point = as_float_leaf(point_nm)
        field, slope = jax.linearize(field_of, point)
        # What the function holds as NumPy arrays comes back as such.
        return cls(names, point, field, jax.tree.map(jnp.asarray, slope))

    @classmethod
    def from_table(
        cls,
        names: Iterable[str],
        point_nm: ArrayLike,
        field: ArrayLike,
        response: ArrayLike,
    ) -> Self:
        """Take a delivered response, shape ``(M, C, ny, nx)`` per nm."""
        response = as_complex_leaf(response)
        star = cls(names, point_nm, field, jax.tree_util.Partial(_contract, response))
        wanted = len(star.names), *star.field.shape
        if response.shape != wanted:
            raise ValueError(f"expected a response {wanted}, got {response.shape}")
        return star

    def at(self, wavefront: Wavefront) -> Array:
        """Return the field at a whole wavefront, zero in each mode it leaves out."""
        return self.field + self.slope(
            wavefront.match(self.names).mean_nm - self.point_nm
        )

    def places(self, names: Iterable[str]) -> Array:
        """Return where some modes stand in ``names``. Each may be asked for once."""
        names = tuple(names)
        if len(set(names)) < len(names):
            raise ValueError(f"the mode names {names} repeat")
        places = {name: i for i, name in enumerate(self.names)}
        missing = [name for name in names if name not in places]
        if missing:
            raise ValueError(f"the star's field does not answer the modes {missing}")
        return jnp.array([places[name] for name in names], dtype=jnp.int32)

    def answers(self, names: Iterable[str]) -> Array:
        """Return the change of the field per nm of some modes, ``(n, C, ny, nx)``."""
        still = jnp.zeros(len(self.names))
        return jax.lax.map(
            lambda i: self.slope(still.at[i].set(1.0)), self.places(names)
        )
