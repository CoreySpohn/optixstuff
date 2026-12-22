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
from hwoutils.leaves import as_complex_leaf, as_float_leaf
from hwoutils.precision import require_float64
from jaxtyping import Array, ArrayLike

from optixstuff.light import Wavefront

__all__ = ["StarField"]


def _contract(response, nm):
    return jnp.tensordot(nm, response, axes=1)


class StarField(eqx.Module):
    """The star's field on the detector about one wavefront, linear in named modes.

    Its unit is the root of what the light is counted in, such as recorded electrons of
    one frame.

    Attributes:
        names: The modes that it answers, those of mirrors and of a drift alike.
        point_nm: Coefficients at which it holds, shape ``(M,)``.
        field: Field there, shape ``(C, ny, nx)``. Copies along the first axis do not
            interfere: the light is the sum of their squares. They are wavelengths,
            points on the star, polarizations, or places inside a pixel.
        slope: Linear map from a step ``(M,)`` in nm to the change of the field.
    """

    names: tuple[str, ...] = eqx.field(static=True, converter=tuple)
    point_nm: Array = eqx.field(converter=as_float_leaf)
    field: Array = eqx.field(converter=as_complex_leaf)
    slope: Callable[[Array], Array]

    def __check_init__(self):
        """Refuse shapes that do not fit, and single precision."""
        require_float64("StarField", self)
        if len(set(self.names)) < len(self.names):
            raise ValueError(f"the mode names {self.names} repeat")
        if self.point_nm.shape != (len(self.names),) or self.field.ndim != 3:
            raise ValueError("expected one coefficient per name and a field (C, y, x)")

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
        """Return the field at a wavefront. A mode that it does not name is at zero."""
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
