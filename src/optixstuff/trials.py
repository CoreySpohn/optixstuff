"""Map scalar experiments over named hypotheses, keeping sampling shared."""

from collections.abc import Callable, Mapping, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.leaves import as_bulk_leaf, as_leaf
from jax.typing import ArrayLike
from jaxtyping import Array, PyTree

from optixstuff.grids import GridArray
from optixstuff.optical_elements import check_name
from optixstuff.rates import Rates
from optixstuff.spectral import Quadrature

_INTRINSIC = {
    "band",
    "node",
    "wavelength",
    "quadrature",
    "mode",
    "component",
    "source",
    "x",
    "y",
    "polarization",
    "stokes",
    "path",
    "increment",
}
_Axis = tuple[str, ...]
_Id = str | int


def _record(value):
    return isinstance(value, (Quadrature, Rates, GridArray))


def _split(result, shared):
    """Keep sampling and explicitly constant rate fields out of both maps."""

    def varying(value):
        if isinstance(value, Quadrature):
            return False
        if isinstance(value, Rates):
            return jax.tree.map_with_path(
                lambda path, leaf: (
                    not isinstance(leaf, Quadrature) and path[-1].name not in shared
                ),
                value,
                is_leaf=lambda x: isinstance(x, Quadrature),
            )
        return True

    mask = jax.tree.map(varying, result, is_leaf=_record)
    return eqx.partition(result, mask)


class Trials(eqx.Module):
    """A rectangular collection of scalar calls with named leading axes.

    Each array leaf declares the ordered subset of axes on which it varies.
    An empty tuple declares a shared leaf. All remaining dimensions belong
    to the scalar value. A shared (band, node) spectrum and a (planet, epoch)
    scalar table can have exactly the same shape.

    Attributes:
        values: PyTree of arrays. Call scalar methods through ``map``.
        axes: Names in output order.
        ids: Ordered identifiers per axis. These are static keys. Pass
            varying physical coordinates such as times as array leaves.
        valid: Boolean array in axis order, False on padding, or None for
            a dense batch. Independent of physical coverage and status.
    """

    values: PyTree
    axes: _Axis = eqx.field(static=True)
    ids: tuple[tuple[_Id, ...], ...] = eqx.field(static=True)
    valid: Array | None
    _layout: tuple[_Axis, ...] = eqx.field(static=True)

    def __init__(
        self,
        values: PyTree,
        *,
        axes: Mapping[str, Sequence[_Id]],
        layout: PyTree,
        valid: ArrayLike | None = None,
    ):
        """Bind arrays to a single ordered set of hypothesis identities.

        Args:
            values: Array or tree of arrays. Explicit floating and complex
                dtypes are preserved when supported by the active precision.
            axes: Trial names and their unique integer or string keys.
                Boolean keys are rejected.
            layout: Same tree as values, with one tuple of names per array.
            valid: Optional full boolean mask, without broadcasting.
        """

        def convert(x):
            if isinstance(x, Array):
                # Typed random keys have no weak_type attribute.
                return as_leaf(x) if getattr(x, "weak_type", False) else x
            return as_bulk_leaf(x) if eqx.is_inexact_array(x) else as_leaf(x)

        self.axes = tuple(axes)
        self.ids = tuple(tuple(keys) for keys in axes.values())
        self.values = jax.tree.map(convert, values)
        self.valid = None if valid is None else jnp.asarray(valid)
        self._layout = tuple(jax.tree.structure(values).flatten_up_to(layout))

    def __check_init__(self):
        """Reject ambiguous layouts even when all axis lengths coincide."""
        for name, keys in zip(self.axes, self.ids, strict=True):
            check_name(name, "trial axis")
            if name in _INTRINSIC:
                raise ValueError(f"{name!r} is intrinsic to the value")
            if any(
                isinstance(key, bool) or not isinstance(key, (str, int)) for key in keys
            ):
                raise TypeError(
                    "trial identities must be strings or non-boolean integers"
                )
            if len(set(keys)) != len(keys):
                raise ValueError(f"duplicate identities on {name!r}")
        if self.valid is not None and (
            self.valid.dtype != jnp.bool_ or self.valid.shape != self.shape
        ):
            raise ValueError(f"valid must be boolean with shape {self.shape}")
        sizes = dict(zip(self.axes, self.shape, strict=True))
        for value, names in zip(
            jax.tree.leaves(self.values), self._layout, strict=True
        ):
            if not isinstance(names, tuple) or names != tuple(
                name for name in self.axes if name in names
            ):
                raise ValueError(
                    f"expected an ordered subset of {self.axes}, got {names}"
                )
            prefix = tuple(sizes[name] for name in names)
            if not eqx.is_array(value) or value.shape[: len(names)] != prefix:
                raise ValueError(
                    f"expected an array with leading shape {prefix} for {names}"
                )

        def check(value, layout):
            if isinstance(value, GridArray):
                intrinsic_rank = len(value.leading_axes) + 2
                if (
                    set(value.leading_axes).intersection(self.axes)
                    or value.data.ndim != len(layout.data) + intrinsic_rank
                ):
                    raise ValueError("an image axis cannot also be a trial axis")
            if isinstance(value, Quadrature) and (layout.nodes_nm or layout.weights_nm):
                raise ValueError("quadrature must be shared")
            if isinstance(value, Rates):
                if layout.status != self.axes or value.status.shape != self.shape:
                    raise ValueError("expected one scalar status word per trial")
                check(value.quadrature, layout.quadrature)
                check(value.variance, layout.variance)

        jax.tree.map(check, self.values, self.layout, is_leaf=_record)

    @property
    def shape(self) -> tuple[int, ...]:
        """Sizes of the named axes in order."""
        return tuple(map(len, self.ids))

    @property
    def layout(self) -> PyTree:
        """The declared tuple of trial names for each array leaf."""
        return jax.tree.structure(self.values).unflatten(self._layout)

    @property
    def _coordinates(self):
        return dict(zip(self.axes, self.ids, strict=True))

    def map(self, fn: Callable, *, shared: tuple[str, ...] = ()) -> "Trials":
        """Apply a scalar operation, preserving trial identities.

        Sampling stays shared. Status always maps, including constant zero.
        On padding the kernel sees ones for varying floating inputs and
        zeros for varying discrete inputs. Choose a kernel regular there.
        Mapped results on padding are zero and carry no derivative.

        Args:
            fn: Scalar operation returning an array or PyTree of arrays.
            shared: Output Rates component names or ``n_pix`` to keep
                shared in both moments. JAX rejects a varying output here.

        Returns:
            Trials with all varying results in leading axis order.
        """
        unknown = set(shared) - {*Rates.component_names(), "n_pix"}
        if unknown:
            raise ValueError(f"unknown shared rate fields: {sorted(unknown)}")

        def one(values, valid):
            if valid is not None:

                def safe(x, names):
                    # With no axes left, () describes the reduced trial itself.
                    if self.axes and not names:
                        return x
                    fill = (
                        jnp.ones_like(x)
                        if eqx.is_inexact_array(x)
                        else jnp.zeros_like(x)
                    )
                    return jnp.where(valid, x, fill)

                values = jax.tree.map(safe, values, self.layout)
            varying, fixed = _split(fn(values), shared)
            if valid is not None:
                varying = jax.tree.map(
                    lambda x: jnp.where(valid, x, jnp.zeros_like(x)), varying
                )
            return varying, fixed

        structure = jax.tree.structure(self.values)
        mapped = one
        for name, size in reversed(tuple(zip(self.axes, self.shape, strict=True))):
            inputs = structure.unflatten(
                0 if name in names else None for names in self._layout
            )
            mapped = jax.vmap(
                mapped,
                in_axes=(inputs, None if self.valid is None else 0),
                out_axes=(0, None),
                axis_size=size,
            )
        varying, fixed = mapped(self.values, self.valid)
        result = eqx.combine(varying, fixed)
        output = jax.tree.structure(result)
        layout = output.unflatten(
            () if x is None else self.axes for x in output.flatten_up_to(varying)
        )
        return Trials(result, axes=self._coordinates, layout=layout, valid=self.valid)

    def select(self, axis: str, ids: Sequence[_Id]) -> "Trials":
        """Select or reorder an axis by identity, retaining singleton axes.

        Args:
            axis: Name of the trial axis.
            ids: Unique existing keys in the requested order.

        Returns:
            The selected coordinates, values and padding.
        """
        coords = self._coordinates
        positions = {key: i for i, key in enumerate(coords[axis])}
        coords[axis] = tuple(ids)
        indices = jnp.asarray([positions[key] for key in coords[axis]], dtype=jnp.int32)

        def take(value, names):
            if axis not in names:
                return value
            return jnp.take(value, indices, axis=names.index(axis))

        values = jax.tree.map(take, self.values, self.layout)
        valid = None if self.valid is None else take(self.valid, self.axes)
        return Trials(values, axes=coords, layout=self.layout, valid=valid)

    def zip(self, other: "Trials") -> "Trials":
        """Pair values on identical coordinates, intersecting their validity.

        Args:
            other: Trials with the same names and keys in the same order.

        Returns:
            Paired inputs for a scalar kernel.
        """
        if self.axes != other.axes or self.ids != other.ids:
            raise ValueError(
                "trial coordinates differ; select matching identities first"
            )
        valid = self.valid
        if valid is None:
            valid = other.valid
        elif other.valid is not None:
            valid = valid & other.valid
        return Trials(
            (self.values, other.values),
            axes=self._coordinates,
            layout=(self.layout, other.layout),
            valid=valid,
        )

    def sum(self, axis: str) -> "Trials":
        """Sum a mapped array over active trials along a named axis.

        Args:
            axis: Trial axis to remove.

        Returns:
            Array trials, invalid where the slice was empty or entirely padded.
        """
        if not eqx.is_array(self.values) or self.layout != self.axes:
            raise ValueError("sum requires a fully mapped array result")
        coords = self._coordinates
        del coords[axis]
        index = self.axes.index(axis)
        values = self.values
        valid = None
        if self.valid is not None:
            tail = (1,) * (values.ndim - len(self.axes))
            mask = self.valid.reshape(self.shape + tail)
            values = jnp.where(mask, values, jnp.zeros_like(values))
            valid = self.valid.any(axis=index)
        elif self.shape[index] == 0:
            valid = jnp.zeros(tuple(map(len, coords.values())), dtype=bool)
        return Trials(
            values.sum(axis=index), axes=coords, layout=tuple(coords), valid=valid
        )
