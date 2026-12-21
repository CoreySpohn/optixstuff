"""Keyword-only fields on the records other libraries extend."""

import dataclasses

import equinox as eqx
import jax.numpy as jnp
import pytest
from conftest import make_linear_speckle
from jaxtyping import Array
from test_linear_remainder import _record

import optixstuff as ox
from optixstuff.grids import GridArray
from optixstuff.testing import check_record_subclass

# Every public abstract base, plus the concrete records other libraries subclass.
EXTENSIBLE = (
    *(
        getattr(ox, name)
        for name in ox.__all__
        if name.startswith("Abstract") and issubclass(getattr(ox, name), eqx.Module)
    ),
    ox.LinearRemainder,
    ox.FocalResponse,
    GridArray,
    ox.Image,
    ox.LinearSpeckleField,
)
# Positional defaults kept because other libraries pass them positionally.
EXEMPT = {
    # Passed positionally by physicaloptix and coronachrome; its one
    # subclass elsewhere adds no field.
    ("Image", "reconstruction"),
}


def test_extensible_records_default_by_keyword():
    """Fails if an extensible record has a defaulted positional field.

    A defaulted positional field in a base forbids every subclass from adding a
    required positional field: the dataclass refuses to build the subclass, as
    a defaulted ``LinearRemainder.probe_status`` once broke a downstream record.
    """
    offending = {
        cls.__name__: names
        for cls in EXTENSIBLE
        if (
            names := [
                field.name
                for field in dataclasses.fields(cls)
                if field.init
                and not field.kw_only
                and (cls.__name__, field.name) not in EXEMPT
                and (
                    field.default is not dataclasses.MISSING
                    or field.default_factory is not dataclasses.MISSING
                )
            ]
        )
    }
    assert not offending


class _AffineRemainder(ox.LinearRemainder):
    """A downstream record that adds one keyword-only field."""

    linear_path: bool = eqx.field(static=True, kw_only=True)


class _ChannelResponse(ox.FocalResponse):
    """A downstream response that adds one keyword-only field."""

    channel: str = eqx.field(static=True, kw_only=True)

    def __init__(self, *, channel, **kwargs):
        super().__init__(**kwargs)
        self.channel = channel


class _PositionalInformation(ox.AbstractInformation):
    """Adds a positional field, which a later base field could displace."""

    weight: Array


class _RedeclaredInformation(ox.AbstractInformation):
    """Redeclares the inherited word as positional, moving it to the front."""

    weight: Array = eqx.field(kw_only=True)
    status: Array


class _PositionalInitInformation(ox.AbstractInformation):
    """Keyword-only field that a custom constructor takes positionally."""

    weight: Array = eqx.field(kw_only=True)

    def __init__(self, weight, *, status=0):
        self.weight = weight
        self.status = status


class _RenamedInformation(ox.AbstractInformation):
    """Keyword-only field behind a constructor that does not name it."""

    weight: Array = eqx.field(kw_only=True)

    def __init__(self, values):
        self.weight = values


def test_record_subclass_check():
    """Fails if the subclass check passes a positional or unbuildable subclass.

    A keyword-only addition passes, also with NaN probe errors and on a focal
    response carrying its full linear-range record. A positional
    addition, a positional redeclaration of a base field, a constructor that
    takes an added field positionally, and a constructor that cannot rebuild
    the record from its fields by keyword each fail.
    """
    base = _record(jnp.ones(1), jnp.ones((1, 1)), jnp.ones(1))
    fields = {f.name: getattr(base, f.name) for f in dataclasses.fields(base)}
    check_record_subclass(
        _AffineRemainder(**fields, linear_path=True), ox.LinearRemainder
    )
    nan_errors = fields | {"probe_errors": jnp.full((1, 1), jnp.nan)}
    check_record_subclass(
        _AffineRemainder(**nan_errors, linear_path=True), ox.LinearRemainder
    )
    response = make_linear_speckle().response
    response_fields = {
        f.name: getattr(response, f.name) for f in dataclasses.fields(response)
    } | {
        "remainder": _record(jnp.ones(3), jnp.ones((2, 3)), jnp.ones(2)),
        "tolerance": 0.1,
        "source_nodes_nm": jnp.array([500.0]),
        "exact_node": False,
    }
    check_record_subclass(
        _ChannelResponse(**response_fields, channel="a"), ox.FocalResponse
    )
    weight = jnp.ones(2)
    for record, message in (
        (_PositionalInformation(weight), "weight"),
        (_PositionalInitInformation(weight), "weight"),
        (_RedeclaredInformation(jnp.int32(0), weight=weight), "status"),
        (_RenamedInformation(weight), "by keyword"),
    ):
        with pytest.raises(AssertionError, match=message):
            check_record_subclass(record, ox.AbstractInformation)
    with pytest.raises(AssertionError, match="subclass"):
        check_record_subclass(base, ox.AbstractInformation)
