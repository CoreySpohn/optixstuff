"""Keyword-only fields on the records other libraries extend."""

import dataclasses

import equinox as eqx

import optixstuff as ox
from optixstuff.grids import GridArray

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
