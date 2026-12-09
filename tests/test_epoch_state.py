"""Construction refusals of the epoch and state records."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import pytest
from conftest import GaussianTableCoronagraph

import optixstuff as ox
from optixstuff import epoch_state

DETECTOR = ox.Detector(pixel_scale_arcsec=0.01, shape=(8, 8), qe=0.9)


class _Coeffs(ox.AbstractSurface):
    coeffs: jax.Array


def _outline(frame="stop"):
    loop = [
        ox.Segment((0, 0), (2, 0)),
        ox.Segment((2, 0), (2, 1)),
        ox.Segment((2, 1), (0, 0)),
    ]
    return ox.Outline.from_loops([loop], unit="m", frame=frame)


def _instrument(**kwargs):
    return ox.Instrument(
        "nircam",
        coronagraph=GaussianTableCoronagraph(diameter_m=6.0),
        detector=DETECTOR,
        **kwargs,
    )


def _state(name="s0", instrument="nircam", outline=None, frame="stop", **kwargs):
    outline = outline or _outline()
    return ox.InstrumentState(
        kwargs.pop("placement", ox.Placement(frame=frame)),
        instrument=instrument,
        outline_digest=outline.digest,
        name=name,
        **kwargs,
    )


def _epoch(name="e0", instrument="nircam", n=3):
    return ox.InstrumentEpoch(jnp.zeros(n), instrument=instrument, name=name)


def _tel_epoch(name="t0"):
    return ox.TelescopeEpoch(_Coeffs(jnp.ones(2)), name=name)


def _telescope(surface=None):
    return ox.Telescope(
        ox.SimplePupil(circumscribed_diameter_m=6.0, collecting_area_m2=28.0),
        surface=surface,
    )


def _check(**overrides):
    args = {
        "telescope": _telescope(_Coeffs(jnp.ones(2))),
        "instrument": _instrument(),
        "outline": _outline(),
        "telescope_epochs": (_tel_epoch("t0"), _tel_epoch("t1")),
        "states": (_state(),),
        "instrument_epochs": (_epoch("e0"), _epoch("e1")),
    }
    args.update(overrides)
    ox.check_epoch_records(**args)


def _jit_baseline():
    # Under jit the baseline surface is traced: a jit input, not necessarily a
    # free parameter. The other records are built outside the trace.
    rest = {
        "instrument": _instrument(),
        "outline": _outline(),
        "telescope_epochs": (_tel_epoch(),),
        "states": (_state(),),
    }

    @jax.jit
    def run(coeffs):
        ox.check_epoch_records(_telescope(_Coeffs(coeffs)), **rest)
        return coeffs

    run(jnp.ones(2))


# Each row: guard patched out by the mutant, the refusing call, its message.
REFUSALS = {
    "duplicate-telescope-epoch": (
        "_check_unique",
        lambda: _check(telescope_epochs=(_tel_epoch("t0"), _tel_epoch("t0"))),
        "duplicate telescope epoch",
    ),
    "duplicate-state": (
        "_check_unique",
        lambda: _check(states=(_state("a"), _state("a"))),
        "duplicate instrument state",
    ),
    "duplicate-instrument-epoch": (
        "_check_unique",
        lambda: _check(instrument_epochs=(_epoch("e0"), _epoch("e0"))),
        "duplicate instrument epoch",
    ),
    "element-image-offset": (
        "_check_no_element_offsets",
        lambda: _check(
            instrument=_instrument(
                attenuating_elements=(
                    ox.ConstantThroughput(
                        throughput=1.0, name="wedge", image_offset_mas=(1.0, 0.0)
                    ),
                )
            )
        ),
        "wedge",
    ),
    "state-of-another-instrument": (
        "_check_states",
        lambda: _check(states=(_state(instrument="other"),)),
        "belongs to instrument",
    ),
    "state-of-another-outline": (
        "_check_states",
        lambda: _check(
            states=(
                _state(
                    outline=_outline("stop").from_loops(
                        [
                            [
                                ox.Segment((0, 0), (3, 0)),
                                ox.Segment((3, 0), (3, 1)),
                                ox.Segment((3, 1), (0, 0)),
                            ]
                        ],
                        unit="m",
                        frame="stop",
                    )
                ),
            )
        ),
        "another outline",
    ),
    "state-frame-mismatch": (
        "_check_states",
        lambda: _check(states=(_state(frame="other"),)),
        "frame",
    ),
    "epoch-of-another-instrument": (
        "_check_epochs",
        lambda: _check(instrument_epochs=(_epoch(instrument="other"),)),
        "belongs to instrument",
    ),
    "epochs-disagree-on-size": (
        "_check_epochs",
        lambda: _check(instrument_epochs=(_epoch("e0", n=3), _epoch("e1", n=4))),
        "disagree",
    ),
    "focal-placement-in-state": (
        "_require_pupil_placement",
        lambda: _state(placement=ox.FocalPlacement()),
        "detector",
    ),
}


@vv.case("epoch-state-records", "code-verification")
@pytest.mark.parametrize("case", REFUSALS)
def test_construction_refusal_and_its_mutant(case, monkeypatch):
    """Fails if a model that breaks a record rule is accepted.

    Each refusal is tested twice. The rule must raise with its own message on
    the broken input. The mutant, the same guard replaced by a no-op, must let
    the same input through; a refusal that the mutant leaves standing is
    enforced by some other check and the case proves nothing about its guard.
    The tolerance is exact: refusals are discrete.

    Args:
        case: Name of a row of the refusal table.
        monkeypatch: Pytest fixture that installs the mutant.
    """
    guard, build, message = REFUSALS[case]
    with pytest.raises((ValueError, TypeError), match=message):
        build()
    monkeypatch.setattr(epoch_state, guard, lambda *a, **k: None)
    build()


@vv.case("epoch-state-records", "code-verification")
def test_valid_records_pass_and_single_fields_are_refused():
    """Fails if the accepted configuration is refused or a field rule is lost.

    The assembled model of two telescope epochs, one state and two instrument
    epochs passes. Each field rule (surface type, scalar edge offset, name
    syntax, coefficient rank) refuses its own bad input.
    """
    _check()
    _check(telescope=_telescope(None), telescope_epochs=())
    with pytest.raises(TypeError, match="AbstractSurface"):
        ox.TelescopeEpoch(jnp.ones(2), name="t")
    with pytest.raises(ValueError, match="scalar"):
        _state(edge_offset_m=(0.1, 0.2))
    with pytest.raises(ValueError, match="name"):
        _epoch(name="bad name")
    with pytest.raises(ValueError, match="shape"):
        ox.InstrumentEpoch(jnp.zeros((2, 2)), instrument="nircam", name="e")


@vv.case("epoch-state-records", "code-verification")
def test_state_and_epochs_are_pytrees_with_only_their_leaves(precision):
    """Fails if a record holds a leaf beyond the fitted quantities.

    Args:
        precision: Active floating-point dtype.
    """
    state = _state(edge_offset_m=jnp.asarray(0.01, precision))
    leaves = jax.tree_util.tree_leaves(eqx.filter(state, eqx.is_array))
    assert sum(leaf.size for leaf in leaves) == 7  # six placement coordinates, offset
    assert jax.tree_util.tree_leaves(_epoch())[0].shape == (3,)


@vv.case("epoch-state-records", "code-verification")
def test_a_traced_baseline_is_a_jit_input_not_a_refusal():
    """Fails if a traced baseline surface is refused beside epoch records.

    Whether a leaf is free belongs to the fit, which knows its free paths; the
    record check cannot tell a jit input from a free parameter, so the same
    assembled model passes eagerly and with the baseline traced.
    """
    _check()
    _jit_baseline()
