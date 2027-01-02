"""How a wavefront answers to the roll, against sums over the time of an exposure."""

import jax.numpy as jnp
import numpy as np
import pytest

from optixstuff import Pointing
from optixstuff.attitude import AttitudeResponse
from optixstuff.light import Wavefront

pytestmark = pytest.mark.float64_only(reason="a wavefront is stored in 64 bits")

TIMES, WEIGHTS = np.polynomial.legendre.leggauss(60)
TIMES, WEIGHTS = (TIMES + 1) / 2, WEIGHTS / 2


def by_hand(lag_s, first, last, length_s, before):
    """Powers 1 and 3 of the roll in an exposure, at ``TIMES`` of it and at its end.

    An answer that lags is the integral of what it follows.
    """
    powers = np.array([[1], [3]])
    if lag_s is None:
        return (first + (last - first) * TIMES) ** powers, None
    shares = np.append(TIMES, 1.0)
    inner = shares[:, None] * TIMES
    goal = (first + (last - first) * inner) ** powers[:, None]
    fades = np.exp(-(shares[:, None] - inner) * length_s / lag_s) * length_s / lag_s
    moved = shares * np.einsum("t,pst,st->ps", WEIGHTS, goal, fades)
    seen = before[:, None] * np.exp(-shares * length_s / lag_s) + moved
    return seen[:, :-1], seen[:, -1]


@pytest.mark.parametrize(
    ("lag_s", "stop_deg", "rtol"),
    [(None, 30.0, 1e-12), (700.0, None, 1e-12), (700.0, 30.0, 2e-3)],
)
def test_an_exposure_holds_the_mean_and_the_scatter_of_the_answer(
    lag_s, stop_deg, rtol
):
    """Fails if a power, the center, the unit, the lag or the scatter enters wrongly.

    The roll crosses north, and the center lies on the other side of it. A mode that
    drifts has the name of one that answers. The products of all modes, averaged over
    the exposure, are compared with a sum over its time.
    """
    answer = AttitudeResponse(
        ("focus", "coma"), 1.0, (1, 3), center_deg=-5.0, unit_deg=20.0, lag_s=lag_s
    )
    assert answer.states == ("focus:roll", "focus:roll^3", "coma:roll", "coma:roll^3")
    roll, before = Pointing(350.0, None, stop_deg and stop_deg + 340), [0.9, -0.3]
    first, last = -5 / 20, (-5 + (0 if stop_deg is None else 20.0)) / 20
    seen, end = by_hand(lag_s, first, last, 1000.0, np.array(before))

    nm, rng = np.array([0.3, -0.5, 0.8, 0.2, 1.1]), np.random.default_rng(0)
    for root in (None, rng.normal(size=(5, 5))):
        states = Wavefront(("focus", *answer.states), nm, root)
        modes = answer.modes(states, roll, 1000.0, jnp.array(before))
        assert modes.names == ("focus", "coma")
        reads = np.zeros((TIMES.size, 2, 5))
        reads[:, 0, 0] = 1.0
        reads[:, 0, 1:3] = reads[:, 1, 3:] = seen.T
        mean = np.einsum("t,tms,s->m", WEIGHTS, reads, nm)
        np.testing.assert_allclose(modes.mean_nm, mean, rtol=rtol)
        products = np.outer(nm, nm) + (0 if root is None else root @ root.T)
        whole = np.einsum("t,tms,sr,tnr->mn", WEIGHTS, reads, products, reads)
        spread = modes.spread_nm @ modes.spread_nm.T
        found = spread + np.outer(modes.mean_nm, modes.mean_nm)
        np.testing.assert_allclose(found, whole, rtol=rtol, atol=1e-12)
    if lag_s is not None:
        after = answer.after(roll, 1000.0, jnp.array(before))
        np.testing.assert_allclose(after, end, atol=rtol * abs(end).max(), rtol=0)


def test_a_wavefront_that_does_not_say_the_answer_is_refused():
    """Fails if what the telescope answers is left out of an image in silence."""
    answer = AttitudeResponse(("focus",), 1.0)
    with pytest.raises(ValueError, match="does not say how much"):
        answer.modes(Wavefront(("focus",), [1.0]), Pointing(0.0), 1.0)


def test_a_pitch_and_an_own_change_are_read_at_their_attitude():
    """Fails if a term is read at another attitude, or a width goes to another term.

    Worked out by hand for three attitudes, the last a return to the first roll at
    another pitch. Then the telescope turns from the first to the second with a lag, and
    each term goes the same share of its way.
    """
    answer = AttitudeResponse(
        ("focus",), 1.0, (1,), pitch_powers=(1, 2), own_deg=(-20.0, 350.0),
        pitch_center_deg=5.0, unit_deg=10.0, lag_s=100.0,
    )  # fmt: skip
    ends = "roll", "pitch", "pitch^2", "own@-20", "own@350"
    assert answer.states == tuple(f"focus:{end}" for end in ends)
    at = [
        Pointing(roll, pitch_deg=pitch)
        for roll, pitch in ((340.0, 5.0), (-10.2, -25.0), (-19.8, 15.0))
    ]
    wanted = np.array(
        [[-2, 0, 0, 1, 0], [-1.02, -3, 9, 0, 1], [-1.98, 1, 1, 1, 0]], float
    )
    found = np.stack([answer.settled(one) for one in at])
    np.testing.assert_allclose(found, wanted, atol=1e-12)
    later = answer.after(at[1], 50.0, wanted[0])
    share = 1 - np.exp(-0.5)
    np.testing.assert_allclose(later, wanted[0] + share * (wanted[1] - wanted[0]))

    for pointing, match in (
        (Pointing(-20.0), "give its Pointing a pitch_deg"),
        (Pointing(0.0, pitch_deg=0.0), "name this roll in own_deg"),
    ):
        with pytest.raises(ValueError, match=match):
            answer.settled(pointing)
    turning = Pointing(-20.0, None, -10.0, pitch_deg=0.0)
    with pytest.raises(ValueError, match="what lies between is not known"):
        answer.after(turning, 1.0, wanted[0])
    with pytest.raises(ValueError, match="are one roll"):
        AttitudeResponse(("focus",), 1.0, (), own_deg=(-180.0, 180.0))
