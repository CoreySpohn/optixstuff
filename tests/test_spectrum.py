"""The record of a measured spectrum: what it expects, joins, hands on and refuses."""

import textwrap

import jax.numpy as jnp
import numpy as np
import pytest
from priorities import Factor

from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule, Image, Passband
from optixstuff.spectral import Band
from optixstuff.spectrum import Measurement, SourceResponse, Spectrum, at_nodes

pytestmark = pytest.mark.float64_only(reason="a factor holds 64-bit rows")

BAND = Band(600.0, 640.0)
RULE = BandRule.from_band(BAND, breaks_nm=[620.0])


def measurement(name, parents, levels=(), seed=0):
    """Two channels and some levels, with responses and rows drawn at random."""
    rng = np.random.default_rng(seed)
    names = (f"{name}.flux[0]", f"{name}.flux[1]", *levels)
    n = len(names)
    rows = rng.normal(size=(n, n)) + 3 * np.eye(n)
    factor = Factor(names, rng.normal(size=n), rows, rng.normal(size=n), -1.0)
    return Measurement(
        name,
        factor,
        RULE,
        rng.normal(size=(n, RULE.nodes_nm.size)) / 8,
        [600.0, 620.0, 640.0],
        [[0.0, 10.0]],
        parents,
        jnp.full(RULE.nodes_nm.size, 5.0),
    )


def line(center, width=0.2):
    """A flux of 2 with a Gaussian line that takes 80 percent of it."""
    sigma = width / 2.355

    def flux(nm):
        return 2 * (1 - 0.8 * jnp.exp(-((nm - center) ** 2) / (2 * sigma**2)))

    return flux


def test_a_model_counts_by_its_moments_and_not_by_its_values_at_the_nodes():
    """Fails if a line far narrower than the nodes are apart is read at the nodes.

    A line of 0.2 nm between nodes 3 nm and more apart takes 0.34 photons/s/m^2, seen
    or not by a node. Against polynomials of degree below four on a piece, the sum over
    the nodes must give its integral, and the two forms of a model must agree.
    """
    fine = np.linspace(600, 640, 4001)
    scaled, nodes = (fine - 620) / 20, (RULE.nodes_nm - 620) / 20
    for center in (603.3, 611.0, 617.7):
        model = line(center)
        values = at_nodes(RULE, model)
        due = [
            np.trapezoid(np.asarray(model(fine)) * scaled**p, fine) for p in (0, 1, 2)
        ]
        got = [RULE.weights_nm * nodes**p @ values for p in (0, 1, 2)]
        np.testing.assert_allclose(got, due, rtol=1e-4)
        table = at_nodes(RULE, (fine, model(fine)))
        np.testing.assert_allclose(table, values, rtol=1e-3)
    one = measurement("a", ("x",))
    np.testing.assert_array_equal(one.centers_nm, [610.0, 630.0])
    expected = Spectrum((one,)).expected(line(611.0))
    np.testing.assert_allclose(expected, one._responses @ at_nodes(RULE, line(611.0)))


def test_a_model_at_the_nodes_is_refused():
    """Fails if a table of values at the nodes, or a coarse one, is taken as a model."""
    spectrum = Spectrum((measurement("a", ("x",)),))
    for grid in (np.r_[600.0, RULE.nodes_nm, 640.0], np.linspace(600, 640, 9)):
        with pytest.raises(ValueError, match="finer grid"):
            spectrum.expected((grid, np.ones_like(grid)))
    fine = np.linspace(600, 640, 2001)
    hole = np.where(np.arange(fine.size) == 100, np.nan, fine)
    for grid, what in ((hole, "NaN"), (fine[::-1], "turn it around")):
        with pytest.raises(ValueError, match=what):
            spectrum.expected((grid, np.ones_like(grid)))
    with pytest.raises(ValueError, match="cover"):
        fine = np.linspace(601, 640, 400)
        spectrum.expected((fine, np.ones_like(fine)))
    # One node tells no wavelengths apart, and takes any grid that covers the band.
    broad, few = BandRule.from_band(RULE.band, order=1), np.linspace(600, 640, 5)
    np.testing.assert_allclose(at_nodes(broad, (few, few)), [620.0])


def test_joined_spectra_keep_every_channel_and_share_a_level():
    """Fails if a channel is lost, a level counts twice or data come twice."""
    a = Spectrum((measurement("a", ("x",), ("dust",), 1),))
    b = Spectrum((measurement("b", ("y",), ("dust",), 2),))
    both = a.add(b)
    assert both.channels == ("a.flux[0]", "a.flux[1]", "b.flux[0]", "b.flux[1]")
    assert both.levels == ("dust",)
    model = line(611.0)
    factor, parts = both.likelihood(model), [a.likelihood(model), b.likelihood(model)]
    for level in (-0.3, 0.7):
        at = jnp.array([level])
        score = [
            f.constant - np.sum((f.rows @ (at - f.point) - f.rhs) ** 2) / 2
            for f in (factor, *parts)
        ]
        np.testing.assert_allclose(score[0], score[1] + score[2], rtol=1e-12)
    for other, what in ((measurement("a", ("z",)), "name"), ("x", "data")):
        if isinstance(other, str):
            other = measurement("c", (other,))
        with pytest.raises(ValueError, match=f"share the {what}"):
            a.add(Spectrum((other,)))


def test_the_arrays_hold_the_same_likelihood():
    """Fails if a response, a level, the covariance or the order of rows is wrong.

    The lines at the end of the description are run as they stand there.
    """
    a = Spectrum((measurement("a", ("x",), ("dust", "sky"), 1),))
    b = Spectrum((measurement("b", ("y",), ("dust",), 2),))
    both = a.add(b)
    grid = np.linspace(600, 640, 2001)
    out = both.as_arrays(grid)
    assert list(out["level_names"]) == ["dust", "sky"]
    values = np.r_[out["flux_photon_per_s_m2_nm"], out["level_fraction"]]
    precision = np.linalg.inv(out["covariance"])
    at = np.array([0.4, -0.2])

    def chi2(model):
        expected = out["response"] @ np.asarray(model(grid))
        miss = values - expected - out["level_design"] @ at
        factor = both.likelihood(model)
        theirs = factor.rows @ (at - factor.point) - factor.rhs
        return miss @ precision @ miss, theirs @ theirs

    mine, theirs = zip(chi2(line(611.0)), chi2(line(630.0, 5.0)), strict=True)
    np.testing.assert_allclose(mine, theirs, rtol=1e-6)
    lines = textwrap.dedent(Spectrum.as_arrays.__doc__.split("::\n")[1])
    found, due = [], []
    for model in (line(611.0), line(630.0, 5.0)):
        given = {"np": np, "a": out, "f": np.asarray(model(grid))}
        exec(lines, given)
        found.append(given["log_likelihood"])
        due.append(both.likelihood(model).marginalize(()).constant)
    np.testing.assert_allclose(np.diff(found), np.diff(due), rtol=1e-6)
    star = out["star_flux_photon_per_s_m2_nm"]
    responses = np.concatenate(
        [np.asarray(m._responses[:2]) for m in both.measurements]
    )
    np.testing.assert_allclose(star, 5 * responses.sum(1), rtol=1e-12)
    np.testing.assert_array_equal(out["channel_center_nm"], [610, 630, 610, 630])


def test_a_published_spectrum_says_what_it_does_not_know():
    """Fails if a channel is no mean, or the covariance or the evidence is wrong."""
    covariance = np.array([[0.04, -0.01], [-0.01, 0.09]])
    spectrum = Spectrum.from_channels("old", [600, 625, 640], [1.0, 2.0], covariance)
    model = line(624.0, 3.0)
    fine = np.linspace(600, 640, 4001)
    means = [
        np.mean(np.asarray(model(fine))[(fine >= lo) & (fine < hi)])
        for lo, hi in ((600, 625), (625, 640))
    ]
    np.testing.assert_allclose(spectrum.expected(model), means, rtol=3e-3)
    one = spectrum.measurements[0]
    belief = one.factor.gaussian()
    np.testing.assert_allclose(belief.mean, [1.0, 2.0], rtol=1e-12)
    np.testing.assert_allclose(belief.root @ belief.root.T, covariance, rtol=1e-12)
    evidence = -np.log(2 * np.pi) - np.log(np.linalg.det(covariance)) / 2
    np.testing.assert_allclose(one.factor.constant, evidence, rtol=1e-12)
    assert len(one.assumed) == 3 and np.isnan(one.star).all()
    assert np.isnan(one.windows_s).all()


def test_a_channel_without_a_width_is_refused():
    """Fails if a channel whose edges count as one wavelength gets no light."""
    with pytest.raises(ValueError, match="two edges are one"):
        Spectrum.from_channels("x", [600, 600.0001, 601], [1.0, 1.0], np.eye(2))


def test_parts_that_do_not_belong_together_are_refused():
    """Fails if a response, a level or a star of another size is stored."""
    grid = PixelGrid.regular((3, 4), 1.0, "arcsec")
    nodes = RULE.nodes_nm.size
    image = Image(np.ones((nodes, 3, 4)), 0, grid, ("node",), "total")
    good = dict(
        image=image,
        passband=Passband(RULE),
        window_s=(0.0, 1.0),
        parent="x",
        target="a",
        star=np.ones(nodes),
        held=np.zeros(nodes),
        levels={"dust": np.ones((3, 4))},
    )
    SourceResponse(**good)
    for name, value in (
        ("held", np.zeros(nodes - 1)),
        ("levels", {"dust": np.ones((4, 3))}),
        ("window_s", (0.0,)),
    ):
        with pytest.raises(ValueError):
            SourceResponse(**good | {name: value})
    one = measurement("a", ("x",))
    with pytest.raises(ValueError, match="must start with"):
        Measurement(
            "b",
            one.factor,
            RULE,
            one._responses,
            one.edges_nm,
            one.windows_s,
            one.parents,
            one.star,
        )
