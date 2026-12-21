"""Named trial layouts at the spectral aperture boundary."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import assert_precision_closed, precision_pair
from jax.test_util import check_grads

import optixstuff as ox


@vv.case("detector-readout", "code-verification")
@pytest.mark.parametrize("k,t,w,q", [(2, 2, 2, 2), (1, 6, 1, 6), (1, 1, 1, 6)])
def test_trial_rates(k, t, w, q, precision):
    """Fails if a node maps as an epoch, or variance status spills into a neighbor.

    Compare each lane with a scalar call. Integer weights and binary fractions
    give exactly representable sums, including the independent QE anchor.
    """
    bands = tuple(ox.Band(400 + 10 * i, 410 + 10 * i) for i in range(w))
    nodes = 401 + 10 * jnp.arange(w)[:, None] + jnp.arange(q)
    weights = 1 + jnp.arange(w * q, dtype=precision).reshape(w, q)
    rule = ox.Quadrature(bands, nodes.astype(precision), weights)
    detector = ox.Detector(pixel_scale_arcsec=0.01, shape=(2, 2), qe=0.5)
    planets = 10 * jnp.arange(k, dtype=precision)
    times = 1 + jnp.arange(t, dtype=precision)
    field = weights + 1
    flags = jnp.ones((k, t, w), bool).at[0, 0, 0].set(False)
    axes = {"planet": range(k), "epoch": range(t)}
    inputs = ox.Trials(
        (planets, times, field, flags),
        axes=axes,
        layout=(("planet",), ("epoch",), (), ("planet", "epoch")),
    )

    def read(args):
        planet, time, background, support = args
        word = jnp.where((planet == 0) & (time == t), ox.NONFINITE, 0)
        variance = ox.Rates(
            rule, "photon", planet=(planet + time) * weights / 4, n_pix=1.0, status=word
        )
        return ox.Rates(
            rule,
            "photon",
            planet=(planet + time) * weights,
            star_leakage=background,
            variance=variance,
            n_pix=2.0,
            supported=support,
            static_supported=jnp.ones(w, bool),
        )

    def convert(batch):
        photons = batch.map(read, shared=("star_leakage", "field_sources", "n_pix"))
        return photons, photons.map(detector.electrons)

    photons, electrons = convert(inputs)
    assert photons.layout.star_leakage == photons.layout.variance.field_sources == ()
    assert photons.layout.quadrature.nodes_nm == ()
    assert photons.layout.variance.quadrature.weights_nm == ()
    assert photons.layout.status == photons.layout.variance.status == tuple(axes)
    assert photons.values.field_sources.shape == ()
    np.testing.assert_array_equal(photons.values.star_leakage, field)
    np.testing.assert_array_equal(electrons.values.supported, flags)
    np.testing.assert_array_equal(electrons.values.static_supported, True)
    expected = np.zeros((k, t), np.int32)
    expected[0, -1] = ox.NONFINITE
    for rates in (electrons.values, electrons.values.variance):
        np.testing.assert_array_equal(rates.status, expected, strict=True)
    for i in range(k):
        for j in range(t):
            one = read((planets[i], times[j], field, flags[i, j]))
            scalar = detector.electrons(one)
            for value, reference in zip(
                jax.tree.leaves(electrons.values), jax.tree.leaves(scalar), strict=True
            ):
                np.testing.assert_array_equal(value[i, j], reference)
            np.testing.assert_array_equal(
                electrons.values.planet[i, j],
                (10 * i + j + 1) * (weights**2).sum(axis=1) / 2,
            )
    if k == 2:
        compiled = eqx.filter_jit(convert)(inputs)
        assert eqx.tree_equal(compiled, (photons, electrons))
        pp = ox.PostProcessing(background_variance_factor=1.0)
        exposure = photons.map(
            lambda rates: ox.exposure_time(
                rates, detector, 1.0, frame_time_s=1.0, post_processing=pp
            )
        )
        np.testing.assert_array_equal(exposure.values.status, expected)
        np.testing.assert_array_equal(
            exposure.values.valid, flags & (expected[..., None] == 0)
        )
        with pytest.raises(ValueError, match="scalar trial word"):
            detector.electrons(photons.values)
        with pytest.raises(ValueError, match="out_axes"):
            inputs.map(read, shared=("planet",))


def test_padded_coordinates():
    """Fails if equal lengths allow a silent join or padding poisons gradients.

    Exact algebra on small squares and powers of two. Entirely padded slices
    contribute zero but remain distinct from valid measurements of zero.
    """
    axes = {"planet": ("b", "c"), "epoch": (8, 3)}
    valid = jnp.array([[True, False], [False, False]])

    def evaluate(x, gain):
        inputs = ox.Trials((x, gain), axes=axes, layout=(tuple(axes), ()), valid=valid)
        return inputs.map(lambda pair: pair[1] * jnp.sqrt(pair[0]))

    x = jnp.array([[4.0, -1.0], [jnp.nan, 0.0]])
    gain = jnp.array(2.0)
    batch = evaluate(x, gain)
    reordered = batch.select("epoch", (3, 8))
    with pytest.raises(ValueError, match="coordinates"):
        batch.zip(reordered)
    np.testing.assert_array_equal(reordered.valid, valid[:, ::-1])
    np.testing.assert_array_equal(reordered.values, [[0, 4], [0, 0]])
    restored = reordered.select("epoch", (8, 3))
    other = ox.Trials(
        jnp.array([[4.0, 0.0], [9.0, 0.0]]),
        axes=axes,
        layout=tuple(axes),
        valid=jnp.array([[True, False], [True, False]]),
    )
    np.testing.assert_array_equal(restored.zip(other).valid, valid)
    combined = other.zip(restored).map(lambda pair: pair[0] + pair[1])
    np.testing.assert_array_equal(combined.valid, valid)
    total = combined.sum("epoch")
    np.testing.assert_array_equal(total.values, [8, 0])
    np.testing.assert_array_equal(total.valid, [True, False])

    def loss(x, gain):
        return evaluate(x, gain).sum("planet").sum("epoch").values

    dx, dg = jax.jit(jax.grad(loss, argnums=(0, 1)))(x, gain)
    np.testing.assert_array_equal(dx, [[0.5, 0], [0, 0]])
    np.testing.assert_array_equal(dg, 2)

    padded = ox.Trials(
        jnp.array([4.0]),
        axes={"epoch": (8,)},
        layout=("epoch",),
        valid=jnp.array([False]),
    )

    def after_sum(g):
        return padded.sum("epoch").map(lambda x: jnp.sqrt(g * x)).values

    derivative = jax.value_and_grad(after_sum)
    for value, grad in (derivative(gain), jax.jit(derivative)(gain)):
        assert value == 0
        assert grad == 0


def test_empty_selection():
    """Fails if a sum without any contributors becomes a valid measurement."""
    for mask in (None, jnp.array([True, True])):
        trials = ox.Trials(
            jnp.array([4.0, 5.0]), axes={"epoch": (7, 8)}, layout=("epoch",), valid=mask
        )
        total = trials.select("epoch", ()).sum("epoch")
        assert total.valid is not None and not total.valid
        assert total.map(lambda x: x + 3).values == 0


def test_trial_keys():
    """Fails if typed random keys change or fail conversion outside a trace."""
    keys = jax.random.split(jax.random.key(0), 2)

    def draw(keys):
        trials = ox.Trials(keys, axes={"epoch": (7, 8)}, layout=("epoch",))
        return trials.map(jax.random.normal).values

    expected = jnp.stack([jax.random.normal(key) for key in keys])
    for draws in (draw(keys), jax.jit(draw)(keys), eqx.filter_jit(draw)(keys)):
        np.testing.assert_array_equal(draws, expected)


@pytest.mark.float64_only(reason="finite differences at eps=1e-4 and mixed precision")
def test_trial_derivatives():
    """Fails if mapping or reduction changes gradients or widens float32.

    Centered differences through order two at unit scale. Exact binary
    inputs give a zero cross-precision floor for the quadratic.
    """

    def energy(x):
        inputs = ox.Trials(x, axes={"sample": (1, 2)}, layout=("sample",))
        return inputs.map(jnp.square).sum("sample").values

    x = jnp.array([1.0, 2.0])
    check_grads(
        energy, (x,), order=2, modes=("fwd", "rev"), eps=1e-4, atol=1e-4, rtol=1e-4
    )
    assert_precision_closed(energy, x.astype(jnp.float32))
    precision_pair(energy, (x,), bound=0)

    def decide(y):
        status = jnp.where(y + 1 > y, 0, ox.NONFINITE)
        rates = ox.Rates((ox.Band(400, 500),), "electron", status=status)
        return (y + 1) - y, rates.status

    def evaluate(values):
        trials = ox.Trials(values, axes={"epoch": (7, 8)}, layout=("epoch",))
        return trials.map(decide).values

    # Adding one rounds back to these powers of two only in single precision.
    host = np.array([2**24, 2**25], dtype=np.float32)
    for delta, status in (
        evaluate(host),
        jax.jit(evaluate)(host),
        eqx.filter_jit(evaluate)(host),
    ):
        np.testing.assert_array_equal(delta, np.zeros_like(host), strict=True)
        np.testing.assert_array_equal(status, [ox.NONFINITE, ox.NONFINITE])
    amplitudes = host.astype(np.complex64) * (1 + 1j)
    trials = ox.Trials(amplitudes, axes={"epoch": (7, 8)}, layout=("epoch",))
    np.testing.assert_array_equal(trials.values, amplitudes, strict=True)


def test_layout_refusals():
    """Fails if a trial can steal intrinsic axes or infer singleton sharing."""
    axes = {"planet": (0,), "epoch": (1, 2)}
    x = jnp.ones((1, 2))
    with pytest.raises(ValueError, match="intrinsic"):
        ox.Trials(x, axes={"node": (0,)}, layout=("node",))
    with pytest.raises(ValueError, match="duplicate"):
        ox.Trials(x, axes={"epoch": (1, 1)}, layout=())
    with pytest.raises(TypeError, match="identities"):
        ox.Trials(x, axes={"epoch": (True, False)}, layout=())
    epochs = ox.Trials(x, axes={"epoch": (1, 0)}, layout=())
    with pytest.raises(TypeError, match="identities"):
        epochs.select("epoch", (True, False))
    with pytest.raises(ValueError, match="ordered subset"):
        ox.Trials(x, axes=axes, layout=("epoch", "planet"))
    with pytest.raises(ValueError, match="leading shape"):
        ox.Trials(x, axes=axes, layout=("epoch",))
    with pytest.raises(ValueError, match="valid"):
        ox.Trials(x, axes=axes, layout=tuple(axes), valid=jnp.ones(2, bool))
    image = ox.Image(
        jnp.ones((1, 6, 6)),
        ox.PixelGrid.pupil(6),
        ("mode",),
        ox.Measure.integral(),
        "flux",
    )
    with pytest.raises(ValueError, match="image axis"):
        ox.Trials(image, axes=axes, layout=jax.tree.map(lambda _: ("planet",), image))
