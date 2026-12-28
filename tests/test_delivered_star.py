"""A star whose field was delivered, in front of an optic for all other light."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import rad2arcsec
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.status import (
    BLUR_LEFT_OUT,
    NONFINITE,
    OUT_OF_LINEAR_RANGE,
    PIXEL_UNKNOWN,
    SOURCE_UNKNOWN,
    is_unknown,
)

from optixstuff import delivered_star
from optixstuff.delivered_star import DeliveredStar, star_from_series, star_of
from optixstuff.focal_response import FocalResponse
from optixstuff.grids import Frame, PixelGrid
from optixstuff.light import BandRule, Pose, Wavefront
from optixstuff.optics import AbstractOptics
from optixstuff.spectral import Band
from optixstuff.testing_optics import check_optics
from optixstuff.toy_optics import ToyCoronagraph

pytestmark = pytest.mark.float64_only(reason="starlight far below that of the star")
BAND, D = Band(500.0, 560.0), 6.0
RULE = BandRule.from_band(BAND, order=2)
LOD = float(lambda_d_to_arcsec(1.0, BAND.low_nm, D))
FRAME = Frame(530.0, D, "circumscribed")
FOCAL = PixelGrid.focal(48, 0.25, FRAME)
GRID = PixelGrid.regular((13, 14), 0.45 * LOD, "arcsec")
MODES = ToyCoronagraph.MODES
STILL = ToyCoronagraph(BAND, D, 12 * LOD, order=36)
"""The design. A star on its axis disappears."""
LIVE = replace(STILL, wavefront_nm=[2.0, 20.0, 30.0])
"""The same with errors, whose starlight is delivered."""
NMS = np.linspace(500.0, 560.0, 3)
AXIS, POSE = jnp.zeros(2), Pose([0.3 * LOD, -0.2 * LOD])


def fields_of(live, nm, diameter_arcsec):
    """Return the star's field on the delivered grid, per lambda/D."""
    lod_arcsec = FRAME.lod_to_arcsec(nm)
    grid = FOCAL.to_arcsec(nm)

    def at(coefficients_nm):
        wavefront = Wavefront(MODES, coefficients_nm)
        seen = live.fields(AXIS, diameter_arcsec, jnp.array([nm]), grid, wavefront)
        return seen[0] * lod_arcsec

    return at


def deliver(live=LIVE, rest=STILL, nms=NMS, diameter_arcsec=0.0, **changes):
    """Take the star's field of a live optic, as somebody would who has only that."""
    still = jnp.zeros(len(MODES))
    lines = [jax.linearize(fields_of(live, nm, diameter_arcsec), still) for nm in nms]
    slopes = [jax.vmap(slope)(jnp.eye(len(MODES))) for _, slope in lines]
    parts = dict(
        grid=FOCAL,
        wavelengths_nm=nms,
        names=MODES,
        field=jnp.stack([field for field, _ in lines]),
        response=jnp.stack(slopes, axis=1),
        reach_nm=5.0,
        diameter_arcsec=diameter_arcsec,
    )
    return DeliveredStar(rest, **{**parts, **changes})


@pytest.fixture(scope="module")
def star():
    return deliver()


@pytest.mark.parametrize("pose", [None, POSE])
def test_the_star_is_that_of_the_optic_that_delivered_it(star, pose):
    """Fails if the scale, the wavelength, a mode, a scatter or a pose is taken wrongly.

    Between the delivered wavelengths, with a wavefront that names its modes in another
    order and leaves one out. The drift is small enough for the line. The table for the
    other light has a star too, which must not be added.
    """
    wavefront = Wavefront(("astigmatism", "tip"), [0.4, -0.3], [[0.5, 0.0], [0.2, 0.6]])
    nodes = jnp.array([507.0, 531.0, 556.0])
    rest = replace(STILL, wavefront_nm=[0.0, 50.0, 0.0])
    seen = replace(star, rest=rest).columns(AXIS, 0.0, nodes, GRID, wavefront, pose)
    true = LIVE.columns(AXIS, 0.0, nodes, GRID, wavefront, pose)
    assert not np.any(seen.status)
    np.testing.assert_allclose(seen.data, true.data, atol=2e-3 * true.data.max())


def test_a_star_with_a_size_and_a_star_of_another_size():
    """Fails if points on a star interfere, or the design's leak is left out or doubled.

    The errors are small, so most of the light is that which the mask passes from the
    edge of the star. A delivery for the right size is right by itself. One for a point
    gets the growth of the design, and a mark that does not stop a read.
    """
    size, nodes, nms = 0.8 * LOD, jnp.array([530.0]), [530.0]
    live = replace(LIVE, wavefront_nm=[0.0, 0.02, 0.05])
    true = live.columns(AXIS, size, nodes, GRID).data
    leak = true - live.columns(AXIS, 0.0, nodes, GRID).data
    assert leak.max() > 0.5 * true.max()
    given = deliver(live, nms=nms, diameter_arcsec=size)
    exact = given.columns(AXIS, size, nodes, GRID)
    assert not np.any(exact.status)
    np.testing.assert_allclose(exact.data, true, atol=1e-3 * true.max())
    grown = deliver(live, nms=nms).columns(AXIS, size, nodes, GRID)
    assert np.all(grown.status == BLUR_LEFT_OUT) and not np.any(
        is_unknown(grown.status)
    )
    np.testing.assert_allclose(grown.data, true, atol=0.1 * leak.max())


def test_other_light_is_that_of_the_table(star):
    """Fails if a planet, a disk or the sky follows the wavefront or the delivery."""
    at, nodes = jnp.array([2.3, -1.1]) * LOD, RULE.nodes_nm
    drift = Wavefront(("tip",), [3.0])
    light = jnp.ones((nodes.size, *STILL.lattice(GRID).grid.shape))
    both = (star, drift), (STILL, None)
    sky = jnp.ones(2)
    pairs = [
        [optic.columns(at, None, nodes, GRID, w) for optic, w in both],
        [optic.apply(light, nodes, GRID, w) for optic, w in both],
        [optic.uniform(sky, nodes, GRID, w) for optic, w in both],
    ]
    given = light[None], sky[None], nodes, GRID
    pairs += zip(*(optic.apply_together(*given, w) for optic, w in both), strict=True)
    for mine, its in pairs:
        np.testing.assert_array_equal(mine.data, its.data)
    np.testing.assert_array_equal(
        star.far_transmission(*(9 * at)), STILL.far_transmission(*(9 * at))
    )
    assert star.point_wavefront(drift) is None
    assert STILL.point_wavefront(drift) is drift
    assert star.open_share == 1.0 and star.lod_arcsec(500.0) == STILL.lod_arcsec(500.0)


def test_no_question_to_an_optic_gets_the_answer_of_the_base_class():
    """Fails if an optic learns to say more, and this one does not ask ``rest`` for it.

    These may stay as the base class has them: they refuse, or build on the others, or
    name fields of its own, and it has none that only say how light is computed.
    """
    refuse, own_fields = {"without_mask", "with_errors"}, {"options"}
    build = {"accept_lattice", "drawing", "fields", "mark_source"}
    build |= {"varies_with_wavelength"}
    asked = {name for name in vars(AbstractOptics) if not name.startswith("_")}
    own = set(vars(DeliveredStar)) | set(DeliveredStar.__annotations__)
    assert asked - own == refuse | build | own_fields


def test_an_error_without_a_name_is_refused_with_what_would_hold_it(star):
    """Fails if a caller is told that a pupil is missing, and not what to deliver."""
    for ask in (star.pupil_axes_m, star.pupil_response):
        with pytest.raises(NotImplementedError, match="delivered as more modes"):
            ask()


def test_what_the_delivery_does_not_hold_is_no_number(star):
    """Fails if a wavefront, a place, a time, a pixel or a node beyond it gives one."""

    def words(wavefront=None, offset=AXIS, grid=GRID, nm=530.0):
        image = star.columns(offset, 0.0, jnp.array([nm]), grid, wavefront)
        return np.asarray(image.status)

    assert np.all(words(Wavefront(("tip",), [5.1])) == OUT_OF_LINEAR_RANGE)
    assert np.all(words(Wavefront(("tip",), [4.0], [[3.1]])) == OUT_OF_LINEAR_RANGE)
    assert not np.any(words(Wavefront(("tip",), [3.9], [[3.1]])))
    assert np.all(words(Wavefront(("tip",), [jnp.nan])) == NONFINITE)
    assert np.any(words(offset=jnp.array([2e-3, 0.0]) * LOD) & SOURCE_UNKNOWN)
    assert not np.any(words(offset=jnp.array([5e-4, 0.0]) * LOD))
    wide = words(grid=PixelGrid.regular((41, 41), 0.45 * LOD, "arcsec"))[0]
    assert wide[20, 0] == PIXEL_UNKNOWN and wide[20, 10] == 0
    with pytest.raises(RuntimeError, match="delivered for"):
        jax.block_until_ready(
            eqx.filter_jit(star.columns)(AXIS, 0.0, jnp.array([561.0]), GRID).data
        )
    with pytest.raises(ValueError, match=r"the modes \['focus'\].*own observatory"):
        star.columns(AXIS, 0.0, RULE.nodes_nm, GRID, Wavefront(("focus",), [1.0]))


def test_one_wavelength_serves_a_band_if_that_is_said():
    """Fails if a field at one wavelength is used at others in silence, or unscaled.

    The pattern grows with the wavelength, and the field falls as one over it.
    """
    nodes = jnp.array([530.0, 545.0])
    with pytest.raises(RuntimeError, match="delivered for"):
        jax.block_until_ready(package_and_delivery().fields(AXIS, 0.0, nodes, GRID))
    seen = package_and_delivery(band=BAND).fields(AXIS, 0.0, nodes, GRID)[:, 0]
    x, y = map(np.asarray, GRID.coordinates())
    for field, nm in zip(seen, np.asarray(nodes), strict=True):
        lod = FRAME.lod_to_arcsec(nm)
        true = 1e-4 * spots(x / lod, y / lod) / lod * 530.0 / nm
        np.testing.assert_allclose(field, true, atol=2e-3 * abs(true).max())


def test_slanted_pixels_are_read_at_their_places():
    """Fails if the axes of slanted pixels are dropped, or their kernel is a bad one."""
    basis = ((0.4 * LOD, 0.05 * LOD), (0.0, 0.4 * LOD))
    slanted = PixelGrid((9, 9), 4, 4, basis, "arcsec")
    lod = FRAME.lod_to_arcsec(530.0)
    star = package_and_delivery()
    seen = star.fields(AXIS, 0.0, jnp.array([530.0]), slanted)[0, 0]
    x, y = map(np.asarray, slanted.coordinates())
    true = 1e-4 * spots(x / lod, y / lod) / lod
    np.testing.assert_allclose(seen, true, atol=0.02 * abs(true).max())


def test_the_field_is_the_root_of_the_light(star):
    """Fails if a loop gets another field than the camera squares, or one too large."""
    drift, nodes = Wavefront(("tip",), [2.0]), RULE.nodes_nm
    light = jnp.sum(abs(star.fields(AXIS, 0.0, nodes, GRID, drift)) ** 2, axis=1)
    image = star.columns(AXIS, 0.0, nodes, GRID, drift).data
    np.testing.assert_allclose(light, image, rtol=1e-12)
    given = dict(
        offset_arcsec=AXIS,
        diameter_arcsec=0.0,
        nodes_nm=nodes,
        grid=GRID,
        wavefront=drift,
    )
    for change, words in (
        (dict(diameter_arcsec=0.1 * LOD), "delivered for a star of another size"),
        (dict(offset_arcsec=jnp.array([0.1 * LOD, 0.0])), "source lies too far out"),
        (dict(wavefront=Wavefront(("tip",), [6.0])), "beyond what this optic"),
        (dict(grid=PixelGrid.regular((41, 41), 0.45 * LOD, "arcsec")), "too far from"),
    ):
        with pytest.raises(RuntimeError, match=words):
            jax.block_until_ready(star.fields(**{**given, **change}))
    with pytest.raises(ValueError, match="without a spread"):
        star.fields(AXIS, 0.0, nodes, GRID, Wavefront(("tip",), [1.0], [[1.0]]))


@pytest.mark.medium(reason="several hundred images, and apply six times")
def test_a_delivered_star_keeps_the_contract():
    """Fails if an image, a mark, a slope or a refusal is not that of an optic.

    The star is that of the table, as points on its disk, so that the contract of a
    star can be asked too. No wavefront: here a star follows it and a point does not,
    and the contract wants them alike.
    """
    size = 0.2 * LOD
    check_optics(
        deliver(STILL, diameter_arcsec=size, reach_nm=1e3),
        PixelGrid.regular((17, 17), 0.5 * LOD, "arcsec"),
        RULE,
        offset_arcsec=np.array([3.32, -1.38]) * LOD,
        edge_arcsec=[STILL.reach_arcsec * (1e-12 - 1), 0.0],
        beyond_arcsec=[4 * LOD, STILL.reach_arcsec * 1.001],
        refused_nm=561.0,
        throughput=0.8**2 * np.sin(np.pi * 3.32 / 12) ** 4,
        diameter_arcsec=size,
        pose=POSE,
        spilled=0.15,
    )


def spots(u, v, seed=1):
    """A field of some spots at random places, no two alike and none in the middle."""
    rng = np.random.default_rng(seed)
    at, size = rng.uniform(-4.0, 4.0, (9, 2)), rng.normal(size=(9, 2)) @ [1, 1j]
    return sum(
        s * np.sinc(0.8 * (u - x)) * np.sinc(0.8 * (v - y))
        for (x, y), s in zip(at, size, strict=True)
    )


def package_and_delivery(turn=lambda u, v: (u, v), scale=1.0, **changes):
    """A table with starlight of its own, and the same star as somebody delivers it."""

    def star(rest, turn, scale):
        x, y = map(np.asarray, FOCAL.coordinates())
        field = 1e-4 * scale * spots(*turn(x, y))[None, None]
        parts = dict(grid=FOCAL, wavelengths_nm=[530.0], diameter_arcsec=0.0)
        parts |= dict(names=("a",), field=field, response=field[None], reach_nm=1.0)
        return DeliveredStar(rest, **{**parts, **changes})

    return star(star(STILL, lambda u, v: (u, v), 1.0), turn, scale)


@pytest.mark.parametrize(
    ("turn", "found"),
    [
        (lambda u, v: (u, v), "as it is"),
        (lambda u, v: (-u, v), "mirrored left to right"),
        (lambda u, v: (u, -v), "mirrored up to down"),
        (lambda u, v: (-u, -v), "turned by 180 degrees"),
        (lambda u, v: (v, u), "transposed"),
    ],
)
def test_a_mirrored_delivery_is_named(turn, found):
    """Fails if a delivery that is mirrored, turned or transposed passes for a good one.

    Another unit of its field is named by the ratio of the light: 3 times the root.
    """
    report = package_and_delivery(turn, scale=3.0).compare()
    assert report.best == (found,)
    like = dict(zip(report.orientations, report.likeness, strict=True))
    np.testing.assert_allclose(like.pop(found), 1.0, atol=1e-3)
    assert max(like.values()) < 0.5
    ratio = report.ratio[report.orientations.index(found)]
    np.testing.assert_allclose(ratio, 9.0, rtol=1e-6)
    assert f"fits best {found}. It has 9 times the light" in str(report)


def test_a_comparison_says_what_it_cannot_tell():
    """Fails if a star that looks the same both ways up is given one orientation.

    The toy's starlight is the same up and down. Where the table has no starlight, or
    the delivery is out of its range, there is nothing to compare.
    """
    own = replace(LIVE, wavefront_nm=[8.0, 20.0, 30.0])
    both = deliver(own, own, nms=[530.0])
    report = both.compare()
    assert report.best == ("as it is", "mirrored up to down")
    assert "cannot tell which" in str(report)
    with pytest.raises(ValueError, match="no starlight of its own"):
        replace(both, rest=STILL).compare()
    with pytest.raises(ValueError, match="no pixel is known in both"):
        both.compare(Wavefront(("tip",), [9.0]))


def series(count=40, seed=5):
    """Fields of the live optic for a wavefront that wanders by 1 nm."""
    steps = np.random.default_rng(seed).normal(size=(count, len(MODES)))
    path = jnp.asarray(np.cumsum(steps, axis=0) / count**0.5)
    fields = [jax.lax.map(fields_of(LIVE, nm, 0.0), path) for nm in NMS]
    return np.arange(count) * 60.0, np.stack(fields, axis=1)


@pytest.mark.parametrize("held", ["linear", "bins"])
@pytest.mark.parametrize("kind", ["fields", "images"])
def test_a_series_without_modes_plays_back(kind, held):
    """Fails if a sample is lost, or the light of a window is not the mean of samples.

    Every sample at its own time, and a window over some of them.
    """
    times_s, fields = series()
    given = fields if kind == "fields" else np.sum(np.abs(fields) ** 2, axis=2)
    edges_s = times_s if held == "linear" else np.append(times_s, 2400.0) - 30.0
    star, history = star_from_series(
        STILL,
        grid=FOCAL,
        wavelengths_nm=NMS,
        times_s=edges_s,
        held=held,
        diameter_arcsec=0.0,
        left_out=1e-10,
        **{kind: given},
    )
    assert len(star.names) < (12 if kind == "fields" else 40)
    native = FOCAL.to_arcsec(530.0)
    middle = replace(native, shape=(40, 40), center_x=19.5, center_y=19.5)
    light = np.sum(np.abs(fields[:, 1, :, 4:44, 4:44]) ** 2, axis=1)

    @eqx.filter_jit
    def seen(start_s, stop_s):
        wavefront = history.over(start_s, stop_s)
        image = star.columns(AXIS, 0.0, jnp.array([530.0]), middle, wavefront)
        return image.data[0] * FRAME.lod_to_arcsec(530.0) ** 2, image.status

    for k in (0, 7, 39):
        data, status = seen(times_s[k], times_s[k])
        assert not np.any(status)
        np.testing.assert_allclose(data, light[k], atol=2e-4 * light.max())
    ends = (times_s[4], times_s[9]) if held == "linear" else (edges_s[4], edges_s[9])
    weights = np.ones(6 if held == "linear" else 5)
    if held == "linear":
        weights[[0, -1]] = 0.5
    true = np.average(light[4 : 4 + len(weights)], axis=0, weights=weights)
    np.testing.assert_allclose(seen(*ends)[0], true, atol=2e-4 * light.max())


def test_images_do_not_say_what_a_mirror_does():
    """Fails if a series of images answers a command, or gives a field."""
    times_s, fields = series(6)
    images = np.sum(np.abs(fields) ** 2, axis=2)
    parts = dict(grid=FOCAL, wavelengths_nm=NMS, times_s=times_s, held="linear")
    parts |= dict(diameter_arcsec=0.0)
    star, history = star_from_series(STILL, images=images, name="hole", **parts)
    assert history.names[0] == "hole 0"
    with pytest.raises(ValueError, match="delivered as images"):
        star.fields(AXIS, 0.0, RULE.nodes_nm, GRID)
    with pytest.raises(ValueError, match="this star was delivered for"):
        star.columns(AXIS, 0.0, RULE.nodes_nm, GRID, Wavefront(("dm3",), [1.0]))
    for wrong in (
        {},
        dict(images=images, fields=fields),
        dict(images=images[:, 0]),
        dict(images=images[:1]),
        dict(fields=np.repeat(fields[:1], 3, axis=0)),
    ):
        with pytest.raises(ValueError, match=r"either|at least two|the same"):
            star_from_series(STILL, **parts, **wrong)


def test_a_series_that_may_leave_out_nothing_keeps_all_modes(monkeypatch):
    """Fails if rounding of the running sum leaves one mode of 300.

    Ten strong modes and many whose power is lost when it is added to theirs.
    """
    power = np.r_[np.full(290, 4e-16), np.ones(10)]
    monkeypatch.setattr(delivered_star, "eigh", lambda _: (power, np.eye(300)))
    images = np.random.default_rng(0).uniform(1.0, 2.0, (300, 1, 8, 8))
    star, _ = star_from_series(
        STILL,
        grid=PixelGrid.focal(8, 0.25, FRAME),
        wavelengths_nm=[530.0],
        times_s=np.arange(300.0),
        held="linear",
        diameter_arcsec=0.0,
        images=images,
        left_out=1e-17,
    )
    assert len(star.names) == 300


def test_a_delivery_that_does_not_fit_is_refused():
    """Fails if arrays of another shape, scale of the pupil or pitch are taken."""
    good = deliver(nms=[530.0])
    slow = replace(FOCAL, basis=((1.1, 0.0), (0.0, 1.1)))
    larger, smaller = (
        PixelGrid.focal(48, 0.25, Frame(530.0, size, "circumscribed"))
        for size in (8.0, 5.0)
    )
    hole = good.field.at[0, 0, 3, 3].set(jnp.nan)
    for change, why in (
        (dict(field=good.field[:, 0]), "has the shape"),
        (dict(response=good.response[:2]), "have a response of the shape"),
        (dict(grid=FOCAL.to_arcsec(530.0)), "upright grid in lambda/D"),
        (dict(grid=slow), "a field needs 1 or less"),
        (dict(grid=larger), "pupil of 8 m, and all other light for one of 6 m"),
        (dict(grid=smaller), "pupil of 5 m, and all other light for one of 6 m"),
        (dict(field=hole), "nobody worked out"),
        (dict(reach_nm=jnp.full(3, jnp.inf)), "reach_nm must be finite"),
        (dict(names=("tip", "tip", "astigmatism")), "repeat"),
        (dict(wavelengths_nm=[jnp.nan]), "wavelengths_nm must be finite"),
        (dict(known=np.zeros(FOCAL.shape)), "at least one known sample"),
        (dict(known=np.ones((9, 9))), "a mask of the shape"),
        (dict(known=np.eye(48)), r"\(L, C, P\) = \(1, 'C', 48\)"),
    ):
        with pytest.raises(ValueError, match=why):
            replace(good, **change)


def test_the_tilt_of_the_toy_is_its_own():
    """Fails if the field of the toy has another sign than its image."""
    shift = 5 * 4e-9 / D * rad2arcsec
    tilted = Wavefront(("tip",), [5.0])
    one = LIVE.fields(AXIS, None, RULE.nodes_nm, GRID, tilted)
    two = LIVE.fields(jnp.array([shift, 0.0]), None, RULE.nodes_nm, GRID)
    np.testing.assert_allclose(abs(one) ** 2, abs(two) ** 2, atol=1e-9 * abs(two).max())
    image = LIVE.columns(AXIS, 0.3 * LOD, RULE.nodes_nm, GRID, tilted, POSE).data
    field = LIVE.fields(AXIS, 0.3 * LOD, RULE.nodes_nm, GRID, tilted, POSE)
    np.testing.assert_allclose(jnp.sum(abs(field) ** 2, axis=1), image, rtol=1e-10)


@pytest.mark.parametrize("held", ["fields", "images"])
def test_a_series_of_a_dark_hole_plays_back(held):
    """Fails if the known samples are put in other places, or taken for all there are.

    Only a part of the frame was worked out. There it is the star of the whole frame,
    read with the same kernel, and elsewhere it is unknown. A pose moves both.
    """
    x, y = map(np.asarray, FOCAL.coordinates())
    zone = (np.hypot(x, y) < 5.0) & (y > -1.0)
    times_s, whole = series(count=6)
    if held == "images":
        whole = np.sum(np.abs(whole) ** 2, axis=2)

    def played(known):
        given = whole.reshape(*whole.shape[:-2], -1)[..., np.ravel(known)]
        optic, history = star_from_series(
            STILL,
            grid=FOCAL,
            wavelengths_nm=NMS,
            times_s=times_s,
            held="linear",
            diameter_arcsec=0.0,
            known=known,
            **{held: given},
        )
        wavefront = history.over(30.0, 160.0)
        pose = Pose([0.0, 0.8 * LOD])
        return optic.columns(AXIS, 0.0, RULE.nodes_nm, GRID, wavefront, pose)

    part, every = played(zone), played(np.ones(FOCAL.shape, dtype=bool))
    known = np.asarray(part.status[0]) == 0
    x, y = (np.asarray(one) / LOD for one in GRID.coordinates())
    assert np.all(np.asarray(part.status[0])[~known] == PIXEL_UNKNOWN)
    assert 60 < known.sum() < known.size - 40 and np.all(y[known] > -0.3)
    np.testing.assert_allclose(part.data[:, known], every.data[:, known], rtol=1e-6)
    # What is unknown goes on from the last sample. A step to zero rings in a detector.
    edge = np.asarray(part.data)[0][~known]
    assert edge.min() > 1e-3 * np.asarray(part.data)[0][known].mean()


def respond(nms, law, energy):
    """Return the linear response of the live optic, per root of a pixel's photons."""
    star = deliver(nms=nms)
    root = jnp.sqrt(jnp.asarray(energy))[:, None, None]
    return FocalResponse(
        star.field[:, 0] * root,
        jnp.moveaxis(star.response[:, :, 0], 0, 1) * root[:, None],
        FOCAL,
        energy,
        wavelengths_nm=nms,
        wavelength_law=law,
        names=MODES,
    )


@pytest.mark.parametrize("law", ["opd", "amplitude", None])
def test_the_star_of_a_response_follows_its_law(law):
    """Fails if the energy, an axis, a name or the law of the wavelengths is lost.

    The truth is the response's own field, squared by hand. A law holds over all of the
    band, which both ends of it and a wavelength between them show. With an error of the
    path the two terms of the light fall apart there: the still field keeps its share
    per lambda/D, and the change of it falls as 1/nm. A table is read at its planes.
    """
    nms, energy = (NMS, [3.0, 5.0, 7.0]) if law is None else ([530.0], [3.0])
    response = respond(nms, law, energy)
    star = star_of(response, STILL, 1.0, band=None if law is None else BAND)
    moved = Wavefront(MODES[::-1], [0.5, -0.9, 0.7])
    eps = moved.match(MODES).mean_nm
    for nm in NMS if law is None else (500.0, 517.0, 560.0):
        field, _ = response.field(eps, wavelength_nm=nm)
        entered = 3.0 if law else energy[list(NMS).index(nm)]
        lod_arcsec = FRAME.lod_to_arcsec(nm)
        true = np.abs(field[0]) ** 2 / entered / lod_arcsec**2
        grid = FOCAL.to_arcsec(nm)
        seen = star.columns(AXIS, 0.0, jnp.array([nm]), grid, moved)
        known = seen.status[0] == 0
        assert known.mean() > 0.8
        np.testing.assert_allclose(
            seen.data[0][known], true[known], atol=1e-10 * true.max()
        )
    narrow = star_of(replace(response, names=None), STILL, 1.0)
    assert narrow.names == ("mode 0", "mode 1", "mode 2")
    assert narrow.band == Band(float(nms[0]), float(nms[-1]))


def test_undefined_correlation_does_not_hide_a_match():
    """Only the second orientation has a defined correlation."""
    result = delivered_star.StarComparison(
        ("flat", "good"), jnp.array([jnp.nan, 1.0]), jnp.array([0.0, 2.0])
    )
    assert result.best == ("good",)
    assert "2 times the light" in str(result)
