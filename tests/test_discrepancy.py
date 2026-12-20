"""Verification of calibration records, their scope, and detector application."""

from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import make_telescope
from hwoutils.provenance import build_stamps, stamp_tree, stamp_value
from hwoutils.testing import ulps
from test_detector_head_support import BANDS, bound

import optixstuff as ox
from optixstuff import status as status_module
from optixstuff.linear_remainder import OUT_OF_LINEAR_RANGE

SHAPE = (1, 3)
AXIS = "pointing_x_arcsec"
STELLAR = "log10_stellar_rate_e_per_s"
CONFIGURATION = "imager"
ESTIMAND = ("point", "planet")
FORWARD = build_stamps(optics="reference")
FOLDS = (("east-dither", 0.0), ("central-dither", 0.0), ("west-dither", 0.0))


def _array(value, precision):
    return jnp.asarray(value, dtype=precision)


def _assert_ulps(actual, expected, precision, *, n=4):
    expected = _array(expected, precision)
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert np.all(
        np.abs(np.asarray(actual) - np.asarray(expected)) <= ulps(n, expected)
    )


def _domain(points=((-1.0,), (1.0,)), *, names=(AXIS,), margin=None, zero_point=""):
    return ox.CalibrationDomain.from_points(
        points,
        names=names,
        scale=np.ones(len(names)),
        margin=np.zeros(len(names)) if margin is None else margin,
        off_span_tolerance=1e-5,
        zero_point=zero_point,
    )


def _record_fields(precision, *, correction=(0.5, -0.25), domain=None):
    return dict(
        basis=_array([[correction]], precision),
        grid=ox.PixelGrid.regular((1, 2), 1, "pixel"),
        support=jnp.ones((1, 2), dtype=bool),
        footprint=jnp.ones(SHAPE, dtype=bool),
        coefficients=_array([1], precision),
        prior_mean=_array([0], precision),
        prior_root=_array([[2]], precision),
        domain=_domain([[]], names=()) if domain is None else domain,
        certificate=None,
        built_at=FORWARD,
    )


def _field_fields(precision, *, domain=None, **overrides):
    """Fields of an optical record whose single mode has unit RMS on its support."""
    fields = _record_fields(precision, correction=(1.0, -1.0), domain=domain)
    return fields | overrides


def _field(precision, *, law="opd", frame="mask", stage="occulter", **kwargs):
    return ox.FieldDiscrepancy(
        frame=frame, stage=stage, law=law, **_field_fields(precision, **kwargs)
    )


def _record(precision, *, kind="response", **kwargs):
    return ox.PixelDiscrepancy(
        frame="detector",
        kind=kind,
        origin_yx=(0, 1),
        **_record_fields(precision, **kwargs),
    )


def _selected(*records, zero_point=None, head=ox.IdealDetector, shape=SHAPE):
    detector = head(pixel_scale_arcsec=0.1, shape=shape)
    instrument = ox.Instrument(
        CONFIGURATION,
        detector=detector,
        **({"discrepancies": list(records)} if records else {}),
        zero_points=() if zero_point is None else (zero_point,),
    )
    return ox.Observatory(make_telescope(), (instrument,)).select(CONFIGURATION)


def _rates(precision, *, stellar_factor=1, **kwargs):
    return ox.Rates(
        BANDS,
        "electron",
        planet=_array([[[1, 2, 4]]], precision),
        star_leakage=stellar_factor * _array([[[10, 20, 40]]], precision),
        local_zodi=_array([[[8, 4, 2]]], precision),
        exozodi=_array([[[4, 8, 16]]], precision),
        thermal=_array([[[2, 4, 8]]], precision),
        field_sources=_array([[[16, 8, 4]]], precision),
        **kwargs,
    )


@vv.case("observatory", "code-verification")
@pytest.mark.parametrize(
    ("field", "frame", "change", "message"),
    [
        (True, "sky", {}, "estimand"),
        (True, "entrance_pupil", {}, "wavefront"),
        (False, "mask", {}, "detector"),
        (False, "detector", {"support": [[True, False]]}, "support"),
        (False, "detector", {"support": [True, True]}, "support"),
        (False, "detector", {"basis": [[[1.0]]]}, "basis"),
        (False, "detector", {"coefficients": [1.0, 2.0]}, "coefficients"),
        (False, "detector", {"prior_mean": 0.0}, "prior_mean"),
        (False, "detector", {"prior_root": [1.0]}, "prior_root"),
        (False, "detector", {"prior_mean": [np.inf]}, "prior_mean"),
    ],
)
def test_record_construction(precision, field, frame, change, message):
    """Fails if forbidden frames, unsupported basis pixels or invalid leaves pass.

    Args:
        precision: Active floating-point dtype.
        field: Whether to construct an optical field record.
        frame: Coordinate frame to declare.
        change: Invalid array field overrides.
        message: Expected diagnostic for the violated contract.
    """
    fields = _record_fields(precision) | change
    with pytest.raises(ValueError, match=message):
        if field:
            ox.FieldDiscrepancy(frame=frame, stage="occulter", law="opd", **fields)
        else:
            ox.PixelDiscrepancy(
                frame=frame, kind="response", origin_yx=(0, 1), **fields
            )


@vv.case("detector-readout", "code-verification")
@pytest.mark.parametrize("kind", ["response", "offset", "infeasible"])
def test_pixel_correction_and_shot_noise(precision, kind):
    """Fails for additive gain, star-only gain, offset shot noise or clamped gain.

    Dyadic gains give exact products; the six-term total allows four ULP.

    Args:
        precision: Active floating-point dtype.
        kind: Correction route or a response with zero and negative gains.
    """
    correction = (-1.0, -1.5) if kind == "infeasible" else (0.5, -0.25)
    record = _record(
        precision,
        kind="offset" if kind == "offset" else "response",
        correction=correction,
    )
    head = ox.GaussianDetector if kind == "offset" else ox.IdealDetector
    selected = _selected(record, head=head)
    rates = _rates(precision)
    result = selected.detector_frame(rates)
    if kind == "offset":
        for original, actual in zip(
            jax.tree.leaves(rates), jax.tree.leaves(result), strict=True
        ):
            assert np.asarray(actual).tobytes() == np.asarray(original).tobytes()
        np.testing.assert_array_equal(result.total(), rates.total())
        _assert_ulps(selected.detector_offset(), [[0, 0.5, -0.25]], precision)
        plan = ox.FramePlan(1.0, 1)
        mean, variance = selected.detector.mean_and_variance(
            result, plan, offset=selected.detector_offset()
        )
        _assert_ulps(
            mean, rates.total() + _array([[[0, 0.5, -0.25]]], precision), precision
        )
        _assert_ulps(variance, rates.total(), precision)
        return

    gain = _array([1, 0, -0.5] if kind == "infeasible" else [1, 1.5, 0.75], precision)
    for name in rates.component_names():
        _assert_ulps(getattr(result, name), getattr(rates, name) * gain, precision)
    _assert_ulps(result.total(), rates.total() * gain, precision)
    assert selected.detector_offset() is None
    assert result.status == (ox.INFEASIBLE_RATE if kind == "infeasible" else 0)
    if kind == "response":
        plan = ox.FramePlan(1.0, 1)
        mean, variance = selected.detector.mean_and_variance(result, plan)
        before = selected.detector.mean_and_variance(rates, plan)
        _assert_ulps(mean, before[0] * gain, precision)
        _assert_ulps(variance, before[1] * gain, precision)

    doubled = selected.detector_frame(_rates(precision, stellar_factor=2))
    _assert_ulps(doubled.planet, result.planet, precision)
    star_change = rates.star_leakage * (gain - 1)
    _assert_ulps(
        doubled.star_leakage - 2 * rates.star_leakage, 2 * star_change, precision
    )


def test_detector_offset_scales_with_live_time(precision):
    """Fails if detector offsets omit exposure scaling or mix band times.

    Allow one ULP for scaling and two ULPs for scaling and adding to the mean.
    """
    selected = _selected(_record(precision, kind="offset"), head=ox.GaussianDetector)
    rate = selected.detector_offset()
    offset = selected.detector_offset(live_time_s=100.0)
    _assert_ulps(offset, 100.0 * rate, precision, n=1)

    band_offset = selected.detector_offset(live_time_s=_array([10.0, 100.0], precision))
    _assert_ulps(band_offset, jnp.stack([10.0 * rate, 100.0 * rate]), precision, n=1)
    assert _selected().detector_offset(live_time_s=100.0) is None

    result = selected.detector_frame(_rates(precision))
    plan = ox.FramePlan(10.0, 10)
    mean, _ = selected.detector.mean_and_variance(result, plan)
    offset_mean, _ = selected.detector.mean_and_variance(result, plan, offset=offset)
    _assert_ulps(offset_mean, mean + 100.0 * rate, precision, n=2)


@vv.case("detector-readout", "code-verification")
def test_stacked_pixel_corrections(precision):
    """Fails for overwritten maps, ignored coefficients, or incorrect placement.

    The two responses multiply and the two offsets add on their overlap.
    The expected dyadic values require no rounding allowance.

    Args:
        precision: Active floating-point dtype.
    """
    initial = _record(precision, correction=(0.25, -0.125))
    response = replace(initial, coefficients=_array([2], precision))
    assert response.digest == initial.digest
    other = replace(_record(precision, correction=(0.25, 1.0)), origin_yx=(0, 0))
    offset = replace(response, kind="offset")
    other_offset = replace(other, kind="offset")
    field = _field(precision, law="transmission", domain=_domain())
    rates = _rates(precision)
    expected = [[[1.25, 6.0, 3.0]]]
    for records in ((response, other), (other, response)):
        view = _selected(
            *records, offset, other_offset, field, head=ox.GaussianDetector
        )
        _assert_ulps(view.detector_frame(rates).planet, expected, precision, n=0)
        _assert_ulps(view.detector_offset(), [[0.25, 1.5, -0.25]], precision, n=0)
        plain = _selected(head=ox.GaussianDetector).image_reads()
        assert view.image_reads() == (*plain, f"{view.owner_path()}.discrepancies")
        pixels_only = _selected(
            *records, offset, other_offset, head=ox.GaussianDetector
        )
        assert pixels_only.image_reads() == plain
    framed = _selected(field).detector_frame(rates)
    assert framed.frame == "detector"
    for output, original in zip(
        jax.tree.leaves(framed), jax.tree.leaves(rates), strict=True
    ):
        assert np.asarray(output).tobytes() == np.asarray(original).tobytes()


@vv.case("detector-readout", "code-verification")
@pytest.mark.parametrize(
    "failure", ["bounds", "negative_origin", "type", "aperture", "spatial"]
)
def test_detector_rejects_incompatible_records(precision, failure):
    """Fails if placement clips an invalid origin or installation bypasses checks.

    Args:
        precision: Active floating-point dtype.
        failure: Placement, variance or type contract to violate.
    """
    record = _record(precision)
    rates = _rates(precision)
    if failure == "type":
        with pytest.raises(TypeError, match="discrepancies"):
            _selected(object())
    elif failure == "aperture":
        rates = ox.Rates(BANDS, "electron", planet=_array([4], precision), n_pix=2)
        with pytest.raises(ValueError, match="per-pixel"):
            _selected(record).detector_frame(rates)
    elif failure == "spatial":
        rates = ox.Rates(BANDS, "electron", planet=_array([[1, 2, 4]], precision))
        with pytest.raises(ValueError, match="spatial"):
            _selected(record).detector_frame(rates)
    else:
        origin = (0, -1) if failure == "negative_origin" else (0, 2)
        with pytest.raises(ValueError, match=r"fit|bounds"):
            _selected(replace(record, origin_yx=origin)).detector_frame(rates)


@vv.case("detector-readout", "code-verification")
@pytest.mark.parametrize("kind", ["response", "offset"])
@pytest.mark.parametrize("supported", [True, False])
def test_batched_domain_status(precision, kind, supported):
    """Fails for an open face, support-gated domain or overwritten trial word.

    The score follows a linear ramp up to the inclusive boundary, with exact
    rejection after it. The ramp's derivative is exactly two inside.

    Args:
        precision: Active floating-point dtype.
        kind: Pixel record whose domain contributes the status.
        supported: Value for both rate support flags.
    """
    head = ox.GaussianDetector if kind == "offset" else ox.IdealDetector
    selected = _selected(_record(precision, kind=kind, domain=_domain()), head=head)
    rates = _rates(
        precision,
        supported=supported,
        static_supported=supported,
        status=ox.HEAD_ACCURACY,
    )
    clean = _rates(precision, supported=supported, static_supported=supported)

    def evaluate(conditions):
        word = selected.detector_frame(clean, conditions=conditions).status
        merged = selected.detector_frame(rates, conditions=conditions).status
        return word, merged, ox.apply_status(2 * conditions[AXIS] + 1, word)

    samples = _array([0.5, 1.0, 1.125, 1.25], precision)
    word, merged, value = jax.jit(jax.vmap(evaluate))({AXIS: samples})
    outside = ox.OUT_OF_CALIBRATION_DOMAIN
    np.testing.assert_array_equal(word, [0, 0, outside, outside])
    np.testing.assert_array_equal(merged, np.asarray(word) | ox.HEAD_ACCURACY)
    np.testing.assert_array_equal(value, [2, 3, -np.inf, -np.inf])
    assert jax.grad(lambda x: evaluate({AXIS: x})[2])(samples[0]) == 2
    with pytest.raises(ValueError, match="conditions"):
        selected.detector_frame(clean)


@vv.case("detector-readout", "code-verification")
def test_calibrated_electrons_passes_conditions(precision):
    """Fails if the radiometric route drops the exposure conditions.

    A thermal-only frame supplies an exact rate before the dyadic gain.

    Args:
        precision: Active floating-point dtype.
    """
    zero_point = _zero_point(precision)
    selected = _selected(_record(precision, domain=_domain()), zero_point=zero_point)
    inside = selected.calibrated_electrons(
        {}, {}, band=BANDS[0], thermal_electrons=4.0, conditions={AXIS: 0.0}
    )
    outside = selected.calibrated_electrons(
        {}, {}, band=BANDS[0], thermal_electrons=4.0, conditions={AXIS: 2.0}
    )
    _assert_ulps(inside.thermal, [[[4, 6, 3]]], precision, n=0)
    assert inside.status == 0
    assert outside.status == ox.OUT_OF_CALIBRATION_DOMAIN


@vv.case("observatory", "code-verification")
def test_collinear_domain(precision):
    """Fails if the hull ignores affine rank, residuals or box margin support.

    Args:
        precision: Active floating-point dtype.
    """
    names = (AXIS, "pointing_y_arcsec")
    points = [[-1, -1], [0, 0], [1, 1]]
    domain = _domain(points, names=names, margin=(0.25, 0.125))
    assert domain.span.shape == (2, 1)
    query = _array([[0.5, 0.5], [0.5, 0.51], [1.125, 1.125], [1.25, 1.25]], precision)
    np.testing.assert_array_equal(
        jax.jit(ox.CalibrationDomain.contains)(domain, query),
        [True, False, True, False],
    )
    assert ox.eligible_holdouts(
        points, names=names, scale=(1, 1), off_span_tolerance=1e-5
    ) == (False, True, False)
    assert ox.eligible_holdouts(
        points[:2], names=names, scale=(1, 1), off_span_tolerance=1e-5
    ) == (False, False)


@vv.case("observatory", "code-verification")
def test_square_domain(precision):
    """Fails if a hull facet is absent, mapping columns swap, or NaNs pass.

    Args:
        precision: Active floating-point dtype.
    """
    other = "pointing_y_arcsec"
    domain = _domain([[-1, -2], [-1, 2], [1, -2], [1, 2]], names=(AXIS, other))
    assert domain.span.shape == (2, 2)
    x = _array([-0.99, -1.01, 0.99, 1.01, 0, 0, 0, 0, np.nan], precision)
    y = _array([0, 0, 0, 0, -1.99, -2.01, 1.99, 2.01, 0], precision)
    actual = jax.jit(ox.CalibrationDomain.contains)(domain, {other: y, AXIS: x})
    np.testing.assert_array_equal(actual, [True, False] * 4 + [False])
    with pytest.raises(ValueError, match=other):
        domain.contains({AXIS: 0})


@vv.case("observatory", "code-verification")
def test_constant_stellar_coordinate(precision):
    """Fails if a constant coordinate is rejected or its calibration is unstamped.

    Args:
        precision: Active floating-point dtype.
    """
    points = [[-1, 3], [0, 3], [1, 3]]
    options = dict(names=(AXIS, STELLAR))
    domain = _domain(points, **options, zero_point="reference")
    query = _array([[0.5, 3], [0.5, 3.0001]], precision)
    np.testing.assert_array_equal(
        jax.jit(ox.CalibrationDomain.contains)(domain, query), [True, False]
    )
    assert domain.digest != replace(domain, zero_point="different").digest
    assert domain.digest != replace(domain, margin=_array([0, 0.5], precision)).digest
    with pytest.raises(ValueError, match="zero_point"):
        _domain(points, **options)


@vv.case("observatory", "code-verification")
@pytest.mark.parametrize(
    ("start", "end", "step"), [(0.1, 0.2, 1e-5), (1000.0, 1000.2, 1e-3)]
)
def test_nondyadic_training_boundary(precision, start, end, step):
    """Fails if rounding the hull makes a stored training endpoint infeasible.

    Args:
        precision: Active floating-point dtype.
        start: Lower training endpoint.
        end: Upper training endpoint.
        step: Offset that puts a query outside the represented interval.
    """
    domain = _domain([[start], [end]])
    query = _array([[start - step], [start], [end], [end + step]], precision)
    expected = [False, True, True, False]
    np.testing.assert_array_equal(
        jax.jit(ox.CalibrationDomain.contains)(domain, query), expected
    )


@vv.case("observatory", "code-verification")
@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("scale", [0.001, 1.0, 1000.0])
def test_nondyadic_training_faces(precision, dimension, scale):
    """Fails if dot-product rounding excludes vertices or masks extrapolation.

    Args:
        precision: Active floating-point dtype.
        dimension: Full affine rank of the training points.
        scale: Raw units per scaled coordinate.
    """
    rng = np.random.default_rng(0)
    contains = jax.jit(jax.vmap(ox.CalibrationDomain.contains, in_axes=(None, 0)))
    for points in rng.uniform(-1, 1, (12, 5, dimension)):
        domain = ox.CalibrationDomain.from_points(
            points,
            names=tuple(f"condition_{i}" for i in range(dimension)),
            scale=np.full(dimension, scale),
            margin=np.zeros(dimension),
            off_span_tolerance=1e-15,
        )
        assert domain.span.shape == (dimension, dimension)
        span = np.asarray(domain.span, dtype=np.float64)
        normal = np.asarray(domain.normals[0], dtype=np.float64)
        scaled = (points - np.asarray(domain.origin)) / scale
        coords = scaled @ span
        vertex = np.argmax(coords @ normal)
        bound = max(1.0, np.abs(coords[vertex]) @ np.abs(normal))
        step = 10 * (dimension + 2) * np.finfo(precision).eps * bound
        outside = points[vertex] + scale * step * (span @ normal)
        query = _array(np.vstack((points, outside)), precision)
        np.testing.assert_array_equal(contains(domain, query), [True] * 5 + [False])


@vv.case("observatory", "code-verification")
def test_off_span_projection_rounding(precision):
    """Fails if rounding rejects an on-span point or hides an off-span point.

    Args:
        precision: Active floating-point dtype.
    """
    domain = ox.CalibrationDomain.from_points(
        [[-1100.1, -1100.1], [1100.1, 1100.1]],
        names=(AXIS, "pointing_y_arcsec"),
        scale=(1, 1),
        margin=(0, 0),
        off_span_tolerance=5 * np.finfo(precision).eps * 1100.1,
    )
    assert domain.span.shape == (2, 1)
    step = 20 * np.finfo(precision).eps * 1100.1
    points = _array([[1100.1, 1100.1], [550.05, 550.05 + step]], precision)
    np.testing.assert_array_equal(
        jax.jit(jax.vmap(domain.contains))(points), [True, False]
    )


@vv.case("observatory", "code-verification")
def test_rank_zero_holdouts():
    """Fails if a rank-zero holdout is eligible without a matching training row."""
    assert ox.eligible_holdouts(
        [[0.0], [0.0], [2e-6]],
        names=(AXIS,),
        scale=(1.0,),
        off_span_tolerance=1e-5,
    ) == (True, True, False)


@vv.case("observatory", "code-verification")
@pytest.mark.parametrize("entry", ["direct", "fit", "holdouts"])
def test_off_span_tolerance_requires_positive(entry):
    """Fails if any domain entry point accepts a zero rank cutoff.

    Args:
        entry: Constructor or host operation being checked.
    """
    points = [[-1.0], [0.0], [1.0]]
    options = dict(names=(AXIS,), scale=(1.0,), off_span_tolerance=0.0)
    with pytest.raises(ValueError, match="off_span_tolerance"):
        if entry == "direct":
            replace(_domain(), off_span_tolerance=0.0)
        elif entry == "fit":
            ox.CalibrationDomain.from_points(points, margin=(0.0,), **options)
        else:
            ox.eligible_holdouts(points, **options)


@vv.case("observatory", "code-verification")
def test_degenerate_training_hull():
    """Fails if a simplex below hull precision leaks a QhullError."""
    with pytest.raises(ValueError, match="degenerate training points"):
        ox.CalibrationDomain.from_points(
            [[-1.0, 0.0], [0.0, 1e-16], [1.0, 0.0]],
            names=(AXIS, "pointing_y_arcsec"),
            scale=(1.0, 1.0),
            margin=(0.0, 0.0),
            off_span_tolerance=1e-18,
        )


def _zero_point(precision, *, gain=2.0):
    nodes = _array([450, 500], precision)
    ones = jnp.ones_like(nodes)
    return ox.ZeroPoint.build(
        band=BANDS[0],
        aperture=ox.ReferenceAperture("infinite", None, None, CONFIGURATION),
        nodes_nm=nodes,
        weights_nm=ones,
        response=ones,
        reference_node_fractions=ones,
        pixel_solid_angle_sr=1e-12,
        photmjsr=4.0,
        gain=gain,
    )


@pytest.fixture
def certified(precision):
    """A bound exposure and a matching record with one accepted estimand.

    Args:
        precision: Active floating-point dtype.

    Returns:
        Record, selected instrument, bound observation and check arguments.
    """
    zero_point = _zero_point(precision)
    selected = _selected(zero_point=zero_point)
    observation = bound(selected.detector, [[[1, 2, 3]]], ox.FramePlan(1.0, 1))
    record = _record(precision, domain=_domain())
    certificate = ox.Certificate(
        mode="disjoint",
        trained_on=("other-exposure",),
        law=ox.discrepancy_law(selected, observation),
        masks=stamp_value(observation.valid),
        zero_point=stamp_tree(zero_point),
        forward=FORWARD,
        record=record.digest,
        footprint=stamp_value(record.footprint),
        folds=FOLDS,
        budgets=(0.9, 0.1),
        estimands=(ox.EstimandResult(*ESTIMAND, 1.0, (1.0, 0.9, 1.1), True),),
        source_free=(1, 3, 0.0),
    )
    options = dict(band=BANDS[0], forward=FORWARD, conditions={AXIS: 0.0})
    return replace(record, certificate=certificate), selected, observation, options


@vv.case("observatory", "code-verification")
@pytest.mark.float64_only(reason="Observation.bind requires float64")
@pytest.mark.parametrize(
    "label",
    [
        "estimand:disk:dust",
        "estimand:point:planet",
        "masks",
        "law",
        "zero_point",
        "domain_zero_point",
        "forward",
        "footprint",
        "outside_footprint",
        "record",
        "scored_in_training",
        "unverified:forward",
        "unknown_forward",
        "unverified:zero_point",
        "unverified:domain",
        "no_certificate",
    ],
)
def test_certificate_scope(precision, certified, label):
    """Fails if any changed or absent fact yields authorization in science.

    Args:
        precision: Active floating-point dtype.
        certified: Matching record, view, observation and conditions.
        label: Fact that should fail or be unverifiable.
    """
    record, selected, observation, options = certified
    cert = record.certificate
    estimands = (ESTIMAND,)
    assert (
        ox.check_discrepancy(record, selected, observation, estimands, **options) == ()
    )
    if label == "estimand:disk:dust":
        estimands = (*estimands, ("disk", "dust"))
    elif label == "estimand:point:planet":
        cert = replace(cert, estimands=(replace(cert.estimands[0], accepted=False),))
    elif label in {"masks", "law", "footprint"}:
        cert = replace(cert, **{label: "different"})
    elif label == "outside_footprint":
        footprint = jnp.asarray([[True, False, True]])
        record = replace(record, footprint=footprint)
        cert = replace(cert, record=record.digest, footprint=stamp_value(footprint))
        label = "footprint"
    elif label == "zero_point":
        selected = _selected(zero_point=_zero_point(precision, gain=4.0))
    elif label == "domain_zero_point":
        domain = _domain(
            [[-1, 3], [1, 3]], names=(AXIS, STELLAR), zero_point="different"
        )
        record = replace(record, domain=domain)
        cert = replace(cert, record=record.digest)
        options["conditions"] = {AXIS: 0, STELLAR: 3}
        label = "zero_point"
    elif label == "record":
        changed = replace(record, basis=record.basis.at[0, 0, 1].add(0.5))
        assert changed.digest != record.digest
        record = changed
    elif label == "forward":
        options["forward"] = build_stamps(optics="changed")
    elif label == "unknown_forward":
        options["forward"] = build_stamps(optics=None)
        label = "unverified:forward"
    elif label == "scored_in_training":
        cert = replace(cert, trained_on=(stamp_value(observation.built_at),))
    elif label == "no_certificate":
        cert = None
    else:
        key = {"forward": "forward", "zero_point": "band", "domain": "conditions"}
        options[key[label.removeprefix("unverified:")]] = None
    record = replace(record, certificate=cert)
    with pytest.raises(ValueError, match=label):
        ox.check_discrepancy(record, selected, observation, estimands, **options)
    assert ox.check_discrepancy(
        record, selected, observation, estimands, role="training", **options
    ) == (label,)


@vv.case("observatory", "code-verification")
@pytest.mark.float64_only(reason="Observation.bind requires float64")
@pytest.mark.parametrize("field", ["domain", "kind", "origin_yx", "support"])
def test_certificate_binds_record_scope(precision, certified, field):
    """Fails if a changed scope retains the certified record digest.

    Args:
        precision: Active floating-point dtype.
        certified: Matching record, view, observation and conditions.
        field: Record field to change while holding the certificate fixed.
    """
    record, selected, observation, options = certified
    if field == "support":
        record = replace(record, basis=_array([[[0.5, 0.0]]], precision))
        record = replace(
            record, certificate=replace(record.certificate, record=record.digest)
        )
    changes = {
        "domain": _domain([[-2], [2]]),
        "kind": "offset",
        "origin_yx": (0, 0),
        "support": [[True, False]],
    }
    changed = replace(record, **{field: changes[field]})
    assert changed.digest != record.digest
    with pytest.raises(ValueError, match=r"failed: record$"):
        ox.check_discrepancy(changed, selected, observation, (ESTIMAND,), **options)


@vv.case("observatory", "code-verification")
@pytest.mark.parametrize(
    "field", ["frame", "stage", "law", "grid", "footprint", "coefficients"]
)
def test_field_record_digest(precision, field):
    """Fails if field scope is omitted from the digest or live coefficients bind it.

    Args:
        precision: Active floating-point dtype.
        field: Record field to vary.
    """
    record = _field(precision)
    changes = {
        "frame": "post_mask_pupil",
        "stage": "lyot",
        "law": "transmission",
        "grid": ox.PixelGrid.regular((1, 2), 2, "pixel"),
        "footprint": [[True, False, True]],
        "coefficients": [2.0],
    }
    changed = replace(record, **{field: changes[field]})
    assert (changed.digest == record.digest) == (field == "coefficients")


@vv.case("observatory", "code-verification")
@pytest.mark.float64_only(reason="Observation.bind requires float64")
@pytest.mark.parametrize("role", ["science", "training"])
def test_certificate_requires_estimands(certified, role):
    """Fails if an empty estimand request is treated as certified.

    Args:
        certified: Matching record, view, observation and conditions.
        role: Certificate consumer.
    """
    record, selected, observation, options = certified
    if role == "science":
        with pytest.raises(ValueError, match="no_estimands"):
            ox.check_discrepancy(
                record, selected, observation, (), role=role, **options
            )
    else:
        assert ox.check_discrepancy(
            record, selected, observation, (), role=role, **options
        ) == ("no_estimands",)


@vv.case("observatory", "code-verification")
@pytest.mark.float64_only(reason="Observation.bind requires float64")
def test_certificate_without_folds(certified):
    """Fails if an empty fold set uses the hull or loses a stored training point.

    Args:
        certified: Matching record, view, observation and conditions.
    """
    record, selected, observation, options = certified
    domain = jax.tree.map(
        lambda leaf: leaf.astype(jnp.float32), _domain([[-0.1], [0.2]])
    )
    record = replace(record, domain=domain)
    record = replace(
        record, certificate=replace(record.certificate, folds=(), record=record.digest)
    )
    with pytest.raises(ValueError, match="domain"):
        ox.check_discrepancy(record, selected, observation, (ESTIMAND,), **options)
    options["conditions"] = {AXIS: -0.1}
    assert (
        ox.check_discrepancy(record, selected, observation, (ESTIMAND,), **options)
        == ()
    )


@vv.case("observatory", "code-verification")
@pytest.mark.float64_only(reason="Observation.bind requires float64")
@pytest.mark.parametrize("folds", [(), FOLDS])
def test_certificate_requires_scalar_conditions(certified, folds):
    """Fails if an array condition is reduced or raises an ambiguous diagnostic.

    Args:
        certified: Matching record, view, observation and conditions.
        folds: Eligible folds supplied by the certificate.
    """
    record, selected, observation, options = certified
    record = replace(record, certificate=replace(record.certificate, folds=folds))
    options["conditions"] = {AXIS: [-1.0, 0.0]}
    with pytest.raises(ValueError, match=r"conditions.*scalar"):
        ox.check_discrepancy(record, selected, observation, (ESTIMAND,), **options)


@vv.case("observatory", "code-verification")
@pytest.mark.float64_only(reason="Observation.bind requires float64")
def test_rank_zero_domain_matches_no_fold_margin(precision, certified):
    """Fails if rank zero ignores margin, truncates corners, or uses a radial box.

    Args:
        precision: Active floating-point dtype.
        certified: Matching record, view, observation and conditions.
    """
    record, selected, observation, options = certified
    names = (AXIS, "pointing_y_arcsec")
    domain = ox.CalibrationDomain.from_points(
        [[1.0, 2.0]],
        names=names,
        scale=(2.0, 1.0),
        margin=(0.25, 0.125),
        off_span_tolerance=1e-5,
    )
    record = replace(record, domain=domain)
    record = replace(
        record, certificate=replace(record.certificate, folds=(), record=record.digest)
    )
    query = _array([[1, 2], [1.5, 2.125], [0.5, 1.875], [1, 2.140625]], precision)
    actual = jax.jit(jax.vmap(domain.contains))(query)
    expected = [True, True, True, False]
    for point, inside in zip(np.asarray(query), expected, strict=True):
        options["conditions"] = dict(zip(names, point, strict=True))
        labels = ox.check_discrepancy(
            record, selected, observation, (ESTIMAND,), role="training", **options
        )
        assert labels == (() if inside else ("domain",))
    np.testing.assert_array_equal(actual, expected)


@vv.case("observatory", "code-verification")
@pytest.mark.parametrize("mode", ["other", "disjoint", "hierarchical"])
def test_certificate_mode(mode):
    """Fails for unchecked modes, unhashable metadata or hierarchical scoring.

    Args:
        mode: Certificate mode to construct and, if reserved, check.
    """
    args = dict(
        trained_on=(),
        law="",
        masks="",
        zero_point="",
        forward=(),
        record="",
        footprint="",
        folds=(),
        budgets=(1.0, 0.0),
        estimands=(),
        source_free=(0, 0, 0.0),
    )
    if mode == "other":
        with pytest.raises(ValueError, match="mode"):
            ox.Certificate(mode=mode, **args)
        return
    certificate = ox.Certificate(mode=mode, **args)
    assert {certificate: mode}[replace(certificate)] == mode
    if mode == "hierarchical":
        record = replace(_record(jnp.asarray(0.0).dtype), certificate=certificate)
        for role in ("science", "training"):
            with pytest.raises(
                NotImplementedError, match="hierarchical calibration is reserved"
            ):
                ox.check_discrepancy(record, None, None, (), role=role)


@vv.case("observatory", "code-verification")
@pytest.mark.parametrize(("kind", "interval"), [("other", (1, 1, 1)), ("disk", (1, 1))])
def test_estimand_metadata(kind, interval):
    """Fails if an unknown estimand kind or incomplete recovery interval is accepted.

    Args:
        kind: Estimand kind.
        interval: Estimate and interval endpoints to validate.
    """
    with pytest.raises(ValueError):
        ox.EstimandResult(kind, "flux", 1.0, interval, True)


@vv.case("detector-readout", "code-verification")
def test_status_word_plumbing(precision):
    """Fails if trial bits are renumbered, overlap or disappear across rate routes.

    Args:
        precision: Active floating-point dtype.
    """
    bits = (
        ox.INFEASIBLE_RATE,
        ox.HEAD_ACCURACY,
        ox.OUT_OF_CALIBRATION_DOMAIN,
        ox.OUT_OF_LINEAR_RANGE,
        ox.NONFINITE,
        ox.NO_LINEAR_BOUND,
    )
    assert bits == (1, 2, 4, 8, 16, 32)
    assert OUT_OF_LINEAR_RANGE == ox.OUT_OF_LINEAR_RANGE
    assert all(a & b == 0 for index, a in enumerate(bits) for b in bits[index + 1 :])
    nodes = _array([[450, 500]], precision)
    quad = ox.Quadrature(BANDS, nodes, jnp.ones_like(nodes))
    rates = ox.Rates(
        quad, "photon", planet=jnp.ones_like(nodes), status=bits[1] | bits[3]
    )
    integrated = rates.integrate()
    assert integrated.status == 10
    assert integrated.floor()[0].status == 10
    assert _selected().detector.electrons(rates).status == 10
    existing = _rates(precision, status=10)
    assert _selected().detector_frame(existing).status == 10


@vv.case("detector-readout", "code-verification")
def test_merge_status_broadcasts():
    """Fails if repeated bits add, None contributes, or array words do not broadcast."""
    merged = ox.merge_status(jnp.asarray([[1], [2]]), None, jnp.asarray([1, 4, 8]))
    assert merged.dtype == jnp.int32
    np.testing.assert_array_equal(merged, [[1, 5, 9], [3, 6, 10]])
    np.testing.assert_array_equal(ox.merge_status(), np.int32(0))


def _named_bits():
    """Every single-bit constant the status module names."""
    return {
        name: value
        for name, value in vars(status_module).items()
        if name.isupper()
        and isinstance(value, int)
        and value > 0
        and value & (value - 1) == 0
    }


def test_status_bits_are_classified():
    """Fails if a bit changes class, the classes overlap, or a new bit is not fatal.

    The unverified class is exactly the calibration-domain and the two linear
    bits; every other named bit, and a bit no one has named yet, is fatal, so
    ``status_ok`` refuses it under either policy. ``status_names`` names each
    set bit in order. Exact.
    """
    named = _named_bits()
    assert set(named) == {
        "INFEASIBLE_RATE",
        "HEAD_ACCURACY",
        "OUT_OF_CALIBRATION_DOMAIN",
        "OUT_OF_LINEAR_RANGE",
        "NONFINITE",
        "NO_LINEAR_BOUND",
    }
    unverified = {"OUT_OF_CALIBRATION_DOMAIN", "OUT_OF_LINEAR_RANGE", "NO_LINEAR_BOUND"}
    assert ox.LINEAR_BITS == ox.OUT_OF_LINEAR_RANGE | ox.NO_LINEAR_BOUND
    assert ox.LINEAR_BITS & ~ox.UNVERIFIED_BITS == 0
    for name, bit in named.items():
        assert bool(bit & ox.UNVERIFIED_BITS) == (name in unverified), name
        assert bool(ox.status_ok(bit, unverified="allow")) == (name in unverified)
        assert not ox.status_ok(bit)
        assert ox.status_names(bit) == (name,)
    unnamed = 1 << 6
    assert unnamed & ox.UNVERIFIED_BITS == 0
    assert not ox.status_ok(unnamed, unverified="allow")
    assert ox.status_names(unnamed | ox.NO_LINEAR_BOUND | ox.HEAD_ACCURACY) == (
        "HEAD_ACCURACY",
        "NO_LINEAR_BOUND",
        "bit 6",
    )
    assert ox.status_names(0) == ()
    with pytest.raises(ValueError, match="scalar"):
        ox.status_names(jnp.zeros(2, dtype=jnp.int32))


def test_status_ok_truth_table():
    """Fails if a policy admits a fatal bit or refuses an unverified-only word.

    Evaluated under ``jit(vmap)`` so each lane carries its own word; a
    misspelled policy raises. Exact.
    """
    words = jnp.asarray(
        [
            0,
            ox.NO_LINEAR_BOUND,
            ox.OUT_OF_LINEAR_RANGE | ox.OUT_OF_CALIBRATION_DOMAIN,
            ox.NONFINITE,
            ox.NO_LINEAR_BOUND | ox.NONFINITE,
            ox.INFEASIBLE_RATE,
            ox.HEAD_ACCURACY,
        ],
        dtype=jnp.int32,
    )
    expected = {
        "reject": [True, False, False, False, False, False, False],
        "allow": [True, True, True, False, False, False, False],
    }
    for policy, table in expected.items():
        check = jax.jit(jax.vmap(lambda w, p=policy: ox.status_ok(w, unverified=p)))
        np.testing.assert_array_equal(check(words), table)
    with pytest.raises(ValueError, match="unverified"):
        ox.status_ok(words, unverified="ignore")


class _ToyBasis(ox.AbstractBasis):
    """Modes of shape (nodes, k, ny, nx); the map of a node is its mode sum."""

    modes: jax.Array
    label: str = "reference"

    @property
    def size(self):
        return self.modes.shape[1]

    @property
    def nodes(self):
        return self.modes.shape[0]

    def map(self, coeffs, node=0):
        return jnp.tensordot(coeffs, self.modes[node], axes=1)


@vv.case("observatory", "code-verification")
@pytest.mark.parametrize("field", [False, True])
def test_basis_object_map_and_digest(precision, field):
    """Fails if the basis is coerced to an array or omitted from the digest.

    Args:
        precision: Active floating-point dtype.
        field: Whether the record corrects an optical field.
    """
    record = _field(precision) if field else _record(precision, correction=(1.0, -1.0))
    toy = _ToyBasis(_array([[[[1.0, -1.0]]]], precision))
    implicit = replace(record, basis=toy)
    expected = [[2, -2]]

    @jax.jit
    def correction(modes):
        return replace(implicit, basis=_ToyBasis(modes), coefficients=[2.0]).map

    np.testing.assert_array_equal(correction(toy.modes), expected)
    np.testing.assert_array_equal(replace(implicit, coefficients=[2.0]).map, expected)
    np.testing.assert_array_equal(replace(record, coefficients=[2.0]).map, expected)
    changed = replace(implicit, basis=_ToyBasis(_array([[[[-1.0, 1.0]]]], precision)))
    assert implicit.digest != changed.digest


@vv.case("observatory", "code-verification")
def test_field_basis_map_takes_a_node(precision):
    """Fails if a node-aware basis is coerced to one grid or ignores its node.

    Two nodes carry different modes of unit RMS, so each node's map is its own.

    Args:
        precision: Active floating-point dtype.
    """
    modes = _array([[[[1.0, -1.0]]], [[[-1.0, 1.0]]]], precision)
    record = replace(_field(precision), basis=_ToyBasis(modes), coefficients=[3.0])
    np.testing.assert_array_equal(record.map, [[3, -3]])
    np.testing.assert_array_equal(record.map_at(0), [[3, -3]])
    np.testing.assert_array_equal(record.map_at(1), [[-3, 3]])
    both = jax.jit(jax.vmap(record.map_at))(jnp.arange(2))
    np.testing.assert_array_equal(both, [[[3, -3]], [[-3, 3]]])
    with pytest.raises(ValueError, match="node"):
        _field(precision).map_at(1)


@vv.case("observatory", "code-verification")
def test_evaluate_only_basis_is_refused(precision):
    """Fails if the retired evaluate(grid) protocol still installs.

    Args:
        precision: Active floating-point dtype.
    """

    class Retired:
        size = 1

        def evaluate(self, grid):
            return jnp.ones((1, *grid.shape))

    with pytest.raises(TypeError, match="AbstractBasis"):
        replace(_field(precision), basis=Retired())


@vv.case("observatory", "code-verification")
@pytest.mark.parametrize(
    ("modes", "overrides", "message"),
    [
        ([[[[0.5]]]], {}, "basis"),
        ([[[[0.5, -0.25]], [[0.5, 0.0]]]], {}, "coefficients"),
        ([[[[0.5, -0.25]]]], {"support": [[True, False]]}, "support"),
        ([[[[np.inf, 0.0]]]], {}, "basis"),
        ([[[[0.5, -0.25]]]], {"coefficients": [1.0, 2.0]}, "coefficients"),
        ([[[[0.5, -0.25]]]], {"prior_mean": []}, "prior_mean"),
        ([[[[0.5, -0.25]]]], {"prior_root": [[0.0], [1.0]]}, "prior_root"),
    ],
)
def test_basis_object_rejects_inconsistent_record(precision, modes, overrides, message):
    """Fails if unchecked modes violate shape, finiteness, support or mode count.

    Args:
        precision: Active floating-point dtype.
        modes: Mode images produced by the toy basis.
        overrides: Record fields to replace.
        message: Expected diagnostic.
    """
    basis = _ToyBasis(_array(modes, precision))
    with pytest.raises(ValueError, match=message):
        replace(_record(precision), basis=basis, **overrides)


def _indexed_record(precision, shape, basis, coefficients, *, kind="response"):
    """Build a pixel record on the supplied grid."""
    mask = jnp.ones(shape, dtype=bool)
    fields = _record_fields(precision) | dict(
        grid=ox.PixelGrid.regular(shape, 1, "pixel"),
        basis=basis,
        support=mask,
        footprint=mask,
        coefficients=_array(coefficients, precision),
        prior_mean=_array(np.zeros(len(coefficients)), precision),
        prior_root=_array(np.zeros((len(coefficients), 0)), precision),
    )
    return ox.PixelDiscrepancy(frame="detector", kind=kind, origin_yx=(0, 0), **fields)


@vv.case("detector-readout", "code-verification")
@pytest.mark.parametrize("kind", ["response", "offset"])
def test_index_basis_matches_dense_detector_route(precision, kind):
    """Fails if mode amplitudes disappear or row and column indices are swapped.

    Args:
        precision: Active floating-point dtype.
        kind: Pixel correction route.
    """
    shape = (7, 11)
    pixels = [(row, col) for row in range(1, 6) for col in range(1, 11)]
    values = [0.5 if i % 2 == 0 else -0.25 for i in range(50)]
    coefficients = [0.125 if i < 25 else 0.25 for i in range(50)]
    indexed_basis = ox.IndexBasis(jnp.asarray(pixels), _array(values, precision))
    modes = np.zeros((50, *shape), dtype=precision)
    for mode, (row, col) in enumerate(pixels):
        modes[mode, row, col] = values[mode]

    dense = _indexed_record(
        precision, shape, _array(modes, precision), coefficients, kind=kind
    )
    indexed = replace(dense, basis=indexed_basis)
    assert jnp.issubdtype(indexed_basis.pixels.dtype, jnp.integer)
    assert indexed_basis.size == 50
    np.testing.assert_array_equal(indexed_basis.evaluate(indexed.grid), modes)

    rates = ox.Rates(
        BANDS, "electron", planet=_array(np.full((1, *shape), 2), precision)
    )
    dense_view = _selected(dense, shape=shape, head=ox.GaussianDetector)
    indexed_view = _selected(indexed, shape=shape, head=ox.GaussianDetector)
    dense_frame = dense_view.detector_frame(rates)
    indexed_frame = indexed_view.detector_frame(rates)
    for expected, actual in zip(
        jax.tree.leaves(dense_frame), jax.tree.leaves(indexed_frame), strict=True
    ):
        assert np.asarray(expected).tobytes() == np.asarray(actual).tobytes()
    if kind == "offset":
        offset = np.asarray(indexed_view.detector_offset())
        assert offset.tobytes() == np.asarray(dense_view.detector_offset()).tobytes()
        assert (offset[0, 0], offset[1, 1], offset[1, 2]) == (0, 0.0625, -0.03125)
        np.testing.assert_array_equal(indexed_frame.planet, rates.planet)
    else:
        planet = indexed_frame.planet[0]
        assert (planet[0, 0], planet[1, 1], planet[1, 2]) == (2, 2.125, 1.9375)


@vv.case("observatory", "code-verification")
@pytest.mark.parametrize(
    ("pixels", "values", "message"),
    [
        ([0, 1], None, "shape"),
        ([[0.0, 1.0]], None, "integer"),
        ([[0, 1], [0, 1]], None, "unique"),
        ([[0, 1]], [1, 2], "values"),
        ([[0, 1]], [np.nan], "values"),
    ],
)
def test_index_basis_rejects_invalid_leaves(precision, pixels, values, message):
    """Fails if malformed, noninteger or repeated indices or invalid values pass.

    Args:
        precision: Active floating-point dtype.
        pixels: Candidate row-column pairs.
        values: Optional mode amplitudes.
        message: Expected diagnostic.
    """
    kwargs = {} if values is None else {"values": _array(values, precision)}
    with pytest.raises((TypeError, ValueError), match=message):
        ox.IndexBasis(jnp.asarray(pixels), **kwargs)


@vv.case("observatory", "code-verification")
@pytest.mark.parametrize(
    ("pixel", "field", "error", "message"),
    [
        ((0, -1), False, ValueError, "grid"),
        ((0, 2), False, ValueError, "grid"),
        ((0, 1), False, ValueError, "support"),
        ((0, 0), True, TypeError, "IndexBasis"),
    ],
)
def test_index_basis_rejects_incompatible_records(
    precision, pixel, field, error, message
):
    """Fails if invalid placement or an indexed optical field record is accepted.

    Args:
        precision: Active floating-point dtype.
        pixel: Row-column pair for the indexed mode.
        field: Whether to construct a field record.
        error: Exception type required for the invalid record.
        message: Expected diagnostic.
    """
    fields = _record_fields(precision) | dict(
        basis=ox.IndexBasis([pixel]), support=[[True, False]]
    )
    with pytest.raises(error, match=message):
        if field:
            ox.FieldDiscrepancy(frame="mask", stage="occulter", law="opd", **fields)
        else:
            ox.PixelDiscrepancy(
                frame="detector", kind="response", origin_yx=(0, 0), **fields
            )


@vv.case("observatory", "code-verification")
def test_index_basis_digest_tracks_pixels(precision):
    """Fails if changing a pixel leaves the digest unchanged or defaults to zero.

    Args:
        precision: Active floating-point dtype.
    """
    original = replace(_record(precision), basis=ox.IndexBasis([[0, 0]]))
    shifted = replace(original, basis=ox.IndexBasis([[0, 1]]))
    np.testing.assert_array_equal(shifted.map, [[0, 1]])
    assert original.digest != shifted.digest


@vv.case("observatory", "code-verification")
def test_index_basis_map_stays_sparse_until_scatter(precision, monkeypatch):
    """Fails if record construction or map evaluation materializes dense modes.

    Args:
        precision: Active floating-point dtype.
        monkeypatch: Fixture that intercepts attempts to allocate the dense modes.
    """
    shape = (4096, 4096)
    pixels = [(i, 4095 - i) for i in range(50)]
    basis = ox.IndexBasis(pixels, _array(np.full(50, 0.5), precision))

    def forbid_dense_evaluation(self, grid):
        pytest.fail("record requested a dense basis exceeding 4 GiB in float64")

    monkeypatch.setattr(ox.IndexBasis, "evaluate", forbid_dense_evaluation)
    record = _indexed_record(precision, shape, basis, list(range(1, 51)))
    image = record.map
    assert image.shape == shape
    rows, cols = np.asarray(pixels).T
    np.testing.assert_array_equal(image[rows, cols], np.arange(1, 51) / 2)
    assert image[4095, 0] == 0


@vv.case("detector-readout", "code-verification")
@pytest.mark.parametrize(
    "head",
    [ox.IdealDetector, ox.PoissonDetector, ox.EMCCDDetector, ox.GaussianDetector],
)
@pytest.mark.parametrize("route", ["detector_frame", "detector_offset"])
def test_offset_requires_continuous_law(precision, head, route):
    """Fails if either route accepts count offsets or refuses Gaussian offsets.

    Args:
        precision: Active floating-point dtype.
        head: Detector class used by the selected instrument.
        route: Selected instrument method to exercise.
    """
    selected = _selected(_record(precision, kind="offset"), head=head)
    rates = _rates(precision)
    run = getattr(selected, route)
    args = (rates,) if route == "detector_frame" else ()
    if head is not ox.GaussianDetector:
        with pytest.raises(ValueError, match=rf"offset.*{head.__name__}"):
            run(*args)
    elif route == "detector_frame":
        np.testing.assert_array_equal(run(*args).planet, rates.planet)
    else:
        np.testing.assert_array_equal(run(), [[0, 0.5, -0.25]])


@vv.case("detector-readout", "code-verification")
def test_h26_detector_frame_refuses_an_offset_on_every_count_law(precision):
    """Fails if a head declaring count_law accepts an offset record in the frame.

    The heads are read from the declaration, so a new count-law head is covered.

    Args:
        precision: Active floating-point dtype.
    """
    heads = [
        head
        for head in (
            ox.IdealDetector,
            ox.PoissonDetector,
            ox.EMCCDDetector,
            ox.GaussianDetector,
            ox.Detector,
            ox.DeliveredVarianceDetector,
        )
        if head.count_law
    ]
    assert {head.__name__ for head in heads} == {
        "IdealDetector",
        "PoissonDetector",
        "EMCCDDetector",
    }
    for head in heads:
        selected = _selected(_record(precision, kind="offset"), head=head)
        with pytest.raises(ValueError, match="offset"):
            selected.detector_frame(_rates(precision))


@vv.case("detector-readout", "code-verification")
@pytest.mark.parametrize(
    "head", [ox.IdealDetector, ox.PoissonDetector, ox.EMCCDDetector]
)
def test_response_allows_count_law(precision, head):
    """Fails if a count-law head is rejected when only a response is installed.

    Args:
        precision: Active floating-point dtype.
        head: Count-law detector class.
    """
    view = _selected(_record(precision), head=head)
    np.testing.assert_array_equal(
        view.detector_frame(_rates(precision)).planet, [[[1, 3, 3]]]
    )
    assert view.detector_offset() is None


@vv.case("detector-readout", "code-verification")
def test_count_law_offset_checked_before_response(precision):
    """Fails if an earlier response masks rejection of a count-law offset.

    Args:
        precision: Active floating-point dtype.
    """
    view = _selected(_record(precision), _record(precision, kind="offset"))
    rates = _rates(precision, variance=_rates(precision))
    with pytest.raises(ValueError, match=r"offset.*IdealDetector"):
        view.detector_frame(rates)


@vv.case("detector-readout", "code-verification")
@pytest.mark.parametrize("with_offset", [False, True])
def test_detector_frame_merges_variance_status(precision, with_offset):
    """Fails if a rebuild drops either upstream trial word or the offset domain bit.

    Args:
        precision: Active floating-point dtype.
        with_offset: Whether an offset record adds an out-of-domain bit.
    """
    variance = _rates(precision, status=ox.HEAD_ACCURACY)
    rates = _rates(precision, status=ox.OUT_OF_LINEAR_RANGE, variance=variance)
    offsets = (
        (_record(precision, kind="offset", domain=_domain()),) if with_offset else ()
    )
    view = _selected(*offsets, head=ox.GaussianDetector)
    output = view.detector_frame(rates, conditions={AXIS: 2.0} if with_offset else None)
    assert output.status == (14 if with_offset else 10)
    assert output.variance.status == ox.HEAD_ACCURACY
    np.testing.assert_array_equal(output.variance.total(), variance.total())
    np.testing.assert_array_equal(output.planet, rates.planet)


@vv.case("detector-readout", "code-verification")
def test_coefficient_leaf_transforms(precision):
    """Fails if jit, vmap or grad cannot see the shared coefficient leaf.

    The summed electron rate is linear in the coefficient: 161 + 4.5 c, from the
    pixel totals 41, 46 and 74 and the gains 1, 1 + c / 2 and 1 - c / 4.

    Args:
        precision: Active floating-point dtype.
    """
    record = _record(precision)
    rates = _rates(precision)

    def total(coefficients):
        view = _selected(replace(record, coefficients=coefficients))
        return view.detector_frame(rates).total().sum()

    one = _array([1], precision)
    assert jax.grad(total)(one)[0] == 4.5
    cases = _array([[0], [1], [2], [-2]], precision)
    np.testing.assert_array_equal(
        jax.jit(jax.vmap(total))(cases), [161, 165.5, 170, 152]
    )

    indexed = replace(
        record,
        basis=ox.IndexBasis([[0, 0], [0, 1]], _array([0.5, -2], precision)),
        coefficients=_array([1, 1], precision),
        prior_mean=_array([0, 0], precision),
        prior_root=_array(np.zeros((2, 0)), precision),
    )

    def image_sum(coefficients):
        return replace(indexed, coefficients=coefficients).map.sum()

    np.testing.assert_array_equal(jax.grad(image_sum)(indexed.coefficients), [0.5, -2])
    batch = _array([[2, 1], [0, 3]], precision)
    np.testing.assert_array_equal(jax.jit(jax.vmap(image_sum))(batch), [-1, -6])


def _hand_triangle(margin=(0.0, 0.0)):
    return ox.CalibrationDomain.from_points(
        [[0, 0], [1, 0], [0, 1]],
        names=(AXIS, "pointing_y_arcsec"),
        scale=(1, 1),
        margin=margin,
        off_span_tolerance=1e-5,
    )


@vv.case("observatory", "code-verification")
def test_hull_facets_against_a_hand_triangle(precision):
    """Fails if the hull is a bounding box or a margin face is not oblique.

    The legs lie on x = 0 and y = 0 and the hypotenuse on x + y = 1. A margin of
    (0.25, 0.125) moves the hypotenuse to x + y = 1.375, and the legs by the
    margin along each axis.

    Args:
        precision: Active floating-point dtype.
    """
    query = _array(
        [[0.75, 0.75], [0.5, 0.5], [0.25, 0.25], [0.25, 0.8], [0.8, 0.25]], precision
    )
    plain = jax.jit(jax.vmap(_hand_triangle().contains))(query)
    np.testing.assert_array_equal(plain, [False, True, True, False, False])
    grown = _hand_triangle((0.25, 0.125))
    query = _array(
        [[0.5, 0.75], [0.5, 0.9], [-0.25, 0.5], [-0.3, 0.5], [0.5, -0.125]], precision
    )
    np.testing.assert_array_equal(
        jax.jit(jax.vmap(grown.contains))(query), [True, False, True, False, True]
    )


@vv.case("observatory", "code-verification")
def test_domain_rank_ignores_repeated_rows(precision):
    """Fails if repeating training rows changes which directions the span keeps.

    Two points 0.1 apart span a line when the tolerance is 0.02 and a single
    covered point when it is 0.08, whatever the number of repeats.

    Args:
        precision: Active floating-point dtype.
    """
    for tolerance, rank, inside in ((0.02, 1, True), (0.08, 0, False)):
        for repeats in (1, 4, 16):
            domain = ox.CalibrationDomain.from_points(
                [[0.0], [0.1]] * repeats,
                names=(AXIS,),
                scale=(1.0,),
                margin=(0.0,),
                off_span_tolerance=tolerance,
            )
            assert domain.span.shape == (1, rank)
            assert bool(domain.contains(_array([0.05], precision))) == inside


@vv.case("observatory", "code-verification")
def test_domain_rejects_unrepresentable_training(precision):
    """Fails if a domain that rejects its own training rows is built silently.

    A float32 domain cannot hold coordinates near 2000 to within 1e-7.

    Args:
        precision: Active floating-point dtype.
    """
    build = lambda: ox.CalibrationDomain.from_points(  # noqa: E731
        [[1000.0, 2000.0], [1000.1, 2000.3], [1000.2, 2000.6]],
        names=(AXIS, "pointing_y_arcsec"),
        scale=(1.0, 1.0),
        margin=(0.0, 0.0),
        off_span_tolerance=1e-7,
    )
    if precision == jnp.float32:
        with pytest.raises(ValueError, match="precision"):
            build()
    else:
        domain = build()
        assert bool(jnp.all(domain.contains(domain.training_points)))


@vv.case("observatory", "code-verification")
def test_domain_geometry_validation(precision):
    """Fails if a hull without facets, or a linear stellar rate, is accepted.

    Args:
        precision: Active floating-point dtype.
    """
    with pytest.raises(ValueError, match="facets"):
        replace(_domain(), normals=jnp.empty((0, 1)), offsets=jnp.empty(0))
    with pytest.raises(ValueError, match="zero_point"):
        _domain([[1.0], [2.0]], names=("stellar_rate_e_per_s",))


@vv.case("observatory", "code-verification")
def test_rank_zero_margin_box_includes_its_face(precision):
    """Fails if rounding of the offset puts a point on the box face outside.

    The point -1.07 lies exactly 0.9 scaled units from 0.1 with scale 1.3.

    Args:
        precision: Active floating-point dtype.
    """
    domain = ox.CalibrationDomain.from_points(
        [[0.1]], names=(AXIS,), scale=(1.3,), margin=(0.9,), off_span_tolerance=1e-5
    )
    query = _array([[-1.07], [-1.08]], precision)
    np.testing.assert_array_equal(
        jax.jit(jax.vmap(domain.contains))(query), [True, False]
    )


@vv.case("observatory", "code-verification")
def test_field_record_refuses_the_entrance_pupil_stage(precision):
    """Fails if the wavefront parameters' own stage is accepted by stage name.

    Args:
        precision: Active floating-point dtype.
    """
    with pytest.raises(ValueError, match="wavefront"):
        _field(precision, frame="post_mask_pupil", stage="entrance_pupil")


@vv.case("observatory", "code-verification")
@pytest.mark.float64_only(reason="Observation.bind requires float64")
@pytest.mark.parametrize("folds", [(), FOLDS[:1], FOLDS[:2], FOLDS])
def test_few_folds_license_training_conditions_only(precision, certified, folds):
    """Fails if fewer than three folds interpolate on either route.

    The domain spans -1 to 1 with no margin. The point 0 lies between the two
    training points and is covered only with three eligible folds, on the host
    check and on the traced status word alike.

    Args:
        precision: Active floating-point dtype.
        certified: Matching record, view, observation and conditions.
        folds: Eligible folds in the certificate.
    """
    record = certified[0]
    record = replace(record, certificate=replace(record.certificate, folds=folds))
    view = _selected(record)
    status = jax.jit(
        jax.vmap(
            lambda x: (
                view.detector_frame(_rates(precision), conditions={AXIS: x}).status
            )
        )
    )(_array([-1.0, 0.0, 1.0, 2.0], precision))
    covered = len(folds) >= 3
    outside = ox.OUT_OF_CALIBRATION_DOMAIN
    np.testing.assert_array_equal(status, [0, 0 if covered else outside, 0, outside])
    selected, observation, options = certified[1:]
    options["conditions"] = {AXIS: 0.0}
    labels = ox.check_discrepancy(
        record, selected, observation, (ESTIMAND,), role="training", **options
    )
    assert labels == (() if covered else ("domain",))


@vv.case("observatory", "code-verification")
@pytest.mark.float64_only(reason="Observation.bind requires float64")
def test_rebinding_an_exposure_keeps_its_identity(certified):
    """Fails if a new pedestal on the same data escapes the training guard.

    Args:
        certified: Matching record, view, observation and conditions.
    """
    record, selected, observation, options = certified
    again = bound(selected.detector, [[[1, 2, 3]]], observation.plan, pedestal=1.0)
    assert dict(again.built_at)["data"] == dict(observation.built_at)["data"]
    assert stamp_value(again.built_at) != stamp_value(observation.built_at)
    trained = (dict(observation.built_at)["data"],)
    record = replace(
        record, certificate=replace(record.certificate, trained_on=trained)
    )
    labels = ox.check_discrepancy(
        record, selected, again, (ESTIMAND,), role="training", **options
    )
    assert labels == ("scored_in_training",)


@vv.case("observatory", "code-verification")
@pytest.mark.float64_only(reason="Observation.bind requires float64")
def test_certificate_binds_detector_parameters(precision, certified):
    """Fails if two detectors of one class share a certificate law.

    Args:
        precision: Active floating-point dtype.
        certified: Matching record, view, observation and conditions.
    """
    record, selected, observation, options = certified
    zero_point = selected.zero_point(BANDS[0])
    quiet = _selected(zero_point=zero_point, head=ox.GaussianDetector)
    noisy = _selected(
        zero_point=zero_point,
        head=lambda **kw: ox.GaussianDetector(**kw, read_noise_e_rms=20.0),
    )
    views = [
        (view, bound(view.detector, [[[1, 2, 3]]], observation.plan))
        for view in (quiet, noisy)
    ]
    law = ox.discrepancy_law(*views[0])
    assert law != ox.discrepancy_law(*views[1])
    record = replace(record, certificate=replace(record.certificate, law=law))
    kwargs = dict(role="training", **options)
    assert ox.check_discrepancy(record, *views[0], (ESTIMAND,), **kwargs) == ()
    assert ox.check_discrepancy(record, *views[1], (ESTIMAND,), **kwargs) == ("law",)


@vv.case("observatory", "code-verification")
@pytest.mark.float64_only(reason="Observation.bind requires float64")
def test_certificate_requires_band_and_forward_facts(certified):
    """Fails if a foreign band or an empty forward stamp set certifies.

    Args:
        certified: Matching record, view, observation and conditions.
    """
    record, selected, observation, options = certified
    foreign = replace(observation, bands=(ox.Band(900.0, 1000.0),))
    check = lambda *args, **kw: ox.check_discrepancy(  # noqa: E731
        record, selected, args[0], (ESTIMAND,), role="training", **kw
    )
    assert check(foreign, **options) == ("band",)
    empty = replace(record, certificate=replace(record.certificate, forward=()))
    labels = ox.check_discrepancy(
        empty,
        selected,
        observation,
        (ESTIMAND,),
        role="training",
        **(options | {"forward": ()}),
    )
    assert labels == ("unverified:forward",)


@vv.case("observatory", "code-verification")
def test_hierarchical_records_cannot_be_installed(precision):
    """Fails if a hierarchical certificate reaches an instrument or a detector call.

    Args:
        precision: Active floating-point dtype.
    """
    certificate = ox.Certificate(
        mode="hierarchical",
        trained_on=(),
        law="",
        masks="",
        zero_point="",
        forward=(),
        record="",
        footprint="",
        folds=(),
        budgets=(1.0, 0.0),
        estimands=(),
        source_free=(0, 0, 0.0),
    )
    record = replace(_record(precision), certificate=certificate)
    with pytest.raises(NotImplementedError, match="hierarchical"):
        _selected(record)
    installed = ox.Instrument(
        CONFIGURATION,
        detector=ox.GaussianDetector(pixel_scale_arcsec=0.1, shape=SHAPE),
        discrepancies=[_record(precision)],
    )
    object.__setattr__(installed, "discrepancies", (record,))
    bypass = ox.Observatory(make_telescope(), (installed,)).select(CONFIGURATION)
    for call in (
        lambda: bypass.detector_frame(_rates(precision)),
        lambda: bypass.detector_offset(),
    ):
        with pytest.raises(NotImplementedError, match="hierarchical"):
            call()


@vv.case("detector-readout", "code-verification")
@pytest.mark.parametrize("gains", [(float("nan"), 0.0), (1e30, 1e30)])
def test_nonfinite_gain_sets_the_status(precision, gains):
    """Fails if a NaN or overflowing combined gain leaves a clean status word.

    The NaN arrives through a traced coefficient, which no host check sees. Two
    finite float32 gains of 1e30 overflow when multiplied.

    Args:
        precision: Active floating-point dtype.
        gains: Coefficient pair applied to the two corrected pixels.
    """
    record = _record(precision, correction=(1.0, 0.0))
    two = replace(record, origin_yx=(0, 1))
    view = _selected(record, two)

    def status(coefficient):
        changed = replace(record, coefficients=_array([1], precision) * coefficient)
        return _selected(changed, changed).detector_frame(_rates(precision)).status

    big = 1e30 if precision == jnp.float32 else 1e200
    coefficient = jnp.asarray(gains[0] if gains[0] != gains[0] else big)
    assert jax.jit(status)(coefficient) == ox.INFEASIBLE_RATE
    assert view.detector_frame(_rates(precision)).status == 0


@vv.case("detector-readout", "code-verification")
def test_variance_status_merges_distinct_upstream_words(precision):
    """Fails if a rebuild keeps only one of two different upstream words.

    The top-level and the variance words are set after construction, so the
    expected OR is not already present in the input.

    Args:
        precision: Active floating-point dtype.
    """
    rates = _rates(precision, variance=_rates(precision))
    rates = eqx.tree_at(
        lambda item: (item.status, item.variance.status),
        rates,
        (jnp.int32(ox.OUT_OF_LINEAR_RANGE), jnp.int32(ox.HEAD_ACCURACY)),
        is_leaf=lambda x: x is None or isinstance(x, int),
    )
    assert rates.status == ox.OUT_OF_LINEAR_RANGE
    view = _selected(head=ox.GaussianDetector)
    out = view.detector_frame(rates)
    assert out.status == ox.OUT_OF_LINEAR_RANGE | ox.HEAD_ACCURACY


def _only_coefficient_grads(grads):
    """Return the paths of nonzero gradients outside the coefficient leaf."""
    return [
        jax.tree_util.keystr(path)
        for path, leaf in jax.tree_util.tree_leaves_with_path(grads)
        if path[0].name != "coefficients" and np.any(np.asarray(leaf))
    ]


@vv.case("observatory", "code-verification")
@pytest.mark.parametrize("kind", ["dense", "index", "object"])
def test_only_coefficients_are_fit_leaves(precision, kind):
    """Fails if a certified array can be trained beside the shared coefficients.

    The loss reads the record's map, its prior, its domain status and the
    detector frame.
    Every array except the coefficients must have no gradient, and the
    coefficient gradient is the exact linear value.

    Args:
        precision: Active floating-point dtype.
        kind: Dense array, index basis or basis object.
    """
    record = _record(precision, domain=_domain())
    expected = [5.75]
    if kind == "index":
        record = replace(
            record,
            basis=ox.IndexBasis([[0, 0], [0, 1]], _array([0.5, -0.25], precision)),
            coefficients=_array([1, 1], precision),
            prior_mean=_array([0, 0], precision),
            prior_root=_array(np.zeros((2, 0)), precision),
        )
        expected = [24.5, -17.75]
    elif kind == "object":
        record = replace(record, basis=_ToyBasis(_array([[[[0.5, -0.25]]]], precision)))
    rates = _rates(precision)

    def loss(item):
        frame = _selected(item).detector_frame(rates, conditions={AXIS: 0.0})
        mean, root = item.prior
        return (
            item.map.sum()
            + frame.total().sum()
            + (item.coefficients - mean).sum()
            + root.sum()
        )

    grads = eqx.filter_grad(loss)(record)
    assert _only_coefficient_grads(grads) == []
    np.testing.assert_array_equal(grads.coefficients, expected)


@vv.case("observatory", "code-verification")
def test_transmission_is_real_and_amplitude_only(precision):
    """Fails if a complex basis or coefficient reaches the transmission law.

    Args:
        precision: Active floating-point dtype.
    """
    with pytest.raises(TypeError, match="real"):
        _field(precision, law="transmission", coefficients=[1j])
    with pytest.raises(TypeError, match="real"):
        _field(precision, law="transmission", basis=[[[1j, -1j]]])
    complex_modes = _ToyBasis(jnp.asarray([[[[1j, -1j]]]]))
    with pytest.raises(TypeError, match="amplitude"):
        replace(_field(precision, law="transmission"), basis=complex_modes)


@vv.case("observatory", "code-verification")
@pytest.mark.parametrize(
    ("mode", "support", "valid"),
    [
        ([[1.0, -1.0]], [[True, True]], True),
        ([[1.0 + 5e-7, -1.0 - 5e-7]], [[True, True]], True),
        ([[1.0 + 4e-6, -1.0 - 4e-6]], [[True, True]], False),
        ([[0.5, -0.25]], [[True, True]], False),
        ([[0.0, 0.0]], [[True, True]], False),
        ([[1.0, 0.0]], [[True, False]], True),
        ([[2.0, 0.0]], [[True, False]], False),
    ],
)
def test_field_modes_have_unit_rms_over_the_support(precision, mode, support, valid):
    """Fails if a field mode that is not unit RMS on its support installs.

    The tolerance is 1e-6 on the RMS, computed in float64 from the stored values.

    Args:
        precision: Active floating-point dtype.
        mode: Mode image on the 1 by 2 grid.
        support: Correction support.
        valid: Whether the record should be accepted.
    """
    fields = dict(basis=_array([mode], precision), support=support)
    if valid:
        _field(precision, **fields)
    else:
        with pytest.raises(ValueError, match="unit RMS"):
            _field(precision, **fields)


@vv.case("observatory", "code-verification")
def test_domain_refuses_a_scale_the_precision_cannot_resolve(precision):
    """Fails if a domain built where its geometry cannot be represented installs.

    One coordinate sits at 1 / eps with a spread of one unit and a scale of
    one: a query one unit off the line rounds back onto it. A second domain has
    a spread of one unit in the last place.

    Args:
        precision: Active floating-point dtype.
    """
    eps = float(jnp.finfo(precision).eps)
    build = ox.CalibrationDomain.from_points
    with pytest.raises(ValueError, match="resolve"):
        build(
            [[-1.0, 1 / eps], [1.0, 1 / eps]],
            names=("x", "y"),
            scale=(1.0, 1.0),
            margin=(0.0, 0.0),
            off_span_tolerance=1e-5,
        )
    with pytest.raises(ValueError, match="spread"):
        build(
            [[1.0], [1.0 + eps]],
            names=("x",),
            scale=(eps,),
            margin=(0.0,),
            off_span_tolerance=1e-5,
        )
    resolved = build(
        [[-1.0, 1.0], [1.0, 1.0]],
        names=("x", "y"),
        scale=(1.0, 1.0),
        margin=(0.0, 0.0),
        off_span_tolerance=1e-5,
    )
    assert not bool(resolved.contains(_array([0.0, 1.0 + 1e-3], precision)))


@vv.case("observatory", "code-verification")
@pytest.mark.float64_only(reason="Observation.bind requires float64")
def test_accepted_estimand_must_meet_the_information_budget(certified):
    """Fails if an estimand marked accepted below the budget is certified.

    Args:
        certified: Matching record, view, observation and conditions.
    """
    record, selected, observation, options = certified
    low = ox.EstimandResult(*ESTIMAND, 0.5, (1.0, 0.9, 1.1), True)
    record = replace(record, certificate=replace(record.certificate, estimands=(low,)))
    labels = ox.check_discrepancy(
        record, selected, observation, (ESTIMAND,), role="training", **options
    )
    assert labels == ("estimand:point:planet",)
    with pytest.raises(ValueError, match="estimand:point:planet"):
        ox.check_discrepancy(record, selected, observation, (ESTIMAND,), **options)


@vv.case("detector-readout", "code-verification")
@pytest.mark.parametrize("with_field", [False, True])
def test_conditions_without_pixel_records_raise(precision, with_field):
    """Fails if exposure conditions are silently dropped with no pixel record.

    Args:
        precision: Active floating-point dtype.
        with_field: Whether an optical record is installed.
    """
    view = _selected(*((_field(precision),) if with_field else ()))
    with pytest.raises(NotImplementedError, match="no detector response records"):
        view.detector_frame(_rates(precision), conditions={AXIS: 0.0})


@vv.case("detector-readout", "code-verification")
@pytest.mark.parametrize("kind", ["response", "offset"])
def test_response_scales_delivered_variance_by_the_squared_gain(precision, kind):
    """Fails if a response leaves the variance record unscaled or an offset scales it.

    Multiplying the rates by a gain g multiplies their variance by g squared.

    Args:
        precision: Active floating-point dtype.
        kind: Pixel record kind.
    """
    selected = _selected(_record(precision, kind=kind), head=ox.GaussianDetector)
    variance = _rates(precision, stellar_factor=3)
    rates = _rates(precision, variance=variance)
    result = selected.detector_frame(rates)
    gain = _array([1, 1.5, 0.75] if kind == "response" else [1, 1, 1], precision)
    for name in rates.component_names():
        _assert_ulps(
            getattr(result.variance, name), getattr(variance, name) * gain**2, precision
        )
        _assert_ulps(getattr(result, name), getattr(rates, name) * gain, precision)
    if kind == "response":
        weighted = ox.Rates(BANDS, "electron", planet=_array([4], precision), n_pix=2)
        with pytest.raises(ValueError, match="per-pixel"):
            selected.detector_frame(_rates(precision, variance=weighted))


@vv.case("detector-readout", "code-verification")
@pytest.mark.float64_only(reason="Detector scoring requires float64")
@pytest.mark.parametrize("kind", ["response", "offset"])
def test_domain_wall_through_the_detector_score(precision, kind):
    """Fails if the actual detector head scores a proposal outside the domain.

    The score is the head's own log density of a bound exposure, batched under
    jit and vmap, with exact negative infinity beyond the inclusive boundary.

    Args:
        precision: Active floating-point dtype.
        kind: Pixel record whose domain contributes the status.
    """
    head = ox.GaussianDetector if kind == "offset" else ox.IdealDetector
    selected = _selected(_record(precision, kind=kind, domain=_domain()), head=head)
    observation = bound(selected.detector, [[[1, 2, 3]]], ox.FramePlan(1.0, 1))
    rates = _rates(precision)

    def score(x):
        conditions = {AXIS: x}
        frame = selected.detector_frame(rates, conditions=conditions)
        offset = selected.detector_offset(conditions=conditions)
        return selected.detector.log_prob(observation, frame, offset=offset)

    samples = _array([0.5, 1.0, 1.125, 1.25], precision)
    values = np.asarray(jax.jit(jax.vmap(score))(samples))
    assert np.all(np.isfinite(values[:2]))
    np.testing.assert_array_equal(values[2:], [-np.inf, -np.inf])
    np.testing.assert_array_equal(values[:2], [score(samples[0]), score(samples[1])])
    assert np.isfinite(jax.grad(score)(samples[0]))


@vv.case("observatory", "code-verification")
def test_every_node_is_checked_and_a_traced_node_is_guarded(precision):
    """Fails if one node's invalid modes install or a traced node aliases node 0.

    Args:
        precision: Active floating-point dtype.
    """
    zero_second = _array([[[[1.0, -1.0]]], [[[0.0, 0.0]]]], precision)
    with pytest.raises(ValueError, match="node 1"):
        replace(_field(precision), basis=_ToyBasis(zero_second))
    # The first node has zero RMS, but support errors take precedence at any node.
    with pytest.raises(ValueError, match="exactly zero outside support"):
        _field(precision, basis=_ToyBasis(zero_second[::-1]), support=[[True, False]])
    with pytest.raises(ValueError, match="nonempty support"):
        _field(precision, basis=zero_second[1], support=[[False, False]])
    record = _field(precision, coefficients=[3.0])
    image = jax.jit(lambda node: record.map_at(node))(jnp.asarray(0))
    np.testing.assert_array_equal(image, [[3, -3]])
    assert np.all(np.isnan(jax.jit(lambda node: record.map_at(node))(jnp.asarray(1))))
    labeled = replace(record, basis=_ToyBasis(_array([[[[1.0, -1.0]]]], precision)))
    np.testing.assert_array_equal(labeled.map, [[3, -3]])


@vv.case("observatory", "code-verification")
def test_domain_resolution_is_counted_in_units_of_the_last_place(precision):
    """Fails if a spread of several units in the last place is refused, or a
    zero-margin training box widens beyond its stored coordinates.

    Args:
        precision: Active floating-point dtype.
    """
    ulp = float(np.spacing(np.asarray(1.5, dtype=precision)))
    build = ox.CalibrationDomain.from_points
    five = build(
        [[1.5], [1.5 + 5 * ulp]],
        names=("x",),
        scale=(ulp,),
        margin=(0.0,),
        off_span_tolerance=1e-5,
    )
    assert five.span.shape == (1, 1)
    eps = float(jnp.finfo(precision).eps)
    wide = build(
        [[1.0], [1.0 + 8 * eps]],
        names=("x",),
        scale=(eps,),
        margin=(0.0,),
        off_span_tolerance=1e-5,
    )
    query = _array([[1.0], [1.0 + 4 * eps], [1.0 + 8 * eps]], precision)
    np.testing.assert_array_equal(wide.contains_training(query), [True, False, True])


@vv.case("observatory", "code-verification")
@pytest.mark.float64_only(reason="Observation.bind requires float64")
def test_certificate_evidence_is_validated(certified):
    """Fails if infinite conditions, repeated folds or infinite ratios certify.

    Args:
        certified: Matching record, view, observation and conditions.
    """
    record, selected, observation, options = certified
    options["conditions"] = {AXIS: np.inf}
    none = replace(record.certificate, folds=())
    labels = ox.check_discrepancy(
        replace(record, certificate=none),
        selected,
        observation,
        (ESTIMAND,),
        role="training",
        **options,
    )
    assert labels == ("domain",)
    with pytest.raises(ValueError, match="distinct"):
        replace(record.certificate, folds=(("one", 0.0),) * 3)
    with pytest.raises(ValueError, match="finite"):
        ox.EstimandResult(*ESTIMAND, np.inf, (1.0, 0.9, 1.1), True)
    with pytest.raises(ValueError, match="finite"):
        replace(record.certificate, budgets=(np.inf, 0.1))


@vv.case("detector-readout", "code-verification")
def test_variance_gain_is_applied_before_it_can_overflow(precision):
    """Fails if the squared gain overflows where the scaled variance is finite.

    Args:
        precision: Active floating-point dtype.
    """
    big, tiny = (1e20, 1e-30) if precision == jnp.float32 else (1e200, 1e-300)
    record = _record(precision, correction=(big, 0.0))
    values = _array([[[tiny, tiny, tiny]]], precision)
    rates = ox.Rates(
        BANDS,
        "electron",
        planet=values,
        variance=ox.Rates(BANDS, "electron", planet=values),
    )
    result = _selected(record).detector_frame(rates)
    expected = tiny * float(1 + big) * float(1 + big)
    assert np.isfinite(expected)
    np.testing.assert_allclose(
        np.asarray(result.variance.planet)[0, 0, 1], expected, rtol=1e-6
    )
    assert result.status == 0
