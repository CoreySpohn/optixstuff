"""A test that every optic passes.

``check_optics`` compares an implementation of ``AbstractOptics`` with its contract.
"""

import itertools
from dataclasses import dataclass, replace
from functools import partial
from math import ceil

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float64
from jaxtyping import Array, ArrayLike

from optixstuff.grids import PixelGrid
from optixstuff.light import (
    BandRule,
    Image,
    Lattice,
    Pose,
    Wavefront,
    is_unknown,
)
from optixstuff.optics import AbstractOptics

__all__ = ["check_optics"]

# A smaller one lets waves above the cutoff pass, and a larger one refuses good images.
_FAINT_WAVE = 1e-6  # tol: algorithm, singular value over the largest
_STEPS = (1e-4, 1e-3, 3e-3, 1e-2)
"""Steps of the differences, in units over which an image changes by about one."""


_LIT_POINTS = 128
"""Points of a lattice that hold light where ``apply`` is compared with ``columns``."""


def _require(condition, message) -> None:
    if not condition:
        raise AssertionError(message)


def _require_close(actual, expected, tolerance, message) -> None:
    """Compare arrays, with a tolerance in the unit of the values."""
    error = np.max(np.abs(np.asarray(actual) - np.asarray(expected)))
    _require(error <= tolerance, f"{message}: off by {error}, allowed {tolerance}")


def _require_same(actual, expected, rtol, message) -> None:
    """Compare two images: what they are, their marks, and what both know."""
    for name in ("axes", "measure", "cutoff"):
        mine, its = getattr(actual, name), getattr(expected, name)
        _require(mine == its, f"{message}: {name} is {mine!r} and not {its!r}")
    _require(
        actual.grid.same_registration(expected.grid), f"{message}: it has another grid"
    )
    marks = [np.asarray(image.status) for image in (actual, expected)]
    _require(np.array_equal(*marks), f"{message}: the marks differ")
    known = ~np.asarray(is_unknown(marks[0]))
    values = [np.where(known, image.data, 0) for image in (actual, expected)]
    _require_close(*values, rtol * np.max(np.abs(values[1])), message)


@eqx.filter_jit
def _image(optics, method, *args) -> Image:
    return getattr(optics, method)(*args)


@eqx.filter_jit
def _values(optics, method, *args) -> Array:
    """Return the values alone, so that a check that only guards the marks is gone."""
    return getattr(optics, method)(*args).data


@dataclass(frozen=True)
class _Case:
    """An optic and the arguments that its checks share."""

    optics: AbstractOptics
    grid: PixelGrid
    nodes: Array
    offset: Array
    wavefront: Wavefront | None
    pose: Pose | None
    rtol: float

    @property
    def rest(self) -> tuple:
        """The arguments that follow the light in every method."""
        return self.nodes, self.grid, self.wavefront, self.pose

    def image(self, offset, diameter=None, **changes) -> Image:
        """Return the compiled image of one source."""
        rest = replace(self, **changes).rest
        return _image(self.optics, "columns", offset, diameter, *rest)

    def per_node(self, image) -> np.ndarray:
        """Return the values with a node axis, also when the image has none."""
        shape = (self.nodes.size, *image.data.shape[-2:])
        return np.broadcast_to(np.asarray(image.data), shape)


def check_optics(
    optics: AbstractOptics,
    grid: PixelGrid,
    rule: BandRule,
    *,
    offset_arcsec: ArrayLike,
    edge_arcsec: ArrayLike,
    beyond_arcsec: ArrayLike,
    refused_nm: float,
    throughput: ArrayLike,
    diameter_arcsec: float | None = None,
    wavefront: Wavefront | None = None,
    pose: Pose | None = None,
    tilt: tuple[str, ArrayLike] | None = None,
    rtol: float = 1e-9,
    spilled: float = 0.1,
    sky_rtol: float = 0.1,
    band_rtol: float = 1e-6,
    average_rtol: float = 0.05,
    slope_rtol: float = 1e-5,
) -> None:
    """Check an optic against the contract of ``AbstractOptics``.

    Give every option that the optic accepts. One that is left out, a spread of the
    wavefront included, has to be refused.

    Use a small grid, because ``apply`` runs several times. The grid has to lie inside
    the data of the optic, and to hold most of the light of the source at
    ``offset_arcsec``. Put that source where the masks change its light: only there does
    a pose that moves the source differ from one that moves the image.

    It does not see light at a wavelength outside ``rule``, a missing ``PIXEL_UNKNOWN``
    where the data of the optic end, whether ``support`` is a good estimate, or, without
    ``tilt``, a wrong sign or scale of the wavefront. Nor does it see a ``focal_field``
    whose phase has the wrong sign: the conjugate field is that of the same optic with
    each path difference turned, ``-opd(-u)``, and gives the same images. Test those
    with the optic.

    Args:
        optics: The optic.
        grid: Points on which to sample the images, in arcsec.
        rule: Wavelength rule of the band.
        offset_arcsec: Position (x, y) of a source, nearer to none of its mirror images
            or its transpose than twice the resolution.
        edge_arcsec: The farthest position that the optic can place.
        beyond_arcsec: A position that it cannot place, close enough to ``grid`` for its
            support to reach it.
        refused_nm: A wavelength that it cannot apply.
        throughput: Share of the light of the source at ``offset_arcsec`` that the
            optic lets through at each node, without a wavefront, from a calculation
            that forms no image.
        diameter_arcsec: Diameter of a star on the axis, small against lambda/D.
        wavefront: Wavefront with every mode of the optic. Three images are formed per
            column of its spread and all their combinations, so give one or two. The
            spread is made small against a wave for the test. Test an optic whose own
            coefficients are not zero, or one that replaces them passes.
        pose: Displacement of the detector, a good part of lambda/D.
        tilt: Name of a mode that is a pure tilt, and the shift (x, y) in arcsec of a
            source that acts like one nm of it.
        rtol: Tolerance of identities, relative to the largest value. Raise it for an
            optic that propagates in 32 bits or an override that interpolates.
        spilled: Share of the light of the source that may miss the grid.
        sky_rtol: Tolerance of the even sky, which may include sky outside the cells.
        band_rtol: Largest part of an image that may lie above its cutoff.
        average_rtol: Tolerance of what a diameter or a spread changes.
        slope_rtol: Tolerance of derivatives against the best of several differences.
            In 32 bits about 1e-4 is within reach.

    Raises:
        AssertionError: If the optic breaks the contract. The message says how.
        ValueError: If the positions cannot tell a right optic from a wrong one.
    """
    offset, edge, beyond = map(as_float64, (offset_arcsec, edge_arcsec, beyond_arcsec))
    nodes = as_float64(rule.nodes_nm)
    case = _Case(optics, grid, nodes, offset, wavefront, pose, rtol)
    for name, at in (("the source", offset), ("the edge", edge)):
        image = case.image(at)
        _require(image.axes in ((), ("node",)), f"columns has the axes {image.axes}")
        _require(image.measure == "density", "columns must return a density")
        _require(image.cutoff is not None, "the image must state its cutoff")
        _require(not np.any(image.status), f"{name} has a place, and marks")
    _check_band(case, band_rtol)
    _check_place(case)
    _check_nodes(case, rule)
    _check_grid(case)
    _check_energy(case, throughput, spilled)
    _check_marks(case, beyond)
    _check_refusals(case, diameter_arcsec, refused_nm)
    _check_wavefront(case, tilt, average_rtol)
    if diameter_arcsec is not None:
        _check_star(case, diameter_arcsec, average_rtol)
    if type(optics).focal_field is not AbstractOptics.focal_field:
        _check_field(case, diameter_arcsec)
    _check_light(case, sky_rtol)
    _check_slopes(case, slope_rtol)


def _check_band(case, band_rtol) -> None:
    """The samples are waves no faster than the cutoff, along either axis."""
    cutoff = case.image(case.offset).cutoff
    steps = np.hypot(*np.asarray(case.grid.basis))
    factor = ceil(8 * cutoff * steps.max())
    fine = case.grid.refined(factor)
    values = case.per_node(case.image(case.offset, grid=fine))
    rest = values
    for axis, step in ((-1, steps[0]), (-2, steps[1])):
        waves = _slow_waves(fine.shape[axis], cutoff * step / factor)
        moved = np.moveaxis(rest, axis, -1)
        rest = np.moveaxis(moved @ waves @ waves.T, -1, axis)
    message = f"the image has structure above its cutoff of {cutoff} cycles per arcsec"
    _require_close(rest, values, band_rtol * np.max(np.abs(values)), message)


def _slow_waves(count, cutoff) -> np.ndarray:
    """Return an orthonormal basis of the waves up to a cutoff in cycles per sample.

    Waves of every frequency up to the cutoff, not only those that fit the array a whole
    number of times, so the ends of the array need no window.
    """
    at = np.arange(count) - (count - 1) / 2
    phase = 2 * np.pi * np.outer(at, np.linspace(0, cutoff, 2 * count))
    waves = np.concatenate([np.cos(phase), np.sin(phase)], axis=1)
    basis, size, _ = np.linalg.svd(waves, full_matrices=False)
    return basis[:, size > _FAINT_WAVE * size[0]]


def _check_place(case) -> None:
    """The image of a source peaks at the source, without a wavefront or a pose."""
    image = case.image(case.offset, wavefront=None, pose=None)
    (a, b), (c, d) = case.grid.basis
    near = 1 / image.cutoff + np.hypot(abs(a) + abs(b), abs(c) + abs(d)) / 2
    offset = np.asarray(case.offset)
    flips = [offset * s for s in ((-1, 1), (1, -1), (-1, -1))]
    flips += [flip[::-1] for flip in (offset, *flips)]
    if min(np.hypot(*(flip - offset)) for flip in flips) <= 2 * near:
        raise ValueError(
            f"offset_arcsec must be more than {2 * near} arcsec from its mirror images"
        )
    x, y = (np.asarray(axis).ravel() for axis in case.grid.coordinates())
    for values in case.per_node(image):
        found = np.array([x[np.argmax(values)], y[np.argmax(values)]])
        message = f"a source at {offset} arcsec has its peak at {found}"
        _require(np.hypot(*(found - offset)) <= near, message)


def _check_nodes(case, rule) -> None:
    """Each node has its own image, whatever the others are, and so has a coarse one."""
    whole = case.per_node(case.image(case.offset))
    for q, values in enumerate(whole):
        alone = case.image(case.offset, nodes=case.nodes[q : q + 1]).data
        message = f"the image at node {q} depends on the other nodes"
        _require_close(alone, values, case.rtol * np.max(values), message)
    for n in {1, rule.nodes_nm.size // 2 + 1}:
        coarse = case.optics.coarse(rule, n)
        _require(coarse.nodes_nm.size == n, f"coarse must give {n} nodes")
        image = case.image(case.offset, nodes=coarse.nodes_nm)
        _require(np.all(np.isfinite(image.data)), "a coarse node has no image")


def _check_grid(case) -> None:
    """A part of a grid gives a part of the image, and a pose only moves the samples."""
    grid, still = case.grid, case.image(case.offset, pose=None)
    ny, nx = grid.shape
    part = replace(grid, shape=(ny - 1, nx - 2), center_x=grid.center_x - 2)
    corner = [leaf[..., :-1, 2:] for leaf in (still.data, still.status)]
    _require_same(
        case.image(case.offset, pose=None, grid=part),
        Image(*corner, part, still.axes, still.measure, still.cutoff),
        case.rtol,
        "a part of the grid gives another image",
    )
    if case.pose is not None:
        dx, dy = np.asarray(grid.shift_to_pixels(case.pose.shift_arcsec))
        moved = replace(grid, center_x=grid.center_x + dx, center_y=grid.center_y + dy)
        _require_same(
            case.image(case.offset),
            replace(case.image(case.offset, pose=None, grid=moved), grid=grid),
            case.rtol,
            "a pose must move the image and nothing else",
        )


def _check_energy(case, throughput, spilled) -> None:
    """The density times the area of a sample adds up to what the optic lets through."""
    values = case.per_node(case.image(case.offset, wavefront=None, pose=None))
    total = values.sum(axis=(1, 2)) * case.grid.cell_area("grid")
    expected = np.broadcast_to(throughput, total.shape)
    message = f"the image holds {total} of the light, and the optic passes {expected}"
    _require(np.all(total <= (1 + case.rtol) * expected), message)
    _require(np.all(total >= (1 - spilled) * expected), message)


def _check_marks(case, beyond) -> None:
    """A source without a place gives no light and the marks of the contract.

    It is the same alone and in a map, plain and compiled, and its slope is finite.
    """
    lost = case.image(beyond)
    _require(np.all(lost.data == 0), "a source without a place must give no light")
    expected = AbstractOptics.mark_source(
        case.optics, False, beyond, None, case.grid, case.pose
    )
    if not np.any(is_unknown(expected)):
        raise ValueError("beyond_arcsec must have its support partly on the grid")
    _require(
        np.array_equal(lost.status, np.broadcast_to(expected, lost.status.shape)),
        "a source without a place must have the marks of mark_source",
    )
    slope = eqx.filter_jacfwd(lambda at: case.image(at).data)(beyond)
    _require(np.all(np.isfinite(slope)), "a source without a place spoils a slope")

    both = jax.vmap(case.image)(jnp.stack([case.offset, beyond]))
    for i, alone in enumerate((case.image(case.offset), lost)):
        mapped = jax.tree.map(lambda leaf: leaf[i], both)  # noqa: B023
        _require_same(mapped, alone, case.rtol, "columns change when mapped")
    plain = case.optics.columns(case.offset, None, *case.rest)
    alone = case.image(case.offset)
    _require_same(plain, alone, case.rtol, "columns change when compiled")


def _check_refusals(case, diameter, refused_nm) -> None:
    """What the optic does not know, or the caller did not give, raises an error.

    The same calls with good arguments have to work, so the argument is the reason.
    """
    given = case.wavefront
    stranger = "a mode of no optic"
    wrong = [("a node outside its band", dict(nodes=case.nodes.at[-1].set(refused_nm)))]
    if given is None:
        wrong.append(("a wavefront", dict(wavefront=Wavefront((stranger,), [1.0]))))
    else:
        more = Wavefront((*given.names, stranger), jnp.append(given.mean_nm, 1))
        wrong.append(("a mode that it does not have", dict(wavefront=more)))
        if given.spread_nm is None:
            spread = jnp.ones((len(given.names), 1))
            wide = Wavefront(given.names, given.mean_nm, spread)
            wrong.append(("a spread", dict(wavefront=wide)))
    if case.pose is None:
        wrong.append(("a pose", dict(pose=Pose([0.0, 0.0]))))

    count = case.nodes.size
    own = case.optics.lattice(case.grid)
    dark = jnp.zeros((count, *own.grid.shape))
    calls = {
        "columns": (case.offset, None),
        "apply": (dark,),
        "uniform": (jnp.ones(count),),
    }
    for method, light in calls.items():
        jax.block_until_ready(_values(case.optics, method, *light, *case.rest))
        for name, change in wrong:
            rest = replace(case, **change).rest
            call = partial(_values, case.optics, method, *light, *rest)
            _require_refusal(name, method, call)
    coarser = replace(own, cutoff=0.99 * own.cutoff)
    call = partial(_values, case.optics, "apply", dark, *case.rest, coarser)
    _require_refusal("a lattice with a lower cutoff", "apply", call)
    if diameter is None:
        light = case.offset, jnp.asarray(1e-3)
        call = partial(_values, case.optics, "columns", *light, *case.rest)
        _require_refusal("a diameter", "columns", call)


def _require_refusal(name, method, call) -> None:
    try:
        jax.block_until_ready(call())
    except (ValueError, RuntimeError):
        return
    raise AssertionError(f"{method} must refuse {name}, also when it is compiled")


def _check_wavefront(case, tilt, average_rtol) -> None:
    """A wavefront adds, a tilt is a change of pointing, and a spread is an average."""
    given = case.wavefront
    if given is None:
        return
    zero = Wavefront(given.names, jnp.zeros(len(given.names)))
    _require_same(
        case.image(case.offset, wavefront=zero),
        case.image(case.offset, wavefront=None),
        case.rtol,
        "a wavefront of zeros does not leave the optic's own as it is",
    )
    some = Wavefront(given.names[1:], given.mean_nm[1:])
    _require_same(
        case.image(case.offset, wavefront=some),
        case.image(case.offset, wavefront=zero + some),
        case.rtol,
        "a mode that is not named does not stay where it is",
    )
    if tilt is not None:
        name, shift = tilt[0], as_float64(tilt[1])
        still = jnp.zeros(len(given.names))
        size_nm = 0.2 / case.image(case.offset).cutoff / jnp.hypot(*shift)
        tilted = still.at[given.names.index(name)].set(size_nm)
        _require_same(
            case.image(case.offset, wavefront=Wavefront(given.names, tilted)),
            case.image(
                case.offset + size_nm * shift, wavefront=Wavefront(given.names, still)
            ),
            case.rtol,
            f"{name!r} does not act like a source that moves by its tilt",
        )
    if given.spread_nm is not None:
        largest = jnp.max(jnp.abs(given.spread_nm))
        spread = given.spread_nm * jnp.minimum(1, case.nodes[0] / 100 / largest)
        # Three points per normal average polynomials up to degree five.
        z = np.array(list(itertools.product((-1, 0, 1), repeat=spread.shape[1])))
        weights = np.prod(np.where(z == 0, 2 / 3, 1 / 6), axis=1)
        means = given.mean_nm + np.sqrt(3) * z @ spread.T
        held = [Wavefront(given.names, mean) for mean in (given.mean_nm, *means)]
        middle, *images = (case.image(case.offset, wavefront=w) for w in held)
        wide = Wavefront(given.names, given.mean_nm, spread)
        name = "a spread is not the average over its wavefronts"
        average = case.image(case.offset, wavefront=wide)
        _check_average(case, average, images, weights, middle, average_rtol, name)


def _check_star(case, diameter, average_rtol) -> None:
    """A star is the average of points over its disk, and zero is a size as well."""
    sizes = jnp.array([0.0, 1e-6]) * diameter
    none, tiny = (case.image(jnp.zeros(2), size) for size in sizes)
    peak = np.max(np.abs(case.image(case.offset).data))
    message = "a star of diameter zero is not the limit of a small one"
    _require_close(none.data, tiny.data, case.rtol * peak, message)
    # Seven points that average polynomials up to degree five over a disk.
    turn = np.pi / 3 * np.arange(6)
    ring = np.sqrt(2 / 3) * diameter / 2 * np.stack([np.cos(turn), np.sin(turn)])
    images = [case.image(jnp.array(at)) for at in (np.zeros(2), *ring.T)]
    star = case.image(jnp.zeros(2), jnp.asarray(diameter))
    weights = [1 / 4] + [1 / 8] * 6
    name = "a star is not the average of points over its disk"
    _check_average(case, star, images, weights, images[0], average_rtol, name)


def _check_field(case, diameter) -> None:
    """At each node the weighted squares of the field are the image, with its marks.

    So for the source, and for a star if there is one, with the wavefront and its
    spread.
    """
    sources = [(case.offset, None)]
    if diameter is not None:
        sources.append((jnp.zeros(2), diameter))
    for offset, size in sources:
        image = case.image(offset, size)
        values, marks = case.per_node(image), np.asarray(image.status)
        marks = np.broadcast_to(marks, values.shape)
        for q, nm in enumerate(case.nodes):
            args = offset, size, nm, case.grid, case.wavefront, case.pose
            field = _image(case.optics, "focal_field", *args).intensity()
            message = f"the square of the field at node {q} is not the image"
            _require(np.array_equal(field.status, marks[q]), f"{message}: marks")
            _require_close(field.data, values[q], case.rtol * np.max(values), message)


def _check_average(case, average, images, weights, middle, average_rtol, name) -> None:
    """Compare what the averaging changes, which is much less than the image."""
    middle = np.asarray(middle.data)
    values = np.stack([image.data for image in images])
    change = np.tensordot(weights, values, axes=1) - middle
    tolerance = average_rtol * np.max(np.abs(change)) + case.rtol * np.max(middle)
    _require_close(average.data - middle, change, tolerance, name)


def _check_slopes(case, slope_rtol) -> None:
    """The slopes of ``columns``, and of ``apply``, which has the same values."""
    small = 1 / (2 * np.pi * case.image(case.offset).cutoff)
    start, along = {}, {}
    if case.pose is not None:
        start["pose"] = case.pose.shift_arcsec
        along["pose"] = small * jnp.array([0.6, 1.0])
    if case.wavefront is not None:
        mean = start["wavefront"] = case.wavefront.mean_nm
        size_nm = case.nodes[0] / (2 * np.pi)
        along["wavefront"] = size_nm * jnp.linspace(0.2, 0.5, mean.size)

    def rest(at):
        pose = Pose(at["pose"]) if "pose" in at else None
        wavefront = case.wavefront
        if "wavefront" in at:
            mean = at["wavefront"]
            wavefront = eqx.tree_at(lambda w: w.mean_nm, wavefront, mean)
        return case.nodes, case.grid, wavefront, pose

    # Light on the one point of the lattice nearest to the source.
    x, y = case.optics.lattice(case.grid).grid.coordinates()
    apart = jnp.hypot(x - case.offset[0], y - case.offset[1])
    lit = jnp.where(apart == jnp.min(apart), 1.0, 0.0)
    light = jnp.broadcast_to(lit, (case.nodes.size, *lit.shape))

    def columns(at):
        return _values(case.optics, "columns", at["position"], None, *rest(at))

    def apply(at):
        return _values(case.optics, "apply", light, *rest(at))

    tolerances = slope_rtol, case.rtol
    if start:
        _check_slope(apply, start, along, *tolerances, "apply")
    start["position"] = case.offset
    along["position"] = small * jnp.array([1.0, -0.7])
    _check_slope(columns, start, along, *tolerances, "columns")


def _check_slope(function, start, along, slope_rtol, rtol, method) -> None:
    """Compare the slope along one direction with differences and with the reverse one.

    The direction moves every input at once, so one that is held fixed shows. One step
    cannot serve a calculation in 32 bits and one in 64, so the best of several counts.
    """
    push = eqx.filter_jit(lambda at, along: jax.jvp(function, (at,), (along,)))
    pull = eqx.filter_jit(lambda at, weights: jax.vjp(function, at)[1](weights)[0])
    value, slope = push(start, along)
    errors = []
    for step in _STEPS:
        ends = [
            function(jax.tree.map(lambda a, d: a + sign * step * d, start, along))  # noqa: B023
            for sign in (1, -1)
        ]
        difference = (ends[0] - ends[1]) / (2 * step)
        residual = np.max(np.abs(difference - slope))
        scale = np.max(np.abs(difference))
        error = residual / scale if scale else (np.inf if residual else 0.0)
        errors.append(float(error))
        if error <= slope_rtol:
            break
    else:
        raise AssertionError(
            f"the slope of {method} in {', '.join(start)} is off by {min(errors)} of "
            f"the largest difference, allowed {slope_rtol}"
        )
    weights = jnp.asarray(np.random.default_rng(0).normal(size=value.shape))
    back = sum(jax.tree.leaves(jax.tree.map(jnp.vdot, pull(start, weights), along)))
    tolerance = max(rtol, slope_rtol / 10) * jnp.sum(jnp.abs(weights * slope))
    message = f"the reverse slope of {method} is not the transpose of the forward one"
    _require_close(back, jnp.vdot(weights, slope), tolerance, message)


def _check_light(case, sky_rtol) -> None:
    """``apply`` is linear and the sum of ``columns``, and ``uniform`` applies ones."""
    optics, rest, count = case.optics, case.rest, case.nodes.size
    own = optics.lattice(case.grid)
    points = own.grid
    rng = np.random.default_rng(0)
    # Light on a few points spread over the lattice, so their columns are soon summed.
    every = points.shape[0] * points.shape[1]
    lit = np.sort(rng.choice(every, min(every, _LIT_POINTS), replace=False))
    one, two = np.zeros((2, count, every))
    one[:, lit], two[:, lit] = rng.uniform(0.0, 1.0, (2, count, lit.size))
    one, two = (jnp.asarray(a.reshape(count, *points.shape)) for a in (one, two))

    @eqx.filter_jit
    def sum_columns(optics, light, offsets, rest):
        def image(point):
            offset, values = point
            return optics.columns(offset, None, *rest).weigh("node", values)

        parts = jax.lax.map(image, (offsets, light.T))
        parts = replace(parts, axes=("source",))
        return parts.weigh("source", jnp.ones(len(offsets)))

    def offsets_of(grid):
        return jnp.stack([jnp.ravel(axis) for axis in grid.coordinates()], axis=-1)

    total = sum_columns(
        optics, one.reshape(count, -1)[:, lit], offsets_of(points)[lit], rest
    )
    first = _image(optics, "apply", one, *rest)
    _require(not np.all(is_unknown(first.status)), "apply knows no sample of the grid")
    _require_same(first, total, case.rtol, "apply is not the sum of columns")
    # Six points half as far apart, inside those of the optic and away from the middle.
    half = points.refined(2)
    left, down = (n // 3 for n in points.shape[::-1])
    few = replace(
        half,
        shape=(2, 3),
        center_x=half.center_x - left,
        center_y=half.center_y - down,
    )
    other = Lattice(few, own.cutoff, points=None)
    light = jnp.asarray(rng.uniform(0.0, 1.0, (count, 2, 3)))
    _require_same(
        _image(optics, "apply", light, *rest, other),
        sum_columns(optics, light.reshape(count, -1), offsets_of(few), rest),
        case.rtol,
        "apply does not put the light on the points of the lattice that it is given",
    )
    second = _values(optics, "apply", two, *rest)
    mixed = _image(optics, "apply", one - 0.5 * two, *rest)
    apart = replace(first, data=first.data - 0.5 * second)
    _require_same(mixed, apart, 10 * case.rtol, "apply is not linear in the light")

    radiance = rng.uniform(0.5, 1.5, count)
    ones = radiance[:, None, None] * points.cell_area("sr") * np.ones(one.shape)
    even = _image(optics, "apply", ones, *rest)
    sky = _image(optics, "uniform", radiance, *rest)
    if np.any(even.status):
        # An override may know sky that the points cannot place, and never less.
        _require(not np.any(sky.status & ~even.status), "uniform adds a mark")
        even = replace(even, status=sky.status)
    _require_same(sky, even, sky_rtol, "uniform is not apply of ones")
