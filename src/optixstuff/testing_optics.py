"""A test that every optic passes, and a small coronagraph with a closed form.

``check_optics`` compares an implementation of ``AbstractOptics`` with the contract.
``ToyCoronagraph`` passes it, costs about a millisecond per image, and stands in for a
real instrument in the tests of a library that only reads optics.
"""

import itertools
from dataclasses import dataclass, replace
from math import ceil
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import arcsec2rad, two_pi
from hwoutils.conversions import arcsec_to_lambda_d, lambda_d_to_arcsec
from hwoutils.leaves import is_concrete
from jaxtyping import Array, ArrayLike

from optixstuff.grids import PixelGrid
from optixstuff.light import (
    PIXEL_UNKNOWN,
    BandRule,
    Image,
    Pose,
    Wavefront,
    _as_float64,
    is_left_out,
    is_unknown,
)
from optixstuff.optics import AbstractOptics, Support
from optixstuff.spectral import Band

__all__ = ["ToyCoronagraph", "check_optics"]

# A smaller one lets waves above the cutoff pass, and a larger one refuses good images.
_FAINT_WAVE = 1e-6  # tol: algorithm, singular value over the largest


def _disk_rule(order: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return points on chords of the unit disk, and weights that average over it.

    Row k holds the points (x[k, :], y[k]) of one chord, spaced so that the average is
    exact for polynomials of degree up to 2 * order - 1.
    """
    angle = np.pi * np.arange(1, order + 1) / (order + 1)
    y, across = np.cos(angle), np.sin(angle)
    along, weight = np.polynomial.legendre.leggauss(order)
    weights = (across**2)[:, None] * weight / (order + 1)
    return across[:, None] * along, y, weights


class ToyCoronagraph(AbstractOptics):
    """A clear round pupil, a mask that varies along x, and a round stop.

    The mask multiplies the focal field by ``(1 - cos(2 pi x / period_arcsec)) / 2``.
    In the pupil that is a sum of three displaced copies of the field, so an image is
    one sum over the stop, with no transform and no sampled mask. Without a wavefront
    a point at ``s`` gives the Airy pattern of the stop at ``s``, times the square of
    the mask at ``s``. A star on the axis disappears.

    It places sources and samples up to :attr:`reach_arcsec` along x and y.

    Attributes:
        band: Wavelengths that the optic accepts.
        diameter_m: Diameter of the pupil in m.
        period_arcsec: Period of the mask in arcsec.
        stop: Diameter of the stop over that of the pupil. It has to stay inside all
            three copies of the pupil at every wavelength of the band.
        order: Number of chords, and of points on each. More of them reach farther.
    """

    MODES: ClassVar[tuple[str, ...]] = ("tip", "defocus", "astigmatism")
    """Modes of the wavefront, each with an rms of one over the pupil. One nm of
    ``"tip"`` moves the source by 4 nm over the diameter of the pupil, toward +x."""

    band: Band = eqx.field(static=True)
    diameter_m: float = eqx.field(static=True)
    period_arcsec: Array = eqx.field(converter=_as_float64)
    stop: Array = eqx.field(default=0.8, converter=_as_float64)
    order: int = eqx.field(static=True, default=48)

    def __check_init__(self):
        """Refuse a stop that sees the edge of a displaced pupil, and too few points."""
        if self.order < 16:
            raise ValueError("order must be at least 16")
        if is_concrete(self.period_arcsec, self.stop):
            shift = self._lod_arcsec(self.band.high_nm) / float(self.period_arcsec)
            if not 0 < float(self.stop) <= 1 - 2 * shift:
                raise ValueError(
                    f"stop must be positive and at most {1 - 2 * shift}, or the mask "
                    "moves the edge of the pupil into it"
                )

    def _lod_arcsec(self, nm) -> float:
        return float(lambda_d_to_arcsec(1.0, nm, self.diameter_m))

    @property
    def reach_arcsec(self) -> float:
        """Largest distance along an axis at which the sum over the stop converges."""
        return (self.order - 12) / 3.5 * self._lod_arcsec(self.band.low_nm)

    @property
    def support(self) -> Support:
        """Four lambda/D, and twice the largest Airy ring of the stop beyond that.

        The factor of two leaves room for a wavefront of up to about a tenth of a wave.
        """
        nm = self.band.high_nm
        radius_lod = 4.0
        # x * J1(x)**2 never exceeds 0.7, so 0.7 bounds the rings of an Airy pattern.
        rings = 0.7 * self.stop / (np.pi**2 * radius_lod**3)
        leak = 2 * rings * arcsec_to_lambda_d(1.0, nm, self.diameter_m) ** 2
        return Support(radius_lod * self._lod_arcsec(nm), leak)

    def cells(self, grid: PixelGrid) -> PixelGrid:
        """Return square cells of 0.8 lambda/D that cover ``grid`` and the support."""
        pitch = 0.8 * self._lod_arcsec(self.band.low_nm)
        half = np.abs(grid.corners()).max() + 4 * self._lod_arcsec(self.band.high_nm)
        count = 2 * int(min(np.ceil(half / pitch), self.reach_arcsec // pitch)) + 1
        return PixelGrid.regular(
            (count, count), pitch, "arcsec", orientation=grid.orientation
        )

    def _accept(self, nodes_nm, grid, wavefront) -> tuple[Array, Wavefront | None]:
        """Return the nodes and the matched wavefront, or refuse them."""
        if grid.unit != "arcsec":
            raise ValueError("this optic needs a grid in arcsec")
        if wavefront is not None:
            wavefront = wavefront.match(self.MODES)
        nodes = _as_float64(nodes_nm)
        outside = (nodes < self.band.low_nm) | (nodes > self.band.high_nm)
        nodes = eqx.error_if(nodes, outside, "a node lies outside the optic's band")
        return nodes, wavefront

    def _axes(self, grid, pose) -> tuple[Array, Array, Array]:
        """Return the axes of the samples before the pose, and their status."""
        shift = jnp.zeros(2) if pose is None else pose.shift_arcsec
        x, y = (
            jnp.asarray(a) - s for a, s in zip(grid.regular_axes(), shift, strict=True)
        )
        far = jnp.maximum(jnp.abs(x), jnp.abs(y)[:, None]) > self.reach_arcsec
        return x, y, jnp.where(far, PIXEL_UNKNOWN, 0).astype(jnp.int32)

    def _image(self, data, status, grid, axes) -> Image:
        cutoff = 1 / self._lod_arcsec(self.band.low_nm)
        return Image(data, status, grid, axes, "density", cutoff)

    def _density(self, offset, coefficients_nm, nm, x, y) -> Array:
        """Return the image of a point for one wavefront, per square arcsec."""
        per_arcsec = arcsec_to_lambda_d(1.0, nm, self.diameter_m)
        across, up, weights = _disk_rule(self.order)
        # Positions in the stop are in diameters of the pupil.
        u, v = self.stop / 2 * across, self.stop / 2 * up[:, None]
        field = 0.0
        copy = 1 / (self.period_arcsec * per_arcsec)
        for shift, amplitude in ((0.0, 0.5), (-copy, -0.25), (copy, -0.25)):
            a, b = 2 * (u + shift), 2 * v
            modes = (
                2 * a,
                np.sqrt(3) * (2 * (a**2 + b**2) - 1),
                np.sqrt(6) * (a**2 - b**2),
            )
            path = sum(c * mode for c, mode in zip(coefficients_nm, modes, strict=True))
            tilt = per_arcsec * (offset[0] * a + offset[1] * b) / 2
            field = field + amplitude * jnp.exp(1j * two_pi * (path / nm + tilt))
        rows = jnp.exp(-1j * two_pi * per_arcsec * x[:, None, None] * u)
        rows = jnp.einsum("xkt,kt->xk", rows, field * weights)
        columns = jnp.exp(-1j * two_pi * per_arcsec * y[:, None] * v[:, 0])
        focal = jnp.einsum("yk,xk->yx", columns, rows)
        # The mean over the stop becomes its integral, per light on the pupil.
        scale = np.pi / 4 * self.stop**4 * per_arcsec**2
        return scale * (focal.real**2 + focal.imag**2)

    def columns(
        self, offset_arcsec, diameter_arcsec, nodes_nm, grid, wavefront=None, pose=None
    ) -> Image:
        """Return the image of one source of unit light at each wavelength.

        A diameter is an average over 16 points, and a spread one over 5 points per
        column. Both are close while they are small against lambda/D and a wave.
        """
        nodes, wavefront = self._accept(nodes_nm, grid, wavefront)
        x, y, status = self._axes(grid, pose)
        offset = _as_float64(offset_arcsec)
        points, chances = np.zeros((1, 2)), np.ones(1)
        radius = 0.0
        if diameter_arcsec is not None:
            radius = _as_float64(diameter_arcsec) / 2
            across, up, weights = _disk_rule(4)
            up = np.broadcast_to(up[:, None], across.shape)
            points = radius * np.stack([across.ravel(), up.ravel()], axis=-1)
            chances = weights.ravel()
        placed = jnp.all(jnp.abs(offset) + radius <= self.reach_arcsec)
        offset = jnp.where(placed, offset, 0.0)

        mean, draws, odds = jnp.zeros(len(self.MODES)), np.zeros((1, 3)), np.ones(1)
        if wavefront is not None:
            mean = wavefront.mean_nm
            if wavefront.spread_nm is not None:
                z, odds = _normal_rule(5, wavefront.spread_nm.shape[1])
                draws = z @ wavefront.spread_nm.T

        def at_node(nm):
            def one(point, draw):
                return self._density(offset + point, mean + draw, nm, x, y)

            each = jax.vmap(jax.vmap(one, (None, 0)), (0, None))(points, draws)
            return jnp.einsum("p,d,pdyx->yx", chances, odds, each)

        data = jnp.where(placed, jax.lax.map(at_node, nodes), 0.0)
        lost = self.mark_source(placed, offset_arcsec, diameter_arcsec, grid, pose)
        return self._image(data, status | lost, grid, ("node",))

    def uniform(self, light, nodes_nm, grid, wavefront=None, pose=None) -> Image:
        """Return the image of an even sky without an edge, in closed form.

        Two copies of the pupil interfere only where the sky point is the same, so the
        wavefront cancels, and the overlap of two displaced stops is what remains.
        """
        nodes, _ = self._accept(nodes_nm, grid, wavefront)
        x, _, status = self._axes(grid, pose)
        copy = self._lod_arcsec(1.0) * nodes / self.period_arcsec / self.stop
        phase = two_pi * x[:, None] / self.period_arcsec

        def overlap(apart):
            return 2 / np.pi * (jnp.arccos(apart) - apart * jnp.sqrt(1 - apart**2))

        passed = 3 / 8 - overlap(copy) * jnp.cos(phase) / 2
        passed = passed + overlap(2 * copy) * jnp.cos(2 * phase) / 8
        across = self.stop**2 * arcsec2rad**2 * passed @ _as_float64(light)
        return self._image(jnp.broadcast_to(across, grid.shape), status, grid, ())


def _normal_rule(order: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Return points and weights that average over ``count`` standard normals."""
    z, weight = np.polynomial.hermite_e.hermegauss(order)
    weight = weight / weight.sum()
    points = np.array(list(itertools.product(z, repeat=count)))
    return points, np.array(list(itertools.product(weight, repeat=count))).prod(axis=1)


def _require(condition, message) -> None:
    if not condition:
        raise AssertionError(message)


def _require_close(actual, expected, tolerance, message) -> None:
    """Compare arrays, with a tolerance in the unit of the values."""
    error = np.max(np.abs(np.asarray(actual) - np.asarray(expected)))
    _require(error <= tolerance, f"{message}: off by {error}, allowed {tolerance}")


@eqx.filter_jit
def _columns(optics, *args) -> Image:
    return optics.columns(*args)


@eqx.filter_jit
def _apply(optics, *args) -> Image:
    return optics.apply(*args)


@eqx.filter_jit
def _uniform(optics, *args) -> Image:
    return optics.uniform(*args)


@dataclass(frozen=True)
class _Case:
    """An optic and the arguments that most of its checks share."""

    optics: AbstractOptics
    grid: PixelGrid
    nodes: Array
    offset: Array
    wavefront: Wavefront | None
    pose: Pose | None
    rtol: float

    def image(self, offset, diameter=None, **changes) -> Image:
        """Return the compiled image of one source."""
        case = replace(self, **changes)
        return _columns(
            case.optics,
            offset,
            diameter,
            case.nodes,
            case.grid,
            case.wavefront,
            case.pose,
        )

    @property
    def rest(self) -> tuple:
        """The arguments of ``apply`` and ``uniform`` after the light."""
        return self.nodes, self.grid, self.wavefront, self.pose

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

    The check forms a few hundred images and runs ``apply`` six times, so use a small
    grid. It has to lie inside the data of the optic, and to hold most of the light of
    the source at ``offset_arcsec``. Put that source where the masks change its light:
    only there does a pose that moves the source differ from one that moves the image.

    It does not see a wrong sign or scale of a wavefront mode, light at a wavelength
    outside ``rule``, or a missing ``PIXEL_UNKNOWN`` where the data of the optic end.
    Test those with the optic.

    Args:
        optics: The optic.
        grid: Points on which to sample the images, in arcsec.
        rule: Wavelength rule of the band.
        offset_arcsec: Position (x, y) of a source, nearer to none of its mirror images
            or its transpose than twice the resolution.
        edge_arcsec: The farthest position that the optic can place.
        beyond_arcsec: A position that it cannot place.
        refused_nm: A wavelength that it cannot apply.
        throughput: Share of the light of the source at ``offset_arcsec`` that the
            optic lets through at each node, without a wavefront, from a calculation
            that forms no image.
        diameter_arcsec: Diameter of a star on the axis, small against lambda/D.
        wavefront: Wavefront with every mode of the optic.
        pose: Displacement of the detector, a good part of lambda/D.
        rtol: Tolerance of identities, relative to the largest value. Raise it for an
            optic that propagates in 32 bits or an override that interpolates.
        spilled: Share of the light of the source that may miss the grid.
        sky_rtol: Tolerance of the even sky, which may include sky outside the cells.
        band_rtol: Largest part of an image that may lie above its cutoff.
        average_rtol: Tolerance of what a diameter or a spread changes.
        slope_rtol: Tolerance of derivatives against differences.

    Raises:
        AssertionError: If the optic breaks the contract. The message says how.
        ValueError: If the positions cannot tell a right optic from a wrong one.
    """
    offset, edge, beyond = map(_as_float64, (offset_arcsec, edge_arcsec, beyond_arcsec))
    case = _Case(optics, grid, rule.nodes_nm, offset, wavefront, pose, rtol)
    _check_record(case, edge)
    _check_nodes(case, rule)
    _check_band(case, band_rtol)
    _check_place(case)
    _check_support(case, edge)
    _check_grid(case)
    _check_energy(case, throughput, spilled)
    _check_marks(case, edge, beyond)
    _check_refusals(case, diameter_arcsec, refused_nm)
    _check_averages(case, diameter_arcsec, average_rtol)
    _check_slopes(case, slope_rtol)
    _check_light(case, sky_rtol)


def _check_record(case, edge) -> None:
    """A source that has a place gives a known density with a cutoff."""
    for name, offset in (("the source", case.offset), ("the edge", edge)):
        image = case.image(offset)
        _require(image.axes in ((), ("node",)), f"wrong axes {image.axes}")
        _require(image.measure == "density", "columns must return a density")
        _require(image.cutoff is not None, "the image must state its cutoff")
        _require(
            image.grid.same_registration(case.grid), "the image is on another grid"
        )
        _require(
            not np.any(image.status), f"{name} has a place, and its image has marks"
        )


def _check_nodes(case, rule) -> None:
    """Each node has its own image, whatever the others are, and so has a coarse one."""
    whole = case.per_node(case.image(case.offset))
    for q, values in enumerate(whole):
        _require_close(
            case.image(case.offset, nodes=case.nodes[q : q + 1]).data,
            values,
            case.rtol * np.max(values),
            f"the image at node {q} depends on the other nodes",
        )
    for n in {1, rule.nodes_nm.size // 2 + 1}:
        coarse = case.optics.coarse(rule, n)
        _require(coarse.nodes_nm.size == n, f"coarse must give {n} nodes")
        image = case.image(case.offset, nodes=coarse.nodes_nm)
        _require(jnp.all(jnp.isfinite(image.data)), "a coarse node has no image")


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
        peak = np.argmax(values)
        found = np.array([x[peak], y[peak]])
        _require(
            np.hypot(*(found - offset)) <= near,
            f"a source at {offset} arcsec has its peak at {found}",
        )


def _check_support(case, edge) -> None:
    """Sources that have a place keep to the stated support."""
    support = case.optics.support
    if support is None:
        return
    x, y = case.grid.coordinates()
    for offset in (case.offset, edge):
        center = offset if case.pose is None else offset + case.pose.shift_arcsec
        far = jnp.hypot(x - center[0], y - center[1]) > support.radius_arcsec
        largest = jnp.max(jnp.where(far, case.image(offset).data, 0.0))
        _require(
            largest <= support.leak_per_arcsec2,
            f"a source at {offset} arcsec puts {largest} outside the support, more "
            f"than the stated {support.leak_per_arcsec2}",
        )


def _check_grid(case) -> None:
    """A pose moves the samples, and a part of a grid gives a part of the image."""
    grid, still = case.grid, case.image(case.offset, pose=None)
    peak = np.max(np.abs(still.data))
    part = replace(
        grid,
        shape=(grid.shape[0] - 1, grid.shape[1] - 2),
        center_x=grid.center_x - 2,
    )
    _require_close(
        case.image(case.offset, pose=None, grid=part).data,
        still.data[..., :-1, 2:],
        case.rtol * peak,
        "a part of the grid gives another image",
    )
    if case.pose is not None:
        dx, dy = np.asarray(grid.shift_to_pixels(case.pose.shift_arcsec))
        moved = replace(grid, center_x=grid.center_x + dx, center_y=grid.center_y + dy)
        _require_close(
            case.image(case.offset).data,
            case.image(case.offset, pose=None, grid=moved).data,
            case.rtol * peak,
            "a pose must move the image and nothing else",
        )


def _check_energy(case, throughput, spilled) -> None:
    """The density times the area of a sample adds up to what the optic lets through."""
    values = case.per_node(case.image(case.offset, wavefront=None, pose=None))
    total = values.sum(axis=(1, 2)) * case.grid.cell_area("grid")
    expected = np.broadcast_to(throughput, total.shape)
    _require(
        np.all(np.abs(total - expected) <= spilled * expected),
        f"the image holds {total} of the light, and the optic passes {expected}",
    )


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
    _require_close(
        rest,
        values,
        band_rtol * np.max(np.abs(values)),
        f"the image has structure above its cutoff of {cutoff} cycles per arcsec",
    )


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


def _check_light(case, sky_rtol) -> None:
    """``apply`` is linear and the sum of ``columns``, and ``uniform`` applies ones."""
    optics, nodes = case.optics, case.nodes
    cells = optics.cells(case.grid)
    rng = np.random.default_rng(0)
    lit = rng.choice(cells.shape[0] * cells.shape[1], size=8, replace=False)
    flux = rng.uniform(0.5, 1.5, (8, nodes.size))
    few = np.zeros((nodes.size, cells.shape[0] * cells.shape[1]))
    few[:, lit] = flux.T
    few = few.reshape(nodes.size, *cells.shape)

    x, y = (np.asarray(axis).ravel()[lit] for axis in cells.coordinates())
    parts = [
        case.image(jnp.array(at)).weigh("node", values)
        for at, values in zip(zip(x, y, strict=True), flux, strict=True)
    ]
    total = sum(parts[1:], parts[0])
    image = _apply(optics, few, *case.rest)
    _require(image.axes == (), "apply must sum over the nodes")
    for name in ("measure", "cutoff"):
        _require(
            getattr(image, name) == getattr(total, name),
            f"apply and columns state another {name}",
        )
    known = ~np.asarray(is_unknown(image.status))
    _require(np.any(known), "apply knows no sample of the grid")
    _require(not np.any(known & is_unknown(total.status)), "apply drops a mark")

    def require_same(actual, expected, message, tolerance=case.rtol):
        scale = np.max(np.abs(np.asarray(expected)[known]))
        actual, expected = (np.where(known, part, 0) for part in (actual, expected))
        _require_close(actual, expected, tolerance * scale, message)

    require_same(image.data, total.data, "apply is not the sum of columns")
    plain = optics.apply(few, *case.rest)
    require_same(plain.data, image.data, "apply changes when it is compiled")

    dense = rng.uniform(0.0, 1.0, few.shape)
    mixed = _apply(optics, 2 * few - 0.5 * dense, *case.rest).data
    apart = 2 * image.data - 0.5 * _apply(optics, dense, *case.rest).data
    require_same(mixed, apart, "apply is not linear in the light", 10 * case.rtol)

    radiance = rng.uniform(0.5, 1.5, nodes.size)
    ones = radiance[:, None, None] * cells.cell_area("sr") * np.ones(few.shape)
    sky = _uniform(optics, radiance, *case.rest)
    even = _apply(optics, ones, *case.rest)
    _require(sky.axes == (), "uniform must sum over the nodes")
    require_same(sky.data, even.data, "uniform is not apply of ones", sky_rtol)


def _check_marks(case, edge, beyond) -> None:
    """A source that has no place marks its image, alone and in a map."""
    offsets = jnp.stack([case.offset, edge, beyond])
    images = jax.vmap(case.image)(offsets)
    lost = images.status[-1]
    missing = AbstractOptics.mark_source(
        case.optics, False, beyond, None, case.grid, case.pose
    )
    if not jnp.any(is_unknown(missing)):
        raise ValueError("beyond_arcsec must have its support partly on the grid")
    _require(jnp.all(is_left_out(lost)), "a source without a place is not left out")
    _require(
        jnp.all(is_unknown(lost) | ~is_unknown(missing)),
        "a source without a place leaves its support known",
    )
    _require(jnp.all(jnp.isfinite(images.data)), "a source without a place gives NaN")

    slope = eqx.filter_jacfwd(lambda at: case.image(at).data)(beyond)
    _require(jnp.all(jnp.isfinite(slope)), "a source without a place spoils a slope")

    for i, offset in enumerate(offsets):
        alone = case.image(offset)
        tolerance = case.rtol * np.max(np.abs(alone.data))
        others = [("mapped", images.data[i], images.status[i])]
        if i != 1:
            plain = case.optics.columns(
                offset, None, case.nodes, case.grid, case.wavefront, case.pose
            )
            others.append(("compiled", plain.data, plain.status))
        for how, data, status in others:
            _require_close(data, alone.data, tolerance, f"columns change when {how}")
            _require(np.array_equal(status, alone.status), f"marks change when {how}")


def _check_refusals(case, diameter, refused_nm) -> None:
    """What the optic does not know, or the caller did not give, raises an error."""
    given = case.wavefront
    wrong = [("a node outside its band", dict(nodes=case.nodes.at[-1].set(refused_nm)))]
    if given is None:
        stranger = Wavefront(("a mode of no optic",), jnp.ones(1))
        wrong.append(("a wavefront", dict(wavefront=stranger)))
    else:
        more = Wavefront(
            (*given.names, "a mode of no optic"), jnp.append(given.mean_nm, 1)
        )
        less = Wavefront(given.names[1:], given.mean_nm[1:])
        wrong.append(("a mode that it does not have", dict(wavefront=more)))
        wrong.append(("a wavefront without all its modes", dict(wavefront=less)))
        if given.spread_nm is None:
            spread = jnp.ones((len(given.names), 1))
            wide = Wavefront(given.names, given.mean_nm, spread)
            wrong.append(("a spread", dict(wavefront=wide)))
    if case.pose is None:
        wrong.append(("a pose", dict(pose=Pose([0.0, 0.0]))))

    count = case.nodes.size
    dark = jnp.zeros((count, *case.optics.cells(case.grid).shape))
    for name, change in wrong:
        rest = replace(case, **change).rest
        _require_refusal(name, "columns", case.image, case.offset, **change)
        _require_refusal(name, "apply", _apply, case.optics, dark, *rest)
        _require_refusal(name, "uniform", _uniform, case.optics, jnp.ones(count), *rest)
    if diameter is None:
        _require_refusal("a diameter", "columns", case.image, jnp.zeros(2), 1e-3)


def _require_refusal(name, method, call, *args, **kwargs) -> None:
    try:
        jax.block_until_ready(call(*args, **kwargs).data)
    except (ValueError, RuntimeError):
        return
    raise AssertionError(f"{method} must refuse {name}")


def _check_averages(case, diameter, average_rtol) -> None:
    """A star is an average over its disk, and a spread one over its wavefronts."""

    def check(actual, images, weights, middle, name):
        base = np.asarray(middle.data)
        change = (
            sum(w * np.asarray(i.data) for w, i in zip(weights, images, strict=True))
            - base
        )
        tolerance = average_rtol * np.max(np.abs(change)) + case.rtol * np.max(base)
        _require_close(actual.data - base, change, tolerance, name)

    if diameter is not None:
        # Seven points that average polynomials up to degree five over a disk.
        turn = np.pi / 3 * np.arange(6)
        ring = np.sqrt(2 / 3) * diameter / 2 * np.stack([np.cos(turn), np.sin(turn)])
        middle = case.image(jnp.zeros(2))
        images = [middle, *(case.image(jnp.array(at)) for at in ring.T)]
        star = case.image(jnp.zeros(2), jnp.asarray(diameter))
        name = "a star is not the average of points over its disk"
        check(star, images, [1 / 4] + [1 / 8] * 6, middle, name)
    given = case.wavefront
    if given is not None and given.spread_nm is not None:
        z, weights = _normal_rule(3, given.spread_nm.shape[1])
        means = given.mean_nm + z @ given.spread_nm.T
        held = [Wavefront(given.names, mean) for mean in (given.mean_nm, *means)]
        middle, *images = (case.image(case.offset, wavefront=w) for w in held)
        name = "a spread is not the average over its wavefronts"
        check(case.image(case.offset), images, weights, middle, name)


def _check_slopes(case, slope_rtol) -> None:
    """Derivatives equal differences, and the reverse ones are their transpose."""
    small = 1e-4 / case.image(case.offset).cutoff
    leaves = {"position": (case.offset, small)}
    if case.pose is not None:
        leaves["pose"] = (case.pose.shift_arcsec, small)
    if case.wavefront is not None:
        nm = 1e-5 * float(case.nodes[0])
        leaves["wavefront"] = (case.wavefront.mean_nm, nm)
    start = {name: value for name, (value, _) in leaves.items()}

    def image(at):
        changes = {}
        if "pose" in at:
            changes["pose"] = Pose(at["pose"])
        if "wavefront" in at:
            changes["wavefront"] = eqx.tree_at(
                lambda w: w.mean_nm, case.wavefront, at["wavefront"]
            )
        return case.image(at["position"], **changes).data

    slopes = eqx.filter_jit(jax.jacfwd(image))(start)
    for name, (value, step) in leaves.items():
        for i in range(value.size):
            ends = [
                image({**start, name: value.at[i].add(sign * step)}) for sign in (1, -1)
            ]
            difference = (ends[0] - ends[1]) / (2 * step)
            _require_close(
                slopes[name][..., i],
                difference,
                slope_rtol
                * max(np.max(np.abs(slopes[name])), np.max(np.abs(difference))),
                f"the derivative in the {name} is wrong",
            )
    values, pull = jax.vjp(image, start)
    weights = jnp.asarray(np.random.default_rng(0).normal(size=values.shape))
    for name, slope in pull(weights)[0].items():
        forward = jnp.tensordot(weights, slopes[name], axes=weights.ndim)
        scale = float(jnp.sum(jnp.abs(weights)) * jnp.max(jnp.abs(slopes[name])))
        _require_close(
            slope,
            forward,
            case.rtol * scale,
            f"the reverse slope in the {name} is wrong",
        )
