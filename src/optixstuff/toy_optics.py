"""A small coronagraph and spectrograph with closed forms, for tests around them.

``ToyCoronagraph`` keeps the contract of ``AbstractOptics`` and ``ToySpectrograph`` that
of ``AbstractCamera``. An image costs about a millisecond in each, so they stand in for
a real instrument.
"""

import itertools
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import arcsec2rad, two_pi
from hwoutils.conversions import arcsec_to_lambda_d
from hwoutils.leaves import as_float64, is_concrete, require_range
from jaxtyping import Array

from optixstuff.camera import IndependentSpots, mark_spots, require_on_detector
from optixstuff.grids import PixelGrid
from optixstuff.light import PIXEL_UNKNOWN, FocalField, Image, Lattice, Wavefront
from optixstuff.optics import AbstractOptics, Support
from optixstuff.spectral import Band

__all__ = ["ToyCoronagraph", "ToySpectrograph"]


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

    The modes are ``"tip"``, ``"defocus"`` and ``"astigmatism"``. Each has an rms of one
    over the whole pupil: tip 2x, defocus sqrt(3)(2r^2 - 1) and astigmatism
    sqrt(6)(x^2 - y^2), with x, y and r over the radius of the pupil. One nm of tip
    moves the source by 4 nm over the diameter of the pupil, toward +x.

    It places sources and samples up to :attr:`reach_arcsec` along x and y. A larger
    ``order`` reaches farther, and an image takes longer with its square.

    Attributes:
        band: Wavelengths that the optic accepts.
        diameter_m: Diameter of the pupil in m.
        period_arcsec: Period of the mask in arcsec.
        stop: Diameter of the stop over that of the pupil. It has to stay inside all
            three copies of the pupil at every wavelength of the band.
        order: Number of chords, and of points on each.
        wavefront_nm: Coefficients in nm of the wavefront that the optic has by itself,
            in the order of ``MODES``. A wavefront of the exposure adds to them.
    """

    MODES: ClassVar[tuple[str, ...]] = ("tip", "defocus", "astigmatism")
    """Modes of the wavefront, each with an rms of one over the pupil."""

    band: Band = eqx.field(static=True)
    diameter_m: float = eqx.field(static=True)
    period_arcsec: Array = eqx.field(converter=as_float64)
    stop: Array = eqx.field(default=0.8, converter=as_float64)
    order: int = eqx.field(static=True, default=48)
    wavefront_nm: Array = eqx.field(default=(0.0, 0.0, 0.0), converter=as_float64)

    def __check_init__(self):
        """Refuse a stop that sees the edge of a displaced pupil, and too few points."""
        if self.order < 16:
            raise ValueError("order must be at least 16")
        if self.wavefront_nm.shape != (len(self.MODES),):
            raise ValueError(f"wavefront_nm needs one number for each of {self.MODES}")
        require_range("period_arcsec", self.period_arcsec, 0, open_low=True)
        if is_concrete(self.period_arcsec, self.stop):
            shift = self.lod_arcsec(self.band.high_nm) / float(self.period_arcsec)
            if not 0 < float(self.stop) <= 1 - 2 * shift:
                raise ValueError(
                    f"stop must be positive and at most {1 - 2 * shift}, or the mask "
                    "moves the edge of the pupil into it"
                )

    @property
    def open_share(self) -> float:
        """The pupil is a whole disk."""
        return 1.0

    def open_area_m2(self) -> None:
        """Return None: a toy stands in for any mirror of its width, gaps and all."""
        return None

    @property
    def reach_arcsec(self) -> float:
        """Largest distance along an axis at which the sum over the stop converges.

        From one corner of that square to the opposite one the wings are right to about
        1e-5 of the peak.
        """
        return (self.order - 12) / 3.5 * self.lod_arcsec(self.band.low_nm)

    @property
    def support(self) -> Support:
        """Four lambda/D at the red edge."""
        radius_lod = 4.0
        return Support(
            radius_lod * self.lod_arcsec(self.band.high_nm),
            "four lambda/D, past the bright rings of the stop",
        )

    def lattice(self, grid: PixelGrid) -> Lattice:
        """Return points 0.25 lambda/D apart for ``grid`` and the sky around it.

        The room for light ends ``Lattice.margin`` points inside the reach. Where that
        is nearer than :meth:`Lattice.room_for` asks, more ``order`` lays more points.
        """
        lod = self.lod_arcsec(self.band.low_nm)
        step = lod / 4
        farthest = np.abs(grid.corners()).max()
        square = Lattice.room_for(farthest, self.lod_arcsec(self.band.high_nm))
        margin = Lattice.margin
        room = int(min(np.ceil(square / step), self.reach_arcsec // step - margin))
        count = 2 * (room + margin) + 1
        points = PixelGrid.regular((count, count), step, "arcsec")
        return Lattice(points, 1 / lod)

    def far_transmission(self, x_arcsec, y_arcsec) -> Array:
        """Return the square of the mask, which goes on over all of the sky."""
        x, _ = jnp.broadcast_arrays(x_arcsec, y_arcsec)
        return ((1 - jnp.cos(two_pi * x / self.period_arcsec)) / 2) ** 2

    def _accept(self, nodes_nm, grid, wavefront) -> tuple[Array, Wavefront | None]:
        """Return the nodes and the matched wavefront, or refuse them."""
        if grid.unit != "arcsec":
            raise ValueError("this optic needs a grid in arcsec")
        if wavefront is not None:
            wavefront = wavefront.match(self.MODES)
        nodes = as_float64(nodes_nm)
        inside = (nodes >= self.band.low_nm) & (nodes <= self.band.high_nm)
        nodes = eqx.error_if(nodes, ~inside, "a node lies outside the optic's band")
        return nodes, wavefront

    def _place(self, grid, pose) -> tuple[Array, Array]:
        """Return the shift of the image, and the status of the samples."""
        shift = jnp.zeros(2) if pose is None else pose.shift_arcsec
        x, y = grid.regular_axes()
        x, y = jnp.abs(x - shift[0]), jnp.abs(y - shift[1])
        far = jnp.maximum(x, y[:, None]) > self.reach_arcsec
        return shift, jnp.where(far, PIXEL_UNKNOWN, 0).astype(jnp.int32)

    def _image(self, data, status, grid, axes) -> Image:
        cutoff = 1 / self.lod_arcsec(self.band.low_nm)
        return Image(data, status, grid, axes, "density", cutoff)

    def _stop(self, coefficients_nm, nm, shift):
        """Return the stop, and what each copy of the pupil brings to its points.

        Returns:
            Cycles per arcsec and per diameter of the pupil, the places (u, v) of the
            points in diameters, the three copies as (move along u, weighted field of
            a source on the axis), and the factor from a squared sum to a density.
        """
        per_arcsec = arcsec_to_lambda_d(1.0, nm, self.diameter_m)
        across, up, weights = _disk_rule(self.order)
        u, v = self.stop / 2 * across, self.stop / 2 * up[:, None]
        # The pose is a ramp behind the mask.
        ramp = jnp.exp(1j * two_pi * per_arcsec * (shift[0] * u + shift[1] * v))
        copy = 1 / (self.period_arcsec * per_arcsec)
        copies = []
        for moved, amplitude in ((0.0, 0.5), (-copy, -0.25), (copy, -0.25)):
            a, b = 2 * (u + moved), 2 * v
            modes = (
                2 * a,
                np.sqrt(3) * (2 * (a**2 + b**2) - 1),
                np.sqrt(6) * (a**2 - b**2),
            )
            path = sum(c * mode for c, mode in zip(coefficients_nm, modes, strict=True))
            field = amplitude * jnp.exp(1j * two_pi * path / nm)
            copies.append((moved, field * ramp * weights))
        # The mean over the stop becomes its integral, per light on the pupil.
        scale = np.pi / 4 * self.stop**4 * per_arcsec**2
        return per_arcsec, u, v[:, 0], copies, scale

    def _focal(self, offset, coefficients_nm, nm, grid, shift) -> tuple[Array, Array]:
        """Return the field of a point for one wavefront, and what scales its square."""
        per_arcsec, u, v, copies, scale = self._stop(coefficients_nm, nm, shift)
        turn = 1j * two_pi * per_arcsec
        field = sum(
            f * jnp.exp(turn * (offset[0] * (u + moved) + offset[1] * v[:, None]))
            for moved, f in copies
        )
        x, y = grid.regular_axes()
        rows = jnp.exp(-turn * x[:, None, None] * u)
        rows = jnp.einsum("xkt,kt->xk", rows, field)
        columns = jnp.exp(-turn * y[:, None] * v)
        return jnp.einsum("yk,xk->yx", columns, rows), scale

    def _density(self, *args) -> Array:
        """Return the image of a point for one wavefront, per square arcsec."""
        focal, scale = self._focal(*args)
        return scale * (focal.real**2 + focal.imag**2)

    def _extended(self, light, axes, coefficients_nm, nm, grid, shift) -> Array:
        """Return the image of light on points along x and y, per square arcsec.

        The field of a source at (x, y) is a sum over the chords of the stop of a
        factor of y times a factor of x, so it is formed for all points at once.
        """
        per_arcsec, u, v, copies, scale = self._stop(coefficients_nm, nm, shift)
        turn = 1j * two_pi * per_arcsec
        at_x, at_y = axes
        x, y = grid.regular_axes()
        of_x = sum(
            f * jnp.exp(turn * at_x[:, None, None] * (u + moved)) for moved, f in copies
        )
        of_x = jnp.einsum("ikt,xkt->ikx", of_x, jnp.exp(-turn * x[:, None, None] * u))

        def add_row(total, row):
            place, values = row
            of_y = jnp.exp(turn * (place - y[:, None]) * v)
            focal = jnp.einsum("yk,ikx->iyx", of_y, of_x)
            power = focal.real**2 + focal.imag**2
            return total + jnp.einsum("i,iyx->yx", values, power), None

        dark = jnp.zeros(grid.shape)
        return scale * jax.lax.scan(add_row, dark, (at_y, light))[0]

    def _drift(self, wavefront) -> tuple[Array, np.ndarray, np.ndarray]:
        """Return the coefficients, the steps away from them and their weights."""
        mean, draws, odds = self.wavefront_nm, np.zeros((1, 3)), np.ones(1)
        if wavefront is not None:
            mean = mean + wavefront.mean_nm
            if wavefront.spread_nm is not None:
                z, odds = _normal_rule(5, wavefront.spread_nm.shape[1])
                draws = z @ wavefront.spread_nm.T
        return mean, draws, odds

    @staticmethod
    def _disk(diameter_arcsec):
        """Return the radius of a source, points on it, and their shares."""
        if diameter_arcsec is None:
            return 0.0, np.zeros((1, 2)), np.ones(1)
        radius = as_float64(diameter_arcsec) / 2
        radius = eqx.error_if(radius, ~(radius >= 0), "a diameter is not negative")
        across, up, weights = _disk_rule(4)
        up = np.broadcast_to(up[:, None], across.shape)
        points = radius * np.stack([across.ravel(), up.ravel()], axis=-1)
        return radius, points, weights.ravel()

    def focal_field(
        self, offset_arcsec, diameter_arcsec, nm, grid, wavefront=None, pose=None
    ) -> FocalField:
        """Return each point of the star for each draw of the wavefront."""
        nm, wavefront = self._accept(nm, grid, wavefront)
        shift, status = self._place(grid, pose)
        offset = as_float64(offset_arcsec)
        radius, points, chances = self._disk(diameter_arcsec)
        placed = jnp.all(jnp.abs(offset) + radius <= self.reach_arcsec)
        offset = jnp.where(placed, offset, 0.0)
        mean, draws, odds = self._drift(wavefront)

        def one(point, draw):
            focal, scale = self._focal(offset + point, mean + draw, nm, grid, shift)
            return jnp.sqrt(scale) * focal

        each = jax.vmap(jax.vmap(one, (None, 0)), (0, None))(points, draws)
        data = jnp.where(placed, each, 0.0).reshape(-1, *grid.shape)
        words = self.mark_source(placed, offset_arcsec, diameter_arcsec, grid, pose)
        return FocalField(
            data,
            np.outer(chances, odds).ravel(),
            status | words,
            grid,
            1 / self.lod_arcsec(self.band.low_nm),
        )

    def fields(
        self, offset_arcsec, diameter_arcsec, nodes_nm, grid, wavefront=None, pose=None
    ) -> Array:
        """Return the field of one source of unit light, shape ``(Q, C, y, x)``.

        The copies are the points on a star. What :meth:`columns` marks is an error.
        """
        if wavefront is not None and wavefront.spread_nm is not None:
            raise ValueError("a field belongs to one wavefront, without a spread")
        nodes, wavefront = self._accept(nodes_nm, grid, wavefront)
        shift, status = self._place(grid, pose)
        radius, points, chances = self._disk(diameter_arcsec)
        offset = as_float64(offset_arcsec)
        placed = jnp.all(jnp.abs(offset) + radius <= self.reach_arcsec)
        beyond = ~placed | jnp.any(status)
        nodes = eqx.error_if(nodes, beyond, "the source or a sample lies too far out")
        coefficients_nm, _, _ = self._drift(wavefront)

        def at_node(nm):
            def one(point):
                place = offset + point
                focal, scale = self._focal(place, coefficients_nm, nm, grid, shift)
                return jnp.sqrt(scale) * focal

            return np.sqrt(chances)[:, None, None] * jax.vmap(one)(points)

        return jax.lax.map(at_node, nodes)

    def columns(
        self, offset_arcsec, diameter_arcsec, nodes_nm, grid, wavefront=None, pose=None
    ) -> Image:
        """Return the image of one source of unit light at each wavelength.

        A diameter is an average over 16 points, and a spread one over 5 points per
        column. Both are close while they are small against lambda/D and a wave.
        """
        nodes, wavefront = self._accept(nodes_nm, grid, wavefront)
        shift, status = self._place(grid, pose)
        offset = as_float64(offset_arcsec)
        radius, points, chances = self._disk(diameter_arcsec)
        placed = jnp.all(jnp.abs(offset) + radius <= self.reach_arcsec)
        offset = jnp.where(placed, offset, 0.0)

        mean, draws, odds = self._drift(wavefront)

        def at_node(nm):
            def one(point, draw):
                return self._density(offset + point, mean + draw, nm, grid, shift)

            each = jax.vmap(jax.vmap(one, (None, 0)), (0, None))(points, draws)
            return jnp.einsum("p,d,pdyx->yx", chances, odds, each)

        data = jnp.where(placed, jax.lax.map(at_node, nodes), 0.0)
        lost = self.mark_source(placed, offset_arcsec, diameter_arcsec, grid, pose)
        return self._image(data, status | lost, grid, ("node",))

    def apply(
        self, light, nodes_nm, grid, wavefront=None, pose=None, lattice=None
    ) -> Image:
        """Return the image of light on a lattice, summed over the wavelengths.

        Points along x and y within the reach are summed as two products of matrices,
        which is the sum of ``columns`` over them and takes about as long as a few of
        them. Any others are summed one by one.
        """
        points = self.accept_lattice(grid, lattice).grid
        (_, b), (c, _) = points.basis
        axes = points.regular_axes() if not (b or c) else None
        if axes is None or max(np.abs(at).max() for at in axes) > self.reach_arcsec:
            return super().apply(light, nodes_nm, grid, wavefront, pose, lattice)
        nodes, wavefront = self._accept(nodes_nm, grid, wavefront)
        light = as_float64(light)
        if light.shape != (nodes.size, *points.shape):
            raise ValueError(
                f"light must have shape {(nodes.size, *points.shape)}: one value "
                f"per node and point of the lattice, got {light.shape}"
            )
        shift, status = self._place(grid, pose)
        mean, draws, odds = self._drift(wavefront)

        def add_node(total, node):
            nm, values = node

            def one(draw):
                coefficients = mean + draw
                return self._extended(values, axes, coefficients, nm, grid, shift)

            each = jax.lax.map(one, jnp.asarray(draws))
            return total + jnp.einsum("d,dyx->yx", odds, each), None

        data = jax.lax.scan(add_node, jnp.zeros(grid.shape), (nodes, light))[0]
        return self._image(data, status, grid, ())

    def uniform(self, light, nodes_nm, grid, wavefront=None, pose=None) -> Image:
        """Return the image of an even sky without an edge, in closed form.

        Two copies of the pupil interfere only where the sky point is the same, so the
        wavefront cancels, and the overlap of two displaced stops is what remains.
        """
        nodes, _ = self._accept(nodes_nm, grid, wavefront)
        shift, status = self._place(grid, pose)
        copy = self.lod_arcsec(1.0) * nodes / self.period_arcsec / self.stop
        x = grid.regular_axes().x - shift[0]
        phase = two_pi * x[:, None] / self.period_arcsec

        def overlap(apart):
            touch = apart < 1
            apart = jnp.where(touch, apart, 0.0)
            area = jnp.arccos(apart) - apart * jnp.sqrt(1 - apart**2)
            return jnp.where(touch, 2 / np.pi * area, 0.0)

        passed = 3 / 8 - overlap(copy) * jnp.cos(phase) / 2
        passed = passed + overlap(2 * copy) * jnp.cos(2 * phase) / 8
        across = self.stop**2 * arcsec2rad**2 * passed @ as_float64(light)
        return self._image(jnp.broadcast_to(across, grid.shape), status, grid, ())


def _normal_rule(order: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Return points and weights that average over ``count`` standard normals."""
    z, weight = np.polynomial.hermite_e.hermegauss(order)
    weight = weight / weight.sum()
    points = np.array(list(itertools.product(z, repeat=count)))
    return points, np.array(list(itertools.product(weight, repeat=count))).prod(axis=1)


class ToySpectrograph(IndependentSpots):
    """An upright array of lenslets that each read the light at one point.

    Light of wavelength ``nm`` in the lenslet at ``p`` falls on a round Gaussian spot at
    ``magnification * p``, moved along x by ``dispersion_arcsec * log(nm / reference)``.
    The width of the spot grows with the wavelength. Everything is separable, so a frame
    is two products of matrices. A lenslet counts the density at its center times its
    area, and for light below the cutoff these add up to all of it.

    Attributes:
        band: Wavelengths that the camera accepts.
        count: Lenslets along each side.
        pitch_arcsec: Their distance on the sky.
        magnification: Distance of the spots in arcsec of the detector, over the pitch.
        dispersion_arcsec: Way of a spot along x per unit of ln(wavelength).
        spot_arcsec: Standard deviation of a spot at the middle of the band.
    """

    band: Band = eqx.field(static=True)
    count: int = eqx.field(static=True)
    pitch_arcsec: float = eqx.field(static=True)
    magnification: float = eqx.field(static=True)
    dispersion_arcsec: Array = eqx.field(converter=as_float64)
    spot_arcsec: float = eqx.field(static=True)

    def cells(self) -> PixelGrid:
        """Return the centers of the lenslets."""
        return PixelGrid.regular((self.count,) * 2, self.pitch_arcsec, "arcsec")

    def _width(self, nm):
        return self.spot_arcsec * nm / self.band.center_nm

    def largest_gap_nm(self, nm) -> Array:
        """Return the way of a spot by its own standard deviation."""
        return self._width(nm) * nm / jnp.abs(self.dispersion_arcsec)

    def check_detector(self, grid) -> None:
        """Refuse a detector that does not hold the spots. Its pixels have any size."""
        ends = np.log(np.array([self.band.low_nm, self.band.high_nm]))
        moves = self.dispersion_arcsec * (ends - np.log(self.band.center_nm))
        x, y = (self.magnification * at.ravel() for at in self.cells().coordinates())
        x, y = jnp.broadcast_arrays(x + moves[:, None], y)
        require_on_detector(x, y, 5 * self._width(self.band.high_nm), grid)

    def _spots(self, light, nm, grid) -> Image:
        """Return the spots of one wavelength."""
        data, nm = self._accept(light, nm, grid, self.band, 0.5)
        data = data * light.grid.pixel_area
        x, y = (self.magnification * at for at in light.grid.regular_axes())
        x = x + self.dispersion_arcsec * jnp.log(nm / self.band.center_nm)

        def spots(at, to):
            away = (to[:, None] - at) / self._width(nm)
            return jnp.exp(-(away**2) / 2) / (np.sqrt(two_pi) * self._width(nm))

        to_x, to_y = grid.regular_axes()
        data = jnp.einsum("yj,...ji,xi->...yx", spots(y, to_y), data, spots(x, to_x))
        # Beyond this frequency a Gaussian holds 1e-4 of its height, and beyond this
        # reach 1e-6 of its light.
        cutoff = 0.683 / self._width(self.band.low_nm)
        words = light.status.reshape(*light.status.shape[:-2], -1)
        x, y = (jnp.ravel(at) for at in jnp.meshgrid(x, y))
        reach = 5 * self._width(self.band.high_nm)
        marks = mark_spots(words, x, y, reach, grid)
        return Image(data, marks, grid, light.axes, "density", cutoff)
