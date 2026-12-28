"""The contract of an optic: one linear map from sky light to the focal plane.

``AbstractOptics`` is what a detector, a camera or a fit reads, whether a table of
images, a live propagation or an instrument's own relay is behind it. ``Support``
estimates how much light is missing when an optic cannot place a source.

Every optic keeps to these conventions:

- Angles are in arcsec in the detector frame, (x, y), from the optical axis. The
  axis is the zero of ``grid.coordinates()``, which need not be the array center.
- A source of unit light is one photon that arrives on the entrance pupil, per
  whatever time and bandwidth the caller counts in. An image therefore holds what
  the masks and stops let through. Mirror and filter losses are not in it.
- An image is a density per square arcsec, sampled at the centers of ``grid``, with
  a stated cutoff. The detector integrates it over pixels, never the optic.
- A wavefront coefficient is optical path in nm that adds to the phase. One that
  grows toward +x moves the image toward +x, as a source at larger x does.
- An optic can have a wavefront of its own. The one that a caller gives **adds** to it,
  mode by mode, and a mode that the caller does not name stays where it is. So a
  mirror's command and a drift may name different modes.
"""

from abc import abstractmethod
from collections.abc import Callable
from functools import partial
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.leaves import as_float64, is_concrete
from jaxtyping import Array, ArrayLike

from optixstuff.grids import PixelGrid
from optixstuff.light import (
    SOURCE_LEFT_OUT,
    SOURCE_UNKNOWN,
    BandRule,
    FocalField,
    Image,
    Lattice,
    Pose,
    Wavefront,
)
from optixstuff.placement import Placement

__all__ = ["AbstractOptics", "Support"]

_SAME_CUTOFF = 1e-12  # tol: algorithm, rounding of one cutoff worked out twice


class Support(eqx.Module):
    """The reach of a source's light, for a source that an optic cannot place.

    Inside the radius the image of such a source is unknown, and outside it the light
    is left out. **It is not a bound.** The light of a real pupil falls with the
    distance but does not end, so a reader that needs a guarantee treats everything
    that is left out as unknown.

    A value that is not finite or is negative estimates nothing. It is refused, or, in
    a compiled function, taken as infinite.

    Attributes:
        radius_arcsec: Radius in arcsec inside which nothing is said.
        basis: How the radius was chosen, for a person to read.
    """

    radius_arcsec: Array
    basis: str = eqx.field(static=True)

    def __init__(self, radius_arcsec, basis):
        """Store a radius and where it comes from.

        Args:
            radius_arcsec: Radius in arcsec.
            basis: How the radius was chosen.
        """
        if not isinstance(basis, str) or not basis.strip():
            raise ValueError("basis must say how the radius was chosen")
        self.basis = basis
        value = as_float64(radius_arcsec)
        if value.shape != ():
            raise ValueError("radius_arcsec must be one number")
        if is_concrete(value) and not 0 <= float(value) < np.inf:
            raise ValueError("radius_arcsec must be finite and not negative")
        known = (value >= 0) & (value < jnp.inf)
        self.radius_arcsec = jnp.where(known, value, jnp.inf)


class AbstractOptics(eqx.Module):
    """One linear map from sky light to the focal plane.

    An implementation writes ``support``, ``columns`` and ``lattice``. It may override
    ``apply`` and ``uniform`` with something faster, which must give the same images.
    ``optixstuff.testing_optics.check_optics`` compares them.

    **What an optic cannot do.** It refuses, with an error, a wavefront, a pose, a
    diameter or a node that it cannot apply. Ignoring one would give the image of
    another instrument. A node is often traced, so its refusal has to work in a
    compiled function. A check whose result is not used is compiled away, so go on
    with the nodes that the check returns, and make the image from them::

        nodes = eqx.error_if(nodes, ~known, "a node lies outside the band")
        field = propagate(nodes)  # or an index into maps, found from these nodes

    A source that it cannot place is not an error, because one planet beyond the data
    must not stop a map over planets. The optic then returns zeros with the words of
    :meth:`mark_source`. It moves such a source to a safe position before its
    calculation, so that the derivative stays finite. A sample of ``grid`` that its
    data do not reach carries ``PIXEL_UNKNOWN``.

    Attributes:
        diameter_m: Width of the telescope's pupil that the optic is drawn for, in m, a
            fixed number, or None for an optic that does not say. Its masks, grids and
            tables are in units of it.
        support: How far the light of a source that cannot be placed reaches.
        options: Names of the static fields that say how the light is computed, such as
            the number of wavelengths side by side, and not what the optic is. A setting
            of an observatory still holds after such a field is changed.
    """

    options: ClassVar[tuple[str, ...]] = ()
    diameter_m: eqx.AbstractVar[float | None]
    support: eqx.AbstractVar[Support]

    @abstractmethod
    def columns(
        self,
        offset_arcsec: ArrayLike,
        diameter_arcsec: ArrayLike | None,
        nodes_nm: ArrayLike,
        grid: PixelGrid,
        wavefront: Wavefront | None = None,
        pose: Pose | None = None,
    ) -> Image:
        """Return the image of one source of unit light at each wavelength.

        Map over sources with ``jax.vmap``.

        Args:
            offset_arcsec: Position (x, y) of the source, shape (2,).
            diameter_arcsec: Diameter of a star, a uniform disk, or None for a point.
                Zero is a star too: an optic with separate data for stars and for
                points tells them by None alone. It is always the diameter of the star
                in the scene, however small. An optic that draws a disk point by point
                may draw a small one as a single point. It says up to which diameter, as
                a fixed number, so that the cost is known before anything is compiled.
                It refuses a larger star, and a derivative in the diameter.
            nodes_nm: Wavelengths in nm, shape (Q,). They may be traced.
            grid: Points on which to sample the image, in arcsec.
            wavefront: What the exposure adds to the wavefront of the optic, or None.
                A mode without a name in it stays where it is. With a spread, the
                image is the average over its normal law. An optic may approximate
                that for a small spread and says how well.
            pose: Where the detector sits, or None for no displacement. It moves the
                image and leaves the source where it is on the masks.

        Returns:
            A density per square arcsec with a cutoff that holds at every node. Its
            axes are ``("node",)``, or ``()`` for the same image at every node.
        """

    def drawing(
        self,
        offset_arcsec: ArrayLike,
        diameter_arcsec: ArrayLike | None,
        grid: PixelGrid,
        wavefront: Wavefront | None = None,
        pose: Pose | None = None,
    ) -> tuple[Callable[[Array], Image], int]:
        """Return :meth:`columns` of one source as a function of the nodes alone.

        Whoever adds up many nodes a few at a time calls this once, before the loop. An
        optic overrides it to do there, and once, what no wavelength changes. A compiled
        loop on a GPU does not take that out of itself.

        Returns:
            The function, and how many nodes it takes side by side.
        """

        def draw(nodes_nm):
            return self.columns(
                offset_arcsec, diameter_arcsec, nodes_nm, grid, wavefront, pose
            )

        return draw, 1

    def focal_field(
        self,
        offset_arcsec: ArrayLike,
        diameter_arcsec: ArrayLike | None,
        nm: ArrayLike,
        grid: PixelGrid,
        wavefront: Wavefront | None = None,
        pose: Pose | None = None,
    ) -> FocalField:
        """Return one source's waves on a spectrograph entrance at one wavelength.

        Arguments follow ``columns``, with scalar ``nm``. The weighted sum of the
        squares must give that column, including its marks. Give separate
        copies for a spread. A field across several slits must retain their
        relative phase. Leave this method out for an intensity table.
        """
        raise NotImplementedError(f"{type(self).__name__} has no focal field")

    def fields(
        self,
        offset_arcsec: ArrayLike,
        diameter_arcsec: ArrayLike | None,
        nodes_nm: ArrayLike,
        grid: PixelGrid,
        wavefront: Wavefront | None = None,
        pose: Pose | None = None,
    ) -> Array:
        """Return the complex field of one source of unit light, shape (Q, C, y, x).

        These are the copies of :meth:`focal_field` at each node, each times the root
        of its weight. They do not interfere, such as points on a star or
        polarizations: the sum of their squares is what :meth:`columns` gives for the
        same arguments. It is linear in the wavefront for small steps, and
        ``optixstuff.star_field.StarField`` holds that line. A field has no status
        words, so a sample that :meth:`focal_field` marks is an error, and a spread,
        whose weights may be negative, is refused.
        """
        if wavefront is not None and wavefront.spread_nm is not None:
            raise ValueError("a field belongs to one wavefront, without a spread")
        diameter = None if diameter_arcsec is None else as_float64(diameter_arcsec)
        offset, nodes = as_float64(offset_arcsec), as_float64(nodes_nm)
        return _fields(self, offset, diameter, nodes, grid, wavefront, pose)

    def _fields(self, offset, diameter, nodes, grid, wavefront, pose) -> Array:
        def at_node(nm):
            field = self.focal_field(offset, diameter, nm, grid, wavefront, pose)
            data = eqx.error_if(
                field.data,
                jnp.any(field.status != 0),
                "the source lies too far out, the wavefront is beyond what this optic "
                "holds, or a sample of the grid is too far from the source or from the "
                "axis: the marks of columns say which",
            )
            return jnp.sqrt(field.weights)[:, None, None] * data

        return jax.lax.map(at_node, nodes)

    def point_wavefront(self, wavefront: Wavefront | None) -> Wavefront | None:
        """Return the part of a wavefront that the image of a point depends on.

        What is kept about a point, such as the light of a planet at every place, serves
        all wavefronts with the same part. This one returns all of it. An optic whose
        points do not follow the wavefront returns None.
        """
        return wavefront

    def lod_arcsec(self, wavelength_nm: float) -> float | None:
        """Return one wavelength over the diameter of the telescope, in arcsec.

        None for an optic that does not say, and where the diameter is traced. This one
        reads ``diameter_m``.
        """
        diameter = self.diameter_m
        if diameter is None or not is_concrete(diameter):
            return None
        return float(lambda_d_to_arcsec(1.0, wavelength_nm, diameter))

    @property
    def clock_rad(self) -> float:
        """Turn of the axes on which the optic draws its light, from +x toward +y.

        Whoever picks points for a field lays them along these axes, because an optic
        that carries a pupil to the image along two axes takes no others. A fixed
        number, and 0 for an optic that is drawn on the axes of the detector, as this
        one is.
        """
        return 0.0

    @property
    def varies_with_wavelength(self) -> bool:
        """Whether the image of a source changes with the wavelength.

        An optic that shows one picture for its whole band says False. No rule of a
        band is then too coarse for it.
        """
        return True

    @property
    def open_share(self) -> Array | float | None:
        """Open area of the pupil over that of a full disk of ``diameter_m``.

        This one reads ``entrance``: its light over that of its brightest sample, on a
        grid that is measured in diameters. None for an optic that has no such pupil.
        """
        entrance = getattr(self, "entrance", None)
        if entrance is None:
            return None
        power = jnp.abs(entrance.data) ** 2
        return power.sum() / power.max() * entrance.grid.step**2 / (np.pi / 4)

    def open_area_m2(self) -> float | None:
        """Return the open area of the pupil that light enters, in m^2.

        It is :attr:`open_share` of a disk that is ``diameter_m`` wide. None for an
        optic that has no such pupil, and where the pupil is traced.
        """
        share = self.open_share
        if share is None or self.diameter_m is None or not is_concrete(share):
            return None
        return float(share) * np.pi / 4 * self.diameter_m**2

    def pupil_axes_m(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the places in meters of the columns and rows of the entrance pupil.

        All optics of a telescope draw its pupil the same way up. An optic without
        :meth:`pupil_response` leaves this out too. Only errors that nobody names need
        it (:class:`~optixstuff.wavefront_error.WavefrontError`).
        """
        raise NotImplementedError(f"{type(self).__name__} has no pupil")

    def pupil_response(
        self,
        nodes_nm: ArrayLike,
        grid: PixelGrid,
        rows: ArrayLike,
        columns: ArrayLike,
        wavefront: Wavefront | None = None,
        pose: Pose | None = None,
        offset_arcsec: ArrayLike = (0.0, 0.0),
    ) -> Array:
        """Return how the star's field in some pixels answers to errors on the pupil.

        An optic may leave this out, and then refuses. It is the transpose of the optic:
        one row for each pixel, exact for small errors of any kind. An error that is the
        same all over the pupil changes nothing that a camera sees, and is taken out.

        Args:
            nodes_nm: Wavelengths, shape ``(Q,)``.
            grid: Grid of the detector.
            rows: Rows of ``J`` pixels of it.
            columns: Their columns.
            wavefront: What is added to the optic's own wavefront, without a spread.
            pose: Where the detector sits, or None.
            offset_arcsec: Place of the star on the axes of the detector.

        Returns:
            The change of the field of :meth:`fields` for a relative error of one of the
            entrance field in one sample of the pupil, shape ``(Q, C, J, ny, nx)``.
        """
        raise NotImplementedError(
            f"{type(self).__name__} cannot carry errors of the pupil to the image. "
            "Take an optic that propagates the field"
        )

    def with_errors(
        self, path_nm: ArrayLike, log_amplitude: ArrayLike
    ) -> "AbstractOptics":
        """Return the same optic with errors of the field on its entrance pupil.

        An optic without :meth:`pupil_response` leaves this out too, and then refuses.
        No approximation is made: the errors pass mask and stops as those of a
        telescope do. They move light on the pupil and add none.

        Args:
            path_nm: Optical path to add at each sample of the pupil, ``(ny, nx)``, on
                the places of :meth:`pupil_axes_m`.
            log_amplitude: Logarithm of the factor on the amplitude there.
        """
        raise NotImplementedError(
            f"{type(self).__name__} cannot take errors on its pupil. Take an optic "
            "that propagates the field"
        )

    def without_mask(self) -> "AbstractOptics":
        """Return the same optic with its focal mask taken out, stops left in.

        An optic may leave this out, and then refuses. It says what a contrast is
        counted from: the peak of the star's image through this optic.
        """
        raise NotImplementedError(
            f"{type(self).__name__} cannot take its mask out, which the light of "
            "errors that nobody names is counted from"
        )

    def passed_share(self, stop: Placement) -> Array:
        """Return the share of the light on the pupil that passes the stops, mask out.

        A count rate that was measured on a standard star holds this share: the star
        stood beside the mask, and its light went through the pupil stop. Its light came
        from the same mirror as that of every other star, so the share is that of the
        mirror as it is now, with whatever a fit has done to it. The stop is moved from
        one visit to the next, so its place at the measurement has to be given.

        An optic may leave this out, and then refuses.

        Args:
            stop: Where the stop stood.

        Returns:
            The share, at the middle of the band.
        """
        raise NotImplementedError(
            f"{type(self).__name__} cannot say what its stop passes. Give the share of "
            "the light at the calibration as a number"
        )

    @abstractmethod
    def lattice(self, grid: PixelGrid) -> Lattice:
        """Return the points on which this optic takes extended light.

        Behind a pupil of width D the response to the sky holds nothing finer than one
        cycle per lambda/D, so light on points closer than half of the shortest wave
        holds all that reaches the image. Whoever has light at other places puts it on
        the points with :meth:`~optixstuff.light.Lattice.deposit` or
        :meth:`~optixstuff.light.Lattice.deposit_cells`. The lattice is worked out from
        the optic, its band and ``grid``, and nobody types it.

        Args:
            grid: Points on which the image will be sampled.

        Returns:
            A lattice in arcsec, from the optical axis. Its ``cutoff`` is that of the
            optic at the blue edge of the band, and its room is that of
            :meth:`~optixstuff.light.Lattice.room_for`, where the optic has data that
            far. A table takes all that it has. For the light from beyond the room see
            :class:`~optixstuff.far_sky.FarSky`.
        """

    def far_transmission(self, x_arcsec: ArrayLike, y_arcsec: ArrayLike) -> Array:
        """Return how much light the masks let through from far sources, in any unit.

        It says which places on the sky beyond the points of :meth:`lattice` count for
        the light that reaches the image from there. A mask works near the axis, and one
        everywhere is right for it. An optic whose mask goes on over the sky says how.

        Args:
            x_arcsec: Places on the sky along x, of any shape.
            y_arcsec: The same along y.
        """
        return jnp.ones(jnp.broadcast_shapes(jnp.shape(x_arcsec), jnp.shape(y_arcsec)))

    def accept_lattice(
        self, grid: PixelGrid, lattice: Lattice | None = None
    ) -> Lattice:
        """Return the lattice that ``apply`` takes the light on, or refuse one.

        Points that were laid for a coarser optic cannot hold what this one sees, so a
        lattice with a lower cutoff than :meth:`lattice` states is refused.

        Args:
            grid: Points on which the image will be sampled.
            lattice: The lattice of the light, or None for the optic's own.

        Returns:
            The lattice.

        Raises:
            ValueError: If the cutoff of the lattice is below that of the optic.
        """
        own = self.lattice(grid)
        if lattice is None:
            return own
        if lattice.cutoff < own.cutoff * (1 - _SAME_CUTOFF):
            raise ValueError(
                f"the lattice holds responses up to {lattice.cutoff:.6g} cycles per "
                f"arcsec, and this optic reaches {own.cutoff:.6g}: take the lattice "
                "of this optic"
            )
        return lattice

    def apply(
        self,
        light: ArrayLike,
        nodes_nm: ArrayLike,
        grid: PixelGrid,
        wavefront: Wavefront | None = None,
        pose: Pose | None = None,
        lattice: Lattice | None = None,
    ) -> Image:
        """Return the image of light on a lattice, summed over the wavelengths.

        It is the sum of ``columns`` over the points, one at a time, so memory does not
        grow with their number and time does. A point that the optic cannot place marks
        the image even when it is dark. The light on a point can be negative. An
        override that is made for its own lattice hands all others to this method.

        The sum over wavelengths belongs to the optic, which can do it first when its
        image is the same at every node. A detector whose response depends on the
        wavelength, and a spectrograph, need one image per node. They map this method,
        or :meth:`uniform`, over single nodes, and name the axis before they sum::

            def one(light, nm):
                return optics.apply(light[None], nm[None], grid)

            images = jax.lax.map(lambda node: one(*node), (light, nodes_nm))
            images = dataclasses.replace(images, axes=("node",))

        Args:
            light: Light on each point, shape ``(Q, *lattice.grid.shape)``, with the
                weights of the wavelength rule in it.
            nodes_nm: Wavelengths in nm, shape (Q,).
            grid: Points on which to sample the image, in arcsec.
            wavefront: As for :meth:`columns`.
            pose: As for :meth:`columns`.
            lattice: The lattice that the light is on. None means
                ``self.lattice(grid)``.

        Returns:
            A density per square arcsec without named axes.
        """
        points = self.accept_lattice(grid, lattice).grid
        light, nodes_nm = as_float64(light), as_float64(nodes_nm)
        if light.shape != (nodes_nm.size, *points.shape):
            raise ValueError(
                f"light must have shape {(nodes_nm.size, *points.shape)}: one value "
                f"per node and point of the lattice, got {light.shape}"
            )
        return _sum_points(self, light, nodes_nm, points, grid, wavefront, pose)

    def _sum_points(self, light, nodes_nm, points, grid, wavefront, pose) -> Image:
        def columns(offset, nodes):
            return self.columns(offset, None, nodes, grid, wavefront, pose)

        offsets = jnp.stack([jnp.ravel(axis) for axis in points.coordinates()], axis=-1)
        # Node by node, whatever depends on the wavelength alone is worked out once per
        # node and not at every point. One pass serves an image that is always the same.
        kind = jax.eval_shape(columns, offsets[0], nodes_nm)
        together = 1 if "node" in kind.axes else nodes_nm.size

        # A scan needs no barrier against merging, and one would undo the sharing above.
        @partial(jax.checkpoint, prevent_cse=False)
        def one_point(offset, nodes, values):
            return columns(offset, nodes).weigh("node", values)

        def add_nodes(total, part):
            nodes, values = part

            def add_point(total, point):
                offset, values = point
                return total + one_point(offset, nodes, values), None

            return jax.lax.scan(add_point, total, (offsets, values.T))[0], None

        nodes = nodes_nm.reshape(-1, together)
        values = light.reshape(-1, together, len(offsets))
        kind = jax.eval_shape(one_point, offsets[0], nodes[0], values[0, :, 0])
        dark = jax.tree.map(lambda leaf: jnp.zeros(leaf.shape, leaf.dtype), kind)
        return jax.lax.scan(add_nodes, dark, (nodes, values))[0]

    def uniform(
        self,
        light: ArrayLike,
        nodes_nm: ArrayLike,
        grid: PixelGrid,
        wavefront: Wavefront | None = None,
        pose: Pose | None = None,
    ) -> Image:
        """Return the image of a sky that is equally bright everywhere.

        It is ``apply`` of the same light on every point of the lattice, so sky outside
        the points is missing from it. An override may include that sky.

        Args:
            light: Light per steradian, shape (Q,), with the weights of the wavelength
                rule in it.
            nodes_nm: Wavelengths in nm, shape (Q,).
            grid: Points on which to sample the image, in arcsec.
            wavefront: As for :meth:`columns`.
            pose: As for :meth:`columns`.

        Returns:
            A density per square arcsec without named axes.
        """
        lattice = self.lattice(grid)
        points = lattice.grid
        each = as_float64(light)[:, None, None] * points.cell_area("sr")
        each = jnp.broadcast_to(each, (each.shape[0], *points.shape))
        return self.apply(each, nodes_nm, grid, wavefront, pose, lattice)

    def apply_together(
        self,
        light: ArrayLike,
        even: ArrayLike,
        nodes_nm: ArrayLike,
        grid: PixelGrid,
        wavefront: Wavefront | None = None,
        pose: Pose | None = None,
        lattice: Lattice | None = None,
    ) -> tuple[Image, Image]:
        """Return the images of some maps of light and of some even skies.

        They are those of :meth:`apply` and :meth:`uniform`. An optic in which these
        share their work overrides this.

        Args:
            light: Maps of light, shape ``(L, Q, *lattice.grid.shape)``, each as for
                :meth:`apply`.
            even: Light per steradian, shape (E, Q), each as for :meth:`uniform`.
            nodes_nm: Wavelengths in nm, shape (Q,).
            grid: Points on which to sample the images, in arcsec.
            wavefront: As for :meth:`columns`.
            pose: As for :meth:`columns`.
            lattice: The lattice that the maps are on, as for :meth:`apply`.

        Returns:
            The L images of the maps and the E images of the even skies, stacked.
        """
        rest = grid, wavefront, pose
        return (
            jax.vmap(lambda one: self.apply(one, nodes_nm, *rest, lattice))(light),
            jax.vmap(lambda one: self.uniform(one, nodes_nm, *rest))(even),
        )

    def coarse(self, rule: BandRule, n: int) -> BandRule:
        """Return a rule with fewer nodes, all of which this optic can apply.

        A solver forms its preconditioner on it: the sky is cheap and stays on the full
        rule, and only the optics run on the few nodes::

            few = optics.coarse(rule, n)
            light = few.condense(flux * passband.response)  # (Q, ...) to (n, ...)
            columns = optics.columns(offset, None, few.nodes_nm, grid)
            image = columns.weigh("node", few.weights_nm * light)

        An optic that has maps only at the nodes of the full rule overrides this with
        ``rule.subset(n)``.

        Args:
            rule: The full rule of the band.
            n: Number of nodes, from 1 to the size of ``rule``.

        Returns:
            The coarse rule. Never report a number computed with it.
        """
        return rule.coarse(n)

    def quick(self) -> "AbstractOptics":
        """Return the optic for light that only steers, such as a product of a solve.

        One that propagates does it in 32 bits. Its rounding is a share of the light of
        the star, also in a dark hole. A solver that takes its values and slopes from
        the optic itself ends at the same place with either. By default an optic returns
        itself, so one that holds another optic has to hand this on.

        Returns:
            An optic of the same kind. Never report a number computed with it.
        """
        return self

    def mark_source(
        self,
        placed: ArrayLike,
        offset_arcsec: ArrayLike,
        diameter_arcsec: ArrayLike | None,
        grid: PixelGrid,
        pose: Pose | None = None,
    ) -> Array:
        """Return the status words that one source gives the samples of an image.

        Args:
            placed: Whether the optic can place the source. Scalar, may be traced.
            offset_arcsec: Position (x, y) of the source, shape (2,).
            diameter_arcsec: Diameter of the source, or None for a point.
            grid: Points on which the image is sampled.
            pose: Where the detector sits, or None.

        Returns:
            Words of shape ``grid.shape``. They are zero for a source that is placed.
            Otherwise the light is left out everywhere, and unknown inside the support.
        """
        center = as_float64(offset_arcsec)
        if pose is not None:
            center = center + pose.shift_arcsec
        radius = self.support.radius_arcsec
        if diameter_arcsec is not None:
            radius = radius + as_float64(diameter_arcsec) / 2
        x, y = grid.coordinates()
        far = jnp.hypot(x - center[0], y - center[1]) > radius
        # Nobody knows how far away a position is that is not finite.
        far = far & jnp.all(jnp.isfinite(center))
        missing = jnp.where(far, SOURCE_LEFT_OUT, SOURCE_LEFT_OUT | SOURCE_UNKNOWN)
        return jnp.where(placed, 0, missing).astype(jnp.int32)


# A loop with a function made inside of the call is a new program at each call by hand.
# Inside of another program nothing changes.
_sum_points = eqx.filter_jit(AbstractOptics._sum_points, inline=jax.Inline.JAX_EARLY)
_fields = eqx.filter_jit(AbstractOptics._fields)
