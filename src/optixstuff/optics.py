"""The contract of an optic: one linear map from sky light to the focal plane.

``AbstractOptics`` is what a detector, a camera or a fit reads, whether a table of
images, a live propagation or an instrument's own relay is behind it. ``Support``
states how much light is missing when an optic cannot place a source.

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
"""

from abc import abstractmethod

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import is_concrete
from jaxtyping import Array, ArrayLike

from optixstuff.grids import PixelGrid
from optixstuff.light import (
    SOURCE_LEFT_OUT,
    SOURCE_UNKNOWN,
    BandRule,
    Image,
    Pose,
    Wavefront,
    _as_float64,
)

__all__ = ["AbstractOptics", "Support"]


class Support(eqx.Module):
    """How much of a source's light can fall far from the source.

    For a source of unit light, the image is at most ``leak_per_arcsec2`` at every
    point farther than ``radius_arcsec`` from the place where the source belongs.
    A leak of zero is a support in the strict sense.

    An optic uses it for a source that it cannot place: inside the radius the image
    is unknown, and outside it the light is left out. What is left out of a pixel is
    then at most the source's flux times the leak times the pixel's area. Only the
    reader knows the noise, so only the reader can call that negligible.

    Attributes:
        radius_arcsec: Radius of the support in arcsec.
        leak_per_arcsec2: Largest density outside it, for unit light, at any
            wavelength and any wavefront that the optic is meant for.
    """

    radius_arcsec: Array = eqx.field(converter=_as_float64)
    leak_per_arcsec2: Array = eqx.field(converter=_as_float64)

    def __check_init__(self):
        """Refuse arrays, and values that bound nothing."""
        for name in ("radius_arcsec", "leak_per_arcsec2"):
            value = getattr(self, name)
            if value.shape != ():
                raise ValueError(f"{name} must be one number")
            if is_concrete(value) and not 0 <= float(value) < np.inf:
                raise ValueError(f"{name} must be finite and not negative")


class AbstractOptics(eqx.Module):
    """One linear map from sky light to the focal plane.

    An implementation writes ``support``, ``columns`` and ``cells``. It may override
    ``apply`` and ``uniform`` with something faster, which must give the same images.
    ``optixstuff.testing_optics.check_optics`` compares them.

    **What an optic cannot do.** It refuses, with an error, a wavefront, a pose, a
    diameter or a node that it cannot apply. Ignoring one would give the image of
    another instrument. A node is often traced, so its refusal has to work in a
    compiled function: pass a value that the image is made of through
    ``equinox.error_if``, because a check whose result is not used is compiled away.

    A source that it cannot place is not an error, because one planet beyond the data
    must not stop a map over planets. The optic then returns zeros with the words of
    :meth:`mark_source`. It moves such a source to a safe position before its
    calculation, so that the derivative stays finite. A sample of ``grid`` that its
    data do not reach carries ``PIXEL_UNKNOWN``.

    Attributes:
        support: How far the light of a source reaches, or None if the optic cannot
            say. A field or a property. One that follows from a mask that a fit or a
            design changes should be a property, so that it changes too.
    """

    support: eqx.AbstractVar[Support | None]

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
            diameter_arcsec: Diameter of a uniform disk, or None for a point.
            nodes_nm: Wavelengths in nm, shape (Q,). They may be traced.
            grid: Points on which to sample the image, in arcsec.
            wavefront: Wavefront during the exposure, or None for the optic's own.
                With a spread, the image is the average over it.
            pose: Where the detector sits, or None for no displacement. It moves the
                image and leaves the source where it is on the masks.

        Returns:
            A density per square arcsec with a cutoff that holds at every node. Its
            axes are ``("node",)``, or ``()`` for the same image at every node.
        """

    @abstractmethod
    def cells(self, grid: PixelGrid) -> PixelGrid:
        """Return the cells in which this optic wants extended light.

        Every cell counts as a point at its center. The cells should reach past
        ``grid`` by the radius of the support. A sum over cells no wider than the
        shortest wavelength over the pupil's width samples the optic well enough. The
        light may need smaller cells, and the optic cannot know that.

        Args:
            grid: Points on which the image will be sampled.

        Returns:
            A grid in arcsec, on the same axes and with the same origin.
        """

    def apply(
        self,
        light: ArrayLike,
        nodes_nm: ArrayLike,
        grid: PixelGrid,
        wavefront: Wavefront | None = None,
        pose: Pose | None = None,
    ) -> Image:
        """Return the image of a map of light, summed over the wavelengths.

        It is the sum of ``columns`` over the cells, one cell at a time, so memory
        does not grow with their number. A cell that the optic cannot place marks the
        image even when it is dark.

        The sum over wavelengths belongs to the optic, which can do it first when its
        image is the same at every node. For one image per node, map this method over
        single nodes.

        Args:
            light: Light in each cell, shape (Q, *cells(grid).shape), with the
                weights of the wavelength rule in it.
            nodes_nm: Wavelengths in nm, shape (Q,).
            grid: Points on which to sample the image, in arcsec.
            wavefront: As for :meth:`columns`.
            pose: As for :meth:`columns`.

        Returns:
            A density per square arcsec without named axes.
        """
        light, nodes_nm = _as_float64(light), _as_float64(nodes_nm)
        cells = self.cells(grid)
        if light.shape != (nodes_nm.size, *cells.shape):
            raise ValueError(
                f"light must have shape {(nodes_nm.size, *cells.shape)}: one value "
                f"per node and cell, got {light.shape}"
            )

        @jax.checkpoint
        def one_cell(offset, values):
            image = self.columns(offset, None, nodes_nm, grid, wavefront, pose)
            return image.weigh("node", values)

        def add(total, cell):
            return total + one_cell(*cell), None

        offsets = jnp.stack([jnp.ravel(axis) for axis in cells.coordinates()], axis=-1)
        values = light.reshape(nodes_nm.size, -1).T
        kind = jax.eval_shape(one_cell, offsets[0], values[0])
        dark = jax.tree.map(lambda leaf: jnp.zeros(leaf.shape, leaf.dtype), kind)
        return jax.lax.scan(add, dark, (offsets, values))[0]

    def uniform(
        self,
        light: ArrayLike,
        nodes_nm: ArrayLike,
        grid: PixelGrid,
        wavefront: Wavefront | None = None,
        pose: Pose | None = None,
    ) -> Image:
        """Return the image of a sky that is equally bright everywhere.

        It is ``apply`` of the same light in every cell, so sky outside the cells is
        missing from it. An override may include that sky.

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
        cells = self.cells(grid)
        per_cell = _as_float64(light)[:, None, None] * cells.cell_area("sr")
        per_cell = jnp.broadcast_to(per_cell, (per_cell.shape[0], *cells.shape))
        return self.apply(per_cell, nodes_nm, grid, wavefront, pose)

    def coarse(self, rule: BandRule, n: int) -> BandRule:
        """Return a rule with fewer nodes, all of which this optic can apply.

        A solver forms its preconditioner on it. An optic that has maps only at the
        nodes of the full rule overrides this with ``rule.subset(n)``.

        Args:
            rule: The full rule of the band.
            n: Number of nodes, from 1 to the size of ``rule``.

        Returns:
            The coarse rule. Never report a number computed with it.
        """
        return rule.coarse(n)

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
            Otherwise the light is left out everywhere, and unknown inside the support
            or, without a support, everywhere.
        """
        far = jnp.zeros(grid.shape, bool)
        if self.support is not None:
            center = _as_float64(offset_arcsec)
            if pose is not None:
                center = center + pose.shift_arcsec
            radius = self.support.radius_arcsec
            if diameter_arcsec is not None:
                radius = radius + _as_float64(diameter_arcsec) / 2
            x, y = grid.coordinates()
            # A position that is not a number is not far from anything.
            far = (x - center[0]) ** 2 + (y - center[1]) ** 2 > radius**2
        missing = jnp.where(far, SOURCE_LEFT_OUT, SOURCE_LEFT_OUT | SOURCE_UNKNOWN)
        return jnp.where(placed, 0, missing).astype(jnp.int32)
