"""The sky beyond the points on which an optic takes extended light.

An optic takes light from a square of the sky, the room of its lattice. The wings of an
image fall as the third power of the distance, so an even sky beyond a square of half
width R still gives a share of about ``0.2 / R`` of the light in its middle, with R in
lambda/D of the stop: two percent at 10 and 0.6 percent at 30. No square is wide enough
to leave it out.

What lies out there is smooth in nearly every sky, and its image is known: an optic
draws an even sky without an edge (``AbstractOptics.uniform``). Less the image of an
even sky on the same points, that is what an even sky beyond the room gives, exactly.
:class:`FarSky` says how bright the real one is out there, as each pixel sees it::

    far = FarSky(lattice, lod_arcsec)
    radiance = ...  # of the sky at far.places(), shape (Q, M)
    mean, doubt = far.seen_from(grid, radiance)
    rest = optics.uniform(even, nodes_nm, grid) - optics.apply(even_on_points, ...)
    image = optics.apply(light_on_points, ...) + mean / even * rest

"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.map_coordinates import map_coordinates
from jaxtyping import Array, ArrayLike

from optixstuff.grids import PixelGrid
from optixstuff.light import Lattice

__all__ = ["FarSky"]

_FIRST_SHELL_LOD = 0.42
_GROWTH = 1.15
_SHELLS = 34
_ALONG_LOD = 1.0
_APART_LOD = 2.0
_RINGS = (0.5, 0.7, 0.9)
"""The shells of points and the places that see them, in lambda/D, and the rings of an
image, in rings per lambda/D. The shells reach 320 lambda/D past the room."""


class FarSky(eqx.Module):
    """Points on the sky beyond the room of a lattice, and what a pixel sees of them.

    The points lie on square shells around the room, each a little wider than the one
    before. A point weighs its area over the third power of its distance from a pixel,
    which is how the wings of a pupil with an edge fall.

    **How wrong the mean can be.** The wings are rings of light and dark around the
    pixel. Where the sky is smooth over a ring they average out, and at the end of the
    room, at a clump or at a narrow belt they do not. So what the sky has above its mean
    is summed once more with the waves of such rings, for stops of 0.5 to 0.9 of the
    pupil. Twice the largest sum is the doubt. It vanishes for an even sky. Behind a
    round stop it was above the error, or the error was below 2e-3 of the light, for
    dust that falls with the distance and for belts and clumps 1 to 4 lambda/D wide.

    Attributes:
        lattice: The points on which the optic takes light. The sky here begins where
            its room ends.
        lod_arcsec: The longest wavelength over the diameter of the pupil, in arcsec.
    """

    lattice: Lattice
    lod_arcsec: float = eqx.field(static=True, converter=float)

    def _shells(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the points (x, y) and the area that each stands for."""
        room, first = self.lattice.room_arcsec, _FIRST_SHELL_LOD * self.lod_arcsec
        ends = room + first * (_GROWTH ** np.arange(_SHELLS + 1) - 1) / (_GROWTH - 1)
        count = 2 * math.ceil(room / (_ALONG_LOD * self.lod_arcsec))
        along = (np.arange(count) + 0.5) / count * 2 - 1
        middle, width = (ends[1:] + ends[:-1]) / 2, np.diff(ends)
        out = np.repeat(middle, count)
        side = np.outer(middle, along).ravel()
        area = np.repeat(middle * width * 2 / count, count)
        sides = [(out, side), (-side, out), (-out, -side), (side, -out)]
        points = np.concatenate([np.stack(one, axis=-1) for one in sides])
        # The room lies about the middle of the points of the lattice, on their axes.
        of = self.lattice.grid
        basis, (ny, nx) = np.asarray(of.basis), of.shape
        middle = basis @ [(nx - 1) / 2 - of.center_x, (ny - 1) / 2 - of.center_y]
        turned = points @ (basis / np.hypot(*basis)).T
        return turned + middle, np.tile(area, 4)

    def places(self) -> tuple[np.ndarray, np.ndarray]:
        """Return x and y of the points in arcsec from the optical axis, shape (M,)."""
        x, y = self._shells()[0].T
        return x, y

    def seen_from(
        self,
        grid: PixelGrid,
        radiance: ArrayLike,
        passes: ArrayLike = 1.0,
        shift_arcsec: ArrayLike = (0.0, 0.0),
    ) -> tuple[Array, Array]:
        """Return how bright the sky beyond the room is, as each sample sees it.

        Args:
            grid: Samples of the image, in arcsec.
            radiance: Brightness of the sky at :meth:`places`, shape (Q, M).
            passes: How much of the light of each point the masks of the optic let
                through, up to a factor: ``optics.far_transmission(x, y)``.
            shift_arcsec: What the image is displaced by on the grid, (x, y).

        Returns:
            The mean and its doubt, each of shape ``(Q, *grid.shape)``. A sample closer
            to the end of the room than one lambda/D sees the sky beyond through the
            core of its image and not through the wings, and neither number holds there.
            Both are zero when the mask blocks all the far light.
        """
        at, area = self._shells()
        radiance, area = jnp.asarray(radiance), jnp.asarray(area) * passes
        # The mean is as smooth as the distance to the room is long: few places do.
        (ny, nx), steps = grid.shape, np.hypot(*np.asarray(grid.basis))
        few = [
            max(4, math.ceil(n * step / (_APART_LOD * self.lod_arcsec))) + 1
            for n, step in zip((ny, nx), steps[::-1], strict=True)
        ]
        # One place more on each side, for a cubic between them.
        rows, columns = (
            (jnp.arange(-1, count + 1) * (n - 1) / (count - 1))
            for n, count in zip((ny, nx), few, strict=True)
        )
        x, y = grid.pixel_to_unit(columns, rows[:, None])
        x, y = (jnp.ravel(a - s) for a, s in zip((x, y), shift_arcsec, strict=True))

        def one(place):
            square = (at[:, 0] - place[0]) ** 2 + (at[:, 1] - place[1]) ** 2
            weight = area * (square + self.lod_arcsec**2) ** -1.5
            total = jnp.sum(weight)
            weight = weight / jnp.where(total == 0, 1.0, total)
            mean = radiance @ weight
            uneven = (radiance - mean[:, None]) * weight
            turn = 2j * jnp.pi * jnp.sqrt(square) / self.lod_arcsec
            waves = jnp.stack([jnp.exp(turn * rings) for rings in _RINGS], axis=-1)
            return mean, 2 * jnp.max(jnp.abs(uneven @ waves), axis=-1)

        values = jax.lax.map(one, (x, y))
        i, j = (
            jnp.arange(n) * (count - 1) / (n - 1) + 1 if n > 1 else jnp.ones(1)
            for n, count in zip((ny, nx), few, strict=True)
        )
        where = jnp.broadcast_arrays(i[:, None], j)

        def between(few_values):
            field = few_values.reshape(len(rows), len(columns))
            return map_coordinates(field, where, order=3, mode="nearest")

        mean, doubt = (jax.vmap(between, 1)(one) for one in values)
        return mean, jnp.maximum(doubt, 0.0)
