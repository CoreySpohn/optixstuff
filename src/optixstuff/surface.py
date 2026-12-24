"""The wavefront surface a telescope imposes on every configuration."""

import abc

import equinox as eqx
import jax

from optixstuff.grids import PixelGrid


class AbstractSurface(eqx.Module):
    """Marker base for a wavefront surface held by a ``Telescope``.

    It requires no members: a coronagraph that consumes the surface (one with
    ``consumes_telescope_surface`` True) defines what it needs from it.
    """


class AbstractStampedOpdSurface(AbstractSurface):
    """A surface that is an optical path difference on a pupil grid, stamped.

    A reader takes ``opd()`` on ``grid``
    evaluated at the optics' pupil coordinates, with the digest of the pupil
    weight the wavefront basis was made on, so that a same-shaped surface made
    on a different pupil is refused at assembly.

    Attributes:
        grid: Pupil grid of the surface, in meters; its coordinates are the
            coordinates of the optics pupil grid.
        weight_digest: Digest of the nominal pupil weight the surface basis was
            made on. A field or a property.
    """

    grid: eqx.AbstractVar[PixelGrid]
    weight_digest: eqx.AbstractVar[str]

    @abc.abstractmethod
    def opd(self) -> jax.Array:
        """Return the optical path difference in nm on ``grid``.

        Returns:
            Array of shape ``grid.shape``.
        """
