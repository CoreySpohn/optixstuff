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

    The keyed observation forward reads such a surface: ``opd()`` on ``grid``
    evaluated at the optics' pupil coordinates, with the digest of the pupil
    weight the wavefront basis was made on, so that a same-shaped surface made
    on a different pupil is refused at assembly (``surface_stamp``).

    Attributes:
        grid: Pupil grid of the surface, in meters; its coordinates are the
            ``pupil_xy_m`` of the optics that evaluate it. A field or a property.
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


def surface_stamp(what: str, surface: object) -> str:
    """Return the weight digest of a surface the keyed forward can read.

    Args:
        what: Name of the holder, for the messages.
        surface: The surface to check.

    Returns:
        The surface's ``weight_digest``.

    Raises:
        TypeError: If the surface is not an ``AbstractStampedOpdSurface``.
        ValueError: If its grid is not in meters or its digest is empty.
    """
    if not isinstance(surface, AbstractStampedOpdSurface):
        raise TypeError(
            f"{what} holds a {type(surface).__name__}, which is not an "
            "AbstractStampedOpdSurface: the keyed forward reads opd() on a "
            "pupil grid in meters and a weight_digest"
        )
    if surface.grid.unit != "meter":
        raise ValueError(
            f"{what}: the pupil grid is in {surface.grid.unit!r}, not meters"
        )
    if not surface.weight_digest:
        raise ValueError(f"{what}: the surface carries no weight stamp")
    return surface.weight_digest
