"""The wavefront surface a telescope imposes on every configuration."""

import equinox as eqx


class AbstractSurface(eqx.Module):
    """Marker base for a wavefront surface held by a ``Telescope``.

    It requires no members: a coronagraph that consumes the surface (one with
    ``consumes_telescope_surface`` True) defines what it needs from it.
    """
