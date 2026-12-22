"""A measured spectrum: what data say about a source, channel by channel.

``Spectrum`` holds what a fit of an atmosphere needs and nothing of how it was measured,
so a lenslet spectrograph, a slit and a set of filters all give one. Photometry is a
spectrum with few channels.
"""

import equinox as eqx
from hwoutils.leaves import as_float_leaf
from jaxtyping import Array
from priorities import Factor

__all__ = ["Spectrum"]


class Spectrum(eqx.Module):
    """Fluxes in channels with everything that their errors share.

    **Do not compare a channel with the mean of a model in it.** A channel is a weighted
    sum of the spectrum that reaches into its neighbors and is negative in parts,
    because the measurement removed the width of the spots. Where the spectrum is flat
    the two agree. A line of 4.7 nm that takes 80 percent of the light, seen in channels
    of 13 nm, lifts the channel next to it by 7 percent of the continuum. More light
    makes the error bars smaller, and this difference stays.

    For a source with the flux ``f`` at ``nodes_nm``, in photons/s/m^2/nm at the
    telescope, the data expect ``responses @ f``. So a fit compares::

        expected = spectrum.responses @ f          # (n,), one per name
        misfit = factor.rows @ (expected - factor.point) - factor.rhs
        log_likelihood = factor.constant - misfit @ misfit / 2

    That is unbiased for every spectrum, however narrow its lines are against the
    channels.

    ``factor`` may name more than channels: what they share with other data, such as a
    background, stays a coordinate, so that a later fit does not count it twice. **It
    counts from the value that the law of the measurement held**, and not from zero. For
    a background that the law had at 1 and the fit has at 1.1, add 0.1 to its own entry
    of ``expected``.

    For a plot, ``factor.gaussian()`` has the fluxes and a root of their covariance.
    Neighboring channels are correlated, so error bars alone do not say what it holds.

    Attributes:
        factor: What the data say about the channels, and about shared unknowns.
        responses: Weight of each node in each coordinate of the factor, shape (n, Q).
        nodes_nm: Wavelengths of the responses in nm, shape (Q,).
        windows_s: Start and stop of the light of each coordinate, in seconds from the
            epoch of the scene, shape (n, 2). A planet changes between visits.
        parents: Identities of the exposures that it was measured from. Two spectra
            with a parent in common are not independent.
    """

    factor: Factor
    responses: Array = eqx.field(converter=as_float_leaf)
    nodes_nm: Array = eqx.field(converter=as_float_leaf)
    windows_s: Array = eqx.field(converter=as_float_leaf)
    parents: tuple[str, ...] = eqx.field(static=True, converter=tuple)

    def __check_init__(self):
        """Refuse arrays that do not belong to the coordinates of the factor."""
        count = len(self.factor.names)
        nodes = self.nodes_nm
        if nodes.ndim != 1 or self.responses.shape != (count, nodes.size):
            raise ValueError(
                "nodes_nm must have one axis (Q,), and responses one row of that "
                f"length per coordinate, ({count}, Q): got {nodes.shape} and "
                f"{self.responses.shape}"
            )
        if self.windows_s.shape != (count, 2):
            raise ValueError(f"windows_s must have shape ({count}, 2): start and stop")
