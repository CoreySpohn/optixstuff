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

    The flux of a channel is a weighted sum of the spectrum over wavelength, and not its
    value at one. For a source with the flux ``f`` at ``nodes_nm``, in photons/s/m^2/nm
    at the telescope, the data expect ``responses @ f``. So a fit compares::

        expected = spectrum.responses @ f          # (n,), one per name
        misfit = factor.rows @ (expected - factor.point) - factor.rhs
        log_likelihood = factor.constant - misfit @ misfit / 2

    That is unbiased for every spectrum, however narrow its lines are against the
    channels. **Do not compare the channels with the spectrum at their middles, or with
    its mean in them:** a response reaches into the neighboring channels and is negative
    in parts, because the measurement removed the width of the spots.

    ``factor`` may name more than channels: what they share with other data, such as a
    background, stays a coordinate, so that a later fit does not count it twice. Add the
    shared value to its own entry of ``expected``.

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
        if self.responses.shape != (count, *self.nodes_nm.shape):
            raise ValueError(
                f"responses must have shape ({count}, {self.nodes_nm.size}), one row "
                f"per coordinate, got {self.responses.shape}"
            )
        if self.windows_s.shape != (count, 2):
            raise ValueError(f"windows_s must have shape ({count}, 2): start and stop")
