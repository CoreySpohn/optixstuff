"""The optics contract that a keyed observation forward reads.

An instrument package implements ``AbstractObservationOptics`` once; a fit
package renders through it. The optics hold only static data, so every record a
fit varies (a wavefront residual, a stop state, an instrument residual) arrives
as an argument of the call and is never held here.
"""

from __future__ import annotations

import abc

import equinox as eqx
import jax

from optixstuff.epoch_state import InstrumentState
from optixstuff.grids import PixelGrid
from optixstuff.placement import Outline

__all__ = ["AbstractObservationOptics"]


class AbstractObservationOptics(eqx.Module):
    """The builder protocol of one instrument's optics.

    The optics render unit-energy node images. Units and frames:
    wavelengths are in nm; source offsets are in arcsec along the detector
    x (column) and y (row) axes, measured from the optical axis and positive
    toward increasing column and row; pupil coordinates and the stop outline
    are in meters in the outline's frame; wavefronts are in nm of optical path.
    Pixel images are fractions of the entrance energy, so they carry no unit.

    Attributes:
        name: Name of the :class:`optixstuff.Instrument` configuration it serves.
        outline: The stop outline that every :class:`optixstuff.InstrumentState`
            of this instrument was made for.
        parity: Detector handedness, -1 or +1, applied to sky offsets.
        pupil_xy_m: Pupil coordinates in meters, shape ``(2, ...)``, at which the
            telescope surfaces are evaluated.
        path: Reference optical path identifier of the zero point, or ``""``.
    """

    name: eqx.AbstractVar[str]
    outline: eqx.AbstractVar[Outline]
    parity: eqx.AbstractVar[int]
    pupil_xy_m: eqx.AbstractVar[jax.Array]
    path: eqx.AbstractVar[str]

    @abc.abstractmethod
    def response_at(self, nodes_nm: jax.Array) -> jax.Array:
        """Relative response at the nodes, as the zero point was built.

        Args:
            nodes_nm: Wavelength nodes in nm, shape ``(Q,)``.

        Returns:
            Relative response, shape ``(Q,)``.
        """

    @abc.abstractmethod
    def node_fractions(
        self,
        *,
        nodes_nm: jax.Array,
        offsets_arcsec: jax.Array,
        grid: PixelGrid,
        opd_nm: jax.Array,
        si_coeffs: jax.Array,
        state: InstrumentState,
    ) -> jax.Array:
        """Unweighted fractions of entrance energy per pixel at each node.

        Images of unit entrance energy with no weight and no spectrum.

        Args:
            nodes_nm: Wavelength nodes in nm, shape ``(Q,)``.
            offsets_arcsec: Source offsets from the optical axis along detector
                x and y, in arcsec, shape ``(S, 2)``; the star is a source.
            grid: The measured pixel grid, crop-local, with the header mask
                centre.
            opd_nm: Total telescope wavefront in nm on ``pupil_xy_m``: the fixed
                baseline plus the keyed epoch residual.
            si_coeffs: Coefficients of the keyed instrument residual, shape
                ``(n,)``.
            state: The keyed stop state.

        Returns:
            Fractions of entrance energy, shape ``(S, Q, ny, nx)``.
        """

    @abc.abstractmethod
    def reference_node_fractions(
        self, *, nodes_nm: jax.Array, state: InstrumentState
    ) -> jax.Array:
        """Fraction of entrance energy that survives the lossy elements, per node.

        The fractions with the mask out, traced in the state.

        Args:
            nodes_nm: Wavelength nodes in nm, shape ``(Q,)``.
            state: The stop state of the calibration.

        Returns:
            Fractions, shape ``(Q,)``.
        """
