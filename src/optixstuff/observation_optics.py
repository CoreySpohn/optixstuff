"""The optics contract that a keyed observation forward reads.

An instrument package implements ``AbstractObservationOptics`` once; a fit
package renders through it. The optics hold only static data, so every record a
fit varies (a wavefront residual, a stop state, an instrument residual) arrives
as an argument of the call and is never held here.
"""

from __future__ import annotations

import abc
import inspect

import equinox as eqx
import jax
import numpy as np
from hwoutils.leaves import is_concrete

from optixstuff.epoch_state import InstrumentState
from optixstuff.grids import Image, Measure, PixelGrid, require_band_limit
from optixstuff.placement import Outline

__all__ = [
    "AbstractObservationOptics",
    "check_node_images",
    "check_observation_optics",
]

ORTHOGONAL_ATOL = 1e-12  # tol: algorithm, host float64 test of a declared 2 by 2 map
GRID_RTOL = 1e-9  # tol: algorithm, grids built from exact integer ratios


class AbstractObservationOptics(eqx.Module):
    """The builder protocol of one instrument's optics.

    The optics render unit-energy node images. Units and frames:
    wavelengths are in nm; source offsets are in arcsec on the entrance frame,
    the frame the optics' own transform pair starts from. They are already
    converted from the detector frame by ``entrance_from_detector``, which the
    caller applies exactly once; the optics apply no reflection of their own to
    them (a relay that reflects does so through ``entrance_from_detector``, and
    the relay's own sky parity is then the identity). If the optics' evaluator
    works on a clocked frame (a fixed detector rotation), the optics rotate the
    offsets and the registration into it themselves, so a caller never does.
    Pupil coordinates, the stop outline and the pupil grids of the wavefront
    surfaces are in meters; wavefronts are in nm of optical path. Pixel images
    are fractions of the entrance energy, so they carry no unit.

    The registration is the detector's displacement of the image, in arcsec on
    the detector axes (x along columns, y along rows), positive toward
    increasing column and row; it is not an entrance-frame offset, and it moves
    every source by the same amount on the detector.

    Attributes:
        name: Name of the :class:`optixstuff.Instrument` configuration it serves.
        outline: The stop outline that every :class:`optixstuff.InstrumentState`
            of this instrument was made for.
        parity: Detector handedness, -1 or +1, applied to sky offsets.
        pupil_xy_m: Pupil coordinates in meters, shape ``(2, ...)``, at which the
            telescope surfaces are evaluated.
        path: Reference optical path identifier of the zero point, or ``""``.
        entrance_from_detector: Static host 2 by 2 orthonormal map from detector
            offsets to entrance offsets (the relay reflection), as nested
            tuples of floats. It is not the sky parity.
        ote_weight_digest: Digest of the nominal pupil weight the telescope
            surfaces are made on; the surfaces' ``weight_digest`` must equal it.
        n_si_coeffs: Number of coefficients of the instrument residual that
            ``si_coeffs`` carries.
    """

    name: eqx.AbstractVar[str]
    outline: eqx.AbstractVar[Outline]
    parity: eqx.AbstractVar[int]
    pupil_xy_m: eqx.AbstractVar[jax.Array]
    path: eqx.AbstractVar[str]
    entrance_from_detector: eqx.AbstractVar[
        tuple[tuple[float, float], tuple[float, float]]
    ]
    ote_weight_digest: eqx.AbstractVar[str]
    n_si_coeffs: eqx.AbstractVar[int]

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
        registration_arcsec: jax.Array,
        grid: PixelGrid,
        margin_px: int,
        opd_nm: jax.Array,
        si_coeffs: jax.Array,
        state: InstrumentState,
    ) -> Image:
        """Unweighted fractions of entrance energy per cell at each node.

        Images of unit entrance energy with no weight and no spectrum, on the
        grid ``grid.refined(q, margin_px)`` for an integer ``q >= 1`` of the
        optics' choosing, so that the detector that integrates them
        (``AbstractDetector.native_rate``) finds the real field it needs beyond
        the crop.

        Args:
            nodes_nm: Wavelength nodes in nm, shape ``(Q,)``.
            offsets_arcsec: Source offsets from the optical axis on the
                entrance frame, in arcsec, shape ``(S, 2)``, already reflected
                by ``entrance_from_detector``; the star is a source.
            registration_arcsec: Detector displacement of the image, arcsec,
                shape ``(2,)`` as ``(x, y)`` on the detector axes.
            grid: The measured native pixel grid, crop-local, with the header
                mask centre.
            margin_px: Native pixels of real field to carry beyond the crop on
                every side; the detector's ``margin_px()``.
            opd_nm: Total telescope wavefront in nm on ``pupil_xy_m``: the fixed
                baseline plus the keyed epoch residual.
            si_coeffs: Coefficients of the keyed instrument residual, shape
                ``(n_si_coeffs,)``.
            state: The keyed stop state.

        Returns:
            An integral-measure :class:`optixstuff.Image` with leading axes
            ``("source", "node")``, data of shape ``(S, Q, NY, NX)``. A
            ``"band_limited"`` image declares its cutoff, the per-axis maximum
            over the nodes of the shortest wavelength's, strictly below Nyquist.
        """

    @abc.abstractmethod
    def reference_node_fractions(
        self, *, nodes_nm: jax.Array, state: InstrumentState
    ) -> jax.Array:
        """Fraction of entrance energy that survives the lossy elements, per node.

        The fractions with the mask out, traced in the state. The stops after
        the mask are expressed on the same frame as in ``node_fractions``.

        Args:
            nodes_nm: Wavelength nodes in nm, shape ``(Q,)``.
            state: The stop state of the calibration.

        Returns:
            Fractions, shape ``(Q,)``.
        """


def check_observation_optics(optics: AbstractObservationOptics) -> None:
    """Require what the forward reads from an optics, once, at assembly.

    Args:
        optics: The optics to check.

    Raises:
        TypeError: If ``optics`` is not an :class:`AbstractObservationOptics`,
            or its ``entrance_from_detector`` is traced.
        ValueError: For a parity other than -1 or +1, pupil coordinates not of
            shape ``(2, ...)``, a missing digest, a negative coefficient count,
            a non-orthonormal ``entrance_from_detector``, or a ``node_fractions``
            that takes no ``registration_arcsec`` or no ``margin_px``.
    """
    if not isinstance(optics, AbstractObservationOptics):
        raise TypeError(f"{type(optics).__name__} is not an AbstractObservationOptics")
    label = f"optics {optics.name!r}"
    if optics.parity not in (-1, 1):
        raise ValueError(f"{label}: parity must be -1 or +1, got {optics.parity!r}")
    if optics.pupil_xy_m.ndim < 2 or optics.pupil_xy_m.shape[0] != 2:
        raise ValueError(
            f"{label}: pupil_xy_m must have shape (2, ...), got "
            f"{optics.pupil_xy_m.shape}"
        )
    if not isinstance(optics.ote_weight_digest, str) or not optics.ote_weight_digest:
        raise ValueError(f"{label}: ote_weight_digest must be a non-empty string")
    count = optics.n_si_coeffs
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 0:
        raise ValueError(f"{label}: n_si_coeffs must be a non-negative integer")
    if not is_concrete(optics.entrance_from_detector):
        raise TypeError(
            f"{label}: entrance_from_detector is traced; it is static host data"
        )
    matrix = np.asarray(optics.entrance_from_detector, dtype=np.float64)
    if (
        matrix.shape != (2, 2)
        or not np.all(np.isfinite(matrix))
        or not np.allclose(matrix @ matrix.T, np.eye(2), rtol=0, atol=ORTHOGONAL_ATOL)
    ):
        raise ValueError(
            f"{label}: entrance_from_detector must be a 2 by 2 orthonormal map, "
            f"got {matrix.tolist()}"
        )
    parameters = inspect.signature(optics.node_fractions).parameters
    for name in ("registration_arcsec", "margin_px"):
        if name not in parameters:
            raise ValueError(
                f"{label}: node_fractions takes no {name}, so the "
                f"{'detector registration' if name[0] == 'r' else 'detector margin'} "
                "could not reach it"
            )


def _same_grid(a: PixelGrid, b: PixelGrid) -> bool:
    """Whether two host grids agree to the grid-ratio tolerance."""
    return (
        a.shape == b.shape
        and (a.unit, a.frame, a.orientation) == (b.unit, b.frame, b.orientation)
        and np.allclose(a.basis, b.basis, rtol=GRID_RTOL, atol=0)
        and np.allclose(
            (a.center_x, a.center_y),
            (b.center_x, b.center_y),
            rtol=GRID_RTOL,
            atol=GRID_RTOL,
        )
    )


def check_node_images(
    images: Image, *, n_sources: int, n_nodes: int, grid: PixelGrid, margin_px: int
) -> None:
    """Require the node images as the contract of ``node_fractions`` states.

    Args:
        images: What ``node_fractions`` returned.
        n_sources: Number of sources asked for.
        n_nodes: Number of nodes asked for.
        grid: The native grid passed to ``node_fractions``.
        margin_px: The margin passed to ``node_fractions``.

    Raises:
        TypeError: If ``images`` is not an :class:`optixstuff.Image`.
        ValueError: For other leading axes or measure, another source or node
            count, a grid that is not ``grid.refined(q, margin_px)`` for an
            integer ``q``, or a band-limited image with no valid cutoff.
    """
    if not isinstance(images, Image):
        raise TypeError(
            "node_fractions must return an optixstuff.Image over (source, node) so "
            f"that its grid and reconstruction survive the contraction, got "
            f"{type(images).__name__}"
        )
    if (
        images.leading_axes != ("source", "node")
        or images.measure != Measure.integral()
    ):
        raise ValueError(
            "node_fractions must return cell-integrated fractions with leading axes "
            f"('source', 'node'), got {images.leading_axes} as {images.measure}"
        )
    if images.data.shape[:2] != (n_sources, n_nodes):
        raise ValueError(
            f"node_fractions returned {images.data.shape[:2]} source and node "
            f"images for {(n_sources, n_nodes)}"
        )
    ny = grid.shape[0]
    factor, rest = divmod(images.grid.shape[0], ny + 2 * margin_px)
    ok = rest == 0 and factor >= 1
    if ok:
        ok = _same_grid(images.grid, grid.refined(factor, margin_px))
    if not ok:
        raise ValueError(
            f"the node images are on a grid of shape {images.grid.shape} that is "
            f"not the native grid {grid.shape} padded by margin_px={margin_px} and "
            "refined by an integer"
        )
    if images.reconstruction == "band_limited":
        require_band_limit(images)
