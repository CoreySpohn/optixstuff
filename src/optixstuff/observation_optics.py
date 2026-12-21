"""The optics contract that a keyed observation forward reads.

An instrument package implements ``AbstractObservationOptics`` once; a fit
package renders through it. The optics hold only static data, so every record a
fit varies (a wavefront residual, a stop state, an instrument residual) arrives
as an argument of the call and is never held here.
"""

from __future__ import annotations

import abc
from typing import ClassVar, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.provenance import stamp_tree

from optixstuff.epoch_state import InstrumentState
from optixstuff.grids import Image, Measure, PixelGrid, require_band_limit
from optixstuff.placement import Outline

__all__ = [
    "AbstractObservationOptics",
    "check_node_images",
    "is_refined_with_margin",
]


class AbstractObservationOptics(eqx.Module):
    """The builder protocol of one instrument's optics.

    The optics render unit-energy node images. Units and frames:
    wavelengths are in nm; source offsets (``offsets_arcsec``) are in arcsec on
    the detector frame, as the exposure produces them with the instrument's
    parity. The optics own every map from there to their evaluator's frame (a
    relay reflection, a fixed detector rotation) and apply it once; a caller
    never does.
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
        parity: Detector handedness, -1 or +1, applied to sky offsets. Checked
            at construction (invariant: a literal cannot be enforced by the type).
        pupil_grid: Metric sampling geometry of the telescope surfaces.
        pupil_xy_m: Legacy coordinates for implementations awaiting migration.
        path: Reference optical path identifier of the zero point, or ``""``.
        ote_weight_digest: Digest of the nominal pupil weight the telescope
            surfaces are made on; the surfaces' ``weight_digest`` must equal it.
        n_si_coeffs: Number of low-order coefficients of the instrument residual
            that ``si_coeffs`` carries.
        n_si_drift_coeffs: Number of retained white coordinates of the instrument's
            coloured drift map that ``si_drift_coeffs`` carries (zero for none).
        placement_qualified: Names from ``optixstuff.placement.COORDINATES``,
            plus ``"edge_offset"``, that the optics' stop renderer has passed
            an off-nominal reference test for. A fit frees only these.
    """

    name: eqx.AbstractVar[str]
    outline: eqx.AbstractVar[Outline]
    parity: eqx.AbstractVar[Literal[-1, 1]]
    pupil_grid: ClassVar[PixelGrid | None] = None
    pupil_xy_m: ClassVar[jax.Array]
    path: eqx.AbstractVar[str]
    ote_weight_digest: eqx.AbstractVar[str]
    n_si_coeffs: eqx.AbstractVar[int]
    n_si_drift_coeffs: eqx.AbstractVar[int]
    placement_qualified: eqx.AbstractVar[tuple[str, ...]]

    def __check_init__(self):
        """Require what the forward reads from the optics, once, at construction.

        Raises:
            ValueError: For a parity other than -1 or +1, pupil coordinates not
                of shape ``(2, ...)``, a missing digest or a negative
                coefficient count (all invariant: values the types cannot
                bound).
        """
        label = f"optics {self.name!r}"
        if self.parity not in (-1, 1):
            raise ValueError(f"{label}: parity must be -1 or +1, got {self.parity!r}")
        if self.pupil_grid is not None:
            if self.pupil_grid.unit != "meter":
                raise ValueError(f"{label}: pupil_grid must be in meters")
            if "pupil_xy_m" in vars(self):
                raise ValueError("supply only pupil_grid, not duplicate pupil_xy_m")
        elif not hasattr(self, "pupil_xy_m"):
            raise ValueError(f"{label}: a metric pupil_grid is required")
        elif self.pupil_xy_m.ndim < 2 or self.pupil_xy_m.shape[0] != 2:
            raise ValueError(
                f"{label}: pupil_xy_m must have shape (2, ...), got "
                f"{self.pupil_xy_m.shape}"
            )
        if not isinstance(self.ote_weight_digest, str) or not self.ote_weight_digest:
            raise ValueError(f"{label}: ote_weight_digest must be a non-empty string")
        for member in ("n_si_coeffs", "n_si_drift_coeffs"):
            count = getattr(self, member)
            if (
                isinstance(count, bool)
                or not isinstance(count, (int, np.integer))
                or count < 0
            ):
                raise ValueError(f"{label}: {member} must be a non-negative integer")

    def __getattr__(self, name):
        """Use pupil_grid.coordinates() in place of pupil_xy_m.

        Args:
            name: Legacy attribute name.

        Returns:
            Pupil coordinates in meters.
        """
        if name == "pupil_xy_m" and self.pupil_grid is not None:
            return jnp.stack(self.pupil_grid.coordinates())
        raise AttributeError(name)

    @property
    def hardware_stamp(self) -> str:
        """Path stamp for ZeroPoint.build and check_zero_point on metric optics."""
        if self.pupil_grid is None:
            raise ValueError("rebuild optics with a metric pupil_grid before stamping")
        return stamp_tree(
            (self.path, self.pupil_grid, self.ote_weight_digest),
            label="optics",
            coverage="full",
        )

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
        si_drift_coeffs: jax.Array,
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
                detector frame, in arcsec, shape ``(S, 2)``; the star is a
                source.
            registration_arcsec: Detector displacement of the image, arcsec,
                shape ``(2,)`` as ``(x, y)`` on the detector axes.
            grid: The measured native pixel grid, crop-local, with the header
                mask centre.
            margin_px: Native pixels of real field to carry beyond the crop on
                every side; the detector's ``margin_px()``.
            opd_nm: Total telescope wavefront in nm on ``pupil_xy_m``: the fixed
                baseline plus the keyed epoch residual.
            si_coeffs: Low-order coefficients of the keyed instrument residual,
                shape ``(n_si_coeffs,)``.
            si_drift_coeffs: Retained white coordinates of the keyed instrument
                drift map, shape ``(n_si_drift_coeffs,)``.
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


def is_refined_with_margin(fine: PixelGrid, grid: PixelGrid, margin_px: int) -> bool:
    """Use fine.is_refinement_of(grid, margin=margin_px).

    Args:
        fine: Candidate fine grid.
        grid: Native detector grid.
        margin_px: Padding on each side in native pixels.

    Returns:
        Whether the padded grid matches the fine grid after subdivision.
    """
    return fine.is_refinement_of(grid, margin=margin_px)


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
    if not images.grid.is_refinement_of(grid, margin=margin_px):
        raise ValueError(
            f"the node images are on a grid of shape {images.grid.shape} that is "
            f"not the native grid {grid.shape} padded by margin_px={margin_px} and "
            "refined by an integer"
        )
    if images.reconstruction == "band_limited":
        require_band_limit(images)
