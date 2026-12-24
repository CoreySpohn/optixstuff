"""optixstuff -- The contract of optics, grids, bands and plans of the HWO suite."""

from optixstuff._version import __version__
from optixstuff.apertures import ApertureWeights, Circular
from optixstuff.disperser import LensletDisperser
from optixstuff.exposure import FramePlan, Pointing, frames_for_time
from optixstuff.focal_response import FocalResponse
from optixstuff.grids import (
    GridRelation,
    Image,
    Measure,
    PixelGrid,
    SkyOrientation,
    can_reconstruct,
    require_band_limit,
)
from optixstuff.linear_remainder import (
    LinearRemainder,
    l2_norm,
)
from optixstuff.optical_elements import (
    AbstractOpticalElement,
    ConstantThroughput,
    TransmissiveElement,
)
from optixstuff.placement import (
    Arc,
    Outline,
    Placement,
    Segment,
)
from optixstuff.psflet_pack import (
    TEMPLATE_ORIGIN,
    PsfletPack,
    load_psflet_pack,
    save_psflet_pack,
)
from optixstuff.pupil import AbstractPupil, SegmentedPupil, SimplePupil
from optixstuff.spectral import (
    Band,
    ProductKey,
    Quadrature,
    Reduction,
    Resolution,
    SpectralResponse,
    SpectralRow,
    gauss_legendre_cells,
    same_wavelength,
    within_band,
)
from optixstuff.warm_surface import WarmSurface

__all__ = [
    "TEMPLATE_ORIGIN",
    "AbstractOpticalElement",
    "AbstractPupil",
    "ApertureWeights",
    "Arc",
    "Band",
    "Circular",
    "ConstantThroughput",
    "FocalResponse",
    "FramePlan",
    "GridRelation",
    "Image",
    "LensletDisperser",
    "LinearRemainder",
    "Measure",
    "Outline",
    "PixelGrid",
    "Placement",
    "Pointing",
    "ProductKey",
    "PsfletPack",
    "Quadrature",
    "Reduction",
    "Resolution",
    "Segment",
    "SegmentedPupil",
    "SimplePupil",
    "SkyOrientation",
    "SpectralResponse",
    "SpectralRow",
    "TransmissiveElement",
    "WarmSurface",
    "__version__",
    "can_reconstruct",
    "frames_for_time",
    "gauss_legendre_cells",
    "l2_norm",
    "load_psflet_pack",
    "require_band_limit",
    "same_wavelength",
    "save_psflet_pack",
    "within_band",
]
