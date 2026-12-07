"""optixstuff -- Hardware abstractions for the HWO simulation suite."""

from optixstuff._version import __version__
from optixstuff.apertures import (
    DEFAULT_APERTURE_RULE,
    Circular,
    HalfMaximum,
)
from optixstuff.calculator import ExposureTime, PostProcessing, exposure_time, snr
from optixstuff.coronagraph import (
    AbstractCoronagraph,
    AbstractImagingCoronagraph,
    AbstractSceneCoronagraph,
    AbstractTableCoronagraph,
    MultiBandCoronagraph,
    ProductGrids,
    SceneRender,
    SourcePSFs,
)
from optixstuff.data import (
    ELECTRON_COUNT_QUANTITIES,
    ExposureData,
    HostRecords,
    stack_exposure_data,
)
from optixstuff.detector import (
    AbstractDetector,
    DeliveredVarianceDetector,
    Detector,
    EMCCDDetector,
    GaussianDetector,
    IdealDetector,
    PoissonDetector,
    moment_rate,
    per_pixel_rate,
)
from optixstuff.discrepancy import (
    AbstractBasis,
    AbstractDiscrepancy,
    CalibrationDomain,
    Certificate,
    EstimandResult,
    FieldDiscrepancy,
    IndexBasis,
    PixelDiscrepancy,
    check_discrepancy,
    discrepancy_law,
    eligible_holdouts,
)
from optixstuff.disperser import AbstractDisperser, LensletDisperser
from optixstuff.exposure import Exposure, FramePlan, Pointing, RampPlan, frames_for_time
from optixstuff.grids import (
    PLANE_QUANTITIES,
    Image,
    Measure,
    PixelGrid,
    plane_power,
    plane_unit,
)
from optixstuff.information import AbstractInformation
from optixstuff.instrument import Instrument, WarmEmission
from optixstuff.linear_remainder import (
    LinearRemainder,
    bracket_tail,
    l2_norm,
    tail_resolved,
)
from optixstuff.observation import Observation, stack_observations
from optixstuff.observatory import (
    Observatory,
    SelectedInstrument,
    Telescope,
    require_selected,
)
from optixstuff.optical_elements import (
    AbstractOpticalElement,
    AbstractUniformElement,
    ConstantThroughput,
    TransmissiveElement,
)
from optixstuff.performance import (
    PerformanceCurves,
    SampledProfile,
    performance_curves,
)
from optixstuff.pixel_response import PixelResponse
from optixstuff.psflet_pack import (
    TEMPLATE_ORIGIN,
    PsfletPack,
    load_psflet_pack,
    save_psflet_pack,
)
from optixstuff.pupil import (
    AbstractPupil,
    SegmentedPupil,
    SimplePupil,
    check_pupil_matches_frame,
)
from optixstuff.rates import Rates
from optixstuff.sampling import (
    SpectralSampling,
    build_facts,
    check_pupil_forms,
    hardware_facts,
    quadrature_facts,
    require_tiling,
)
from optixstuff.speckle import (
    AbstractSpeckleField,
    FocalResponse,
    LinearSpeckleField,
    SpeckleRealization,
)
from optixstuff.spectral import Band, Quadrature, Reduction, Resolution
from optixstuff.status import (
    HEAD_ACCURACY,
    INFEASIBLE_RATE,
    NONFINITE,
    OUT_OF_CALIBRATION_DOMAIN,
    OUT_OF_LINEAR_RANGE,
    apply_status,
    merge_status,
)
from optixstuff.surface import AbstractSurface
from optixstuff.zero_point import ReferenceAperture, ZeroPoint, check_zero_point

# Keep the PSFlet origin constant next to the pack class.
__all__ = [  # noqa: RUF022
    "DEFAULT_APERTURE_RULE",
    "PLANE_QUANTITIES",
    "AbstractCoronagraph",
    "AbstractDetector",
    "AbstractBasis",
    "AbstractDiscrepancy",
    "AbstractDisperser",
    "AbstractImagingCoronagraph",
    "AbstractOpticalElement",
    "AbstractPupil",
    "AbstractSceneCoronagraph",
    "AbstractSpeckleField",
    "AbstractInformation",
    "AbstractSurface",
    "AbstractTableCoronagraph",
    "AbstractUniformElement",
    "Band",
    "CalibrationDomain",
    "Certificate",
    "Circular",
    "ConstantThroughput",
    "ELECTRON_COUNT_QUANTITIES",
    "DeliveredVarianceDetector",
    "Detector",
    "EMCCDDetector",
    "EstimandResult",
    "Exposure",
    "ExposureData",
    "ExposureTime",
    "FieldDiscrepancy",
    "FocalResponse",
    "FramePlan",
    "GaussianDetector",
    "HEAD_ACCURACY",
    "HalfMaximum",
    "HostRecords",
    "INFEASIBLE_RATE",
    "IdealDetector",
    "Image",
    "IndexBasis",
    "Instrument",
    "LensletDisperser",
    "LinearRemainder",
    "LinearSpeckleField",
    "Measure",
    "MultiBandCoronagraph",
    "NONFINITE",
    "OUT_OF_CALIBRATION_DOMAIN",
    "OUT_OF_LINEAR_RANGE",
    "Observation",
    "Observatory",
    "PerformanceCurves",
    "PixelDiscrepancy",
    "PixelGrid",
    "PixelResponse",
    "plane_power",
    "plane_unit",
    "Pointing",
    "PoissonDetector",
    "PostProcessing",
    "ProductGrids",
    "PsfletPack",
    "TEMPLATE_ORIGIN",
    "Quadrature",
    "RampPlan",
    "Rates",
    "Reduction",
    "ReferenceAperture",
    "Resolution",
    "SampledProfile",
    "SceneRender",
    "SegmentedPupil",
    "SelectedInstrument",
    "SimplePupil",
    "SourcePSFs",
    "SpeckleRealization",
    "SpectralSampling",
    "Telescope",
    "TransmissiveElement",
    "WarmEmission",
    "ZeroPoint",
    "__version__",
    "apply_status",
    "bracket_tail",
    "build_facts",
    "check_discrepancy",
    "check_pupil_forms",
    "check_pupil_matches_frame",
    "check_zero_point",
    "discrepancy_law",
    "eligible_holdouts",
    "exposure_time",
    "frames_for_time",
    "hardware_facts",
    "l2_norm",
    "load_psflet_pack",
    "merge_status",
    "moment_rate",
    "per_pixel_rate",
    "performance_curves",
    "quadrature_facts",
    "require_selected",
    "require_tiling",
    "save_psflet_pack",
    "snr",
    "stack_exposure_data",
    "stack_observations",
    "tail_resolved",
]
