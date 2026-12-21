# optixstuff

<p align="center">
  <a href="https://pypi.org/project/optixstuff/"><img src="https://img.shields.io/pypi/v/optixstuff.svg?style=flat-square&logo=pypi" alt="PyPI"/></a>
  <a href="https://optixstuff.readthedocs.io"><img src="https://readthedocs.org/projects/optixstuff/badge/?version=latest&style=flat-square" alt="Documentation Status"/></a>
  <a href="https://github.com/CoreySpohn/optixstuff/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/CoreySpohn/optixstuff/ci.yml?branch=main&style=flat-square&logo=github&label=tests" alt="Tests"/></a>
  <a href="https://github.com/CoreySpohn/optixstuff/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square" alt="License"/></a>
  <a href="https://github.com/CoreySpohn/optixstuff/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-blue.svg?style=flat-square&logo=python" alt="Python 3.12+"/></a>
  <a href="https://doi.org/10.5281/zenodo.20819379"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20819379-blue?style=flat-square" alt="DOI"/></a>
</p>

Shared hardware objects - with standard values - for the HWO direct-imaging
simulation suite.

## What optixstuff is

`optixstuff` is a **thin shared dependency** that defines the observatory's
hardware as composable JAX modules: primary aperture, throughput-affecting
elements, coronagraph backend, detector. Its job is to be the single source of
truth for the hardware configuration that downstream tools consume.

[coronagraphoto](https://github.com/CoreySpohn/coronagraphoto)
(2D image simulation), [coronachrome](https://github.com/CoreySpohn/coronachrome)
(lenslet-IFS dispersion + spectral extraction), and
[jaxEDITH](https://github.com/CoreySpohn/jaxedith)
(analytic aperture rates for exposure-time calculations) import the same
`Observatory` class and the same detector / throughput / pupil types from
optixstuff; jaxEDITH reads coronagraph performance as `PerformanceCurves`
data, not from the coronagraph slot. Change a value here and every downstream
tool picks it up on the next import. The S/N and exposure-time reduction of a
`Rates` record, `optixstuff.snr` and `optixstuff.exposure_time` with
`optixstuff.PostProcessing`, lives here because both producers end at it; [how an exposure time is
computed](https://optixstuff.readthedocs.io/en/latest/explanation/exposure_time.html)
follows both.

## What optixstuff is *not*

- **Not a wavefront tool.** Diffraction, E-field propagation, and PSFs-from-first-principles
  belong to [dLux](https://github.com/LouisDesdoigts/dLux) and [HCIPy](https://github.com/ehpor/hcipy).
- **Not a PSF interpolator.** Image providers implement the shared
  `AbstractCoronagraph` contract; optixstuff owns the contract and scalar models.
- **Not a scene model.** Stars, planets, disks, and zodi live in
  [skyscapes](https://github.com/CoreySpohn/skyscapes).
- **Not a simulator.** Downstream tools (coronagraphoto, coronachrome, jaxEDITH)
  consume a `SelectedInstrument` to produce images, dispersed IFS frames, or count rates.
  The calculator here only reduces rates they produce to S/N or time.

## Architecture

Built on [JAX](https://github.com/google/jax) and
[Equinox](https://github.com/patrick-kidger/equinox), `optixstuff` provides:

- **Abstract interfaces** - `AbstractPupil`, `AbstractOpticalElement`,
  `AbstractCoronagraph`, `AbstractDetector`, `AbstractDisperser`
- **Concrete implementations** - `SimplePupil`, `SegmentedPupil` (carries
  hex segment geometry for a diffraction backend), `ConstantThroughput`,
  `IdealDetector`, `Detector` (with optional wavelength-dependent QE),
  `LensletDisperser`
- **Containers** - `Telescope`, named `Instrument` configurations and an
  `Observatory`; `observatory.select(name)` returns the `SelectedInstrument`
  view passed to all simulators

Optical elements and coronagraphs accept fidelity axes - **wavelength**, **position**, and
**time** - with defaults so that simple implementations can ignore unused axes while
future high-fidelity models (wavelength-dependent coatings, position-dependent vignetting,
time-dependent detector degradation) can use them without breaking the interface.

### Pupil geometry and coronagraph grids

Pupils expose `diameter("circumscribed")`, `diameter("inscribed")`, and
`collecting_area_m2`. Build a lambda/D frame with `pupil.frame(500.0)`.
`SimplePupil` takes both diameters and collecting area as keyword arguments;
`SegmentedPupil` derives them from segment size, gap, and ring count. Either
may name the calibrated prescription it stands for with `pupil_id`.
`Observatory` raises `ValueError` when its pupil's diameter differs from the
diameter of a coronagraph's lambda/D frame, so the tables and the collecting
area describe one telescope, and a known `pupil_id` that differs from the
coronagraph's raises as well. A yippy `Coronagraph` carries the matching
pupil.

Coronagraph images use `optixstuff.grids.Image` and an explicit target `PixelGrid`.
Coordinates are `(x, y)`, arrays are `(..., y, x)`, and even-grid centres fall
between pixels. For example, `model.off_axis_psf(500.0, 3.0, target)` returns
per-pixel fractions of unocculted source flux. Use `.data` to obtain its array.
Select the imaging model with `model = coro.coronagraph_at(500.0)`. Its
`at_wavelength(500.0)` gives the source, stellar and uniform-sky grids.
Scene models return an image and a validity flag from
`render_scene(scene_image, 500.0, grid=target)`. The image is always finite; the
flag is False only when lit flux lies outside the cells the model covers, and
that flux contributes zero. `AbstractSceneCoronagraph.scene_grid` is the grid on
which a scene (a disk, for example) is built so that it reaches every source the
model can render.

A product ends where its data end. `resample` and `Image` never reflect or
extrapolate: a target pixel that reaches past the source footprint reads zero.
`optixstuff.grids.coverage(source_grid, target_grid, margin)` returns the target
pixels wholly inside the specified margin. Pass `reconstruction=` and `measure=`
in place of `margin` to exclude pixels whose value depends on the zero beyond the
data. This accounts for the extra reach when `resample` deposits cell integrals
onto larger pixels. `cubic_spline`, the not-a-knot cubic spline, and
`band_limited` have no finite reach, so their margin marks a support boundary
rather than an exact bound. `on_grid` reads every density as the integral of
its declared reconstruction over each pixel, on axis-aligned grids only. Consumers mask with it, and `exposure_time` and `snr` report an
unsupported aperture through `Rates.supported` rather than a number. NaN is
reserved for terminal statistics such as `snr` and `exposure_time`.

A speckle field is a product too, and its grid usually covers less of the
detector than the static coronagraph products. `Rates.supported` is the strict
flag: True where every product the render reads covers the pixel, the speckle
field included. `Rates.static_supported` is the same flag without the speckle
field, so `static_supported & ~supported` marks the pixels that lack only the
drift model; None means the record does not distinguish the two, and a reader
falls back to `supported`. Terminal statistics read `supported` alone. A
renderer may offer, on request, to keep the static light where only the field
is missing; such a record carries both flags beside its values, and the excess
it holds there is the field's stored samples, zero-filled, under the field's
own reconstruction. For reconstructions of finite reach (nearest, linear and
cubic) that excess is exactly zero beyond the field's footprint grown by the
margin `coverage` uses; `cubic_spline` and `band_limited` fields carry no such
bound. A field whose array is wider than its data (values on a list of pixels,
zero elsewhere) says so through `data_mask()`, and
`coverage(..., valid=mask, reconstruction=..., measure=...)` then refuses every
pixel whose read reaches a cell without data. A mask is accepted only for
reconstructions of finite reach.

The coronagraph slot is the image capability only: a frame, a bandpass and the
image methods above. Summary curves are a separate characterization record,
`PerformanceCurves`: throughput, core area, stellar leakage fraction, leakage
density, raw contrast, `iwa_lod` and `data_extent_lod`. A provider that stores a
record hands it out as data, and `record.evaluate("throughput", separation_lod)`
is the one read. A record holds data from its first to its last sample and
while the aperture fits inside `data_extent_lod`; `record.supported(separation_lod)`
reports exactly that. Beyond the samples `evaluate` only continues the end
segments of its interpolant, so a consumer gates on `supported` and treats the
rest as unsupported, never as a measurement. `HalfMaximum` and `Circular` are the aperture rules a record is
built for; import them from `optixstuff`.
`MultiBandCoronagraph` selects the first declared bandpass covering the wavelength.
Coronagraph timestamps use `time_d`, days from the scene epoch; exposure
durations remain seconds. A speckle field runs on its own clock: its methods
take `elapsed_s`, seconds since its clock origin, and `field.elapsed_s(time_d)`
converts scene days.

### Linear speckle fields

Subclass `LinearSpeckleField` and implement `coefficients(*, elapsed_s)`.
Build its `FocalResponse` on a native `lod` grid with amplitude densities
`e_nom[L, Y, X]`, sensitivities `G[L, M, Y, X]`, and one `input_energy` and
`wavelengths_nm` entry per plane. Keep the plane axis for one wavelength.
For `wavelength_law="opd"`, sensitivity scales by the ratio of the reference
wavelength to the query wavelength. Use `"amplitude"` for constant
sensitivity and `None` for a table.

`response.increment(eps)` predicts the change in amplitude density.
`response.field(eps)` returns the total field and a status per plane.
Both take real floating commands. The excess stellar flux fraction uses
`[2 Re(conj(e_nom) G eps) + |G eps|^2] / input_energy` with amplitudes
converted to per-pixel units.

`realize(wavelength_nm=..., elapsed_s=...)` returns a `SpeckleRealization`: an
`Image` on the field's own grid, with `Measure.integral()`,
`stellar_flux_fraction` and `band_limited` metadata (zero past its grid), and
an int32 status word per wavelength and time. The word is zero only where the
response's `remainder` record bounds the linear law within its `tolerance` at
that wavelength; a response with no record reports `NO_LINEAR_BOUND`, a
displacement past the bound reports `OUT_OF_LINEAR_RANGE`, and a nonfinite
input or pixel reports `NONFINITE`. Merge it into the status of
whatever is built from the image. Wavelength arrays, including quadrature nodes `(W, Q)`, become leading
axes. Each native lambda/D coordinate uses the node wavelength: convert with
`image.grid.to_arcsec(node_nm)` before resampling that node onto a detector.

`broadened(quadrature=..., elapsed_s=...)` averages realized nodes at fixed native
lambda/D coordinates, normalizing the nm weights to sum to one per band.
Detector-band images instead require resampling and spectral weighting at each
node before integration. `realize_average(..., exposure_s=..., start_elapsed_s=...)`
retains its midpoint time-average meaning. Enable JAX x64 for deep contrast.
With a nonzero `epoch_d`, `elapsed_s(time_d)` refuses a time that is not
binary64. Nonlinear replay models
continue to implement `AbstractSpeckleField` directly.

### Detector chain

Readers supply `Rates` tagged `"photon"`, in photons/s/nm at shared quadrature
nodes. The detector converts them to `Rates` tagged `"electron"`, with spectral
QE and survival applied once, before integration. The observer owns the frame plan.

```python
import jax
import jax.numpy as jnp
from optixstuff.spectral import Band, Quadrature
from optixstuff import Detector, Rates, frames_for_time

detector = Detector(pixel_scale_arcsec=0.01, shape=(1, 1), qe=0.9)
quadrature = Quadrature.build([Band(500.0, 600.0)], detector, order=3)
rates = Rates(quadrature, "photon", planet=jnp.ones((1, 3)))
electrons = detector.electrons(rates)
plan = frames_for_time(time_s=600.0, frame_time_s=300.0)
mean, variance = detector.mean_and_variance(electrons, plan)
counts = detector.draw(jax.random.key(0), electrons, plan)
```

The six source fields retain their names throughout the chain. Image readers
use `(W, Q, ny, nx)` integrands; aperture readers use `(W, Q)`. The detector
returns `(W, *spatial)` electrons/s and count moments. See the
[detector contract](https://optixstuff.readthedocs.io/en/latest/explanation/detector_models.html)
for noise parameters, gain statistics, and readout overlap.

### Ecosystem position

```mermaid
flowchart TB
    physopt["<b>Physical optics</b><br/>dLux / HCIPy / PROPER<br/>E-fields -> PSFs"]
    provider["<b>Image provider</b><br/>PSF interpolation"]
    optix["<b>optixstuff</b><br/>Telescope / Coronagraph / Detector / Observatory<br/>Throughput chains / QE / Noise rates"]
    jaxedith["<b>jaxEDITH</b><br/>Analytic aperture rates"]
    corono["<b>coronagraphoto</b><br/>2D image simulation<br/>Multi-epoch scenes"]
    coronachrome["<b>coronachrome</b><br/>Lenslet-IFS dispersion<br/>Spectral extraction"]

    physopt -- PSF tables --> provider
    provider -- AbstractCoronagraph --> optix
    optix --> jaxedith
    optix --> corono
    optix --> coronachrome
```

## Installation

```bash
pip install optixstuff
```
