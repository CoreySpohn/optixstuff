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
elements, detector, and the contract of the optic between them. Its job is to be the single source of
truth for the hardware configuration that downstream tools consume.

[coronagraphoto](https://github.com/CoreySpohn/coronagraphoto)
(2D image simulation), [coronachrome](https://github.com/CoreySpohn/coronachrome)
(lenslet-IFS dispersion + spectral extraction), and
[jaxEDITH](https://github.com/CoreySpohn/jaxedith)
(analytic aperture rates for exposure-time calculations) import the same
`Observatory` class and the same detector / throughput / pupil types from
optixstuff. Change a value here and every downstream
tool picks it up on the next import. The S/N and exposure-time reduction of a
`Rates` record, `optixstuff.snr` and `optixstuff.exposure_time` with
`optixstuff.PostProcessing`, lives here because both producers end at it; [how an exposure time is
computed](https://optixstuff.readthedocs.io/en/latest/explanation/exposure_time.html)
follows both.

## What optixstuff is *not*

- **Not a wavefront tool.** Diffraction, E-field propagation, and PSFs-from-first-principles
  belong to [dLux](https://github.com/LouisDesdoigts/dLux) and [HCIPy](https://github.com/ehpor/hcipy).
- **Not a PSF interpolator.** Image providers implement the shared
  `optixstuff.optics.AbstractOptics` contract; optixstuff owns the contract.
- **Not a scene model.** Stars, planets, disks, and zodi live in
  [skyscapes](https://github.com/CoreySpohn/skyscapes).
- **Not a simulator.** Downstream tools (coronagraphoto, coronachrome, jaxEDITH)
  consume a `SelectedInstrument` to produce images, dispersed IFS frames, or count rates.
  The calculator here only reduces rates they produce to S/N or time.

## Architecture

Built on [JAX](https://github.com/google/jax) and
[Equinox](https://github.com/patrick-kidger/equinox), `optixstuff` provides:

- **Abstract interfaces** - `AbstractPupil`, `AbstractOpticalElement`,
  `AbstractOptics`, `AbstractDetector`, `AbstractDisperser`
- **Concrete implementations** - `SimplePupil`, `SegmentedPupil` (carries
  hex segment geometry for a diffraction backend), `ConstantThroughput`,
  `IdealDetector`, `Detector` (with optional wavelength-dependent QE),
  `LensletDisperser`
- **Containers** - `Telescope`, named `Instrument` configurations and an
  `Observatory`; `observatory.select(name)` returns the `SelectedInstrument`
  view passed to all simulators

Optical elements accept fidelity axes - **wavelength**, **position**, and
**time** - with defaults so that simple implementations can ignore unused axes while
future high-fidelity models (wavelength-dependent coatings, position-dependent vignetting,
time-dependent detector degradation) can use them without breaking the interface.

### Pupil geometry and image grids

Pupils expose `diameter("circumscribed")`, `diameter("inscribed")`, and
`collecting_area_m2`. Build a lambda/D frame with `pupil.frame(500.0)`.
`SimplePupil` takes both diameters and collecting area as keyword arguments;
`SegmentedPupil` derives them from segment size, gap, and ring count. Either
may name the calibrated prescription it stands for with `pupil_id`.

Images use `optixstuff.grids.Image` on a `PixelGrid`. Coordinates are `(x, y)`,
arrays are `(..., y, x)`, and even-grid centers fall between pixels. Use `.data`
to obtain the array of an image. What a coronagraph does with the light of a scene
is an optic: a subclass of `optixstuff.optics.AbstractOptics`, such as the
`TableOptics` of yippy, which reads a delivered package of images.

A product ends where its data end. `resample` and `Image` never reflect or
extrapolate: a target pixel that reaches past the source footprint reads zero.
`optixstuff.grids.coverage(source_grid, target_grid, margin)` returns the target
pixels wholly inside the specified margin. Pass `reconstruction=` and `measure=`
in place of `margin` to exclude pixels whose value depends on the zero beyond the
data. This accounts for the extra reach when `resample` deposits cell integrals
onto larger pixels. `cubic_spline`, the not-a-knot cubic spline, and
`band_limited` have no finite reach, so their margin marks a support boundary
rather than an exact bound. Consumers mask with it, and `exposure_time` and `snr` report an
unsupported aperture through `Rates.supported` rather than a number. NaN is
reserved for terminal statistics such as `snr` and `exposure_time`.

Where a product holds values on a list of pixels and nothing elsewhere, as a
delivered dark hole does, `coverage(..., valid=mask, reconstruction=...,
measure=...)` refuses every pixel whose read reaches a cell without data. A mask is
accepted only for reconstructions of finite reach.

### Starlight that answers a wavefront

A `FocalResponse` holds the star's field behind a path and its change for each
mode of the wavefront, on a native `lod` grid: amplitude densities `e_nom[L, Y, X]`,
sensitivities `G[L, M, Y, X]`, one `input_energy` and `wavelengths_nm` entry per
plane, and the `names` of the modes. Keep the plane axis for one wavelength.
For `wavelength_law="opd"`, sensitivity scales by the ratio of the reference
wavelength to the query wavelength. Use `"amplitude"` for constant
sensitivity and `None` for a table. `physicaloptix.linearize` makes one.

`response.increment(eps)` predicts the change in amplitude density.
`response.field(eps)` returns the total field and a status per plane.
Both take real floating commands. The word is zero only where the `remainder`
record of the response bounds the linear law within its `tolerance` at that
wavelength; a response with no record reports `NO_LINEAR_BOUND`, a displacement
past the bound reports `OUT_OF_LINEAR_RANGE`, and a nonfinite input or pixel
reports `NONFINITE`.

A camera takes the star of such a response as an optic, and what the wavefront did
as a history on its telescope:

```python notest
from optixstuff.delivered_star import star_of
from optixstuff.history import WavefrontHistory

star = star_of(response, rest, reach_nm=0.1)  # rest: the optic for all other light
history = WavefrontHistory(response.names, times_s, modes_nm, held="linear")
```

`star_from_series` makes the two from fields or images at some times, and
`DeliveredStar` takes a field that somebody else worked out.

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
    optix["<b>optixstuff</b><br/>Telescope / Detector / Observatory / contract of an optic<br/>Throughput chains / QE / Noise rates"]
    jaxedith["<b>jaxEDITH</b><br/>Analytic aperture rates"]
    corono["<b>coronagraphoto</b><br/>2D image simulation<br/>Multi-epoch scenes"]
    coronachrome["<b>coronachrome</b><br/>Lenslet-IFS dispersion<br/>Spectral extraction"]

    physopt -- PSF tables --> provider
    provider -- AbstractOptics --> optix
    optix --> jaxedith
    optix --> corono
    optix --> coronachrome
```

## Installation

```bash
pip install optixstuff
```
