# optixstuff

<p align="center">
  <a href="https://pypi.org/project/optixstuff/"><img src="https://img.shields.io/pypi/v/optixstuff.svg?style=flat-square&logo=pypi" alt="PyPI"/></a>
  <a href="https://optixstuff.readthedocs.io"><img src="https://readthedocs.org/projects/optixstuff/badge/?version=latest&style=flat-square" alt="Documentation Status"/></a>
  <a href="https://github.com/CoreySpohn/optixstuff/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/CoreySpohn/optixstuff/ci.yml?branch=main&style=flat-square&logo=github&label=tests" alt="Tests"/></a>
  <a href="https://github.com/CoreySpohn/optixstuff/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square" alt="License"/></a>
  <a href="https://github.com/CoreySpohn/optixstuff/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-blue.svg?style=flat-square&logo=python" alt="Python 3.12+"/></a>
  <a href="https://doi.org/10.5281/zenodo.20819379"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20819379-blue?style=flat-square" alt="DOI"/></a>
</p>

What an optic, a pixel grid, a band and a pose are, for the HWO direct-imaging
simulation suite.

## What optixstuff is

`optixstuff` is a **thin shared dependency**: the contracts and records that the
libraries of the suite pass to each other, as JAX modules. Its center is
`optixstuff.optics.AbstractOptics`, one linear map from light on the sky to the focal
plane. A delivered package of images ([yippy](https://github.com/CoreySpohn/yippy)), a live
propagation ([physicaloptix](https://github.com/CoreySpohn/physicaloptix)) and published
numbers ([jaxedith](https://github.com/CoreySpohn/jaxedith)) all keep it, so the camera of
[coronagraphoto](https://github.com/CoreySpohn/coronagraphoto) does not know which one it
holds.

```python
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

from optixstuff import Band, PixelGrid
from optixstuff.light import BandRule
from optixstuff.toy_optics import ToyCoronagraph

band = Band(500.0, 550.0)
optic = ToyCoronagraph(band, diameter_m=6.5, period_arcsec=0.4, stop=0.7)
rule = BandRule.from_band(band, order=2)
grid = PixelGrid.regular((72, 72), 0.004, "arcsec")
planet = optic.columns(jnp.array([0.12, 0.05]), None, rule.nodes_nm, grid)
assert planet.data.shape == (2, 72, 72)  # a density per arcsec^2 at each node
assert planet.status.max() == 0  # every sample is known
```

## What optixstuff is *not*

- **Not a telescope or an instrument.** `Telescope`, `Instrument`, `Observatory` and
  `Exposure` belong to coronagraphoto.
- **Not a detector.** Noise, readout and the law of a count belong to
  [chargedup](https://github.com/CoreySpohn/chargedup).
- **Not an exposure time calculator.** `coronagraphoto.aperture_counts` and jaxedith turn
  counts into a time.
- **Not a wavefront tool.** Diffraction and masks belong to physicaloptix,
  [dLux](https://github.com/LouisDesdoigts/dLux) and [HCIPy](https://github.com/ehpor/hcipy).
- **Not a scene model.** Stars, planets, disks, and zodi live in
  [skyscapes](https://github.com/CoreySpohn/skyscapes).

## What is in it

- **Contracts** - `optics.AbstractOptics` and `camera.AbstractCamera`, with
  `testing_optics.check_optics` and `testing_camera.check_camera` to hold an
  implementation to them, and `toy_optics` with a closed form of each
- **Light** - `light.Image` with a status word for each sample, `light.BandRule`,
  `light.Passband`, `light.Lattice`, `light.Pose`, `light.Wavefront`
- **Grids and bands** - `PixelGrid`, `Image`, `Measure`, `resample`, `Band`, `Quadrature`,
  `Transmission`
- **Wavefronts against time** - `history.WavefrontHistory`, `delivered_star.DeliveredStar`,
  `starlight.Starlight`, `star_field.StarField`, `wavefront_error.WavefrontError`
- **What was commanded** - `FramePlan`, `Pointing`
- **Parts** - `SegmentedPupil`, `SimplePupil`, `Outline`, `Placement`, `WarmSurface`,
  `LensletDisperser`, `PsfletPack`

[Architecture](https://optixstuff.readthedocs.io/en/latest/explanation/architecture.html)
says who makes and who reads each of them.

### Pupil geometry and image grids

Pupils expose `diameter("circumscribed")`, `diameter("inscribed")`, and
`collecting_area_m2`. Build a lambda/D frame with `pupil.frame(500.0)`.
`SimplePupil` takes both diameters and collecting area as keyword arguments;
`SegmentedPupil` derives them from segment size, gap, and ring count.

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
rather than an exact bound. Consumers mask with it.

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

### Ecosystem position

```mermaid
flowchart TB
    physopt["<b>physicaloptix</b><br/>propagation through a path"]
    yippy["<b>yippy</b><br/>delivered packages of images"]
    jaxedith["<b>jaxedith</b><br/>published numbers"]
    optix["<b>optixstuff</b><br/>contract of an optic, grids, bands, poses, plans"]
    chargedup["<b>chargedup</b><br/>detectors"]
    corono["<b>coronagraphoto</b><br/>observatory, images, frames, exposure times"]
    coronachrome["<b>coronachrome</b><br/>lenslet spectrographs"]

    physopt -- LiveOptics --> optix
    yippy -- TableOptics --> optix
    jaxedith -- PublishedCoronagraph --> optix
    coronachrome -- AbstractCamera --> optix
    chargedup -- grids and plans --> optix
    optix --> corono
```

## Installation

```bash
pip install optixstuff
```
