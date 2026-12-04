# optixstuff

A coronagraph survey asks one question of the hardware: how long must the telescope stare for a
planet that sends 0.04 photons per second through a 33.6 square metre aperture to reach a
signal-to-noise ratio of 7? The answer depends on the pupil, every mirror and filter the light
crosses, the detector, the band, and how the leftover starlight is subtracted. `optixstuff` holds
those objects as composable JAX modules, with standard values, and the arithmetic that turns them
into an exposure time.

[coronagraphoto](https://coronagraphoto.readthedocs.io/en/latest/) (2D image simulation) and
[jaxedith](https://jaxedith.readthedocs.io/en/latest/) (analytic aperture rates) import the same
{class}`~optixstuff.Observatory` and the same detector, throughput and pupil types. Both end at a
{class}`~optixstuff.Rates` record, which {func}`optixstuff.snr` and
{func}`optixstuff.exposure_time` reduce to S/N or time. Change a value here and both pick it up.

```mermaid
flowchart TB
    physopt["<b>Physical optics</b><br/>E-fields to PSFs"]
    provider["<b>Image provider</b><br/>PSF interpolation"]
    optix["<b>optixstuff</b><br/>Pupil, elements, detector<br/>Band and quadrature, S/N equation"]
    jaxedith["<b>jaxedith</b><br/>Analytic aperture rates"]
    corono["<b>coronagraphoto</b><br/>2D image simulation"]

    physopt -- PSF tables --> provider
    provider -- AbstractCoronagraph --> optix
    optix --> jaxedith
    optix --> corono
```

## Where to start

- To build the objects one at a time, follow the
  [optical path tutorial](tutorials/optical_path.md), then
  [the exposure time by hand](tutorials/exposure_time.md).
- For a specific task, the how-to pages cover choosing a detector, setting post-processing,
  planning frames, building a band and quadrature, and swapping an instrument element.
- For the reasons behind the design, the explanation pages cover the
  [architecture](explanation/architecture.md), the
  [S/N equation](explanation/exposure_time.md), the
  [detector statistics](explanation/detector_models.md) and the
  [grids and spectral quadrature](explanation/grids_and_spectra.md).

```bash
pip install optixstuff
```

## What optixstuff does not do

- Wavefront propagation belongs to [dLux](https://github.com/LouisDesdoigts/dLux) and
  [HCIPy](https://github.com/ehpor/hcipy), or to
  [physicaloptix](https://physicaloptix.readthedocs.io/en/latest/).
- Image providers implement {class}`~optixstuff.AbstractCoronagraph`; optixstuff owns the contract
  and the scalar performance models, not the PSF interpolation.
- Stars, planets, disks and zodiacal light live in
  [skyscapes](https://skyscapes.readthedocs.io/en/latest/).
- Images and count rates come from coronagraphoto, and exposure-time variants and conventions from
  jaxedith, each consuming an {class}`~optixstuff.SelectedInstrument`.

```{toctree}
:maxdepth: 1
:caption: Tutorials
:hidden:

tutorials/optical_path
tutorials/exposure_time
```

```{toctree}
:maxdepth: 1
:caption: How-to guides
:hidden:

how-to/choose_a_detector
how-to/set_post_processing
how-to/plan_frames
how-to/build_a_band_and_quadrature
how-to/swap_an_element
```

```{toctree}
:maxdepth: 1
:caption: Explanation
:hidden:

explanation/architecture
explanation/exposure_time
explanation/detector_models
explanation/grids_and_spectra
```

```{toctree}
:maxdepth: 2
:caption: API Reference
:hidden:

autoapi/index
```
