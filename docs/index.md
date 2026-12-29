# optixstuff

`optixstuff` holds the contracts and records that the libraries of the direct-imaging suite
of the Habitable Worlds Observatory (HWO) pass to each other, as JAX modules of
[Equinox](https://github.com/patrick-kidger/equinox): what an optic is, what a pixel grid and
a band are, where a detector sits, and which frames are taken.

An optic is one linear map from light on the sky to the focal plane
({class}`~optixstuff.optics.AbstractOptics`). [yippy](https://yippy.readthedocs.io/en/latest/)
makes one from a delivered package of images,
[physicaloptix](https://physicaloptix.readthedocs.io/en/latest/) from a path of masks and
stops, and [jaxedith](https://jaxedith.readthedocs.io/en/latest/) from published numbers. The
camera of [coronagraphoto](https://coronagraphoto.readthedocs.io/en/latest/) takes any of them.

## Where to start

- To make an image, start with the
  [first image](https://coronagraphoto.readthedocs.io/en/latest/tutorials/first_image.html) of
  coronagraphoto, and for a time with its page on
  [count rates and exposure time](https://coronagraphoto.readthedocs.io/en/latest/tutorials/count_rates_and_exposure_time.html).
- The how-to pages build a [band and its quadrature](how-to/build_a_band_and_quadrature.md)
  and [plan frames](how-to/plan_frames.md).
- The explanation pages say [who holds what](explanation/architecture.md), and how
  [grids and spectral quadrature](explanation/grids_and_spectra.md) work.

```bash
pip install optixstuff
```

optixstuff needs 64-bit JAX. Call `jax.config.update("jax_enable_x64", True)` before you
build anything: `BandRule`, `DeliveredStar`, `WavefrontHistory`, `StarField` and
`Spectrum.from_channels` refuse to be built without it.

`pip install "optixstuff[docs]"` also installs what these pages import.

## What optixstuff does not do

- The telescope, the instruments and the `Exposure` belong to coronagraphoto, which also
  makes images, frames and exposure times. What was commanded, `Pointing` and `FramePlan`,
  is defined here.
- Detectors belong to [chargedup](https://chargedup.readthedocs.io/en/latest/).
- Wavefront propagation belongs to physicaloptix, to
  [dLux](https://github.com/LouisDesdoigts/dLux) and to [HCIPy](https://github.com/ehpor/hcipy).
- Stars, planets, disks and zodiacal light live in
  [skyscapes](https://skyscapes.readthedocs.io/en/latest/).

```{toctree}
:maxdepth: 1
:caption: How-to guides
:hidden:

how-to/plan_frames
how-to/build_a_band_and_quadrature
```

```{toctree}
:maxdepth: 1
:caption: Explanation
:hidden:

explanation/architecture
explanation/grids_and_spectra
```

```{toctree}
:maxdepth: 2
:caption: API Reference
:hidden:

autoapi/index
```
