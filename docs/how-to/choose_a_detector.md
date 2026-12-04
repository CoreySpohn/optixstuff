---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Choose a detector model

The detector enters an exposure time in three ways: how many photons become electrons,
which noise each frame adds, and how much the gain stage inflates the variance. Optixstuff
has two models, {class}`optixstuff.IdealDetector` and {class}`optixstuff.Detector`, and one
`Detector` covers photon-counting, read-noise-limited and gain-stage sensors through its
arguments. This page sets up four and shows what each costs on the shared example.

```{code-cell} ipython3
:tags: [remove-cell]
import matplotlib

matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

```{code-cell} ipython3
import eyepiece as ep
import hwostyle
import jax
import matplotlib.pyplot as plt
import numpy as np
import optixstuff as ox
from example_ledger import build

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
neutral = ep.style.neutral

example = build()
common = {"pixel_scale_arcsec": 0.01, "shape": (64, 64)}
dark = {"dark_current_e_per_pixel_s": 3e-5, "clock_induced_charge_e_per_pixel_frame": 1e-3}
```

## The four models

An ideal detector has quantum efficiency one and no noise at all, which makes it the
reference that no real sensor beats. A photon-counting sensor has a quantum efficiency below
one and counts every electron, with only dark current and clock-induced charge for noise. A
read-noise-limited CCD adds a Gaussian variance per pixel per frame. A gain stage (an
electron-multiplying sensor) removes the read noise but multiplies the variance of every
electron by an excess noise factor squared, $F_2$, of about two.

```{code-cell} ipython3
detectors = {
    "ideal": ox.IdealDetector(**common),
    "photon counting": ox.Detector(**common, qe=0.9, **dark),
    "CCD, 3 e read": ox.Detector(**common, qe=0.9, **dark, read_noise_e_rms=3.0),
    "gain stage, F2 = 2": ox.Detector(**common, qe=0.9, **dark, excess_noise_factor_sq=2.0),
}
print(detectors["CCD, 3 e read"])
```

## Compare the exposure times

Each detector reads the same photon ledger. A photon-counting sensor can use the short frame
of the tutorial, and a sensor with read noise pays for every frame, so a fixed 100 s frame is the
fair choice for the other two.

```{code-cell} ipython3
frame_for = {"ideal": example.frame_time_s, "photon counting": example.frame_time_s}
times = {}
for name, detector in detectors.items():
    result = ox.exposure_time(
        example.photon_rates,
        detector,
        7.0,
        frame_time_s=frame_for.get(name, 100.0),
        post_processing=example.post_processing,
    )
    times[name] = float(result.time_s[0]) / 3600.0
    print(f"{name:20s} {times[name]:.2f} h")
```

```{code-cell} ipython3
names = list(times)
fig, ax = plt.subplots(figsize=(5.0, 2.6), layout="constrained")
ax.barh(names[::-1], [times[n] for n in names[::-1]], color=neutral(0.5))
ax.set_xlabel("Hours to S/N = 7")
plt.show()
```

The ideal detector is fastest because it also converts every photon. The gain stage
multiplies the variance of every source by $F_2$. The CCD is slowest here: 3 e of read
noise is 9 e$^2$ per pixel per frame, and the four pixels of the aperture pay it every
100 s, which is more than the sources and the other noise add together. Which sensor wins
depends on the rates and the frame length, because read noise is paid per frame and the
excess noise factor is paid on every electron.

## Give the quantum efficiency a wavelength dependence

A real quantum efficiency changes across a band. Pass `qe_curve=(wavelengths_nm, efficiencies)`
instead of `qe`. The detector interpolates linearly, and a quadrature built from the detector
breaks the band at each table point, so the curve is integrated exactly.

```{code-cell} ipython3
wavelength = np.array([450.0, 525.0, 575.0, 650.0])
efficiency = np.array([0.85, 0.95, 0.80, 0.55])
sloped = ox.Detector(**common, qe_curve=(wavelength, efficiency), **dark)
grid = np.linspace(450.0, 650.0, 200)
fig, ax = plt.subplots(figsize=(4.8, 2.8), layout="constrained")
ax.plot(grid, np.asarray(sloped.quantum_efficiency(grid)), color=neutral(0.5))
ax.plot(wavelength, efficiency, "o", color=plt.rcParams["text.color"])
ax.axvspan(525.0, 575.0, color=neutral(0.15), alpha=0.5, lw=0)
ax.set_xlabel("Wavelength [nm]")
ax.set_ylabel("Quantum efficiency")
plt.show()
```

The shaded band is the one we observe. Let's compare the electrons per second from this
sloped detector with those of the constant 0.9.

```{code-cell} ipython3
quadrature = ox.Quadrature.build((example.band,), sloped, order=4)
planet = ox.Rates(
    quadrature, "photon", planet=np.full(quadrature.nodes_nm.shape, 0.0411 / 50.0), n_pix=3.82
)
print(f"constant QE 0.9: {0.0411 * 0.9:.5f} e/s")
print(f"QE curve:        {float(sloped.electrons(planet).planet[0]):.5f} e/s")
print(f"band mean of the curve: {float(quadrature.mean(sloped.quantum_efficiency(quadrature.nodes_nm))[0]):.3f}")
```

For a flat rate the band mean of the curve is the whole effect. When the rate varies across
the band, apply the yield at each node, which is what `detector.electrons` does, and never a
band-mean efficiency.

## Where to go next

The noise terms behind these numbers, including how a draw samples the gain stage, are in
[detector models](../explanation/detector_models.md). The
[frame plan how-to](plan_frames.md) shows how read noise sets a preferred frame length.
