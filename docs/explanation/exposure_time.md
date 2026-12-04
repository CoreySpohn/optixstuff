---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# How an exposure time is computed

Two libraries in the suite answer "how long until this planet reaches a signal-to-noise ratio
of 7", and they start from different places. coronagraphoto renders the scene on the detector
and sums the images in an aperture. jaxedith multiplies a few scalars from performance
curves. Both stop at the same object, an optixstuff `Rates` record for one aperture, and one
pair of functions turns that record into a time. This page follows the two roads to the
record, states the equation the last step solves, and says what each published code assumes. The
[tutorial](../tutorials/exposure_time.md) builds the equation one term at a time.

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
styles = ep.style.SourceStyles(
    ["planet", "star leakage", "local zodi", "exozodi", "detector", "residual"]
)
example = build()
```

## Two roads end in one record

A `Rates` record holds named source rates for one aperture, here in photons per second per nanometre at the nodes of a wavelength quadrature: `planet`, `star_leakage`, `local_zodi`, `exozodi`, `thermal` and `field_sources`. It also holds the aperture's pixel count `n_pix` and a second record, `variance`, summed with the squared aperture weights.

The `thermal` field is the warm telescope's own emission. An `Instrument` built with a `WarmEmission` (the telescope temperature and an effective emissivity, warm emissivity times cold transmission) gives it through `SelectedInstrument.thermal_photon_rate_per_sr`, the Planck photon radiance times the emissivity times the collecting area, in photons per second per nanometre per steradian; a producer multiplies by the aperture solid angle. The default `warm_emission=None` is no emission. `jaxedith.rates` fills `thermal` this way. `coronagraphoto` renders it as a uniform image and records it per pixel for its aperture reads, so both producers fill the field.

```mermaid
flowchart TB
    img["Image path: coronagraphoto<br/>aperture sums of rendered images"]
    ana["Analytic path: jaxedith<br/>curves times scalars"]
    img --> R["optixstuff Rates<br/>photons/s/nm, n_pix, variance"]
    ana --> R
    R --> det["detector.electrons<br/>QE and survival, once"]
    det --> calc["optixstuff.snr and exposure_time<br/>with PostProcessing"]
```

The image path renders the scene and sums the images in an aperture; it is described in
[coronagraphoto's exposure-time explanation](https://coronagraphoto.readthedocs.io/en/latest/explanation/exposure_time.html).
The analytic path reads performance curves and multiplies scalars; it is described in
[jaxedith's conventions](https://jaxedith.readthedocs.io/en/latest/explanation/conventions.html).

Because the two records are the same type, everything after them is shared. Neither producer applies detector yield: the record is photons, and `detector.electrons(rates)` applies quantum efficiency and survival once, at the nodes, before integrating each band. The two roads can differ in their rates, since one measures the coronagraph on images and the other reads summary curves, but they cannot differ in how a rate becomes a time.

## The equation, term by term

After $t$ live seconds the signal is $p\,t$ electrons, where $p$ is the planet's electron
rate. The count variance has a part that grows as $t$ and a part that grows as $t^2$, and
the signal-to-noise ratio and its inverse are

$$
\frac{S}{N}(t) = \frac{p\,t}{\sqrt{b\,t + f_2\,t^2}},
\qquad
t = \frac{\mathrm{S/N}^{2}\,b}{p^2 - \mathrm{S/N}^{2}\,f_2},
$$

with $b$ the whole variance per live second, the planet's shot noise included, and $f_2$ the
squared residual rate. Every symbol maps to one field of one object.

| Symbol | Meaning | Where it comes from |
|---|---|---|
| $p$, $l$, $z$, $e$ | planet, star-leakage, local-zodi and exozodi electron rates in the aperture | `Rates.planet`, `star_leakage`, `local_zodi`, `exozodi` after `detector.electrons` |
| $N_\mathrm{pix}$ | aperture size, the sum of the pixel weights | `Rates.n_pix`, and the sum of squared weights in `Rates.variance.n_pix` |
| $d$, $c$, $\sigma_\mathrm{r}$ | dark current per second, clock-induced charge per frame, read noise per frame, each per pixel | the `Detector` fields of those names |
| $F_2$ | excess noise factor squared of the gain stage, not the residual $f_2$ | `Detector.excess_noise_factor_sq` |
| $t_\mathrm{f}$ | frame length | the `frame_time_s` argument |
| $m$ | background variance factor | `PostProcessing.background_variance_factor` |
| $f_\mathrm{s}$, $f_\mathrm{e}$ | fractions of the star leakage and exozodi that survive subtraction | `PostProcessing.speckle_residual_fraction`, `exozodi_residual_fraction` |

For a photon-counting detector ($F_2 = 1$) with no read noise ($\sigma_\mathrm{r} = 0$) and no exozodi residual
($f_\mathrm{e} = 0$), the two rates are

$$
b = p + m\left[l + z + e + N_\mathrm{pix}(d + c/t_\mathrm{f})\right],
\qquad
f_2 = (f_\mathrm{s}\,l)^2 .
$$

Gain noise multiplies every source and dark term by $F_2$, read noise adds a term, and an exozodi
residual adds to $f_2$, so in general
$b = F_2\,p + m\left[F_2\left(l + z + e + N_\mathrm{pix}(d + c/t_\mathrm{f})\right) + N_\mathrm{pix}\,\sigma_\mathrm{r}^2/t_\mathrm{f}\right]$
and $f_2 = (f_\mathrm{s}\,l)^2 + (f_\mathrm{e}\,e)^2$. The thermal term joins $l$, $z$ and $e$
whenever a producer fills it. The detector supplies $b$ through `detector.mean_and_variance`,
the call that also sizes a drawn image, so an exposure time and a simulated observation share
one statistical model. The $f_2$ term is the reason some targets are unreachable: once $p$ falls
to $\mathrm{S/N}\sqrt{f_2}$ no time is long enough, and the result has `valid` False and a time
of NaN. Let's check the two forms against each other on the shared example, reading $p$, $b$ and
$f_2$ from the library's own pieces.

```{code-cell} ipython3
plan_one = ox.FramePlan(example.frame_time_s, 1.0)
mean, variance = example.detector.mean_and_variance(example.electrons, plan_one)
p = float(example.electrons.planet[0])
leak = float(example.electrons.star_leakage[0])
b_detector = float(variance[0]) / example.frame_time_s
pp = example.post_processing
m = float(pp.background_variance_factor)
# valid because this detector has F2 = 1: the planet is counted once and every
# other variance m times
b = p + m * (b_detector - p)
f2 = (float(pp.speckle_residual_fraction) * leak) ** 2
by_equation = 49.0 * b / (p**2 - 49.0 * f2)
by_library = float(ox.exposure_time(example.photon_rates, example.detector, 7.0, frame_time_s=example.frame_time_s, post_processing=pp).time_s[0])
print(f"p = {p:.4f} e/s, b = {b:.4f} e^2/s, f2 = {f2:.2e}")
print(f"equation {by_equation:.1f} s, exposure_time {by_library:.1f} s")
```

The detector's variance of one frame, divided by the frame length, is the whole $b$ at
$m = 1$, and the factor $m$ then multiplies everything except the planet. Here is $b$ for the
example, split by source in the colors each source keeps on every page, with $f_2$ shown
printed beside it.

```{code-cell} ipython3
leaks = {name: float(getattr(example.electrons, name)[0]) for name in ("star_leakage", "local_zodi", "exozodi")}
detector_part = b - p - m * sum(leaks.values())
pieces = [
    ("planet", p),
    ("star leakage", m * leaks["star_leakage"]),
    ("local zodi", m * leaks["local_zodi"]),
    ("exozodi", m * leaks["exozodi"]),
    ("detector", detector_part),
]
fig, ax = plt.subplots(figsize=(5.2, 1.9), layout="constrained")
left = 0.0
for name, value in pieces:
    ax.barh([0], [value], left=left, color=styles[name]["color"], label=name)
    left += value
ax.set_yticks([])
ax.set_xlabel(r"$b$ [e$^2$/s]")
ax.legend(frameon=False, fontsize=7, ncols=5, loc="upper center", bbox_to_anchor=(0.5, -0.45))
plt.show()
print(f"b = {left:.4f} e^2/s; planet is {p / left:.0%} of it; f2 = {f2:.2e} e^2/s^2")
```

## What PostProcessing states

`optixstuff.PostProcessing` holds the assumptions of the subtraction that follows the
observation. It has three numbers, and the third has no default.

`speckle_residual_fraction` and `exozodi_residual_fraction` lie in [0, 1]. They are the
fractions of the mean star-leakage and exozodi rates that survive subtraction, so $f_2$ is the
sum of their squared products with the rates. AYO and pyEDITH write the speckle fraction as
`1 / ppf`, the inverse of the post-processing factor.

`background_variance_factor` is $m \ge 1$. It multiplies the variance of every source except the
planet's own shot noise: star leakage, zodi, exozodi, thermal, companions, dark current,
clock-induced charge and read noise. Two is differential imaging, where a reference image with
the same background variance is subtracted from the science image, so each background is counted
twice. This is the convention of Stark et al. 2014, AYO and pyEDITH. One means no reference
subtraction. The caller must state it, because no subtraction is a different assumption from
perfect subtraction.

## Which factor a published code uses

The factor is the one place the community codes differ in the arithmetic after the rates. AYO
and pyEDITH use $m = 2$ with `1 / ppf` as the speckle fraction. EXOSIMS characterization uses
$m = 1$, and its detection mode leaves the planet's shot noise out of the variance, which no
setting of `PostProcessing` reproduces. Let's see what the two settings that `PostProcessing`
can state do to the time of the shared example.

```{code-cell} ipython3
settings = {
    "AYO, pyEDITH: m = 2": ox.PostProcessing(1 / 30, 0.0, background_variance_factor=2.0),
    "no reference: m = 1": ox.PostProcessing(1 / 30, 0.0, background_variance_factor=1.0),
}
hours = {}
for label, setting in settings.items():
    result = ox.exposure_time(
        example.photon_rates, example.detector, 7.0,
        frame_time_s=example.frame_time_s, post_processing=setting,
    )
    hours[label] = float(result.time_s[0]) / 3600.0
    print(f"{label:22s} {hours[label]:.2f} h")
fig, ax = plt.subplots(figsize=(4.8, 1.8), layout="constrained")
ax.barh(list(hours)[::-1], list(hours.values())[::-1], color=neutral(0.5))
ax.set_xlabel("Hours to S/N = 7")
plt.show()
```

The time scales with $b$, so the ratio of the two times is close to the ratio of the two
values of $b$ at $m = 2$ and $m = 1$, which only the background terms change. Let's check the
estimate.

```{code-cell} ipython3
ratio = hours["AYO, pyEDITH: m = 2"] / hours["no reference: m = 1"]
estimate = (p + 2.0 * (b_detector - p)) / (p + 1.0 * (b_detector - p))
print(f"time ratio {ratio:.3f}; b ratio {estimate:.3f}")
```

## Where to go next

- The [tutorial](../tutorials/exposure_time.md) builds the equation by hand and matches the library.
- The how-to pages [set the post-processing](../how-to/set_post_processing.md) and
  [plan the frames](../how-to/plan_frames.md).
- coronagraphoto: [aperture rates and exposure time](https://coronagraphoto.readthedocs.io/en/latest/explanation/exposure_time.html)
  covers the three tables, the local zodi and the roll.
- jaxedith: [conventions](https://jaxedith.readthedocs.io/en/latest/explanation/conventions.html) lists
  each term and the settings of each community code.
- [Detector models](detector_models.md) covers the statistics behind $b$.
