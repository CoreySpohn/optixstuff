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
styles = ep.style.SourceStyles(["planet", "residual"])
example = build()
```

## Two roads end in one record

A `Rates` record holds named source rates for one aperture, here in photons per second per nanometre at the nodes of a wavelength quadrature: `planet`, `star_leakage`, `local_zodi`, `exozodi`, `thermal` and `field_sources`. It also holds the aperture's pixel count `n_pix` and a second record, `variance`, summed with the squared aperture weights.

The `thermal` field is the warm telescope's own emission. An `Instrument` built with a `WarmEmission` (the telescope temperature and an effective emissivity, warm emissivity times cold transmission) gives it through `SelectedInstrument.thermal_photon_rate_per_sr`, the Planck photon radiance times the emissivity times the collecting area, in photons per second per nanometre per steradian; a producer multiplies by the aperture solid angle. The default `warm_emission=None` is no emission. `jaxedith.rates` fills `thermal` this way. `coronagraphoto` renders it as a uniform image and records it per pixel for its aperture reads, so both producers fill the field.

```mermaid
flowchart TB
    subgraph image["Image path: coronagraphoto"]
        resp["aperture_response<br/>once per instrument and band set"]
        rec["aperture_record<br/>once per target"]
        read["aperture_rates<br/>once per planet and time"]
        scene["scene_aperture_rates<br/>every planet and time of a scene"]
        resp --> rec --> read
        rec --> scene
    end
    subgraph analytic["Analytic path: jaxedith"]
        rates["rates<br/>curves, scene, instrument, position"]
        sceneRates["scene_rates<br/>every planet and time of a scene"]
    end
    read --> R["optixstuff Rates<br/>photons/s/nm, n_pix, variance"]
    scene --> R
    rates --> R
    sceneRates --> R
    R --> det["detector.electrons<br/>QE and survival, once"]
    det --> calc["optixstuff.snr and exposure_time<br/>with PostProcessing"]
```

The image path pays once to learn what the coronagraph does to a point source and to the backgrounds. `coronagraphoto.aperture_response` places point sources on rings and records the planet throughput against separation. `coronagraphoto.aperture_record` renders the star leakage, a uniform sky and the disk once and sums each in the aperture at every half-pixel position. `coronagraphoto.aperture_rates` reads one planet from those tables, and `coronagraphoto.scene_aperture_rates` reads every planet of a scene at every time. The aperture sums come from the same images the simulator draws, so the record agrees with an aperture sum of `coronagraphoto.expected`.

The analytic path skips the images. `jaxedith.rates` takes a `PerformanceCurves` record, the scene, the instrument and a planet position, reads the curves at the planet's separation in lambda/D, and multiplies each source by the collecting area, the system throughput and the aperture. It is the scalar arithmetic of AYO and pyEDITH, evaluated per spectral node, and it returns the same `Rates` type. `jaxedith.scene_rates` is its counterpart of `coronagraphoto.scene_aperture_rates`: every planet of a scene at every time, with the same `(W, Q, K, T)` layout.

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

In those symbols,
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
# the library counts the planet once, and every other variance m times
b = p + m * (b_detector - p)
f2 = (float(pp.speckle_residual_fraction) * leak) ** 2
by_equation = 49.0 * b / (p**2 - 49.0 * f2)
by_library = float(ox.exposure_time(example.photon_rates, example.detector, 7.0, frame_time_s=example.frame_time_s, post_processing=pp).time_s[0])
print(f"p = {p:.4f} e/s, b = {b:.4f} e^2/s, f2 = {f2:.2e}")
print(f"equation {by_equation:.1f} s, exposure_time {by_library:.1f} s")
```

The detector's variance of one frame, divided by the frame length, is the whole $b$ at
$m = 1$, and the factor $m$ then multiplies everything except the planet.

## When is an exposure

An `Exposure` is the commanded event: `Exposure(time_d, pointing, plan=None, *, epoch, instrument, bands)`. It holds no scene, no observatory and no wavelength rule, so a scheduler can build one alone. `time_d` has one meaning: the start of photon collection, in days from `exposure.epoch`. It is never a midpoint and never days from a scene epoch. The epoch, the configuration name and the ordered commanded bands are static, so two events stack only when all three are equal.

A frame plan collects on gates. Frame `k` (counting from zero) collects on `[k * (frame_time_s + r), k * (frame_time_s + r) + frame_time_s]`, where `r` is the read time when the read cannot overlap collection and zero when it can. Two 10 s frames with a 4 s read between them collect on `[0, 10]` and `[14, 24]`:

```{code-cell} ipython3
frame_s, read_s, n_frames = 10.0, 4.0, 2
gates = [(k * (frame_s + read_s), frame_s) for k in range(n_frames)]
reads = [(start + frame_s, read_s) for start, _ in gates]
plan = ox.FramePlan(frame_s, n_frames)
midpoint = float(plan.collection_midpoint_s(read_time_s=read_s, overlaps_read=False))
occupied = n_frames * (frame_s + read_s)
fig, ax = plt.subplots(figsize=(5.4, 1.9), layout="constrained")
ax.broken_barh(gates, (0.1, 0.8), color=styles["planet"]["color"], label="collecting")
ax.broken_barh(reads, (0.1, 0.8), color=neutral(0.3), label="reading")
ax.axvline(midpoint, color=plt.rcParams["text.color"], lw=1.2)
ax.text(midpoint + 0.4, 1.0, f"midpoint {midpoint:.0f} s", va="bottom", fontsize=8)
ax.set_yticks([])
ax.set_ylim(0.0, 1.35)
ax.set_xlabel("Seconds after time_d")
ax.legend(frameon=False, loc="upper right", fontsize=8, ncols=2)
plt.show()
print(f"occupied time {occupied:.0f} s; midpoint of collection {midpoint:.0f} s, not {occupied / 2:.0f} s")
```

The midpoint of collection is 12 s after `time_d`. It is not half of `occupied_time_s`, which is 28 s here: the last read follows the last gate and collects nothing. `FramePlan.collection_span_s` and `FramePlan.collection_midpoint_s` take the gates as keywords, and `Exposure.collection_midpoint_s` does the same for an event:

```python
import optixstuff as ox

plan = ox.FramePlan(10.0, 2)
assert float(plan.collection_span_s(read_time_s=4.0, overlaps_read=False)) == 24.0
assert float(plan.collection_midpoint_s(read_time_s=4.0, overlaps_read=False)) == 12.0
assert float(plan.collection_midpoint_s(read_time_s=4.0, overlaps_read=True)) == 10.0
```

The result is an offset in seconds. Add it to an elapsed-seconds value, never to `time_d` in days, so that narrow execution keeps its resolution. An event with no plan is an instant, and its offset is zero. Zero frames have no midpoint and give NaN. The caller states the gates: a simulation may pass its detector's values, and archived data passes the values it recorded. A fitted `detector.read_time_s` is never the clock of archived data.

A scene states times on its own epoch. `exposure.on_epoch(scene.epoch).time_d` restates the event on that epoch: the difference of the two epochs is formed on the host and added in binary64, or refused. A float32 `time_d` cannot carry a nonzero shift, so `on_epoch` raises `hwoutils.PrecisionError` for it, and the remedy is to build the event on the target epoch from the original host date. Hardware is not a scene. A speckle field has its own `epoch`, and a caller passes `exposure.on_epoch(field.epoch).time_d` to `field.elapsed_s`.

One visit can serve two scenes on different epochs. The event is built once, on one epoch, and restated for each scene. Where the working precision is float32, the second restatement is refused and the event is rebuilt from the host date:

```python
import optixstuff as ox
from hwoutils.epoch import Epoch
from hwoutils.precision import PrecisionError

plan = ox.FramePlan(10.0, 2)
first_scene, second_scene = Epoch(2460000.5), Epoch(2461000.5)
host_jd = 2460500.5
visit = ox.Exposure(
    first_scene.days(jd=host_jd),
    ox.Pointing(0.0),
    plan,
    epoch=first_scene,
    instrument="eac1",
    bands=(ox.Band(500.0, 600.0),),
)
assert visit.on_epoch(first_scene) is visit
try:
    on_second = visit.on_epoch(second_scene)
except PrecisionError:
    on_second = ox.Exposure(
        second_scene.days(jd=host_jd),
        visit.pointing,
        visit.plan,
        epoch=second_scene,
        instrument=visit.instrument,
        bands=visit.bands,
    )
assert on_second.epoch == second_scene
```

Archived data states its own gates. The wavelength rule that serves an event is a separate object, the `SpectralSampling`, described in [grids and spectra](grids_and_spectra.md).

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

The jaxedith validation tests use the first convention. `tests/validation/test_pyedith.py`
compares `jaxedith.rates` and `optixstuff.exposure_time` against a stored pyEDITH run, whose own
multiplier is 2, and the science time agrees at float64 rounding. `tests/validation/test_ayo.py`
compares the rates against the AYO calibration workbook, and its reference cases use $m = 2$
for the time.

## Where to go next

- The [tutorial](../tutorials/exposure_time.md) builds the equation by hand and matches the library.
- The how-to pages [set the post-processing](../how-to/set_post_processing.md) and
  [plan the frames](../how-to/plan_frames.md).
- coronagraphoto: [aperture rates and exposure time](https://coronagraphoto.readthedocs.io/en/latest/explanation/exposure_time.html)
  covers the three tables, the local zodi and the roll.
- jaxedith: [conventions](https://jaxedith.readthedocs.io/en/latest/explanation/conventions.html) lists
  each term and the settings of each community code.
- [Detector models](detector_models.md) covers the statistics behind $b$.
