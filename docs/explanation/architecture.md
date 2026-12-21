---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Architecture

optixstuff is the thin shared hardware dependency for the HWO
simulation suite. This page covers the hardware objects it
provides and the three-axis design (wavelength / position / time).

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
from optixstuff.spectral import Band, Transmission

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
neutral = ep.style.neutral
styles = ep.style.SourceStyles(
    ["planet", "star leakage", "local zodi", "exozodi", "detector", "residual"]
)
```

## The role of optixstuff

`optixstuff` provides **composable hardware objects** (pupil,
throughput elements, coronagraph backend, detector) and three containers
that bundle them: a `Telescope` (the pupil and the throughput every mode
shares), named `Instrument` configurations (what one observing mode adds
to the telescope) and an `Observatory` that holds one telescope and its
configurations. The hardware objects hold attributes
like quantum efficiency curves, throughput, dark-current
rates, and pixel scales; downstream tools query those attributes to
do their own work.

One screen maps who owns what and which call takes which:

| Object | Owns | Built by | Taken by |
|---|---|---|---|
| `AbstractPupil` (`SimplePupil`, `SegmentedPupil`) | collecting area, diameters, optional `pupil_id` | you | `Telescope` |
| `Telescope` | one pupil, the shared mirror-coating train | you | `Observatory` |
| `Instrument` | one named configuration: its train, coronagraph, detector, disperser, speckle field, flux scale, warm emission | you | `Observatory` |
| `Observatory` | one telescope, the tuple of configurations, the optional observer (the telescope's trajectory) | you | `Observatory.select(name)` |
| `SelectedInstrument` | two references, a telescope and one configuration; no leaf of its own | `observatory.select(name)` | rate, image and exposure-time calls |

An `Exposure` holds only the name of the configuration it observes with; the
caller selects it. A `SelectedInstrument` is built on use and is never stored
in a model, an `Exposure` or a record.

It does **not** simulate. There is no "simulate this observation"
entry point in optixstuff. Instead:

1. **Analytic aperture rates** (jaxEDITH) ask "given this hardware,
   these performance curves and this target, what is the per-aperture
   count rate?" The hardware attributes are inputs.
2. **2D image simulation** (coronagraphoto) asks "given this hardware
   and this scene, what does the detector see?" The same hardware
   attributes are inputs.

Both tools need the same hardware definition. optixstuff is the shared
source of truth: change the detector's QE here and both your ETC
numbers and your simulated images update together on the next import.

## The abstractions

```mermaid
flowchart TB
    AOE[AbstractOpticalElement]
    AUE[AbstractUniformElement]
    CT[ConstantThroughput]
    ST[TransmissiveElement]
    AP[AbstractPupil]
    SP[SimplePupil]
    AC[AbstractCoronagraph]
    IMG[AbstractImagingCoronagraph]
    SCENE[AbstractSceneCoronagraph]
    AD[AbstractDetector]
    ID[IdealDetector]
    D[Detector]
    TEL["<b>Telescope</b>"]
    OP["<b>Instrument</b><br/>(named configuration)"]
    OBS["<b>Observatory</b>"]

    AOE --> AUE
    AUE --> CT
    AUE --> ST
    AP --> SP
    AC --> IMG
    IMG --> SCENE
    AD --> ID
    AD --> D

    SP -.-> TEL
    CT -.-> TEL
    TEL -.-> OBS
    OP -.-> OBS
    CT -.-> OP
    ST -.-> OP
    AC -.-> OP
    ID -.-> OP
    D -.-> OP
```

Five families of abstract base + concrete implementations, composed
into a `Telescope` and named `Instrument` configurations, held by one
`Observatory`:

| Family | Abstract base | Concrete examples |
|---|---|---|
| Pupil geometry | `AbstractPupil` | `SimplePupil`, `SegmentedPupil` |
| Throughput-affecting element | `AbstractOpticalElement` | `ConstantThroughput`, `TransmissiveElement` |
| Coronagraph backend | `AbstractCoronagraph` | `AbstractTableCoronagraph` providers, `MultiBandCoronagraph` |
| Detector | `AbstractDetector` | `IdealDetector`, `Detector` |
| Composition containers | (none) | `Telescope`, `Instrument`, `Observatory` |

## What throughput elements stand in for

`ConstantThroughput` and `TransmissiveElement` represent optical losses.
Tabulated responses use `optixstuff.spectral.Transmission`,
which interpolates linearly and is zero outside its table. `Transmission.from_band`
represents a unit bandpass; constant optical losses use a scalar
`ConstantThroughput`. Mapping to real hardware:

| Concrete element | Represents |
|---|---|
| `ConstantThroughput` | Flat-reflectivity mirror coating, broadband neutral-density filter, fold mirror with achromatic reflectivity |
| `TransmissiveElement` | An element holding a `Transmission`: mirror reflectivity curves, bandpass filters, dichroics, other filters |

A real instrument has many individual physical components (primary
mirror, secondary, deformable mirror, fold mirrors, polarisers,
bandpass filters, dichroics, lenses), each with its own throughput
curve. In optixstuff they all enter the radiometric model the same
way: "a wavelength-dependent fraction that scales the incoming flux."
The `Telescope` holds the `tuple[AbstractOpticalElement, ...]` every mode
shares (mirror coatings) and each `Instrument` holds the one of its own
(filters, relay optics). A train's throughput is the product of its elements'
`get_throughput(wavelength_nm)`. An element may carry an optional `name`,
which addresses it in a model path; an unnamed element is addressed by
position, and explicit names must be unique within a train:

Here a telescope with two mirror coatings is shared by two configurations, an imager with a
bandpass filter and a spectrograph with a lossier relay. Each configuration's train multiplies
the telescope's, and the telescope's factor is paid once however many modes use it.

```{code-cell} ipython3
detector = ox.Detector(pixel_scale_arcsec=0.01, shape=(64, 64), qe=0.9)
telescope = ox.Telescope(
    ox.SimplePupil(circumscribed_diameter_m=7.2, collecting_area_m2=33.6),
    attenuating_elements=(
        ox.ConstantThroughput(throughput=0.95, name="primary"),
        ox.ConstantThroughput(throughput=0.95, name="secondary"),
    ),
)
imager = ox.Instrument(
    "imager",
    attenuating_elements=(
        ox.ConstantThroughput(throughput=0.97, name="fold"),
        ox.TransmissiveElement(
            Transmission([480.0, 500.0, 600.0, 620.0], [0.0, 0.9, 0.9, 0.0]), name="filter"
        ),
    ),
    detector=detector,
)
spectrograph = ox.Instrument(
    "spectrograph",
    attenuating_elements=(ox.ConstantThroughput(throughput=0.6, name="relay"),),
    detector=detector,
)
observatory = ox.Observatory(telescope, (imager, spectrograph))
for name in observatory.names:
    selected = observatory.select(name)
    print(f"{name:13s} system throughput at 550 nm {float(selected.system_throughput(550.0)):.3f}")
print(f"telescope train alone: {float(telescope.throughput(550.0)):.4f} = 0.95 x 0.95")
```

Each element multiplies the light by its throughput, so the running product falls element by
element. The two configurations share the first two steps, which belong to the telescope, and
part ways afterwards.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(5.2, 2.8), layout="constrained")
for name, style in (("imager", {"color": neutral(0.5), "linestyle": "-"}), ("spectrograph", {"color": plt.rcParams["text.color"], "linestyle": "--"})):
    selected = observatory.select(name)
    elements = (*telescope.attenuating_elements, *selected.instrument.attenuating_elements)
    running = np.cumprod([1.0] + [float(e.get_throughput(550.0)) for e in elements])
    ax.plot(range(len(running)), running, marker="o", label=name, **style)
    ax.annotate(f"{running[-1]:.3f}", (len(running) - 1, running[-1]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8)
ax.set_xticks(range(5), ["start", "primary", "secondary", "fold or relay", "filter"], fontsize=8)
ax.set_xlim(-0.3, 4.7)
ax.set_ylabel("Running throughput")
ax.legend(frameon=False, fontsize=8)
plt.show()
```

The abstraction lets you swap real-instrument throughput curves in
and out without changing how downstream tools consume the result.
Higher-fidelity elements (e.g. one with a position-varying vignetting
profile) can subclass `AbstractOpticalElement` directly to use the
position axis, as the next section describes.

## The three-axis design

A response can depend on wavelength, on where in the field it is read, and on when. The
interfaces carry all three axes, with defaults, so a simple element ignores the axes it does
not use and a richer one can use them without changing what downstream code calls. Let's look
at one object per axis from the observatory above: the imager's effective area against
wavelength, the planet's detector position against roll, and the frame plan's live and
occupied time against the number of frames.

```{code-cell} ipython3
from optixstuff import Pointing

imager_view = observatory.select("imager")
wavelengths = np.linspace(470.0, 630.0, 200)
rolls = np.linspace(0.0, 360.0, 181)
planet_xy = np.array([[float(v) for v in Pointing(r).detector_offsets_arcsec(0.10, 0.05, -1)] for r in rolls])
read_detector = ox.Detector(pixel_scale_arcsec=0.01, shape=(8, 8), qe=0.9, read_time_s=20.0, overlaps_read=False)
counts = np.arange(1, 7)
plans = [ox.FramePlan(100.0, float(n)) for n in counts]
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), layout="constrained")
axes[0].plot(wavelengths, [float(imager_view.effective_area_m2(w)) for w in wavelengths], color=neutral(0.9))
axes[0].set_xlabel("Wavelength [nm]")
axes[0].set_ylabel(r"Effective area [m$^2$]")
axes[0].set_title("Wavelength", fontsize=9)
axes[1].plot(planet_xy[:, 0], planet_xy[:, 1], color=styles["planet"]["color"])
axes[1].plot([0.0], [0.0], marker="*", color=styles["star leakage"]["color"], linestyle="")
axes[1].set_aspect("equal")
axes[1].set_xlabel("x [arcsec]")
axes[1].set_ylabel("y [arcsec]")
axes[1].set_title("Position, roll 0 to 360 deg", fontsize=9)
axes[2].plot(counts, [float(p.live_time_s) for p in plans], color=neutral(0.5), label="live")
axes[2].plot(counts, [float(p.occupied_time_s(read_detector)) for p in plans], color=neutral(0.9), label="occupied")
axes[2].set_xlabel("Frames of 100 s")
axes[2].set_ylabel("Time [s]")
axes[2].set_title("Time", fontsize=9)
axes[2].legend(frameon=False, fontsize=8)
plt.show()
```

The detector exposes `quantum_efficiency(wavelength_nm)` for spectral yield, and every
detector subclass shares the same `electrons`, `mean_and_variance` and `draw` contract.
`IdealDetector` supplies QE one, and `Detector` supplies constant or measured spectral QE.
Frame duration belongs to `FramePlan`.

## Observatory, configurations and the selected view

`Observatory` is an `eqx.Module` (PyTree-registered) that holds one
`Telescope` and a tuple of named `Instrument` configurations. A configuration
holds what one observing mode adds to the telescope and does not know the pupil.
This sketch lists the fields in a readable order and is not the class definition.

```python notest
import equinox as eqx
from jaxtyping import Array
from optixstuff import (
    AbstractCoronagraph,
    AbstractDetector,
    AbstractDisperser,
    AbstractOpticalElement,
    AbstractSpeckleField,
)


class Instrument(eqx.Module):
    name: str  # unique in the observatory, a valid model-path key
    attenuating_elements: tuple[AbstractOpticalElement, ...] = ()
    coronagraph: AbstractCoronagraph | None = None
    detector: AbstractDetector
    disperser: AbstractDisperser | None = None
    speckle: AbstractSpeckleField | None = None
    flux_scale: Array = 1.0  # dimensionless flux calibration
    # every field after name is keyword-only
```

The disperser and speckle slots are optional: a disperser marks an IFS
configuration and a speckle field adds time-varying leakage on top of the
coronagraph's deterministic floor. A configuration with no coronagraph is a
curve-only configuration.

Callers do not read a configuration directly. `observatory.select(name)`
returns a `SelectedInstrument`, a view that holds exactly two references (the
telescope and the configuration) and no leaf of its own. It is derived on
every call, so a gradient with respect to the observatory flows through it to
the owner, and the pupil area, for one, exists once however many configurations
there are. The view answers the quantities the readers use.

- `system_throughput(wavelength_nm)`: the telescope's train times the
  configuration's train at a wavelength
- `effective_area_m2(wavelength_nm)`: collecting area times that
  throughput times `flux_scale`, the one place they are combined; a
  simulator multiplies a source's photon flux density by it. `flux_scale` is
  the dimensionless absolute flux calibration, one by default, linear in every
  rate
- `detector.quantum_efficiency(wavelength_nm)`: detector QE at that wavelength
- `spectral_breaks_nm()`: union of the telescope, element, coronagraph,
  detector, disperser and speckle breaks for host quadrature construction
- `coronagraph`: the configuration's coronagraph bound to the telescope with
  `for_telescope`, which refuses a product whose lambda/D frame has another
  diameter than the pupil or whose declared `pupil_id` differs from the
  pupil's; two unknown identifiers are not a match (`pupil_match` reports
  `"unverified"`)
- `owner_path(attribute)`: where the accessor reads, relative to the
  observatory, such as `instruments[imager].detector`, for fit footprints

The detector, and every other component of a configuration, is read through the
view in library code, so a later change to where a component lives touches no
consumer.

Edit an observatory with `eqx.tree_at`, then select. A raw assignment is not
revalidated until the next `select`, which repeats the pupil checks. Let's give the telescope a
larger collecting area and compare the two configurations before and after.

```{code-cell} ipython3
import equinox as eqx

bigger = eqx.tree_at(lambda o: o.telescope.pupil.collecting_area_m2, observatory, 40.0)
fig, ax = plt.subplots(figsize=(5.0, 2.4), layout="constrained")
rows = []
for name in observatory.names:
    before = float(observatory.select(name).effective_area_m2(550.0))
    after = float(bigger.select(name).effective_area_m2(550.0))
    rows.append((name, before, after))
    print(f"{name:13s} effective area at 550 nm: {before:.2f} -> {after:.2f} m^2")
positions = np.arange(len(rows))
ax.barh(positions - 0.18, [r[1] for r in rows], height=0.32, color=neutral(0.4), label="33.6 m$^2$ pupil")
ax.barh(positions + 0.18, [r[2] for r in rows], height=0.32, color=neutral(0.9), label="40 m$^2$ pupil")
ax.set_yticks(positions, [r[0] for r in rows])
ax.set_xlabel(r"Effective area at 550 nm [m$^2$]")
ax.legend(frameon=False, fontsize=8, loc="upper right")
plt.show()
```

Both configurations changed, because the one pupil is held once by the telescope.

The observatory also holds the observer, the trajectory of the telescope
(an `orbix.observatory.AbstractObserver`), in its `observer` field. Field
sources and field galaxies move by parallax, and their parallax is measured
from the observer's position, so the observer belongs to the observatory: it
stays the same when the telescope or an instrument is swapped. It is not part
of the selected view: `SelectedInstrument` holds the telescope and one
configuration, and `image_reads()` lists the hardware paths of that view only.
An image of a scene with field sources reads `observatory.observer` as well. The
default is `None`, not stated; a renderer refuses a scene with field sources
until one is set, and renders any other scene. To add an observer to a built
observatory, replace the field:

```python notest
import dataclasses

from orbix.observatory import L2HaloObserver

observatory = dataclasses.replace(observatory, observer=L2HaloObserver.from_default())
```

A tabulated observer (`orbix.observatory.PrecomputedObserver`) covers only its
table's span. A renderer checks a concrete event time against that span and
refuses one outside it; a traced time cannot be checked, so the caller checks
it on the host before the trace.

Two configurations built from one detector (or coronagraph) object hold
independent copies of its leaves: changing the detector of one leaves the other
unchanged. The container does not own simulation logic; it just holds hardware.
Simulators (coronagraphoto, jaxEDITH) consume the view, query its throughput and
QE, and produce rates. `snr` and `exposure_time` reduce those rates to
science-level outputs. [How an exposure time is computed](exposure_time.md)
follows both producers to that reduction.

## Photon rates, electrons, and detector noise

Scene readers supply photon `Rates` at `optixstuff.spectral.Quadrature` nodes.
`detector.electrons(rates)` applies survival and QE at each
node, then integrates into electron `Rates`. This is the only detector
yield conversion. Optical throughput remains upstream of that boundary.

The observer chooses a frame duration and calls
`frames_for_time(time_s, frame_time_s)` to obtain a `FramePlan`.
`detector.mean_and_variance(electrons, plan)` computes the electron budget;
`detector.draw(key, electrons, plan)` samples that budget with per-pixel
Poisson counts, optional excess gain noise, and Gaussian read noise.
Combine sources before drawing so detector noise is counted once.

See [detector models](detector_models.md) for units, shapes, timing, and the
explicit excess-noise distribution.

## Named trials

A single `Rates` has one status word, even for a whole image. Use `Trials`
when a planet, epoch or other hypothesis needs its own result and status.
Declare which leading axes each input varies over. For example, given a
table of scale factors shaped `(2, 3)` and a shared photon spectrum on a
quadrature of any size, including `(2, 3)`, write

```python
inputs = ox.Trials(
    (scale, spectrum),
    axes={"planet": ("b", "c"), "epoch": (8, 3, 6)},
    layout=(("planet", "epoch"), ()),
)
photons = inputs.map(
    lambda pair: ox.Rates(rule, "photon", planet=pair[0] * pair[1]),
    shared=("star_leakage", "local_zodi", "exozodi", "thermal", "field_sources"),
)
electrons = photons.map(detector.electrons)
```

`photons.values.planet` has axes (planet, epoch, band, node).
The empty layout `()` keeps the spectrum shared. The quadrature stays
shared in both aperture moments, as do the explicitly listed zero sources.
The detector sees one spectrum at a time. Its result has a band vector
per trial in `electrons.values.planet` and one word per trial in
`electrons.values.status`. Use `map` for subsequent scalar operations too.

Axis keys are static strings or integers. Boolean keys would alias 0 and 1,
so they are rejected. Put actual times in an `("epoch",)` leaf.
`select("epoch", (3, 8))` reorders the values and mask together.
`zip` requires identical keys in identical order and intersects the masks.
For padded batches, pass a boolean `valid` array covering all trial axes.
Check it separately from coverage and status. Before evaluation, `map`
replaces padded floating inputs with ones and discrete inputs with zeros.
The kernel must have a finite derivative there. The mapped outputs are zero on
padding. Use `sum("epoch")` on a mapped array to omit padding and keep
the other axes. An empty or fully padded slice has a zero sum and false
validity. This holds even after the last trial axis has been removed.

## S/N and exposure time

`snr(rates, detector, time_s, frame_time_s=..., post_processing=...)` and
`exposure_time(rates, detector, target_snr, ...)`, which take `frame_time_s` and
`post_processing` as required keywords, reduce one aperture's `Rates` to S/N or to the
continuous live time that reaches a target. They read `detector.mean_and_variance`, so the
analytic reduction and a drawn image share one statistical model. The equation, each of its
terms and the convention of each published code are in
[how an exposure time is computed](exposure_time.md), and the
[tutorial](../tutorials/exposure_time.md) builds it by hand.

`PostProcessing` holds the assumptions of the subtraction: two residual fractions and the
background variance factor `m`. It has no default, and neither calculator accepts a missing
one, because the caller states whether a reference image is subtracted. An unreachable
target has `valid` False and a time of NaN; round a reachable time with `frames_for_time`.

## Reference

The sections below are the details a maintainer or an integrator needs: file formats, the
meaning of every field of a record, and the conventions that keep two precisions consistent.

### When an exposure collects

An `Exposure` is the commanded event: `Exposure(time_d, pointing, plan=None, *, epoch, instrument, bands)`. It holds no scene, no observatory and no wavelength rule, so a scheduler can build one alone. `time_d` has one meaning: the start of photon collection, in days from `exposure.epoch`. It is never a midpoint and never days from a scene epoch. The epoch, the configuration name and the ordered commanded bands are static, so two events stack only when all three are equal.

A frame plan collects on gates. Frame `k` (counting from zero) collects on `[k * (frame_time_s + r), k * (frame_time_s + r) + frame_time_s]`, where `r` is the read time when the read cannot overlap collection and zero when it can. Two 10 s frames with a 4 s read between them collect on `[0, 10]` and `[14, 24]`:

```{code-cell} ipython3
frame_s, read_s, n_frames = 10.0, 4.0, 2
gates = [(k * (frame_s + read_s), frame_s) for k in range(n_frames)]
reads = [(start + frame_s, read_s) for start, _ in gates]
gate_plan = ox.FramePlan(frame_s, n_frames)
midpoint = float(gate_plan.collection_midpoint_s(read_time_s=read_s, overlaps_read=False))
occupied = n_frames * (frame_s + read_s)
fig, ax = plt.subplots(figsize=(5.4, 1.9), layout="constrained")
ax.broken_barh(gates, (0.1, 0.8), color=neutral(0.8), label="collecting")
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

### PSFlet template packs

`LensletDisperser.psflet_pack_path` points to a version 2 `.npz` file. At each
field anchor and wavelength, the template is centered on the PSFlet centroid.
The optional `centroids` entry gives the `(dx, dy)` offset in detector pixels
from the dispersion-model centroid to that template origin. If a tilt
displaces a PSFlet by 0.3 pixel in positive x, its `centroids` entry is
`(0.3, 0)` and its template is centered on zero. Regenerate version 1 packs
before loading them with `load_psflet_pack`. Offset coordinates must form a
finite, strictly ascending, uniform axis both on input and after rounding to
float32. This lets either precision lane write a pack that both lanes can read.

External writers must declare `template_origin = "centroid"` as a string in
the format 2 archive. `load_psflet_pack` refuses packs from earlier format 2
writers that omitted this field. Regenerate those packs before loading.

### Exposure pointing

An `Exposure` is the commanded event. It holds `Pointing(roll_deg, offset_mas=None)`
alongside its start time, an optional frame plan, and three static facts: the
`epoch` that `time_d` counts from, the `instrument` configuration name and the
commanded `bands`. The wavelength rule is a separate `SpectralSampling` passed
beside it. A consumer that needs days from a scene epoch calls
`exposure.on_epoch(scene.epoch).time_d` on the host. Construct an
exposure with `pointing=Pointing(roll_deg)` for an on-axis target. The roll and
any supplied offset are floating-point leaves, so a fit can address them at
`exposure.pointing.roll_deg` and `exposure.pointing.offset_mas`.

See [pointing and detector coordinates](grids_and_spectra.md#pointing-and-detector-coordinates)
for the frame, sign, and units of the offset.

### Aperture frames, images, and performance records

A pupil stores collecting area independently of its two diameter conventions.
The diameters, and a segmented pupil's segment size and gap, are structural:
static host floats in float64, fixed at construction, so a pupil's frame and
its sampled mask do not depend on the precision of its leaves. The collecting
area is the pupil's only leaf, the quantity to batch, differentiate or fit. A
traced or array diameter is refused at construction; to change a diameter,
build a new pupil; the next `select` repeats the frame check against it. A
`SimplePupil` stores its diameters, so `dataclasses.replace` sets one. A
`SegmentedPupil` derives its diameters from the ring count, the segment size and
the gap, so neither `eqx.tree_at` nor `dataclasses.replace` sets one: build it
again with the segment size and gap scaled together, which scales every length
of the layout by one factor. The resized pupil is another prescription and does
not inherit the old `pupil_id`.

```python
import math

from optixstuff import SegmentedPupil

pupil = SegmentedPupil(n_rings=2, segment_point_to_point_m=1.2, segment_gap_m=0.01)
scale = 8.0 / pupil.circumscribed_diameter_m
resized = SegmentedPupil(
    n_rings=pupil.n_rings,
    segment_point_to_point_m=pupil.segment_point_to_point_m * scale,
    segment_gap_m=pupil.segment_gap_m * scale,
)
assert math.isclose(resized.circumscribed_diameter_m, 8.0)
```

`pupil.frame(reference_wavelength_nm, convention="circumscribed")` creates a
shared `Frame` without asking the consumer to repeat a diameter conversion.
For segmented apertures the inscribed circle follows the scalloped outer outline,
bridging perimeter gaps; the internal segment gaps reduce collecting area only
through the declared segment sizes, and do not define the aperture diameter.

```{code-cell} ipython3
segmented = ox.SegmentedPupil(n_rings=2, segment_point_to_point_m=1.2, segment_gap_m=0.01)
grid = ox.PixelGrid.regular((240, 240), 1.2 * 1.3 / 240, "pupil_diameter")
half = 120 * grid.step
fig, ax = plt.subplots(figsize=(3.4, 3.4), layout="constrained")
ax.imshow(np.asarray(segmented.amplitude(grid)), cmap=hwostyle.cmaps.pupil, extent=(-half, half, -half, half), origin="lower")
for convention, style in (("circumscribed", "--"), ("inscribed", ":")):
    radius = segmented.diameter(convention) / 2 / segmented.circumscribed_diameter_m
    ax.add_patch(plt.Circle((0, 0), radius, fill=False, color=neutral(0.4), linestyle=style, label=f"{convention} diameter"))
ax.legend(frameon=False, fontsize=7, loc="lower center")
ax.set_xlabel(r"$x$ [$D_\mathrm{circ}$]")
ax.set_ylabel(r"$y$ [$D_\mathrm{circ}$]")
plt.show()
print(f"circumscribed {segmented.circumscribed_diameter_m:.2f} m, inscribed {segmented.inscribed_diameter_m:.2f} m")
```

Select the model for a wavelength with `coronagraph_at(wavelength_nm)`. An imaging model's
`at_wavelength(wavelength_nm)` returns its `source_grid`, `stellar_grid` and
`sky_grid`. Source offsets and stellar diameters use their respective native
frames. The target grid defines the output units, frame and pixel centers.

`source_psfs` returns an image and a validity flag for each source.
`stellar_map` returns the finite-star image, and `uniform_sky_map` describes
extended illumination.
A scene-capable band provides `render_scene(scene, wavelength_nm, grid=target)`.
The result includes a validity flag covering every illuminated position.

| Product | Image measure | Image quantity |
|---|---|---|
| PSFs and stellar maps on a requested grid | `Measure.integral()` | `stellar_flux_fraction` |
| Uniform-sky map | `Measure.intensive()` | `transmission` |
| Extended scene | `Measure.integral()` | Input scene quantity |

Transmission is dimensionless. A native PSF table retains the sampling declared
by its producer. A requested grid receives the fraction of unocculted source
flux collected by each pixel.

`PerformanceCurves` is the coronagraph characterization: a record of profiles
on one lambda/D axis for one aperture rule, built by `performance_curves`.
No simulation reads it from the coronagraph slot; a provider that stores records
hands them out as data, and `record.evaluate(name, separation_lod)` is the one
read; the leakage fields and `raw_contrast` also take `stellar_diameter_lod` (see
below). `leakage_density_lod2` is already per square lambda/D; no pixel-area
correction belongs in consumers. Post-processing may divide that density, or raw
contrast, by `ppf`; `optixstuff.PostProcessing.speckle_residual_fraction` owns the
residual. No noise floor is a coronagraph property.
For table images, `stellar_map(..., grid=None)` and `source_psfs(..., grid=None)`
return native samples and product metadata. An explicit grid requests pixel
integration, including at native pitch.
The record's contrast identity holds at measured knots; `PerformanceCurves`
interpolates the five fields in their declared spaces independently between knots.
The leakage fields and `raw_contrast` carry one profile per stellar diameter of
the product (`stellar_diameters_lod`, in the record's lambda/D, shape `(K, S)`),
so a star's size is part of the read: `evaluate` interpolates the log profile
between diameters with a cubic spline on the measured diameter axis. Range
checks, knot matches, and interval selection use float32 coordinate resolution
in both lanes. The measured diameters must remain distinct on that grid.
A query matching a knot uses that row and its separation slope. Between knots
the polynomial uses the query at working precision.

The shipped product tabulates 12 stellar diameters, from 0 and 0.001 to
1.0 lambda/D, doubling the diameter between positive knots. In the diameter
benchmark, the curves route agreed with the image route to 0.14 percent at
0.045, 0.5 percent at 0.09, 3.8 percent at 0.18, 10 percent at 0.36 and
19 percent at 0.71 lambda/D, for separations of 2.9 to 11 lambda/D. The maps
supply values at the knots, so the larger between-knot residuals limit the
comparison. A Sun at 10 pc is 0.032 lambda/D at 1 micron. A diameter beyond
the last knot raises. At the tabulated diameters the record agrees with the
ring mean of that plane to 0.14 percent up to 0.126 lambda/D and 0.6 percent
from 0.25 lambda/D. A record prepared from one stellar image holds one profile
and serves only a star of that diameter.

`bandpass` is a `optixstuff.spectral.Band` or `None` for unknown coverage;
each child of a multiband model must declare its interval. The first child
covering the requested wavelength supplies the model, including at a shared
edge. Dispatch rounds both coordinates to the float32 wavelength grid before
applying the wavelength merge rule (strictly less than four spacings, with a
1e-9 nm floor). For a single-wavelength product, band dispatch uses the mean
of the two rounded observing-band edges. For a band-averaged product whose
original edges satisfy the merge rule, no positive-width tile fits. A point
observation is allowed, as is an explicit wide-band override.

### Speckle excess

`AbstractSpeckleField` owns a native `lod` `grid` with its `Frame`, a static
`epoch` and an `epoch_d` clock origin. It remains the interface for nonlinear implementations,
including replayed intensity cubes. `LinearSpeckleField` supplies the common
law for coefficient-driven fields; subclasses implement
`coefficients(*, elapsed_s)` and never read `epoch_d`. A field runs on its own
clock: every method takes `elapsed_s`, seconds since the field's clock origin.
`epoch_d` places that origin in days from the field's own `epoch`, and
`field.elapsed_s(time_d)` is the one conversion from a time stated on that
epoch; a caller passes `exposure.on_epoch(field.epoch).time_d`. Hardware never
reads a scene epoch. Wavelengths
are nm and exposure durations are seconds.

A `FocalResponse` stores the linear family's nominal amplitude density
`e_nom` and sensitivity density `G` with shapes `(L, ny, nx)` and
`(L, n_modes, ny, nx)`. Each of the L planes has a wavelength in
`wavelengths_nm` and an unocculted `input_energy`. A single plane keeps
the leading axis. For a real floating command vector, `response.increment(eps)`
returns the change in amplitude density. The checked read
`response.field(eps, wavelength_nm=...)` adds the nominal density and
reports a status per plane. Omitting the wavelength selects all planes.
`response.per_pixel()` supplies the amplitudes for the stable excess law
`[2 Re(conj(e_nom) G eps) + |G eps|^2] / input_energy`.

State `wavelength_law="opd"` for optical path differences, whose phase
sensitivity scales by `reference_wavelength_nm / wavelength_nm`. State
`"amplitude"` for achromatic fractional-amplitude modes, and `None` for a
response tabulated at wavelength nodes, where the consumer reads each
sensitivity as given. For one mode with zero nominal field and a 500 nm
reference, the halo at 1000 nm is 0.25 times the 500 nm halo for `"opd"`
and equal to it for `"amplitude"`. Passing `wavelength_law="opd"`
reproduces the old behavior.

`realize(wavelength_nm=..., elapsed_s=...)` returns a `SpeckleRealization`
holding an `Image` on `self.grid`, with `Measure.integral()`,
`stellar_flux_fraction`, `band_limited`, and `zero` metadata, and an int32
status word per wavelength and time. A table interpolates complex
amplitudes and energy before forming intensities. Its `exact_node` flag
distinguishes an original node from an interpolated sample. Only
a stored node is certified. For any law a plane is valid only where the
record covers its wavelength and bounds the
field error of its displacement within the tolerance. A response with no record
has no bound and reports `NO_LINEAR_BOUND`; a displacement or wavelength past a
bound reports `OUT_OF_LINEAR_RANGE`; a nonfinite input or pixel
reports `NONFINITE`. A change of energy or uniform pitch through
`response.rescaled` rescales the bound, clears the measured probes and
uses a fresh tolerance (zero by default). Wavelength and time arrays form
an outer product. Wavelength axes
lead time axes, followed by `(y, x)`. A `(W, Q)` wavelength array has axes
`("band", "quadrature")`. Native coordinates describe lambda/D at each node:
its angular basis is `grid.basis * grid.frame.lod_to_arcsec(node_nm)`.
Convert each node grid with `grid.to_arcsec(node_nm)` before resampling to a
fixed detector. The same Frame conversion applies to native coronagraph
products, whose stored reference grid remains explicit.

`broadened(quadrature=..., elapsed_s=...)` integrates all realized nodes at fixed
native lambda/D coordinates, dividing the nm weights by their per-band sum.
The output retains flux-fraction units and the band axis. It cannot replace
node-level resampling and spectral weighting for a fixed angular detector.
`realize_average(..., start_elapsed_s=..., exposure_s=..., n_sub=8)` averages
realized Images with the midpoint rule, retaining metadata. Both combine the
status words they read by bitwise or.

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

`epoch_d` is a static host float64 origin, never a leaf. `elapsed_s(time_d)`
subtracts a nonzero epoch in binary64. Python numbers, NumPy float64 or
integer arrays, and concrete float64 JAX arrays can reach the host with their
original precision. With x64 disabled, the host differences those times before
converting elapsed seconds to float32. Traced absolute subtraction requires
x64. A reduced-precision floating time at a nonzero epoch raises
`hwoutils.PrecisionError` in either lane. Use the original data to form elapsed
seconds on the host or to reconstruct the binary64 absolute time. Deep-contrast calculations also require
float64/complex128 arrays.
