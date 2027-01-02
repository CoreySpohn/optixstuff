---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Architecture

optixstuff says what an optic, a pixel grid, a band, a pose and a plan of frames are, so
that the libraries around it can pass them to each other. It holds no telescope, no
detector and no scene. Besides the contracts it holds the closed forms of `toy_optics`,
which stand in for an instrument in tests, and the statistics that turn the fields of
other libraries into light.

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

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
neutral = ep.style.neutral
```

## Who holds what

| Object | What it says | Who makes it |
|---|---|---|
| `optics.AbstractOptics` | the contract of an optic: light on the sky in, a density in the focal plane out | `TableOptics` of yippy from a delivered package, `LiveOptics` of physicaloptix from a path, `PublishedCoronagraph` of jaxedith from numbers in print, `ToyCoronagraph` here from a closed form |
| `camera.AbstractCamera` | the contract of a spectrograph between the optics and the detector | `LensletSpectrograph` of coronachrome, `ToySpectrograph` here |
| `delivered_star.DeliveredStar` | starlight that somebody else worked out, in front of an optic for all other light | `star_of`, `star_from_series` |
| `grids.PixelGrid`, `grids.Image`, `light.Image` | where samples are, in which unit, and which of them are unknown | everybody |
| `light.BandRule`, `light.Passband`, `spectral.Band`, `spectral.Transmission` | a band, its wavelength nodes, and what an instrument makes of light between them | the instrument of coronagraphoto |
| `light.Wavefront`, `history.WavefrontHistory` | what an exposure adds to the wavefront of an optic, by mode or against time | tiptilt, physicaloptix, you |
| `attitude.AttitudeResponse` | how the modes of an optic answer to the roll of the telescope and to its pitch against the Sun, each by an amount that nobody knows | you, from a thermal budget or a guess of its size |
| `wavefront_error.WavefrontError`, `wavefront_error.PowerLawWavefrontError` | how large the errors of such a mirror are at each scale, and how long they last | you, from a budget or a measured curve |
| `wavefront_error_map.WavefrontErrorMap` | the errors of this one mirror | a fit of photomancy, or a draw |
| `light.Pose`, `Pointing`, `FramePlan` | where the detector sits, where the telescope points, and which frames are taken | you |
| `aperture_table.ApertureTable`, `apertures.Circular` | a circle on pixels, and the light of a point source in it against place | `reduce_to_apertures` of coronagraphoto |
| `warm_surface.WarmSurface` | what a warm mirror or window emits | you |
| `SegmentedPupil`, `SimplePupil`, `Outline`, `Placement` | the edge of an aperture in meters, and where a part is | you, for physicaloptix |

What is not here has one owner each:

| Question | Owner |
|---|---|
| Which telescope, detectors and instruments are there, and what is an `Exposure`? | `coronagraphoto.observatory`, `coronagraphoto.exposure` |
| How does a detector turn light into electrons, and with what noise? | `chargedup.integration`, `chargedup.counting` |
| How long until a planet reaches a signal-to-noise ratio? | `coronagraphoto.aperture_counts`, and `jaxedith.counts` for published numbers |
| Which stars, planets and dust are there? | `skyscapes` |
| What is the wavefront of a real mirror and mask? | `physicaloptix` |
| How likely is a recorded frame? | `coronagraphoto.visit`, with the laws of `priorities` |

`hwoutils` and `priorities` are libraries that optixstuff depends on. `hwoutils` holds the
status words, unit conversions and checks of values that the suite shares. `priorities`
holds the laws of chance that the suite shares, such as a Gaussian. Of the other names in the
tables, tiptilt models how a telescope senses and corrects its wavefront, and photomancy fits
models to data.

## The contract of an optic

An optic is one linear map from light on the sky to a density per square arcsecond in the
focal plane, sampled on a grid. A table of delivered images and a live propagation keep the
same contract, so a camera does not know which one it holds. A source of unit light is one
photon that arrives on the entrance pupil, so an image times the pixel area, summed, is the
share of that photon that reaches the pixels. An optic refuses what it cannot
apply, and a sample that its data do not reach carries a status word of `hwoutils.status`.
`optixstuff.testing_optics.check_optics` holds an implementation to the contract, and
`optixstuff.testing_camera.check_camera` does it for a camera.

Here the closed form of `ToyCoronagraph` places a point source at (x, y) = (0.12, 0.05)
arcseconds, 0.13 arcseconds from the star. The `None` in place of a diameter makes it a point:

```{code-cell} ipython3
from optixstuff.light import BandRule
from optixstuff.toy_optics import ToyCoronagraph

band = ox.Band(500.0, 550.0)
optic = ToyCoronagraph(band, 6.5, period_arcsec=0.4, stop=0.7)
rule = BandRule.from_band(band, order=2)
grid = ox.PixelGrid.regular((72, 72), 0.004, "arcsec")
planet = optic.columns(np.array([0.12, 0.05]), None, rule.nodes_nm, grid)
fig, ax = plt.subplots(figsize=(3.2, 3.0), layout="constrained")
ax.imshow(np.asarray(planet.data[0]), extent=grid.extent(), cmap=hwostyle.cmaps.intensity, origin="lower")
ax.plot(0.0, 0.0, marker="*", color=neutral(0.5))
ax.set_xlabel("x [arcsec]")
ax.set_ylabel("y [arcsec]")
plt.show()
print(f"{float(planet.data[0].sum()) * grid.pixel_area:.3f} of the light on the mirror reaches these pixels")
```

## Frames and the time that they take

`FramePlan(frame_time_s, n_frames)` is what a detector takes. `frames_for_time` rounds a time
up to whole frames.

A frame plan collects on gates. Frame `k` (counting from zero) collects on `[k * (frame_time_s + r), k * (frame_time_s + r) + frame_time_s]`, where `r` is the read time when the read cannot overlap collection and zero when it can. Two 10 s frames with a 4 s read between them collect on `[0, 10]` and `[14, 24]`:

```{code-cell} ipython3
frame_s, read_s, n_frames = 10.0, 4.0, 2
gates = [(k * (frame_s + read_s), frame_s) for k in range(n_frames)]
reads = [(start + frame_s, read_s) for start, _ in gates]
gate_plan = ox.FramePlan(frame_s, n_frames)
span = float(gate_plan.collection_span_s(read_time_s=read_s, overlaps_read=False))
occupied = n_frames * (frame_s + read_s)
fig, ax = plt.subplots(figsize=(5.4, 1.9), layout="constrained")
ax.broken_barh(gates, (0.1, 0.8), color=neutral(0.8), label="collecting")
ax.broken_barh(reads, (0.1, 0.8), color=neutral(0.3), label="reading")
ax.axvline(span, color=plt.rcParams["text.color"], lw=1.2)
ax.text(span + 0.4, 1.0, f"span {span:.0f} s", va="bottom", fontsize=8)
ax.set_yticks([])
ax.set_ylim(0.0, 1.35)
ax.set_xlabel("Seconds after the start")
ax.legend(frameon=False, loc="upper right", fontsize=8, ncols=2)
plt.show()
print(f"occupied time {occupied:.0f} s; collection spans {span:.0f} s of it")
```

Collection spans 24 s from the start. That is less than `occupied_time_s`, which is 28 s here: the last read follows the last gate and collects nothing. `FramePlan.collection_span_s` takes the gates as keywords:

```python
import optixstuff as ox

plan = ox.FramePlan(10.0, 2)
assert float(plan.collection_span_s(read_time_s=4.0, overlaps_read=False)) == 24.0
assert float(plan.collection_span_s(read_time_s=4.0, overlaps_read=True)) == 20.0
```

The result is a length in seconds. Zero frames have no span and give NaN. The caller states the gates: a simulation may pass the `read_time_s` and `overlaps_read` of its detector, such as a detector of chargedup, and archived data passes the values it recorded. A read time that a model fits to measurements is never the clock of archived data.

## Pupils

A pupil stores collecting area independently of its two diameter conventions.
The diameters, and a segmented pupil's segment size and gap, are structural:
static host floats in float64, fixed at construction, so a pupil's frame and
its sampled mask do not depend on the precision of its leaves. The collecting
area is the pupil's only leaf, the quantity to batch, differentiate or fit. A
traced or array diameter is refused at construction; to change a diameter,
build a new pupil. A pupil is an Equinox module, a frozen dataclass, so
`dataclasses.replace` and `eqx.tree_at` return a changed copy and never change it. A
`SimplePupil` stores its diameters, so `dataclasses.replace` sets one. A
`SegmentedPupil` derives its diameters from the ring count, the segment size and
the gap, so neither `eqx.tree_at` nor `dataclasses.replace` sets one: build it
again with the segment size and gap scaled together, which scales every length
of the layout by one factor.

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
`SegmentedPupil.outline` is the exact edge of the open area as an `Outline` in
meters, one loop for each segment in the order of `segment_centers_m`, and
`segment_outlines` has the same loops one by one. `amplitude(grid)` is the open share of
each sample.

An outline draws itself on a grid with `outline.shares(grid, placement, edge_offset)`:
the exact share of each sample that lies inside, for lines and arcs that a `Placement`
moves, turns, stretches and shears. A `Placement` must name the frame of the outline.
`SegmentedPupil.outline` is in the frame `"pupil"`, so it takes
`Placement(shift_m=(1e-3, 0.0), frame="pupil")`, and the default frame `""` is refused.
A gap of 10 mm in a sample of 25 mm darkens it by 40 percent. The shares have slopes in the placement and in the offset of the edges, so both
can be free values of a fit. The offset is a number of meters for all edges, positive
away from the light, or one for each name of an edge. In a segmented pupil the edges
along the gaps are named `"gap"` and the outer ones `"rim"`:

```python
from optixstuff.grids import PixelGrid
from optixstuff.pupil import SegmentedPupil

segmented = SegmentedPupil(n_rings=2, segment_point_to_point_m=1.5, segment_gap_m=0.01)
wider = segmented.outline.shares(
    PixelGrid.pupil(64),
    None,
    {"gap": -1e-3},
    pupil_diameter_m=segmented.circumscribed_diameter_m,
)
```

is the pupil with gaps that are 1 mm darker on each side. Corners stay corners: each
edge moves along its normal and goes on to where it meets the next one. A stop that is
known as a raster becomes an outline with `Outline.from_sampled`.

The grid below is in circumscribed diameters. Its 240 samples of 1.2 * 1.3 / 240 =
0.0065 diameters span 1.56 diameters, so the pupil and both circles fit inside it.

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

### Ripples at known frequencies

For a path given in nanometers, supply the cosine and sine coefficients in
nanometers. A quarter cycle from the origin along x, the sine alone remains.
Stack several sets along a leading axis to draw them on the same grid.

```{code-cell} ipython3
import numpy as np
from optixstuff.wavefront_error_map import ripple_maps

axes_m = (np.array([0.0, 0.25, 0.5]), np.array([0.0]))
path_nm = ripple_maps(axes_m, [[1, 0]], [2.0], [3.0])
print(path_nm.round(3))  # [[ 2.  3. -2.]]
```

## Starlight that answers a wavefront

A `FocalResponse` stores the star's nominal amplitude density behind a path,
`e_nom`, and its sensitivity density `G` with shapes `(L, ny, nx)` and
`(L, n_modes, ny, nx)`, and the `names` of the modes. A path is the masks and stops
that the light of the star passes. A mode is a named shape of the wavefront. Its
coefficient, the command, is in a physical unit, and `G` is the derivative per that unit.
Each of the L planes has a wavelength in `wavelengths_nm` and an unocculted
`input_energy`, the count of photons that fall on the path in that plane, with no mask
in their way. A single plane keeps
the leading axis. For a real floating command vector, `response.increment(eps)`
returns the change in amplitude density. The checked read
`response.field(eps, wavelength_nm=...)` adds the nominal density and
reports a status per plane. Omitting the wavelength selects all planes.
`response.per_pixel()` supplies the amplitudes per pixel of the grid.

State `wavelength_law="opd"` for optical path differences, whose phase
sensitivity scales by `reference_wavelength_nm / wavelength_nm`. State
`"amplitude"` for achromatic fractional-amplitude modes, and `None` for a
response tabulated at wavelength nodes, where the consumer reads each
sensitivity as given. A response with `"opd"` or `"amplitude"` holds exactly
one plane, at a wavelength equal to `grid.frame.reference_wavelength_nm`. For one mode with zero nominal field and a 500 nm
reference, the halo at 1000 nm is 0.25 times the 500 nm halo for `"opd"`
and equal to it for `"amplitude"`.

A table interpolates complex amplitudes and energy before forming intensities.
Its `exact_node` flag distinguishes an original node from an interpolated sample.
Only a stored node is certified, that is, can be read with a status of zero. The
record is the `LinearRemainder` in `remainder`. It bounds the relative error of the
field that the linear law predicts for a displacement of the commands, and it can
hold the errors measured at a few probe displacements. `tolerance` is the largest
relative field error that a read accepts, zero by default. For any law a plane is
valid only where the record covers its wavelength and bounds the
field error of its displacement within the tolerance. A response with no record
has no bound and reports `NO_LINEAR_BOUND`; a displacement or wavelength past a
bound reports `OUT_OF_LINEAR_RANGE`; a nonfinite input or pixel
reports `NONFINITE`. A change of energy or uniform pitch through
`response.rescaled` rescales the bound, clears the measured probes and
uses a fresh tolerance (zero by default). Native coordinates describe
lambda/D at each node: its angular basis is `grid.basis * grid.frame.lod_to_arcsec(node_nm)`.
Convert each node grid with `grid.to_arcsec(node_nm)` before resampling to a
fixed detector.

A camera reads the star of a response through an optic: `star_of(response, rest,
reach_nm)` of `optixstuff.delivered_star` puts it in front of `rest`, the optic for
all other light. What the wavefront did is a `WavefrontHistory`, a table of the
named modes against time, on the telescope. The optic reads the field on the pixels
and squares it there, and the light of a window follows from the mean and the
scatter of the modes in it.

Where the samples are values on a list of pixels and nothing elsewhere,
`coverage(..., valid=mask, reconstruction=..., measure=...)` then refuses every
pixel whose read reaches a cell without data. A mask is accepted only for
reconstructions of finite reach.

## PSFlet template packs

A PSFlet is the small image that one lenslet of a lenslet spectrograph, such as the
`LensletSpectrograph` of coronachrome, makes on the detector at one wavelength. A pack
tabulates the light of a PSFlet in a detector pixel against the offset of that pixel
from the PSFlet centroid. It does so at a few field anchors, the positions `field_xy` in
lenslet-index coordinates, counted in lenslets along x and y, and at a few wavelengths.
A renderer places a template at the dispersion-model centroid, the position that its
model of the dispersion gives for that lenslet and wavelength.

A pack is a version 2 `.npz` file, written by `save_psflet_pack` and read by
`load_psflet_pack`. At each field anchor and wavelength, the template is centered on the PSFlet centroid.
The optional `centroids` entry gives the `(dx, dy)` offset in detector pixels
from the dispersion-model centroid to that template origin. If a tilt
displaces a PSFlet by 0.3 pixel in positive x, its `centroids` entry is
`(0.3, 0)` and its template is centered on zero. `load_psflet_pack` refuses a
pack of any other version. Offset coordinates must form a
finite, strictly ascending, uniform axis both on input and after rounding to
float32. This preserves distinct offsets in single-precision tables.

External writers must declare `template_origin = "centroid"` as a string in
the archive. `load_psflet_pack` refuses a pack that does not declare it.
