---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# An optical path from nothing

A photon from a star becomes a counted electron only after it passes a chain of hardware: a
telescope that collects some of it, mirrors and filters that absorb some of it, a coronagraph
that removes most of it, and a detector that converts a fraction of what is left. Every
library in this suite needs to know how many photons survive that chain, so every one of
them asks the same objects. This page builds those objects one at a time, for a 7.2 m
telescope with an imager behind it, and ends by counting the electrons a planet delivers each
second.

```{code-cell} ipython3
:tags: [remove-cell]
import matplotlib

matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

```{code-cell} ipython3
import eyepiece as ep
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optixstuff as ox
from optixstuff.spectral import Band, Quadrature, Transmission

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
neutral = ep.style.neutral
```

## A pupil says how much light is collected, and how finely it resolves

The first object is the aperture. A {class}`optixstuff.SimplePupil` stores two things about
a filled circular mirror: the diameter, which sets the angular scale of the diffraction
pattern, and the collecting area, which sets how many photons arrive. We give both, because
the area of a real telescope is not the area of its circumscribed circle. The numbers are
those of the public EAC1 design the other libraries use: a 7.2 m circumscribed diameter and
33.6 m$^2$ of collecting area.

```{code-cell} ipython3
pupil = ox.SimplePupil(circumscribed_diameter_m=7.2, collecting_area_m2=33.6)
print(pupil)
```

A circle of diameter $D$ would collect $\pi D^2 / 4$. Let's compute that next to the declared area.

```{code-cell} ipython3
d_circ = pupil.circumscribed_diameter_m
disk_area = np.pi * d_circ**2 / 4
print(f"filled disk of {d_circ} m: {disk_area:.1f} m^2")
print(f"declared collecting area: {float(pupil.collecting_area_m2):.1f} m^2")
print(f"area ratio: {float(pupil.collecting_area_m2) / disk_area:.2f}")
```

The telescope collects about four fifths of what a filled disk of its diameter would, which
is what segment gaps, a central obscuration and spiders do. The pupil therefore keeps the
two numbers apart. A {class}`optixstuff.SegmentedPupil` builds the aperture from hexagonal
segments instead, and derives its diameters from the layout. Here is a two-ring layout of 19
segments scaled to the same 7.2 m, drawn beside the filled disk.

```{code-cell} ipython3
scale = d_circ / ox.SegmentedPupil(
    n_rings=2, segment_point_to_point_m=1.2, segment_gap_m=0.01
).circumscribed_diameter_m
segmented = ox.SegmentedPupil(
    n_rings=2, segment_point_to_point_m=1.2 * scale, segment_gap_m=0.01 * scale
)
print(segmented)

grid = ox.PixelGrid.regular((240, 240), 1.2 / 240, "pupil_diameter")
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.3), layout="constrained")
for ax, shape, title in zip(axes, (pupil, segmented), ("SimplePupil", "SegmentedPupil")):
    ax.imshow(
        np.asarray(shape.amplitude(grid)),
        cmap=hwostyle.cmaps.pupil,
        extent=(-0.6, 0.6, -0.6, 0.6),
        origin="lower",
    )
    ax.set_title(title)
    ax.set_xlabel(r"$x$ [$D_\mathrm{circ}$]")
axes[0].set_ylabel(r"$y$ [$D_\mathrm{circ}$]")
plt.show()
```

The diameter fixes the angular size of the diffraction limit, $\lambda/D$. The pupil hands out
a {class}`optixstuff.grids.Frame` that converts between $\lambda/D$ and arcseconds, so no
caller repeats the arithmetic.

```{code-cell} ipython3
frame = pupil.frame(550.0)
lod_mas = float(frame.lod_to_arcsec(550.0)) * 1e3
print(f"lambda/D at 550 nm: {lod_mas:.2f} mas")
print(f"back of the envelope: {550e-9 / 7.2 * 206265 * 1e3:.2f} mas")
```

## Attenuating elements multiply the light by a throughput

Every mirror and filter on the way absorbs a fraction of the light. The only thing the
radiometry needs from one is its throughput at a wavelength, a number between 0 and 1.
{class}`optixstuff.ConstantThroughput` holds one number for every wavelength, and
{class}`optixstuff.TransmissiveElement` holds a tabulated curve. Let's make a relay mirror
set that passes 0.8 at every wavelength, and a filter that passes 0.5 between 500 and 600 nm
and nothing far outside it.

```{code-cell} ipython3
relay = ox.ConstantThroughput(throughput=0.8, name="relay")
filter_curve = Transmission([480.0, 500.0, 600.0, 620.0], [0.0, 0.5, 0.5, 0.0])
bandpass = ox.TransmissiveElement(filter_curve, passband=Band(500.0, 600.0), name="filter")
print(relay)
print(bandpass)
```

An element answers one question, `get_throughput(wavelength_nm)`. The two elements in
series pass the product of their throughputs. Here are the curves, and the product that the
light actually meets.

```{code-cell} ipython3
wavelength = np.linspace(470.0, 630.0, 400)
relay_t = np.full_like(wavelength, float(relay.get_throughput(550.0)))
filter_t = np.asarray(bandpass.get_throughput(wavelength))
fig, ax = plt.subplots(figsize=(5.0, 2.8), layout="constrained")
ax.plot(wavelength, relay_t, color=neutral(0.5), label="relay")
ax.plot(wavelength, filter_t, color=neutral(0.5), linestyle="--", label="filter")
ax.plot(wavelength, relay_t * filter_t, color=plt.rcParams["text.color"], label="product")
ax.set_xlabel("Wavelength [nm]")
ax.set_ylabel("Throughput")
ax.legend(frameon=False, loc="lower center")
plt.show()
print(f"product at 550 nm: {float(relay.get_throughput(550.0) * bandpass.get_throughput(550.0)):.2f}")
```

The product is 0.4 across the flat part of the filter. Nothing here asks where on the mirror
a photon landed, because a uniform element scales every ray the same way. That is why an
element carries no geometry.

## A detector turns photons into electrons and adds its own noise

At the end of the chain a {class}`optixstuff.Detector` counts. It has a pixel scale and a
shape, a quantum efficiency that is the probability a photon becomes an electron, and the
noise a real sensor adds: dark current per pixel per second and clock-induced charge per
pixel per frame. Its read noise and excess noise factor default to the values of an ideal
photon-counting sensor, zero and one.

```{code-cell} ipython3
detector = ox.Detector(
    pixel_scale_arcsec=0.01,
    shape=(64, 64),
    qe=0.9,
    dark_current_e_per_pixel_s=3e-5,
    clock_induced_charge_e_per_pixel_frame=1e-3,
)
print(detector)
print(f"QE at 550 nm: {float(detector.quantum_efficiency(550.0)):.2f}")
```

## A telescope and an instrument hold the pieces, and an observatory pairs them

The pieces now exist. Three containers group them by who shares what. A
{class}`optixstuff.Telescope` holds the pupil and the elements every observing mode shares,
for example mirror coatings. An {class}`optixstuff.Instrument` is one named configuration:
its own elements, its detector, and, in a full system, its coronagraph. An
{class}`optixstuff.Observatory` holds one telescope and its instruments.

```{mermaid}
flowchart LR
    pupil["SimplePupil"] --> tel["Telescope"]
    relay2["ConstantThroughput<br/>relay"] --> inst["Instrument<br/>'imager'"]
    filt["TransmissiveElement<br/>filter"] --> inst
    det["Detector"] --> inst
    tel --> obs["Observatory"]
    inst --> obs
    obs -->|select 'imager'| sel["SelectedInstrument"]
```

Nothing downstream reads the containers directly. `observatory.select(name)` returns a
{class}`optixstuff.SelectedInstrument`, a view of the telescope and one configuration that
answers the questions a simulator asks.

```{code-cell} ipython3
telescope = ox.Telescope(pupil)
imager = ox.Instrument("imager", attenuating_elements=(relay, bandpass), detector=detector)
observatory = ox.Observatory(telescope, (imager,))
selected = observatory.select("imager")
print(imager)
print(f"system throughput at 550 nm: {float(selected.system_throughput(550.0)):.2f}")
print(f"effective area at 550 nm: {float(selected.effective_area_m2(550.0)):.2f} m^2")
```

The effective area is the collecting area times the throughput, the one number a
simulator multiplies a photon flux density by. Let's draw how it builds up from the pupil
through each element.

```{code-cell} ipython3
area = float(pupil.collecting_area_m2)
t_relay = float(relay.get_throughput(550.0))
t_filter = float(bandpass.get_throughput(550.0))
steps = [
    ("collecting area", area),
    ("relay, 0.8", area * t_relay),
    ("filter, 0.5", area * t_relay * t_filter),
]
fig, ax = plt.subplots(figsize=(4.8, 2.4), layout="constrained")
for k, (label, value) in enumerate(steps):
    ax.barh(k, value, color=neutral(0.5) if k < len(steps) - 1 else plt.rcParams["text.color"])
    ax.text(value, k, f" {value:.2f}", va="center")
ax.set_yticks(range(len(steps)), [label for label, _ in steps])
ax.invert_yaxis()
ax.set_xlim(0, 1.15 * area)
ax.set_xlabel(r"Effective area [m$^2$]")
plt.show()
```

The last bar is the number the view printed. Two configurations that share a telescope
share its one pupil, so a change of the collecting area appears in every mode at once.

## A band and a quadrature turn a spectrum into a number

Photon rates are densities per nanometre, and a detector counts over a band. A
{class}`optixstuff.spectral.Band` is a wavelength interval, here 525 to 575 nm, 50 nm wide
and centered on 550 nm. A {class}`optixstuff.spectral.Quadrature` is the rule that turns any
function of wavelength into a band integral: it holds a few nodes and a weight for each, and
the integral is the sum of the weights times the function at the nodes.

```{code-cell} ipython3
band = Band(525.0, 575.0)
quadrature = Quadrature.build((band,), selected, order=4)
print(quadrature)
nodes = np.asarray(quadrature.nodes_nm)[0]
weights = np.asarray(quadrature.weights_nm)[0]
print("nodes [nm]:", np.round(nodes, 2))
print("weights [nm]:", np.round(weights, 2), "sum", round(float(weights.sum()), 2))
```

The weights add up to the band width, 50 nm, as they should for the integral of one. The
quadrature asks the hardware where its response bends, through `selected`. This band sits
inside the flat part of the filter, so nothing bends and the four nodes are one piece.
Here are the nodes on the throughput curve, with the weight of each as the height of its stem.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(5.0, 2.8), layout="constrained")
ax.plot(wavelength, relay_t * filter_t, color=neutral(0.5))
ax.axvspan(band.low_nm, band.high_nm, color=neutral(0.15), alpha=0.5, lw=0)
markerline, stems, base = ax.stem(
    nodes, weights / weights.max() * 0.4, basefmt=" ", bottom=0.0
)
plt.setp(markerline, color=plt.rcParams["text.color"])
plt.setp(stems, color=plt.rcParams["text.color"])
ax.set_xlabel("Wavelength [nm]")
ax.set_ylabel("Throughput")
ax.text(0.68, 0.75, "stem height:\nnode weight", transform=ax.transAxes, color=neutral(0.6), fontsize=8)
plt.show()
total = float(quadrature.integrate(selected.system_throughput(quadrature.nodes_nm))[0])
print(f"integral of the throughput over the band: {total:.1f} nm (0.4 x 50 nm = {0.4 * 50:.1f})")
```

A flat or gently sloped response is integrated exactly by a few nodes. The page on
[grids, bands and quadrature](../explanation/grids_and_spectra.md) shows what changes when
a band straddles the edge of the filter.

## An aperture sums pixels, and its pixel count is a sum of squared weights

A planet is not measured in one pixel. Its image, the point-spread function, spreads over
several, and an aperture adds them with a weight per pixel. The signal is the sum of the
weights times the planet's rate in each pixel. Noise that is independent from pixel to pixel,
such as dark current, adds in quadrature, so its variance scales with the sum of the squared
weights. That sum is the number of pixels $N_\mathrm{pix}$ the detector terms are multiplied
by, and it is smaller than the count of pixels inside the aperture whenever the weights fall
off toward the edge. Let's draw a Gaussian PSF sampled at the pixel scale and the weights that
follow it, normalised to one at the peak.

```{code-cell} ipython3
axis = np.arange(-4, 5)
yy, xx = np.meshgrid(axis, axis, indexing="ij")
fwhm_px = 1.84
psf = np.exp(-4.0 * np.log(2.0) * (xx**2 + yy**2) / fwhm_px**2)
weights_px = psf / psf.max()
n_pix_demo = float((weights_px**2).sum())
fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.6), layout="constrained")
for ax_i, image, title in zip(axes, (psf / psf.sum(), weights_px**2), ("PSF, summing to one", "squared weights")):
    ax_i.imshow(image, origin="lower", cmap=hwostyle.cmaps.pupil, extent=(-4.5, 4.5, -4.5, 4.5))
    ax_i.set_title(title, fontsize=9)
    ax_i.set_xlabel("Pixels")
axes[0].set_ylabel("Pixels")
plt.show()
print(f"sum of squared weights: {n_pix_demo:.2f}; pixels with weight above 0.1: {int((weights_px > 0.1).sum())}")
```

The shared example's ledger uses the aperture that jaxedith builds for its own PSF, whose
sum of squared weights is $N_\mathrm{pix} = 3.82$, and the rest of this page uses that value.

```{code-cell} ipython3
n_pix = 3.82
```

## The detector alone, with no light

Even with no light at all, the detector delivers counts. Let's ask it what the aperture,
with no sources, would read over one hour at 100 s per frame. The answer comes from
`detector.mean_and_variance`, the same call the exposure-time arithmetic uses later. A
frame plan, {func}`optixstuff.frames_for_time`, turns a live time and a frame length into a
whole number of frames, and the record of rates needs the band and quadrature just built.

```{code-cell} ipython3
quad_dark = Quadrature.build((band,), detector, order=2)
dark_only = ox.Rates(quad_dark, "photon", n_pix=n_pix)
electrons_dark = detector.electrons(dark_only)
times = np.arange(1, 37) * 100.0
means, variances = [], []
for t in times:
    mean, var = detector.mean_and_variance(electrons_dark, ox.frames_for_time(t, 100.0))
    means.append(float(mean[0]))
    variances.append(float(var[0]))
print(f"one hour: mean {means[-1]:.4f} e, variance {variances[-1]:.4f} e^2")
print(f"by hand: {n_pix} pixels x (3e-5 x 3600 + 1e-3 x 36) = {n_pix * (3e-5 * 3600 + 1e-3 * 36):.4f}")
fig, ax = plt.subplots(figsize=(4.8, 2.8), layout="constrained")
ax.step(times / 3600.0, means, where="post", color=neutral(0.8))
ax.set_xlabel("Exposure time [h]")
ax.set_ylabel("Dark electrons")
plt.show()
```

The staircase is the clock-induced charge, which arrives once per frame, riding on the
straight line of the dark current. The variance equals the mean because both processes are
Poisson, and the excess noise factor of one leaves it unchanged. The page on
[detector models](../explanation/detector_models.md) covers the noise that depends on
the gain and the read.

## Counting the planet's electrons

Everything needed is in place. The estimate follows the light of the shared example, a
Sun-like star at 10 pc with an Earth-like planet at 1 AU, and goes factor by factor.

The star's photon flux density at the telescope is its Planck photon radiance times the solid
angle it covers. At 550 nm for a 5772 K blackbody of one solar radius at 10 pc, that is
$F = \pi B_\lambda (R/d)^2$, in photons per second per square metre per nanometre.

```{code-cell} ipython3
from hwoutils.constants import Rsun2m, pc2m
from hwoutils.planck import planck_photon_radiance

radiance = float(planck_photon_radiance(550.0, 5772.0))
flux = np.pi * radiance * (Rsun2m / (10.0 * pc2m)) ** 2
print(f"F at 550 nm: {flux:.3e} photons/s/m^2/nm")
```

The planet reflects a tiny fraction of that. The flux ratio of an Earth twin at this phase is
about $1.8 \times 10^{-10}$, and a coronagraph passes about 0.3 of a planet's light at this
separation. Both numbers are chosen for the example; the coronagraph is the
[subject of its own libraries](https://yippy.readthedocs.io/en/latest/). The planet's
photon flux density is therefore $P = F \times 1.8\times10^{-10} \times 0.3$. Multiplying by the
effective area gives photons per second per nanometre at each node, and the quadrature
integrates it over the band.

```{code-cell} ipython3
contrast, tau = 1.8e-10, 0.3
node_density = flux * contrast * tau * selected.effective_area_m2(quadrature.nodes_nm)
planet = ox.Rates(quadrature, "photon", planet=node_density, n_pix=n_pix)
photons_per_s = float(quadrature.integrate(node_density)[0])
print(planet)
print(f"planet photons per second in the band: {photons_per_s:.4f}")
```

The record carries photons per second per nanometre at the nodes, the units of the
{class}`optixstuff.Rates` fields, and the number of pixels the aperture covers. The detector
converts it once, with quantum efficiency applied at every node before the band integral.

```{code-cell} ipython3
electrons = detector.electrons(planet)
print(f"planet electrons per second: {float(electrons.planet[0]):.4f}")
print(f"by hand: {photons_per_s:.4f} x QE {float(detector.quantum_efficiency(550.0)):.1f}"
      f" = {photons_per_s * float(detector.quantum_efficiency(550.0)):.4f}")
```

Every factor in the chain has now been drawn or printed. Here is the running product,
from the star's flux density down to the electrons the detector counts, each row one
factor further along.

```{code-cell} ipython3
chain = [
    ("$F$ [photons/s/m$^2$/nm]", flux),
    (r"$\times$ contrast $\times\,\tau$", flux * contrast * tau),
    (r"$\times$ effective area [photons/s/nm]", photons_per_s / (band.high_nm - band.low_nm)),
    (r"$\times$ band width [photons/s]", photons_per_s),
    (r"$\times$ QE [electrons/s]", float(electrons.planet[0])),
]
fig, ax = plt.subplots(figsize=(5.4, 2.8), layout="constrained")
styles = ep.style.SourceStyles(
    ["planet", "star leakage", "local zodi", "exozodi", "detector", "residual"]
)
for k, (label, value) in enumerate(chain):
    ax.barh(k, np.log10(value) - (-6.0), left=-6.0, color=styles["planet"]["color"] if k == len(chain) - 1 else neutral(0.5))
    ax.text(np.log10(value), k, f" {value:.3g}", va="center", fontsize=8)
ax.set_yticks(range(len(chain)), [label for label, _ in chain], fontsize=8)
ax.invert_yaxis()
ax.set_xlim(-6.0, 7.0)
ax.set_xlabel(r"$\log_{10}$ of the running product")
plt.show()
```

## What the optical path gives you

You can now state a telescope, the elements behind it, a detector, and a band, and read the
effective area and the planet's electron rate from them. The objects are the ones that
[coronagraphoto](https://coronagraphoto.readthedocs.io/en/latest/) uses to draw images and
that [jaxedith](https://jaxedith.readthedocs.io/en/latest/) uses to fill a ledger of rates,
and a change to one of them changes both.

The rate is half the story. Whether a planet at 0.04 photons per second can be detected
depends on the noise, which is the subject of the
[next tutorial](exposure_time.md).
