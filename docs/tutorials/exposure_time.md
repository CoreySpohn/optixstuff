---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# From a rate to an exposure time

A planet that delivers 0.04 photons per second can still be detected, if we wait long
enough. Waiting helps because the planet's electrons add up in proportion to time while the
noise grows only as its square root. It helps less than that, because part of the noise does
not shrink, and for a faint enough planet no amount of waiting is enough. This page
turns the rates of an Earth-like planet and its surroundings into the time to reach a
signal-to-noise ratio of 7, first with arithmetic we write ourselves and then with
{func}`optixstuff.exposure_time` and {func}`optixstuff.snr`, which must agree. It states the
signal-to-noise equation in its general form, the one the other libraries refer to.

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
from optixstuff.spectral import Band, Quadrature

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
neutral = ep.style.neutral
styles = ep.style.SourceStyles(
    ["planet", "star leakage", "local zodi", "exozodi", "detector", "residual"]
)
```

## The ledger is a `Rates` record

The system is the shared example: a Sun-like star at 10 pc, an Earth-like planet at 1 AU, a
7.2 m telescope with an effective area of 13.44 m$^2$ behind it, and the 525 to 575 nm band.
The [previous tutorial](optical_path.md) counted the planet's rate by hand with round
inputs, 0.0372 e/s. This page takes instead the whole ledger that
[jaxedith](https://jaxedith.readthedocs.io/en/latest/tutorials/count_rates.html) builds for
the same system, so that the two libraries print the same exposure time. The ledger sums each
source over an aperture of 3.82 pixels around the planet, and the values below are its
electron rates divided by the quantum efficiency, carried to the six digits it prints. The
planet's 0.0411 photons per second is jaxedith's value for it, half a percent below the
hand count of the previous tutorial, which used rounded inputs.

```{code-cell} ipython3
detector = ox.Detector(
    pixel_scale_arcsec=0.01,
    shape=(64, 64),
    qe=0.9,
    dark_current_e_per_pixel_s=3e-5,
    clock_induced_charge_e_per_pixel_frame=1e-3,
)
band = Band(525.0, 575.0)
width_nm = band.high_nm - band.low_nm
quadrature = Quadrature.build((band,), detector, order=2)
photons_per_s = {
    "planet": 0.0411,
    "star_leakage": 0.022893,
    "local_zodi": 0.020274,
    "exozodi": 0.062907,
}
n_pix = 3.8217
photon_rates = ox.Rates(
    quadrature,
    "photon",
    n_pix=n_pix,
    **{name: np.full((1, 2), value / width_nm) for name, value in photons_per_s.items()},
)
print(photon_rates.component_names())
print(f"aperture pixels: {n_pix}")
```

Each field of a {class}`optixstuff.Rates` record is one source, here flat in wavelength so a
density of rate per nanometre at the two nodes of the quadrature. The record also knows its
band and the number of pixels the aperture covers, and the pixels matter because every
pixel of the aperture pays dark current and clock-induced charge.

## Photons become electrons once

The detector counts electrons, and a photon becomes one with the quantum efficiency, 0.9.
The library applies that yield in a single place, `detector.electrons`, so no later step can
apply it twice. Let's do it by hand beside the library.

```{code-cell} ipython3
electrons = detector.electrons(photon_rates)
names = ("planet", "star_leakage", "local_zodi", "exozodi")
for name in names:
    by_hand = 0.9 * photons_per_s[name]
    print(f"{name:13s} by hand {by_hand:.5f}   detector.electrons {float(getattr(electrons, name)[0]):.5f} e/s")
```

The band integral is the sum over the two nodes of the weight times the density, and since
the density is flat it returns the photons per second again before the yield. Let's draw the
four rates that the rest of the page works with, in the colours each source keeps on every page.

```{code-cell} ipython3
labels = ["planet", "star leakage", "local zodi", "exozodi"]
values = [float(getattr(electrons, name)[0]) for name in names]
fig, ax = plt.subplots(figsize=(5.0, 2.4), layout="constrained")
ax.barh(labels[::-1], values[::-1], color=[styles[label]["color"] for label in labels[::-1]])
ax.set_xlabel("Electron rate in the aperture [e$^-$/s]")
plt.show()
p, lk, zodi, exo = values
print(f"p = {p:.4f} e/s; the planet is {p / (lk + zodi + exo):.0%} of the rest")
```

From here on $p$ is the planet's electron rate and $l$, $z$ and $e$ are those of the star
leakage, the local zodi and the exozodi. The thermal term is zero, as it is for a
`Rates` that leaves it unset. The planet delivers less than the other three sources together, so the noise
from the others will matter.

## Electrons arrive at random, and each source adds its own variance

If a source delivers $x$ electrons per second, the number counted in $t$ seconds has mean $x t$
and, for a Poisson process, a variance equal to its mean, $x t$. Independent noise
sources add their variances. The planet therefore contributes $p t$, and leakage, zodi and
exozodi contribute $l t$, $z t$ and $e t$.

Let's check the rule on the planet. Draw the electrons counted in one hour many times and
compare the spread with the square root of the mean.

```{code-cell} ipython3
rng = np.random.default_rng(1)
counts = rng.poisson(p * 3600.0, size=20000)
print(f"mean {counts.mean():.1f} (p t = {p * 3600.0:.1f}); standard deviation {counts.std():.2f} (sqrt(p t) = {np.sqrt(p * 3600.0):.2f})")
fig, ax = plt.subplots(figsize=(5.0, 2.6), layout="constrained")
ax.hist(counts, bins=np.arange(counts.min() - 0.5, counts.max() + 1.5), color=styles["planet"]["color"], alpha=0.8)
ax.axvline(p * 3600.0, color=neutral(0.3), lw=1.0)
ax.set_xlabel("Planet electrons counted in one hour")
ax.set_ylabel("Draws out of 20000")
plt.show()
```

The detector adds more terms, and each is paid once per pixel of the aperture. Dark
current $d$ is an electron rate, $3\times10^{-5}$ e/s per pixel here. Clock-induced charge
$c$ is a count per pixel per frame, $10^{-3}$ e, and a frame lasts $t_\mathrm{f}$, so it
adds $c/t_\mathrm{f}$ per second. Read noise adds a variance $\sigma_\mathrm{r}^2$ per pixel per
frame, and this detector has none. The frame time is the one quantity we have not chosen.

## A photon-counting camera sets its frame time from the light

A photon-counting camera reads often enough that a pixel rarely holds more than one
electron. The convention of AYO and pyEDITH sets the frame so that a pixel holds
$1/6.73$ electrons on average, which is a frame time $t_\mathrm{f} = 1 / (6.73\,r)$ with $r$
the total electron rate per pixel of the aperture.

```{code-cell} ipython3
r_pixel = (p + lk + zodi + exo) / n_pix
frame_time_s = 1.0 / (6.73 * r_pixel)
print(f"r = {r_pixel:.4f} e/s per pixel, frame time {frame_time_s:.2f} s")
print(f"electrons per pixel per frame: {r_pixel * frame_time_s:.3f} (1/6.73 = {1 / 6.73:.3f})")
```

Faint sources need long frames and bright ones short frames. Let's draw the rule and mark the
rate of this system.

```{code-cell} ipython3
rates_grid = np.logspace(-3, 1, 100)
fig, ax = plt.subplots(figsize=(5.0, 2.8), layout="constrained")
ax.plot(rates_grid, 1.0 / (6.73 * rates_grid), color=neutral(0.4))
ax.plot([r_pixel], [frame_time_s], "o", color=neutral(1.0))
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(r"Electron rate per aperture pixel [e$^-$/s]")
ax.set_ylabel("Frame time [s]")
plt.show()
```

The how-to page on [planning frames](../how-to/plan_frames.md) shows other choices.

## Subtracting a reference image doubles the background noise and leaves a residual

A planet is found by subtracting a reference image of the star from the science image.
That subtraction has two costs. The reference image carries noise of its own, so every
background in the difference has twice the variance. The planet's shot noise is counted
once, because the planet is in the science image only. The factor on the variance of everything
except the planet is the background variance factor $m$, and the AYO and pyEDITH convention is
$m = 2$.

The second cost is that the subtraction leaves a fraction of the starlight behind. A residual
speckle pattern is structure, not noise, so it adds a signal-like term that grows in
proportion to time, $f_\mathrm{s}\,l\,t$, and its square enters the variance as $t^2$. We take
$f_\mathrm{s} = 1/30$ for the star leakage and $f_\mathrm{e} = 0$ for the exozodi, which we assume is modelled well
enough to remove. The three numbers are one {class}`optixstuff.PostProcessing` record.

```{code-cell} ipython3
post_processing = ox.PostProcessing(1 / 30, 0.0, background_variance_factor=2.0)
print(post_processing)
```

The two costs grow differently with time. Let's draw the planet's signal, the standard
deviation of the background after subtraction, and the residual, which is a signal-like term
and is compared with the others in electrons.

```{code-cell} ipython3
r_background = lk + zodi + exo
t_grid = np.logspace(2.0, 6.0, 100)
fig, ax = plt.subplots(figsize=(5.2, 3.0), layout="constrained")
ax.plot(t_grid, p * t_grid, color=styles["planet"]["color"], label="planet signal")
ax.plot(t_grid, np.sqrt(1.0 * r_background * t_grid), color=neutral(0.6), linestyle="--", label=r"background noise, $m=1$")
ax.plot(t_grid, np.sqrt(2.0 * r_background * t_grid), color=neutral(0.3), label=r"background noise, $m=2$")
ax.plot(t_grid, lk / 30.0 * t_grid, color=styles["residual"]["color"], label=r"residual $f_\mathrm{s}\,l\,t$")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Live time [s]")
ax.set_ylabel(r"Electrons")
ax.legend(frameon=False, fontsize=8)
plt.show()
```

The noise rises as $\sqrt{t}$ and the residual as $t$, the same slope as the signal, which is
why it sets a ceiling and not a longer wait.

## The signal-to-noise equation

We have every term for this system. After $t$ live seconds the signal is $p\,t$ electrons,
and the variance is the planet's shot noise, the background terms multiplied by $m$, and the
residual:

$$
\sigma^2 = p\,t
+ m\left[l + z + e + N_\mathrm{pix}\big(d + c/t_\mathrm{f}\big)\right] t
+ (f_\mathrm{s}\,l)^2\,t^2 .
$$

Collect the terms linear in $t$ into one rate $b$, the whole per-second variance with the
planet's included, and the term in $t^2$ into $f_2$. The signal-to-noise ratio is then

$$
\frac{S}{N}(t) = \frac{p\,t}{\sqrt{b\,t + f_2\,t^2}},
\qquad
b = p + m\left[l + z + e + N_\mathrm{pix}\big(d + c/t_\mathrm{f}\big)\right],
\qquad
f_2 = (f_\mathrm{s}\,l)^2 .
$$

This form assumes a photon-counting detector with no read noise and an exozodi that is
modelled away. The last section of this page adds the three terms that relax those
assumptions. Let's evaluate both, and the ratio after one hour.

```{code-cell} ipython3
m, dark, cic = 2.0, 3e-5, 1e-3
b = p + m * (lk + zodi + exo + n_pix * (dark + cic / frame_time_s))
f2 = (lk / 30.0) ** 2

def snr_by_hand(t_s):
    return p * t_s / np.sqrt(b * t_s + f2 * t_s**2)

print(f"b = {b:.4f} e/s, f2 = {f2:.3e} e^2/s^2")
print(f"S/N after one hour: {snr_by_hand(3600.0):.3f}")
print(f"planet shot noise alone would give {np.sqrt(p * 3600.0):.2f}")
```

Planet shot noise alone would give a much higher ratio than the first printed value. Here are
the terms of the variance after that hour, added one at a time, the newest highlighted
against the faded earlier ones.

```{code-cell} ipython3
hour = 3600.0
terms = [
    ("planet", p * hour),
    ("star leakage", m * lk * hour),
    ("local zodi", m * zodi * hour),
    ("exozodi", m * exo * hour),
    ("detector", m * n_pix * (dark + cic / frame_time_s) * hour),
    ("residual", f2 * hour**2),
]
fig, ax = plt.subplots(figsize=(5.2, 2.8), layout="constrained")
for row in range(len(terms)):
    left = 0.0
    for k, (name, value) in enumerate(terms[: row + 1]):
        ax.barh([row], [value], left=left, color=styles[name]["color"], alpha=1.0 if k == row else 0.3)
        left += value
ax.set_yticks(range(len(terms)), [("+ " if i else "") + name for i, (name, _) in enumerate(terms)])
ax.invert_yaxis()
ax.set_xlabel(r"Variance after one hour [e$^2$]")
plt.show()
total_variance = sum(value for _, value in terms)
print(f"total variance {total_variance:.1f} e^2; check p t / sqrt = {p * hour / np.sqrt(total_variance):.3f}")
```

The last row is the total, and its square root divides the signal. The detector and residual slices are thin after one hour because the sources dominate at this depth. The last printed value
agrees with the ratio computed from $b$ and $f_2$ above.

## The ratio saturates, and the time follows from the equation

Each variance term has a different time dependence, and that decides everything. The
shot-noise terms grow linearly, so the ratio they allow grows as $\sqrt{t}$. The residual
grows as $t^2$, the same way the signal squared does, so at long times the ratio stops
improving at $p/\sqrt{f_2}$. Let's draw the ratio against time with the sources of noise added
one group at a time.

```{code-cell} ipython3
grid = np.logspace(2.0, 6.5, 200)
planet_only = p * grid / np.sqrt(p * grid)
with_backgrounds = p * grid / np.sqrt(b * grid)
ceiling = p / np.sqrt(f2)
fig, ax = plt.subplots(figsize=(5.2, 3.2), layout="constrained")
ax.plot(grid / 3600, planet_only, color=neutral(0.6), label="planet shot noise only")
ax.plot(grid / 3600, with_backgrounds, color=neutral(0.4), label="with backgrounds")
ax.plot(grid / 3600, snr_by_hand(grid), color=styles["planet"]["color"], label="with the residual")
ax.axhline(ceiling, color=styles["residual"]["color"], linestyle="--", lw=1.0)
ax.text(0.02, ceiling * 1.08, r"ceiling $p/\sqrt{f_2}$", color=styles["residual"]["color"], fontsize=8, transform=ax.get_yaxis_transform())
ax.axhline(7.0, color=neutral(0.4), lw=1.0)
ax.text(grid[0] / 3600, 7.0 * 1.08, "target 7", fontsize=8, color=neutral(0.6))
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Exposure time [h]")
ax.set_ylabel("Signal-to-noise ratio")
ax.legend(frameon=False, loc="lower right", fontsize=8)
plt.show()
```

Setting $S/N$ to a target and solving the quadratic for $t$ gives the exposure time,

$$
t = \frac{\mathrm{S/N}_\mathrm{target}^{2}\;b}{p^2 - \mathrm{S/N}_\mathrm{target}^{2}\,f_2},
$$

which exists only if $p > \mathrm{S/N}_\mathrm{target}\sqrt{f_2}$, the ceiling above the target.

```{code-cell} ipython3
target = 7.0
time_hand = target**2 * b / (p**2 - target**2 * f2)
print(f"exposure time {time_hand:.0f} s = {time_hand / 3600:.2f} h")
print(f"the ceiling is {ceiling:.1f}, the target is {target / ceiling:.0%} of it")
print(f"S/N at that time: {snr_by_hand(time_hand):.4f}")
no_residual = target**2 * b / p**2
print(f"without the residual: {no_residual:.0f} s; the residual adds {time_hand / no_residual - 1:.1%}")
```

The estimate beside it is $\mathrm{S/N}_\mathrm{target}^2\,b/p^2$, the time with no residual, and
the residual lengthens it by $1/(1-(\mathrm{S/N}_\mathrm{target}/\mathrm{ceiling})^2)$, close to one when the target
sits far below the ceiling, as it does here. The time is for the shared example's ledger and is
not a yield estimate. What carries over is the arithmetic.

## The library gives the same time

{func}`optixstuff.exposure_time` takes the rates, the detector, the target, the frame time
and the post-processing record, and returns an {class}`optixstuff.ExposureTime`: a time in
seconds, a flag saying whether the target is reachable, and the status word of the rates. {func}`optixstuff.snr` is its inverse.

```{code-cell} ipython3
result = ox.exposure_time(
    photon_rates, detector, target, frame_time_s=frame_time_s, post_processing=post_processing
)
print(f"library {float(result.time_s[0]):.1f} s, by hand {time_hand:.1f} s, reachable {bool(result.valid[0])}")
back = ox.snr(
    photon_rates, detector, result.time_s, frame_time_s=frame_time_s, post_processing=post_processing
)
print(f"S/N at that time: {float(back[0]):.4f}")
```

The rates were passed in photons, and both functions apply the detector yield themselves.
The result is a continuous number of live seconds. Round it up to whole frames with
{func}`optixstuff.frames_for_time`.

```{code-cell} ipython3
plan = ox.frames_for_time(float(result.time_s[0]), frame_time_s)
print(f"{float(plan.n_frames):.0f} frames of {frame_time_s:.2f} s = {float(plan.live_time_s):.1f} s")
```

A target above the ceiling cannot be reached, and the library says so with a flag instead of a number.
Let's make the speckle residual three tenths of the leakage instead of a thirtieth.

```{code-cell} ipython3
worse = ox.PostProcessing(0.3, 0.0, background_variance_factor=2.0)
fail = ox.exposure_time(photon_rates, detector, target, frame_time_s=frame_time_s, post_processing=worse)
print(f"ceiling now {p / (0.3 * lk):.1f}; valid {bool(fail.valid[0])}; time {float(fail.time_s[0])}")
```

## Read noise, excess noise and an exozodi residual

A detector with a read noise and a gain stage, and a post-processing that leaves some exozodi
behind, needs three more terms. Let's introduce them one at a time and then write the whole
equation.

Read noise $\sigma_\mathrm{r}$ is a variance per pixel per frame, paid whether or not light
arrives, so over a live second it contributes $N_\mathrm{pix}\sigma_\mathrm{r}^2/t_\mathrm{f}$
and is cut by longer frames. Let's draw that cost against the frame time.

```{code-cell} ipython3
frames_s = np.logspace(0, 3, 100)
fig, ax = plt.subplots(figsize=(5.0, 2.8), layout="constrained")
for read_noise, shade in ((0.0, 0.3), (1.0, 0.6), (3.0, 0.9)):
    cost = n_pix * (dark + cic / frames_s + read_noise**2 / frames_s)
    ax.plot(frames_s, cost, color=neutral(shade), label=rf"$\sigma_\mathrm{{r}}={read_noise:g}$ e")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Frame time [s]")
ax.set_ylabel(r"Detector variance [e$^2$/s]")
ax.legend(frameon=False, fontsize=8)
plt.show()
```

The excess noise factor squared $F_2$ multiplies the variance of every electron the gain
stage amplifies, which is every source and the dark and clock-induced terms but not the read
noise, because that is added after the gain. The exozodi residual $f_\mathrm{e}$ is the
fraction of the exozodi left after subtraction. It joins the star's in $f_2$, so it lowers the
ceiling. Let's draw the ceiling against $f_\mathrm{e}$.

```{code-cell} ipython3
f_e_grid = np.linspace(0.0, 0.3, 100)
ceiling_e = p / np.sqrt((lk / 30.0) ** 2 + (f_e_grid * exo) ** 2)
fig, ax = plt.subplots(figsize=(5.0, 2.8), layout="constrained")
ax.plot(f_e_grid, ceiling_e, color=styles["residual"]["color"])
ax.axhline(7.0, color=neutral(0.4), lw=1.0)
ax.text(0.15, 7.0 + 1.5, "target S/N 7", fontsize=8, color=neutral(0.8))
ax.set_xlabel(r"Exozodi residual $f_\mathrm{e}$")
ax.set_ylabel(r"Ceiling $p/\sqrt{f_2}$")
plt.show()
```

With all three, the equation reads

$$
b = F_2\,p + m\left[F_2\Big(l + z + e + N_\mathrm{pix}\big(d + c/t_\mathrm{f}\big)\Big) + N_\mathrm{pix}\,\sigma_\mathrm{r}^2/t_\mathrm{f}\right],
\qquad
f_2 = (f_\mathrm{s}\,l)^2 + (f_\mathrm{e}\,e)^2 ,
$$

with the same $S/N = p\,t / \sqrt{b\,t + f_2 t^2}$ and the same solution for $t$. The
lower-case $f_2$ is the residual and the capital $F_2$ is the detector's gain noise; they are
unrelated. Let's take a sensor with $\sigma_\mathrm{r} = 1$ e, an excess noise factor squared
$F_2 = 2$, a fixed frame time of 100 s, and 5 percent of the exozodi surviving the
subtraction. The detector and post-processing change, and the rates do not.

```{code-cell} ipython3
gain_detector = ox.Detector(
    pixel_scale_arcsec=0.01,
    shape=(64, 64),
    qe=0.9,
    dark_current_e_per_pixel_s=3e-5,
    clock_induced_charge_e_per_pixel_frame=1e-3,
    read_noise_e_rms=1.0,
    excess_noise_factor_sq=2.0,
)
general_pp = ox.PostProcessing(1 / 30, 0.05, background_variance_factor=2.0)
t_f, rn, f_gain = 100.0, 1.0, 2.0
b_general = f_gain * p + m * (
    f_gain * (lk + zodi + exo + n_pix * (dark + cic / t_f)) + n_pix * rn**2 / t_f
)
f2_general = (lk / 30.0) ** 2 + (0.05 * exo) ** 2
time_general = target**2 * b_general / (p**2 - target**2 * f2_general)
library_general = ox.exposure_time(
    photon_rates, gain_detector, target, frame_time_s=t_f, post_processing=general_pp
)
print(f"b = {b_general:.4f} e/s, f2 = {f2_general:.3e}")
print(f"by hand {time_general:.1f} s, library {float(library_general.time_s[0]):.1f} s")
print(f"{time_general / time_hand:.2f} times the photon-counting time")
```

Here is the per-second variance of each configuration by term. The photon-counting bar uses
the frame time set by the light, and the second bar uses a fixed 100 s frame time, so
the detector slice also changes with the frame. The gain and read-noise
terms can be seen where they enter; the exozodi residual does not appear here because it
enters $f_2$ and not $b$.

```{code-cell} ipython3
def per_second(f_gain, rn, t_f):
    return {
        "planet": f_gain * p,
        "star leakage": f_gain * m * lk,
        "local zodi": f_gain * m * zodi,
        "exozodi": f_gain * m * exo,
        "detector": m * n_pix * (f_gain * (dark + cic / t_f) + rn**2 / t_f),
    }

base_terms = per_second(1.0, 0.0, frame_time_s)
general_terms = per_second(f_gain, rn, t_f)
fig, ax = plt.subplots(figsize=(5.2, 2.6), layout="constrained")
for row, terms_row in enumerate((base_terms, general_terms)):
    left = 0.0
    for name, value in terms_row.items():
        ax.barh([row], [value], left=left, color=styles[name]["color"], label=name if row == 0 else None)
        left += value
ax.set_yticks([0, 1], ["photon counting", r"$\sigma_\mathrm{r}=1$, $F_2=2$"])
ax.invert_yaxis()
ax.set_xlabel(r"Variance per second, $b$ [e$^2$/s]")
ax.legend(frameon=False, fontsize=7, ncols=5, loc="upper center", bbox_to_anchor=(0.5, -0.32))
plt.show()
```

The gain noise doubles every source term, and read noise adds a new slice to the
detector's. The exozodi residual raises $f_2$ and lowers the ceiling. All three are one
change to a constructor argument, and the time is the same equation.

## What you can do now

You can write the signal-to-noise ratio of a faint source as a function of time, name
each term of its variance, and solve it for an exposure time that the library reproduces to
rounding. You know why a residual sets a ceiling and what the library returns when the
target lies above it.

The rates themselves come from [coronagraphoto](https://coronagraphoto.readthedocs.io/en/latest/tutorials/count_rates_and_exposure_time.html) for images and from jaxedith for the analytic path. The how-to pages change one part at a time: the
[detector](../how-to/choose_a_detector.md), the [post-processing](../how-to/set_post_processing.md)
and the [frame plan](../how-to/plan_frames.md). The
[explanation of the equation](../explanation/exposure_time.md) says where the rates of the two
producers come from, and what each published code assumes.
