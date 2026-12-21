---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Detector models

A planet reaches the detector as a handful of photons, and what the detector reports is a
random number. Each photon becomes an electron or does not, a gain stage multiplies the
electrons by a random factor, dark current and clock-induced charge add counts of their own, and
the read adds more. The library keeps this chain in one place so that no step is applied twice:

`Rates` (photon) `-> detector.electrons -> Rates` (electron) `-> moments or draw`.

This page follows one planet through the chain, a step at a time, and ends with the shapes and
conventions the code relies on.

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
from optixstuff.rates import RATE_FLOOR_RTOL, floor_rate
from optixstuff.spectral import Band, Quadrature

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
neutral = ep.style.neutral
styles = ep.style.SourceStyles(
    ["planet", "star leakage", "local zodi", "exozodi", "detector", "residual"]
)
```

## Yield: photons become electrons before the band is summed

The probability that a photon becomes an electron, the quantum efficiency, depends on
wavelength. Let's take a sensor whose QE rises from 0.2 at 400 nm to 0.8 at 600 nm and falls to
0.4 at 800 nm, and a planet whose rate per nanometre rises across the 500 to 600 nm band.

```{code-cell} ipython3
detector = ox.Detector(
    pixel_scale_arcsec=0.01,
    shape=(2, 2),
    qe_curve=([400.0, 600.0, 800.0], [0.2, 0.8, 0.4]),
    survival_fraction=0.9,
    dark_current_e_per_pixel_s=1e-4,
    clock_induced_charge_e_per_pixel_frame=1e-3,
    read_noise_e_rms=3.0,
    read_time_s=0.05,
    overlaps_read=False,
)
band = Band(500.0, 600.0)
quadrature = Quadrature.build((band,), detector, order=3)
nodes = np.asarray(quadrature.nodes_nm)[0]
weights = np.asarray(quadrature.weights_nm)[0]
density = 0.1 * (nodes - 450.0) / 100.0
planet = jnp.asarray(density)[None, :, None, None] * jnp.ones((1, 3, 2, 2))
photons = ox.Rates(quadrature, "photon", planet=planet)
electrons = detector.electrons(photons)
photons_total = float((weights * density).sum())
mean_qe = float(np.asarray(detector.quantum_efficiency(np.linspace(500.0, 600.0, 101))).mean())
print(f"electrons per second, yield applied at each node: {float(electrons.planet[0, 0, 0]):.4f}")
print(f"survival x band-mean QE x the band's photons:      {0.9 * mean_qe * photons_total:.4f}")
```

The two numbers differ, because the planet is brighter where the QE is higher and a band mean
cannot know that. Yield is applied to the density at each node and the integral comes after,
in `detector.electrons`, and nowhere else. Let's draw the pieces.

```{code-cell} ipython3
grid = np.linspace(500.0, 600.0, 200)
qe_grid = np.asarray(detector.quantum_efficiency(grid))
spectrum = (grid - 450.0) / 150.0
fig, ax = plt.subplots(figsize=(5.2, 2.9), layout="constrained")
ax.plot(grid, spectrum, color=styles["planet"]["color"], label="planet rate, scaled")
ax.plot(grid, qe_grid, color=neutral(0.5), label="QE")
ax.plot(grid, 0.9 * qe_grid * spectrum, color=neutral(1.0), label="electron density, scaled")
ax.plot(nodes, np.zeros_like(nodes), "|", color=neutral(1.0), ms=10)
ax.set_xlabel("Wavelength [nm]")
ax.set_ylabel("Relative value")
ax.legend(frameon=False, fontsize=8)
plt.show()
```

The product of the three curves is the density the quadrature nodes, the marks on the axis,
integrate. A concrete survival fraction or QE outside 0 to 1 raises at construction.

## One pixel, drawn many times

Now the count itself. The count in a pixel is random, and the detector describes it with two numbers, a mean and a
variance, that a draw reproduces. Let's take one pixel that receives 0.05 electrons per second
from a planet, with a dark current of 0.003 e/s, clock-induced charge of 0.05 e per frame and 2 e
of read noise, over a single 100 s frame, once with no gain noise and once with an excess noise
factor squared of two.

```{code-cell} ipython3
pixel_plan = ox.FramePlan(100.0, 1)
results = {}
for f2 in (1.0, 2.0):
    pixel_detector = ox.Detector(
        pixel_scale_arcsec=0.01,
        shape=(100, 200),
        qe=0.9,
        dark_current_e_per_pixel_s=3e-3,
        clock_induced_charge_e_per_pixel_frame=0.05,
        read_noise_e_rms=2.0,
        excess_noise_factor_sq=f2,
    )
    quadrature = Quadrature.build((Band(525.0, 575.0),), pixel_detector, order=2)
    photons = ox.Rates(quadrature, "photon", planet=np.full((1, 2, 100, 200), 0.05 / 0.9 / 50.0))
    pixel_electrons = pixel_detector.electrons(photons)
    mean, variance = pixel_detector.mean_and_variance(pixel_electrons, pixel_plan)
    draws = np.asarray(pixel_detector.draw(jax.random.key(0), pixel_electrons, pixel_plan)).ravel()
    by_hand_mean = (0.05 + 3e-3) * 100.0 + 0.05
    by_hand_variance = f2 * by_hand_mean + 2.0**2
    results[f2] = (float(mean[0, 0, 0]), float(variance[0, 0, 0]), draws)
    print(f"F2 = {f2:.0f}: mean {results[f2][0]:.3f} (by hand {by_hand_mean:.3f}), "
          f"variance {results[f2][1]:.3f} (by hand {by_hand_variance:.3f}); "
          f"20000 draws give mean {draws.mean():.3f}, variance {draws.var():.3f}")
```

The variance is $F_2$ times the Poisson mean plus the read variance, and the draws agree with
it. Let's draw the two distributions with the mean and standard deviation of each marked.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(5.2, 3.0), layout="constrained")
bins = np.arange(-8.5, 30.5, 1.0)
for f2, color in ((1.0, neutral(0.4)), (2.0, neutral(0.9))):
    mean_value, variance_value, draws = results[f2]
    ax.hist(draws, bins=bins, histtype="step", density=True, color=color, label=rf"$F_2 = {f2:.0f}$")
    ax.axvline(mean_value, color=color, lw=0.8, linestyle=":")
    sigma = np.sqrt(variance_value)
    ax.annotate("", (mean_value + sigma, 0.005), (mean_value - sigma, 0.005), arrowprops={"arrowstyle": "<->", "color": color})
ax.set_xlabel("Electrons counted in one pixel")
ax.set_ylabel("Probability per bin")
ax.legend(frameon=False)
plt.show()
```

The dotted lines are the means, which the gain does not change, and the arrows span one standard
deviation, which it widens.
## A gain stage multiplies the variance by the excess noise factor

The histogram above uses a gain stage with $F_2 = 2$. Each electron entering such a stage is
multiplied by a random amount whose mean is one, so the mean count is untouched and the variance
grows by the factor $F_2$. The library draws the gain as a gamma distribution for the electrons
that entered it. Let's send four electrons through it many times and check the two moments.

```{code-cell} ipython3
rng = np.random.default_rng(0)
entering = 4.0
fig, ax = plt.subplots(figsize=(5.2, 2.8), layout="constrained")
bins = np.linspace(0.0, 16.0, 49)
for f2, shade in ((1.2, 0.3), (2.0, 0.6), (3.0, 0.9)):
    theta = f2 - 1.0
    out = rng.gamma(entering / theta, theta, size=40000)
    ax.hist(out, bins=bins, histtype="step", density=True, color=neutral(shade), label=rf"$F_2={f2:g}$")
    print(f"F2 = {f2}: mean {out.mean():.2f} (K = {entering:g}), variance {out.var():.2f} (K theta = {entering * theta:.2f})")
ax.set_xlabel("Electrons out of the gain stage")
ax.set_ylabel("Probability density")
ax.legend(frameon=False, fontsize=8)
plt.show()
```

Larger $F_2$ widens the distribution about the same mean. The model is an analog gain for
independent electrons. It omits thresholding, saturation, the geometry of a gain register and
correlated noise, and the read noise is added after it.

## Frames and observatory time

A live exposure is a whole number of frames, and the camera may not collect while it reads.
Let's ask for 600 s at a frame time of 250 s. The plan rounds up to whole frames, and the
occupied time adds one read per frame when the sensor cannot collect during readout.

```{code-cell} ipython3
plan = ox.frames_for_time(time_s=600.0, frame_time_s=250.0)
serial = ox.Detector(pixel_scale_arcsec=0.01, shape=(2, 2), qe=0.9, read_time_s=20.0, overlaps_read=False)
overlapped = ox.Detector(pixel_scale_arcsec=0.01, shape=(2, 2), qe=0.9, read_time_s=20.0, overlaps_read=True)
n_frames = int(plan.n_frames)
print(f"{n_frames} frames of {float(plan.frame_time_s):.0f} s: live time {float(plan.live_time_s):.0f} s")
print(f"occupied time, reads in series:  {float(plan.occupied_time_s(serial)):.0f} s")
print(f"occupied time, reads overlapped: {float(plan.occupied_time_s(overlapped)):.0f} s")
fig, ax = plt.subplots(figsize=(5.4, 2.4), layout="constrained")
for row, is_overlapped in enumerate((False, True)):
    start = 0.0
    for _ in range(n_frames):
        ax.barh(row, 250.0, left=start, color=neutral(0.3), edgecolor="white")
        start += 250.0
        if not is_overlapped:
            ax.barh(row, 20.0, left=start, color=neutral(0.8), edgecolor="white")
            start += 20.0
ax.set_yticks([0, 1], ["reads in series", "reads overlapped"])
ax.invert_yaxis()
ax.set_xlabel("Observatory time [s]")
plt.show()
```

The grey bars are collecting time, the dark bars are reads, and the occupied time is the whole
row. The rules of the plan are in the reference section below.

## A tiny negative rate is integration error, a large one is a failure

A band rate is a sum of node values, and a reconstruction can leave the total slightly below
zero where the true rate is near zero. Let's see how `optixstuff.rates.floor_rate` treats three
totals against a frame whose peak rate is 1 e/s.

```{code-cell} ipython3
totals = jnp.array([0.5, -0.5 * RATE_FLOOR_RTOL, -10.0 * RATE_FLOOR_RTOL])
floored, flagged = floor_rate(totals, 1.0)
for total, value, bad in zip(np.asarray(totals), np.asarray(floored), np.asarray(flagged)):
    print(f"total {total:+.2e} -> {value:.2e}, flagged {bool(bad)}")
```

The first is ordinary and passes through. The second is within $10^{-4}$ of the peak and is
drawn as zero. The third is beyond it, so `draw` raises, even under `jit`, `vmap` and `grad`,
because a Poisson draw of a negative mean returns -1 without notice. The remedy is a break at
the edge (`breaks_nm`) or a higher `order`.

## Reference: the rates record, plans and moments

### The rates record

Readers supply the source terms in photons/s/nm at quadrature nodes,
with shape `(W, Q)` for apertures or `(W, Q, ny, nx)` for images.
Absent terms may be scalar zero. The terms are `planet`, `star_leakage`,
`local_zodi`, `exozodi`, `thermal`, and `field_sources`.

One `Rates` type serves the whole chain. Its static `carrier` is `"photon"`
or `"electron"`. Its `quadrature` is set while the fields are per-nm
integrands at the nodes and is None once they are integrated over the bands.
Every record carries the tuple of bands in `.bands`.

| Rate sampling | Leading image axis names | Component shape | Units |
| --- | --- | --- | --- |
| Spectral density at quadrature nodes | `wavelength`, `quadrature` | `(n_band, n_node, *spatial)` | photon/s/nm or electron/s/nm |
| Integrated over each band | `band` | `(n_band, *spatial)` | photon/s or electron/s |

Each row of quadrature nodes samples one band. `rates.integrate()` weights and
reduces the `quadrature` axis and renames the surviving `wavelength` axis to
`band`. It preserves the carrier and all spatial axes.

`total()` sums the six sources. A scalar applies to every sample. All other
components must include every leading and spatial axis. Leading lengths must
match the sampling exactly. Each spatial length must be one or the full
length for that axis. To give a per-band component to an integrated image,
reshape it from `(n_band,)` to `(n_band, 1, 1)` so it repeats across rows and
columns. `Rates.zeros(quadrature, "photon", (ny, nx))` allocates six full-sized
zero integrands.

Per-pixel records leave `n_pix` as None. A weighted aperture sets `n_pix` to
the sum of its weights in detector pixels, and may carry a second record in
`variance`, summed with the squared weights, whose own `n_pix` is the sum of
squared weights.

### Detector classes

`IdealDetector` has QE one, zero dark current, zero clock-induced charge
(CIC), zero read noise, and excess noise factor squared one. Its draw is
only a Poisson draw of the supplied electron rate times live time.
`Detector` supports constant `qe` or a measured `qe_curve`, interpolated
linearly and zero outside its wavelength range. Both constructors are
keyword-only. `quantum_efficiency(wavelength_nm)` returns an array with
the same shape as the input, including for constant QE.

On the detector grid, `SelectedInstrument.detector_frame` applies the per-pixel
gain of the installed response records. Pass electronic offsets directly to the
detector in its observable unit. A band vector indexes bands even when the
number of columns matches the band count. An offset cannot enlarge an image.
For a draw with one rate per band, the detector first repeats each rate over
its declared grid so pixels receive independent random samples. Explicit
image axes set the output shape. Charge diffusion and inter-pixel coupling
belong to the integrating detector in chargedup.

A `Rates` record carries a static `frame` tag: `"detector"` once `detector_frame`
has applied the installed pixel records, `"raw"` for everything else, including
the output of `electrons`. When a pixel record is installed, `snr` and
`exposure_time` refuse raw electrons, which would otherwise skip it, and
`detector_frame` refuses rates already in the detector frame. With nothing
installed, raw electrons pass as before.

### The yield call

`electrons` is the only place detector yield is applied: it integrates
`survival_fraction * quantum_efficiency(nodes_nm) * rates` with the
quadrature's dimensional weights in nm. Yield is applied before integration,
so a band-mean QE cannot replace the spectral calculation. The result has
shape `(W, *spatial)` in electrons/s. Survival is the fraction of
photoelectrons that survive to be counted; its neutral value is one.
Concrete survival or QE outside `[0, 1]` raises at construction.

### The frame plan

Frame duration belongs to the observation's `FramePlan(frame_time_s, n_frames)`.
Each field is scalar or a vector with one entry per band. Vectors align with
axis 0 of the electron rates, including when the rates are images. Use
`jax.vmap` to batch independent plans and their rates.
Frame duration must be finite and strictly positive. A frame count must
be a nonnegative whole number or NaN. A positive finite time request
takes the smallest whole number of frames whose live time covers it
in the working dtype. Zero seconds takes zero frames. A non-finite or negative
request gives a NaN count and live time, as for an unreachable exposure target.
Counts remain floats under JIT and have zero derivative. The final frame
collects for its entire duration.

`plan.live_time_s = n_frames * frame_time_s` is collecting time.
`plan.occupied_time_s(detector)` additionally pays one `read_time_s` per
frame unless `overlaps_read=True`, for a sensor that collects during readout.

### Moments and sampling

For total electron rate E, effective aperture size n_pix, live time t,
frame count N, dark current d, CIC c, read RMS sigma_r, and excess noise F2:

```text
mean = (E + n_pix*d)*t + n_pix*c*N
variance = F2*mean + n_pix*sigma_r^2*N
```

`mean_and_variance(electrons, plan, sum_bands=False)` returns
two arrays of shape `(W, *spatial)`. With `sum_bands=True`, it sums only
axis zero and returns shape `spatial`, scalar for an aperture. Image
pixels use `n_pix=1`; aperture readers supply their effective pixel count
in `electrons.n_pix`.
Independent bands pay their own detector noise.

`draw(key, electrons, plan)` samples per pixel, using independent subkeys
for Poisson source plus dark, Poisson CIC, gain, and Gaussian read noise.
With F2=1 it adds the two Poisson counts and read noise. With F2>1, let
K be the sum of the Poisson counts and theta=F2-1. The gain output is zero
when K=0, otherwise Gamma(shape=K/theta, scale=theta). Its conditional
mean is K and variance is K*theta. Thus E[G]=lambda and
Var[G]=lambda + lambda*theta=F2*lambda. Read variance is added after gain.
This is an analog gain model for independent electrons; it omits
thresholding, saturation, gain-register geometry, and correlated noise.

Combine all source contributions before drawing once, so the detector
noise is paid once for each band and pixel. QE and survival never act
again on electron rates.

Detector implementations can use {func}`~optixstuff.moment_rate` for the
total rate used in moments and {func}`~optixstuff.per_pixel_rate` for the
floored total used in sampling. Both accept an optional minimum accumulation
dtype and combine rate components using the same arithmetic as the shipped
detectors.

A band rate is a sum of node values, and integration or reconstruction error
can leave a total slightly below zero where the true rate is near zero.
`optixstuff.rates.floor_rate` treats a negative total within
`RATE_FLOOR_RTOL = 1e-4` of the frame peak (the largest summed absolute
component rate over the band's pixels) as that error and draws it as zero. A
more negative total means the band rule under-resolves the scene, and `draw`
raises, also under `jit`, `vmap` and `grad`, because a Poisson draw of a
negative mean returns -1 without notice. The remedy is a break at the edge
(`breaks_nm`) or a higher `order`.

### Likelihood and Fisher information

`detector.bind(data, plan)` validates a measured exposure against the detector
and returns an `Observation`. `detector.log_prob(observation, rates)` is the
log likelihood of that observation, the sum of the per-pixel log densities
over the valid pixels. It requires an x64-enabled process and raises
`hwoutils.PrecisionError` when x64 is unavailable. A float32 forward model
can supply the rates. The detector widens them to float64 before evaluating
the log density, and refuses an observation whose observable, variance source
or bands differ from the ones the detector scores.

`Observation.valid` selects measured pixels for the score, whitening and
information. Charge from a masked pixel, such as a saturated core, can still
reach a scored neighbour through inter-pixel capacitance (IPC). Each scored
pixel requires every input rate that reaches it through a nonzero kernel
tap. A nonfinite or below-floor rate there sets `INFEASIBLE_RATE` on the
affected outputs and makes the joint log likelihood `-inf`. Rates outside
this support are zeroed. The peak for the negative-rate tolerance uses all
required inputs in a band. A masked star affects that tolerance only if
its charge reaches at least one scored pixel. The detector's
`input_support(scored)` gives the required mask. Call `score` to get the
joint log probability and the status word from a single evaluation.

For detector authors, `pixels_independent` describes whether the likelihood
factors over output pixels given the rates. `rate_footprint` gives the
odd-by-odd boolean mask of output offsets reached by one input. It defaults
to `ipc.kernel != 0` for IPC and `None` for pixel-local rates. Override it
for other forms of rate mixing. Scoring dilates the measured mask backwards
through this footprint within each band. With no footprint, only scored
pixels supply rates, even when read noise is correlated. A coupled
information factor mixes rate directions before applying the output mask.
Its transpose can therefore return a nonzero rate component at a masked
pixel. Electronic offsets enter after coupling and only on scored pixels.

Each detector class scores its own law. The Poisson and ideal detectors score
the exact Poisson mass, the EMCCD scores the Poisson-gamma mixture with the
read integral, and the moment-matched detector scores the Gaussian with the
mean and variance of `mean_and_variance`. The total rate passes through the
same floor as `draw`: a total within the tolerance below zero is scored as a
rate of zero, and a more negative one is `-inf`, so a sampler rejects that
proposal rather than stopping. A fit that walks a rate negative meets a wall,
not a penalty. Where the mean is zero the Poisson form is `-inf` for a positive
count, with a zero gradient. `detector.information(observation, rates)`
returns the expected information for the classes that define one, and a class
that does not raises instead of returning a guess.

`fisher_root(electrons, plan)` returns a vector `r` whose Jacobian gives the
expected information of that likelihood. For parameters `theta` that enter
through the rates, `J = dr/dtheta` and the information is `J^T J`, summed over
independent pixels and bands. This curvature calculation requires a float64
detector, rates and frame plan.

```text
Poisson:   r = 2 sqrt(mean)                      J^T J = sum dm^2 / m
Gaussian:  r = (mean / sqrt(v0), ln(v) / sqrt 2) J^T J = sum dm^2 / v + dv^2 / (2 v^2)
           v0 = stop_gradient(v)
```

The Gaussian root covers the mean-dependent variance. The root has the shape of
the mean for the Poisson law and `(2, *mean.shape)` for the Gaussian law, so a
caller can mask pixels before it flattens. It is zero, and so is its
derivative, where the law has no support (a mean that is not positive for the
Poisson law, a variance that is not positive for the Gaussian law); it is never
NaN. A subclass that overrides `log_prob` has a different law, and
`fisher_root` raises `NotImplementedError` naming the class until the subclass
supplies its own root.

The Gaussian is the assumed law of `log_prob`, not the law of `draw`: the gamma
gain of `draw` has the same first two moments and a different score. The
information above is that of the assumed law.

### Testing a detector implementation

The {mod}`optixstuff.testing` module takes caller-supplied detectors, exposures,
and rates. Use {func}`~optixstuff.testing.check_detector_set` with your own
package name to match loaded implementers to your documented classes. Use
{func}`~optixstuff.testing.check_detector_contract` with an interior exposure
and a random key to exercise each detector's declared capabilities.

Supply law-specific cases to check draw moments, likelihood normalization,
dense information products, masked pixels and empty exposures, deterministic
endpoints, binding refusals, or status under batching. For example, provide
your own covariance-based matrix and mixed directions to
{func}`~optixstuff.testing.check_dense_information`.
