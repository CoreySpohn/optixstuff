---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Plan the frames

A detector does not integrate continuously. It collects for a frame, reads out, and starts
again, and every frame pays clock-induced charge and read noise. An exposure time from the
calculator is therefore a continuous number of seconds, and a real observation is a whole
number of frames. This page rounds a time to frames, accounts for the read time, and shows
how the frame length trades against read noise.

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

## Round a time up to whole frames

{func}`optixstuff.frames_for_time` returns the smallest whole number of frames of the given
length that covers the time. A {class}`optixstuff.FramePlan` is the pair, a frame length and
a frame count, and its live time is their product.

```{code-cell} ipython3
result = ox.exposure_time(
    example.photon_rates, example.detector, 7.0,
    frame_time_s=example.frame_time_s, post_processing=example.post_processing,
)
plan = ox.frames_for_time(float(result.time_s[0]), example.frame_time_s)
print(plan)
print(f"{float(plan.n_frames):.0f} frames x {example.frame_time_s:.2f} s = {float(plan.live_time_s):.1f} s")
print(f"requested {float(result.time_s[0]):.1f} s, so the plan overshoots by {float(plan.live_time_s - result.time_s[0]):.2f} s")
```

## Pay for the read time

Reading a frame takes time during which a detector either collects nothing or keeps
collecting, a property of the detector set by `read_time_s` and `overlaps_read`. The plan
reports the wall-clock time it occupies.

```{code-cell} ipython3
reading = ox.Detector(
    pixel_scale_arcsec=0.01, shape=(64, 64), qe=0.9,
    dark_current_e_per_pixel_s=3e-5, clock_induced_charge_e_per_pixel_frame=1e-3,
    read_time_s=1.0,
)
print(f"live time {float(plan.live_time_s):.0f} s, occupied {float(plan.occupied_time_s(reading)):.0f} s")
print(f"by hand: {float(plan.n_frames):.0f} x ({example.frame_time_s:.2f} + 1.00) = {float(plan.n_frames) * (example.frame_time_s + 1.0):.0f} s")
```

The read time lengthens the observation and adds no signal, so it is overhead and not part of
the exposure time. The explanation of
[how an exposure time is computed](../explanation/exposure_time.md) draws the gates and
reads of a short plan.

## Choose a frame length for a detector with read noise

A frame pays read noise once per pixel, so long frames pay less of it per second. A sensor
with 3 e read noise therefore prefers long frames, up to the point where a pixel would
saturate, which this model does not include. Let's draw the exposure time against the frame
length for that sensor and for the photon-counting one.

```{code-cell} ipython3
noisy = ox.Detector(
    pixel_scale_arcsec=0.01, shape=(64, 64), qe=0.9,
    dark_current_e_per_pixel_s=3e-5, clock_induced_charge_e_per_pixel_frame=1e-3,
    read_noise_e_rms=3.0,
)
frame_lengths = np.logspace(0.0, 3.0, 30)
fig, ax = plt.subplots(figsize=(5.0, 3.0), layout="constrained")
for detector, label, color in (
    (example.detector, "photon counting", neutral(0.5)),
    (noisy, "3 e read noise", styles["detector"]["color"]),
):
    curve = [
        float(ox.exposure_time(example.photon_rates, detector, 7.0, frame_time_s=t, post_processing=example.post_processing).time_s[0]) / 3600.0
        for t in frame_lengths
    ]
    ax.plot(frame_lengths, curve, color=color, label=label)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Frame length [s]")
ax.set_ylabel("Hours to S/N = 7")
ax.legend(frameon=False)
plt.show()
```

The photon-counting curve is nearly flat, since only the small clock-induced charge depends
on the frame. The read-noise curve falls steeply at short frames and approaches the other as
the read variance per second shrinks.

## Where to go next

[Set the post-processing](set_post_processing.md) changes the other half of the variance, and
[choose a detector](choose_a_detector.md) changes the hardware that sets the noise per frame.
