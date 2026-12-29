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
again, and every frame pays clock-induced charge and read noise. Clock-induced charge is
the electrons that moving the charge out of the pixels adds to each frame, however short
the frame is. A time from
`coronagraphoto.aperture_counts` is a continuous number of seconds, and a real observation is
a whole number of frames. This page rounds a time to frames and accounts for the read time.

```{code-cell} ipython3
from types import SimpleNamespace

import jax
import optixstuff as ox

jax.config.update("jax_enable_x64", True)
```

## Round a time up to whole frames

{func}`optixstuff.frames_for_time` returns the smallest whole number of frames of the given
length that covers the time. A {class}`optixstuff.FramePlan` is the pair, a frame length and
a frame count, and its live time is their product.

```{code-cell} ipython3
plan = ox.frames_for_time(600.0, 250.0)
print(plan)
print(f"{float(plan.n_frames):.0f} frames x {float(plan.frame_time_s):.0f} s = {float(plan.live_time_s):.0f} s")
```

A time of zero takes no frames. A time that is negative or not finite, such as that of a
planet which no visit can show, gives a count of NaN. The frame time must be finite and
positive. A `FramePlan` refuses a count that is negative or not a whole number, and accepts
NaN.

## Pay for the read time

Reading a frame takes time during which a detector either collects nothing or keeps
collecting. `read_time_s` and `overlaps_read` of the detector say which, and the plan reports
the time that it occupies. Here two clocks stand for the hardware of `chargedup`.

```{code-cell} ipython3
serial = SimpleNamespace(read_time_s=20.0, overlaps_read=False)
overlapped = SimpleNamespace(read_time_s=20.0, overlaps_read=True)
print(f"reads in series:  {float(plan.occupied_time_s(serial)):.0f} s")
print(f"reads overlapped: {float(plan.occupied_time_s(overlapped)):.0f} s")
```

## Choose a frame length

A frame pays read noise once per pixel, so a detector with read noise prefers long frames, up
to the well of its pixels. A detector that counts photons prefers short ones, because two
electrons in one frame count once. `CountingDetector.best_frame_time_s` of chargedup works
out the frame that measures a faint source in the least time.
