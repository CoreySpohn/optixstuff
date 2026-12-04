---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Set the post-processing

How long a planet takes to stand out depends on what happens to the image afterwards. Two
choices matter: whether a reference image is subtracted, which sets the background variance
factor $m$, and how much starlight survives the subtraction, which sets the residual
fractions. They form one {class}`optixstuff.PostProcessing` record, and the calculators accept
none without it, because no subtraction is a different assumption from perfect subtraction.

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
planet_rate = float(example.electrons.planet[0])
leak_rate = float(example.electrons.star_leakage[0])


def hours(post_processing, target=7.0):
    result = ox.exposure_time(
        example.photon_rates,
        example.detector,
        target,
        frame_time_s=example.frame_time_s,
        post_processing=post_processing,
    )
    return float(result.time_s[0]) / 3600.0, bool(result.valid[0])
```

## Pick the convention

The AYO and pyEDITH convention is differential imaging with a speckle residual of one
over the post-processing factor, `PostProcessing(1 / ppf, 1 / ez_ppf, background_variance_factor=2.0)`.
Counting each background once, with no reference, is $m = 1$. The two records below differ
only in $m$.

```{code-cell} ipython3
differential = ox.PostProcessing(1 / 30, 0.0, background_variance_factor=2.0)
single = ox.PostProcessing(1 / 30, 0.0, background_variance_factor=1.0)
t_two, _ = hours(differential)
t_one, _ = hours(single)
print(f"m = 2: {t_two:.2f} h    m = 1: {t_one:.2f} h    ratio {t_two / t_one:.2f}")
```

The time scales with the variance rate $b$, and $m$ multiplies every term of $b$ except the
planet's own shot noise. Let's compute the ratio of $b$ at the two values.

```{code-cell} ipython3
_, one_frame_variance = example.detector.mean_and_variance(
    example.electrons, ox.FramePlan(example.frame_time_s, 1.0)
)
b_one = float(one_frame_variance[0]) / example.frame_time_s
background = b_one - planet_rate
print(f"b ratio {(planet_rate + 2.0 * background) / (planet_rate + background):.2f}")
```

The two ratios agree, and both fall short of two because the planet's shot noise is part of
$b$ and $m$ leaves it alone.

## See what the residual does

A fraction $f_\mathrm{s}$ of the star leakage survives the subtraction and adds
$(f_\mathrm{s}\,l\,t)^2$ to the variance. Let's sweep $f_\mathrm{s}$ and draw the time. The target
becomes unreachable where $p = \mathrm{S/N}\,f_\mathrm{s}\,l$, a fraction we can compute directly.

```{code-cell} ipython3
fractions = np.logspace(-3.5, -0.4, 60)
sweep = [hours(ox.PostProcessing(f, 0.0, background_variance_factor=2.0)) for f in fractions]
limit = planet_rate / (7.0 * leak_rate)
print(f"unreachable above f_s = p / (7 l) = {limit:.3f}")
fig, ax = plt.subplots(figsize=(5.0, 3.0), layout="constrained")
ax.plot(fractions, [t if ok else np.nan for t, ok in sweep], color=styles["planet"]["color"])
ax.axvline(limit, color=styles["residual"]["color"], linestyle="--", lw=1.0)
ax.text(limit * 1.05, 0.5, "unreachable", rotation=90, ha="left", va="center", color=styles["residual"]["color"], transform=ax.get_xaxis_transform())
ax.set_xscale("log")
ax.set_xlabel(r"Speckle residual fraction $f_\mathrm{s}$")
ax.set_ylabel("Hours to S/N = 7")
plt.show()
```

The time is flat while the residual is negligible and climbs steeply as the fraction
approaches the limit. A calculation near the limit is far more sensitive to the assumed
subtraction than to the hardware.

## Where to go next

The [explanation of the equation](../explanation/exposure_time.md) lists the convention each
published code uses, and the [tutorial](../tutorials/exposure_time.md) derives where $m$ and
the fractions enter.
