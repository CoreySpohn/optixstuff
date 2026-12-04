---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Swap an instrument element

A design question is often "what if this mirror had a different coating" or "what if the
filter were wider". An observatory is an immutable Equinox module, so the answer is a new
observatory that differs in one leaf. This page changes a throughput, replaces a filter, and
adds an element, and reads the effective area before and after each change.

```{code-cell} ipython3
:tags: [remove-cell]
import matplotlib

matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

```{code-cell} ipython3
import equinox as eqx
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

pupil = ox.SimplePupil(circumscribed_diameter_m=7.2, collecting_area_m2=33.6)
detector = ox.Detector(pixel_scale_arcsec=0.01, shape=(64, 64), qe=0.9)
relay = ox.ConstantThroughput(throughput=0.8, name="relay")
bandpass = ox.TransmissiveElement(
    Transmission([480.0, 500.0, 600.0, 620.0], [0.0, 0.5, 0.5, 0.0]),
    passband=Band(500.0, 600.0),
    name="filter",
)
observatory = ox.Observatory(
    ox.Telescope(pupil),
    (ox.Instrument("imager", attenuating_elements=(relay, bandpass), detector=detector),),
)
wavelength = np.linspace(470.0, 630.0, 200)


def area(obs):
    return np.asarray(obs.select("imager").effective_area_m2(wavelength))


print(f"effective area at 550 nm: {float(observatory.select('imager').effective_area_m2(550.0)):.2f} m^2")
```

## Change one number

`eqx.tree_at` returns a copy of the observatory with one leaf replaced. Let's give the relay
mirrors a better coating, 0.9 instead of 0.8, by pointing at the throughput of the first
element of the first instrument.

```{code-cell} ipython3
better = eqx.tree_at(
    lambda obs: obs.instruments[0].attenuating_elements[0].throughput, observatory, 0.9
)
before = float(observatory.select("imager").effective_area_m2(550.0))
after = float(better.select("imager").effective_area_m2(550.0))
print(f"{before:.2f} -> {after:.2f} m^2, ratio {after / before:.3f} (0.9 / 0.8 = {0.9 / 0.8:.3f})")
```

The original observatory is untouched. Its `select` validates the pairing again, so a change
that breaks the telescope and instrument match is refused where you make it.

## Replace a filter

A whole element is replaced the same way. Let's swap the filter for one that is 100 nm
wider on each side.

```{code-cell} ipython3
wide = ox.TransmissiveElement(
    Transmission([380.0, 400.0, 700.0, 720.0], [0.0, 0.5, 0.5, 0.0]),
    passband=Band(400.0, 700.0),
    name="filter",
)
widened = eqx.tree_at(
    lambda obs: obs.instruments[0].attenuating_elements[1], observatory, wide
)
print(f"at 550 nm: {float(widened.select('imager').effective_area_m2(550.0)):.2f} m^2, unchanged")
print(f"at 450 nm: {float(observatory.select('imager').effective_area_m2(450.0)):.2f} -> "
      f"{float(widened.select('imager').effective_area_m2(450.0)):.2f} m^2")
```

## Add an element

An element is added by rebuilding the tuple. Here a dichroic that passes 0.95 of the light
joins the instrument.

```{code-cell} ipython3
dichroic = ox.ConstantThroughput(throughput=0.95, name="dichroic")
extended = eqx.tree_at(
    lambda obs: obs.instruments[0].attenuating_elements,
    observatory,
    (relay, bandpass, dichroic),
)
print(f"at 550 nm: {float(extended.select('imager').effective_area_m2(550.0)):.2f} m^2")
```

Here are the four observatories on one axis.

```{code-cell} ipython3
wide_wavelength = np.linspace(370.0, 730.0, 300)
fig, ax = plt.subplots(figsize=(5.2, 3.0), layout="constrained")
for obs, label, style in (
    (observatory, "original", dict(color=neutral(0.6), lw=4.0)),
    (better, "relay 0.9", dict(color=neutral(0.5), linestyle="--")),
    (widened, "wider filter", dict(color=plt.rcParams["text.color"], lw=1.2)),
    (extended, "added dichroic", dict(color=neutral(0.5), linestyle=":")),
):
    ax.plot(
        wide_wavelength,
        np.asarray(obs.select("imager").effective_area_m2(wide_wavelength)),
        label=label,
        **style,
    )
ax.set_xlabel("Wavelength [nm]")
ax.set_ylabel(r"Effective area [m$^2$]")
ax.legend(frameon=False, fontsize=8)
plt.show()
```

## Where to go next

The [optical path tutorial](../tutorials/optical_path.md) builds these objects from
nothing, and the [architecture page](../explanation/architecture.md) says which container owns
which field.
