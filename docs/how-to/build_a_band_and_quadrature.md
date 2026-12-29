---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Build a band and its quadrature

An exposure sees light over a wavelength interval, and light is a density per nanometre at the
nodes of a quadrature. This page builds a band, splits it into channels,
sets the number of nodes, and integrates a function over it. Everything here runs on the host
once, and the same quadrature then serves every spectrum you evaluate.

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
from optixstuff.spectral import Band, Quadrature, Transmission

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
neutral = ep.style.neutral
```

## A band is two edges

A {class}`optixstuff.spectral.Band` is a low and a high edge in nanometres. A band, or a
table such as a `Transmission`, whose wavelengths end below 30 nm is refused, because such
wavelengths are taken to be in micrometres. The band of this page runs from 525 to 575 nm.

```{code-cell} ipython3
band = Band(525.0, 575.0)
print(band)
print(f"width {band.high_nm - band.low_nm:.0f} nm, center {(band.low_nm + band.high_nm) / 2:.0f} nm")
```

## Split it into channels

`Band.split(n)` partitions a band into $n$ contiguous channels, with linear or logarithmic
edges. An integral field spectrograph reads one channel at each wavelength, and a
quadrature built from the channels returns one value per channel.

```{code-cell} ipython3
channels = band.split(5)
for channel in channels:
    print(channel)
```

## Choose the number of nodes

A `Quadrature` holds the nodes and weights of one or more bands, one row for each, and
integrates values at those nodes over each band. Its nodes and weights are JAX leaves. A
{class}`optixstuff.light.BandRule` is the rule of one band, at whose nodes an optic draws its
images. Its numbers are fixed host values, and `BandRule.from_band` places them as
`Quadrature.build` does.

`Quadrature.build(bands, order=...)` puts `order` Gauss-Legendre nodes in each piece. A piece
is the part of a band between two breaks: wavelengths in `breaks_nm`, or where a model passed
to the build bends (below). A band without breaks is one piece. A smooth
integrand needs few nodes, and a count that is too low shows as an error. Let's integrate a function
with a known answer, a Gaussian line with a standard deviation of 10 nm centered on the band, and
draw the error against the order.

```{code-cell} ipython3
def line(wavelength):
    return np.exp(-0.5 * ((wavelength - 550.0) / 10.0) ** 2)

edges = np.linspace(525.0, 575.0, 200001)
exact = np.trapezoid(line(edges), edges)
orders = np.arange(1, 9)
errors = []
for order in orders:
    rule = Quadrature.build((band,), order=int(order))
    errors.append(abs(float(rule.integrate(line(np.asarray(rule.nodes_nm)))[0]) - exact) / exact)
    shrink = f", {errors[-2] / errors[-1]:.1f} times smaller" if order > 1 and errors[-1] > 0 else ""
    print(f"order {order}: relative error {errors[-1]:.2e}{shrink}")
fig, ax = plt.subplots(figsize=(4.6, 2.8), layout="constrained")
ax.semilogy(orders, np.maximum(errors, 1e-17), "o-", color=neutral(0.5))
ax.set_xlabel("Nodes per piece")
ax.set_ylabel("Relative error")
plt.show()
```

Each added node shrinks the error by a larger factor than the one before, printed above, until
the error reaches rounding. The default of four nodes gives about a percent for a feature this narrow and far
better for the smooth rates of a broadband observation, and a feature narrower than that needs
more nodes or a declared break. A steep response, such as thermal emission on the Wien side of
a wide band, needs six to eight.

## Draw the nodes and weights

The nodes cluster toward the edges and the weights sum to the width of the band. A sub-band
built with `split` gets its own nodes, so the weights of each channel sum to its own width.

```{code-cell} ipython3
rule = Quadrature.build(channels, order=3)
fig, ax = plt.subplots(figsize=(5.0, 2.6), layout="constrained")
for row, channel in enumerate(channels):
    nodes = np.asarray(rule.nodes_nm)[row]
    weights = np.asarray(rule.weights_nm)[row]
    ax.axvspan(channel.low_nm, channel.high_nm, color=neutral(0.15 if row % 2 else 0.25), alpha=0.5, lw=0)
    ax.vlines(nodes, 0.0, weights, color=plt.rcParams["text.color"])
    ax.plot(nodes, weights, "o", color=plt.rcParams["text.color"], ms=3)
ax.set_xlabel("Wavelength [nm]")
ax.set_ylabel("Weight [nm]")
plt.show()
print("band widths:", np.round(np.asarray(rule.weights_nm).sum(axis=1), 3))
```

## Integrate, and take a mean

`integrate(values)` takes values at the nodes with shape `(bands, nodes, ...)` and returns one
integral per band. `mean(values)` divides by the band width. A transmission curve integrates to
its equivalent width, and its mean is the band-averaged throughput.

Passing a model such as this transmission to `Quadrature.build` lets the rule split the band
at the places where the model bends, which `spectral_breaks_nm()` of any model declares.

```{code-cell} ipython3
transmission = Transmission([500.0, 550.0, 600.0], [0.5, 0.9, 0.5])
rule = Quadrature.build((band,), transmission, order=4)
samples = transmission(rule.nodes_nm)
print(f"equivalent width {float(rule.integrate(samples)[0]):.2f} nm, mean {float(rule.mean(samples)[0]):.3f}")
print(f"at the center the curve is {float(transmission(550.0)):.2f}; at the edges {float(transmission(525.0)):.2f}")
```

The mean lies between the edge value and the center value, as a mean over a peaked curve should.

## Where to go next

How a band that crosses a sharp edge is handled, and why the hardware is asked where its
response bends, is in [grids, bands and quadrature](../explanation/grids_and_spectra.md).
