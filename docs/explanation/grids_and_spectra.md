---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Grids, measures and spectral quadrature

Every band-integrated quantity in the stack is a sum over a few wavelength nodes, and the whole
accuracy of that sum depends on where the nodes sit. Let's see why with one case: a 525 to 575 nm
band that straddles the edge of a filter, where the transmission is 1 below 540 nm and 0.5 above.

```{code-cell} ipython3
:tags: [remove-cell]
import matplotlib

matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

```{code-cell} ipython3
import math

import eyepiece as ep
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from optixstuff.grids import Image, Measure, PixelGrid, footprint_overlap, integrate_footprints
from optixstuff.spectral import Band, Quadrature, Transmission

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
neutral = ep.style.neutral
styles = ep.style.SourceStyles(
    ["planet", "star leakage", "local zodi", "exozodi", "detector", "residual"]
)

edge = Transmission([500.0, 539.999, 540.001, 600.0], [1.0, 1.0, 0.5, 0.5])
band = Band(525.0, 575.0)
exact = 15.0 * 1.0 + 35.0 * 0.5
print(f"exact integral of the transmission over the band: {exact:.3f} nm")
print(f"breaks the model declares: {edge.spectral_breaks_nm()}")
```

A quadrature built without telling it about the model puts all its nodes across the jump. Built
with the model, it splits the band at the declared breaks first.

```{code-cell} ipython3
with_breaks = Quadrature.build((band,), edge, order=3)
without = Quadrature.build((band,), order=3)

rows = []
for label, rule in (("model passed (breaks used)", with_breaks), ("model not passed", without)):
    value = float(rule.integrate(edge(rule.nodes_nm))[0])
    rows.append((label, rule.nodes_nm.size, value, abs(value - exact) / exact))
    print(f"{label:28s} nodes {rule.nodes_nm.size:2d}  integral {value:7.3f} nm  relative error {abs(value - exact) / exact:.2e}")

grid = np.linspace(520.0, 580.0, 600)
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True, layout="constrained")
for ax, (label, rule), color in zip(axes, (("Model passed", with_breaks), ("Model not passed", without)), (neutral(1.0), neutral(0.5))):
    ax.plot(grid, edge(grid), color=neutral(0.3), lw=1.0)
    ax.axvspan(525.0, 575.0, color=neutral(0.08), alpha=0.5, zorder=0)
    ax.vlines(rule.nodes_nm, 0.0, edge(rule.nodes_nm), color=color, lw=0.8)
    ax.plot(rule.nodes_nm, edge(rule.nodes_nm), "o", color=color, ms=4)
    ax.set_title(label)
    ax.set_xlabel("Wavelength (nm)")
axes[0].set_ylabel("Transmission")
plt.show()
```

The nodes are the dots and the grey strip is the band. With the edge declared, the band is split at the two knots that bracket the edge, so the three
nodes that sit on the 0.002 nm ramp carry almost no weight and every other piece is flat and the
rule is exact. Without it, the jump sits inside one piece, and a
polynomial rule cannot follow a step. This is why every model carries a method that lists its own
breaks, and why the quadrature is built from the models it will be used with.

## A larger field needs more nodes

The quadrature above is built for a response read at one separation. A coronagraph image is
read out to the corner of the detector, and a diffraction pattern slides across a band by a
number of cycles that grows with the separation. Let's count that growth for a 540 to 660 nm
band, building the rule for fields of increasing radius in units of $\lambda/D$ at the band
center.

```{code-cell} ipython3
band_wide = Band(540.0, 660.0)
fields = np.linspace(0.0, 45.0, 46)
node_counts = []
for field in fields:
    rule = Quadrature.build((band_wide,), order=4, field_lod=float(field))
    node_counts.append(rule.pieces[0][0][2])
center = 600.0
cycles = fields * center * (1.0 / band_wide.low_nm - 1.0 / band_wide.high_nm)
corner = 16.0 * math.sqrt(2.0)
corner_nodes = Quadrature.build((band_wide,), order=4, field_lod=corner).pieces[0][0][2]
print(f"cycles across the band at {corner:.1f} lambda/D: {corner * center * (1.0 / 540.0 - 1.0 / 660.0):.2f}")
print(f"nodes for order 4: {node_counts[0]} on axis, {corner_nodes} at the corner of a 128 by 128 pixel image of 0.25 lambda/D pixels")
fig, ax = plt.subplots(figsize=(5.2, 2.9), layout="constrained")
ax.step(fields, node_counts, where="post", color=neutral(0.9))
ax.axvline(corner, color=neutral(0.5), lw=1.0, linestyle="--")
ax.set_xlabel(r"Field radius [$\lambda/D$ at 600 nm]")
ax.set_ylabel("Nodes in the band")
plt.show()
```

A piece that holds no cycles keeps the order, four nodes. Otherwise it gets
`max(order, 2 * ceil((order + 3 * cycles) / 2))` nodes, which is the staircase. The dashed line
marks the corner of a 128 by 128 image at 0.25 $\lambda/D$ per pixel, 22.6 $\lambda/D$, where
the rule needs 18 nodes.

## Where sky lands on the detector

The sky is drawn with north up and east to the left. A detector is drawn with columns to the
right and rows up, and the roll is the position angle of detector +y, measured north through
east. Let's put a planet 0.10 arcseconds east and 0.05 arcseconds north of its star and look
at it at two rolls.

```{code-cell} ipython3
from optixstuff import Pointing

east, north = 0.10, 0.05
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), layout="constrained")
panels = [("Sky", None)] + [(f"Detector, roll {roll:.0f} deg", roll) for roll in (0.0, 40.0)]
for ax, (title, roll) in zip(axes, panels):
    if roll is None:
        x, y = -east, north
        ax.annotate("N", (0.0, 0.14), ha="center", fontsize=8, color=neutral(0.8))
        ax.annotate("E", (-0.14, 0.0), va="center", fontsize=8, color=neutral(0.8))
    else:
        x, y = (float(v) for v in Pointing(roll).detector_offsets_arcsec(east, north, -1))
        print(f"roll {roll:.0f} deg: planet at x = {x:+.3f}, y = {y:+.3f} arcsec")
    ax.plot(0.0, 0.0, marker="*", color=styles["star leakage"]["color"], ms=9, linestyle="")
    ax.plot(x, y, "o", color=styles["planet"]["color"])
    ax.set_xlim(-0.16, 0.16)
    ax.set_ylim(-0.16, 0.16)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=9)
axes[0].set_xlabel("East is left [arcsec]")
axes[0].set_ylabel("North is up [arcsec]")
axes[1].set_xlabel("x, columns [arcsec]")
axes[2].set_xlabel("x, columns [arcsec]")
axes[1].set_ylabel("y, rows [arcsec]")
plt.show()
```

At zero roll the planet sits at negative $x$ and positive $y$, which is east to the left and
north up. A roll turns the sky in the detector frame without moving the star. A pointing offset,
a displacement of the target from the optical axis in milliarcseconds, adds to the planet and
star alike and ignores the roll.

## A pixel collects an integral, not a sample

A table of intensity at cell centers is a set of point samples, and a pixel measures the
integral of the intensity over its footprint. Let's see the difference on a compact PSF drawn
on a fine grid and read onto pixels four times larger, once by the footprint integral and once by
taking the center sample times the pixel area.

```{code-cell} ipython3
n_fine = 40
axis = np.arange(n_fine) - (n_fine - 1) / 2
yy, xx = np.meshgrid(axis, axis, indexing="ij")
psf = np.exp(-(xx**2 + yy**2) / (2 * 2.2**2))
psf /= psf.sum()
source = PixelGrid.regular((n_fine, n_fine), 1.0, "arcsec")
target = PixelGrid.regular((10, 10), 4.0, "arcsec")
fine_image = Image(jnp.asarray(psf), source, (), Measure.integral(), "ph/s")
integrated = np.asarray(integrate_footprints(fine_image, footprint_overlap(source, target)).data)
sampled = psf[1::4, 1::4] * 16.0
print(f"fine grid total {psf.sum():.4f}; footprint integral total {integrated.sum():.4f}; center sample total {sampled.sum():.4f}")
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), layout="constrained")
for ax, image, title in zip(axes, (psf, integrated, sampled), ("Fine PSF", "Footprint integral", "Center sample")):
    ax.imshow(image, origin="lower", cmap=hwostyle.cmaps.pupil)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
plt.show()
```

The footprint integral conserves the flux to rounding, and the center sample total differs
by an amount that depends on where the pixel edges fall, which is why every density is read
by the integral.

For registered grids, `source.relation_to(target)` locates the first target
center on the source array. In this example its index is (1.5, 1.5), so
`start_xy` is (1, 1) and `phase_xy` is (0.5, 0.5). Each target pixel advances
four source samples. Use `source.is_refinement_of(target, margin=0)` to
check the whole footprint and `same_registration` to compare grids at the
same sampling. A positive `shift_xy_px=(dx, dy)` in `footprint_overlap`
moves content toward larger columns and rows on the nominal target.

`can_reconstruct((fx, fy))` admits a frequency box up to 0.5 cycles per
sample, including roundoff in the grid transform. A Fourier detector calls
`require_band_limit(image)` for a known cutoff strictly below 0.5 on both
axes. An image already collected through a box can pass through
`Detector.collect` unchanged only on its own grid.

## Reference

The rest of this page is the contract that the examples above rely on, in the order the code
meets it.

### Spectral integration

Supply wavelength intervals by their endpoints in nm. Use `Band.split` to
partition a band into contiguous intervals with linear or logarithmic spacing. Build the quadrature
once on the host, then evaluate each spectrum on the same array of nodes.
For example, the following integrates a piecewise-linear transmission curve
and returns its mean response in two bands.

```python
from optixstuff.spectral import Band, Quadrature, Transmission

bands = (Band(400, 550), Band(550, 700))
response = Transmission([400, 500, 700], [0, 1, 0])
rule = Quadrature.build(bands, response)
samples = response(rule.nodes_nm)
equivalent_widths_nm = rule.integrate(samples)
mean_transmissions = rule.mean(samples)
```

Models declare slope changes and jumps with a host method
`spectral_breaks_nm()` returning a one-dimensional NumPy array.
Smooth models return an empty array. Each band is split at all interior
breaks before applying Gauss-Legendre integration. The first two axes of
the samples index bands and nodes. Integration preserves all trailing axes.
`rule.band(i)` selects a single band while retaining the band axis.
For a concrete host view, `rule.row(i)` returns a frozen `SpectralRow`.
Its `wavelengths_nm` and `weights_nm` omit padding and keep zero-weight
nodes in their original positions. Use `relative_weights` for a flux fraction
and apply source color once. A monochromatic rule selects an already
integrated rate with unit weight. A one-nm continuum has the same total
weight, so use `rule.is_monochromatic` to distinguish them.

`gauss_legendre_cells(edges_nm, order)` keeps every interval supplied by
the caller. It returns flat wavelength and weight arrays in nm.
`Resolution.merge(*resolutions)` keeps the first rule per layout and table
digest, allowing calibration and science tables to have different domains.
Product tables can declare a `ProductKey` in `product_key` for lookup by
`resolution.product_rule(rule, key)` under JIT.

Every node carries one plain weight, and the rule never depends on a source
spectrum. A rough tabulated spectrum, such as a stellar atmosphere model, is
integrated only as well as its samples at the nodes represent it: its lines
are narrower than any affordable node spacing, so more nodes do not converge.
Reduce such a table to node-effective values (below), or pass it as a model
so its knots become breaks. A factor that is evaluated at the nodes and has a
feature narrower than about the band width over the order needs a declared
break.

The node count of a piece follows the response it is read through. A pixel at
separation s from the axis, in lambda/D at the band center c, sees a
diffraction pattern slide across a piece from a to b by
`s * c * (1 / a - 1 / b)` chromatic cycles. `field_lod` is the largest separation at which the response is read.
A piece that holds no cycles keeps exactly `order` nodes; otherwise it gets
`max(order, 2 * ceil((order + 3 * cycles) / 2))` nodes. The default of zero
suits a response read at one band-center separation for every node, such as
a performance curve. An image out to the corner of a 128 by 128 detector at
0.25 lambda/D reads separations up to 22.6 lambda/D. A `SelectedInstrument` declares
the radius its detector spans through `spectral_field_lod(band)`, the detector
half-diagonal in lambda/D at the band center, and `field_lod=None` takes it.
For a smooth response, a caller who wants the rings of a source at separation
`q` resolved everywhere passes the half-diagonal plus `q`; on a tabulated
product the extra nodes do not remove the floor set by how the pixels read the
table:

```python
import math

from optixstuff.spectral import Band, Quadrature

band = Band(540, 660)
curves = Quadrature.build((band,), order=4)
image = Quadrature.build((band,), order=4, field_lod=16 * math.sqrt(2))
assert curves.pieces == (((540.0, 660.0, 4),),)
assert image.pieces == (((540.0, 660.0, 18),),)
```

`rule.pieces` records the edges and the order of every piece, and
`rule.layout_digest` identifies the bands and pieces; both are static, so
they can be read inside a traced program. `field_lod` also takes one value per
band, or `None` for the largest value that a model declares through
`spectral_field_lod(band)`. Order 4 serves smooth integrands. A steep
flux-form term, such as thermal emission on the Wien side, needs order 6 to 8
in bands 20 percent or wider.

#### Rough tabulated sources

On a piece with nodes `lambda_k`, weights `w_k` and Lagrange polynomials
`l_k`, a source `phi` has the node-effective value
`phibar_k = (1 / w_k) * integral of phi * l_k`. The integral of `phi * R` over
the piece is then `sum_k w_k * phibar_k * R(lambda_k)`, exact in `phi` however
rough it is, and exact for any response `R` of degree below the piece's order.
A tabulated source is linear in its values through its own interpolant, so
`phibar` is a fixed linear map of the table values. `Reduction.build` builds
that map on the host from the nodes and the knots, never from a value, by
transposing the source's interpolant; `apply` acts on the live values inside a
traced program, so a fitted table or a scale keeps its gradient.

A source declares the protocol `SpectralTable`: its `knots`, a `Knots` on a
static field (immutable float64 host data, hashed by its digest, never a leaf),
a `knot_digest` property made with `digest_knots`, its polynomial degree
between knots and, optionally, `spectral_interpolant()`. The values are the
table's only leaves, so a fit can move them and never the knots.
`Resolution.build` builds one rule for every pair of a quadrature and a table
grid, and `Resolution.rule` finds it by the two static digests, also under
`jit`:

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from hwoutils.leaves import as_float_leaf

from optixstuff.spectral import (
    Band,
    Knots,
    Quadrature,
    Resolution,
    as_knots,
    digest_knots,
)


class Table(eqx.Module):
    knots: Knots = eqx.field(static=True, converter=as_knots)
    values: jax.Array = eqx.field(converter=as_float_leaf)
    spectral_degree = 1

    @property
    def knot_digest(self):
        return digest_knots(self.knots, "linear")

    def spectral_breaks_nm(self):
        return self.knots.nm

    def spectral_interpolant(self):
        return lambda values, nm: jnp.interp(nm, self.knots.array(), values)


knots = np.linspace(480.0, 620.0, 1401)
lines = 1 - 0.5 * (np.sin(7 * knots) > 0.9)
star = Table(knots, lines)
rule = Quadrature.build((Band(500, 550), Band(550, 600)), order=4)
resolution = Resolution.build(rule, star)


@jax.jit
def band_flux(resolution, star):
    node_values = resolution.rule(rule, star).apply(star.values)
    return rule.integrate(node_values)


exact = [
    np.trapezoid(np.interp(g, knots, lines), g)
    for g in (np.linspace(500, 550, 50001), np.linspace(550, 600, 50001))
]
np.testing.assert_allclose(band_flux(resolution, star), exact, rtol=1e-6)
```

Every piece of every band must lie inside each table, from its first knot to
its last: a band that leaves a table, or straddles its end, is refused when the
rule is built. End the band at the table end, or load the table over the band.
Two wavelengths from different sources are compared with `same_wavelength`,
which is true within four float32 ULPs (`merge_tolerance_nm`) in x32 and x64
alike: breaks that close merge, a break that close to a band edge is dropped,
and a table end that close to a band edge is at the edge. The layout, its
digest and every operator are therefore the same in both precisions. A table
whose own adjacent knots are that close is refused by `Knots`, which caps a
table's resolving power at about 2e6 to 4e6.
A table whose knots are all piece edges takes the `"identity"` kind, which
holds no arrays, because a Gauss rule on each piece is already exact there; a
source that is not one table (a product of two tables) takes the `"fine"`
kind and is evaluated at `Reduction.fine_nm`. A rule belongs to the full
quadrature: a route that works band by band computes the node values once and
carries the rows of each band. `Exposure.resolution` carries the rules beside
the quadrature, and the knot grids they were built from are static, so no fit
can free them.

A band or a piece narrower than the wavelength tolerance is refused, because
two edges that close are one wavelength to every comparison above and a rule
on them would hold coincident nodes. The refusal does not depend on the
precision: `Quadrature.build` also refuses a piece whose nodes at the
requested order collide at float32 resolution, whether or not x64 is on. The
refusal is not monotonic in width, because float32 spacing at 450 nm is about a
quarter of the tolerance: a piece starting at 450 nm and a few tolerances wide
may or may not be refused. Scanned in steps of 0.01 tolerances above one
tolerance, the widest piece refused is 2.93 tolerances for 8 nodes, 10.93 for 16
nodes and 42.18 for 32 nodes, so no refusal remains above those widths; a
4-node piece is not refused at any width.
Narrower pieces may or may not be refused. Widen the band, lower the order, or
merge breaks that differ by rounding.
Breaks that chain, each within the tolerance of the next but spanning more
than one tolerance, are refused too, with the breaks named, since merging them
would move a break farther than the tolerance. The limit is a resolving power
of about 2e6 to 4e6.

`Quadrature.monochromatic(wavelength_nm)` represents an already integrated
rate at one wavelength. Its single node has unit weight. A mean density
is undefined for this zero-width channel.

### Pointing and detector coordinates

`Pointing.detector_offsets_arcsec(east_arcsec, north_arcsec, parity)`
rotates a target-relative sky position into detector coordinates, then adds
the target's displacement from the optical axis. Roll is the position angle
of detector +y, measured north through east. The displacement is a pair
`(x, y)` in sky-projected milliarcseconds along columns and rows. It is
converted to arcseconds in the transform. For an on-axis target, use
`offset_mas=None`.

At zero roll and parity -1, east points toward lower columns and north
toward higher rows. A positive x pointing offset moves all sources toward
higher columns independently of roll. `PixelGrid.unit_to_pixel` converts the
transformed coordinates on an arcsecond grid to pixel coordinates using
the optical axis at `(center_x, center_y)`.

### The event and its sampling

An `Exposure` is the commanded event and holds no wavelength rule. The rule that serves it is a `SpectralSampling(quadrature, resolution)`, passed beside the event. `resolution` holds the operators that read the tabulated sources of a scene at the quadrature nodes, and is empty when there are none. The quadrature's nodes and weights stay JAX leaves, so a rule built by hand, even from tracers inside `jit` or `scan`, is a legal sampling and node gradients keep working; `SpectralSampling(quadrature)` is that hand-built form. The guard that a resolution was built for the same layout as its quadrature lives on the sampling.

A builder records what it did. `reads` lists, as owner-qualified paths such as `scene.star`, the fitted values the build froze, and `built_at` records the facts that determined the sampling as typed stamps: the configuration name, the pupil identifiers, the spectral breaks, the field radius per band, the scene layout, the quadrature layout, the order and the precision. `SpectralSampling.check_event(exposure, selected=..., scene=...)` compares the ordered bands and the configuration name, and with the selected instrument view and the scene it recomputes the other facts and compares them. A fact that is unknown on either side is returned as unverified, never as a mismatch; two known and different facts raise `hwoutils.provenance.StampMismatchError`. A hand-built sampling has no stamps, so every fact is unverified.

`Quadrature.digest` is the 64-hex SHA-256 identity of the bands, nodes, weights and piece layout, and every exact comparison uses it. A hand-built rule and a built rule with equal numbers differ, and so do two layouts with equal numbers. `Quadrature.key` is its first 16 characters, for messages only. `layout_digest` stays a static layout index that can be read under trace, so equal layouts with different digests are the normal state after a node edit.

### An image with its exposure

An `ExposureData` holds an `Image`, its `Exposure`, and quality arrays on
the image's pixel grid. A boolean `valid` mask can cover the whole image or
just the spatial plane. When unsigned `flags` are supplied, `flag_names`
names their bits from least significant upward. A pixel is valid when none
of the bits named in `invalid_flags` is set. Any supplied mask must agree
with that rule.

Variance is per pixel, in the square of the image quantity, and includes
the noise terms the producer accounts for. When `variance` is `None`, the
consumer supplies variance from its noise model. An integral electron image
with omitted variance can retain integer detector counts. The exposure
carries the roll and target offset. On an arcsecond grid, `target_px()` gives the
commanded target position. Use `sky_mapping(parity)` for a measured event
or `image.sky_mapping()` for a standalone oriented image. The mapping
converts east and north in arcseconds to pixel (column, row) coordinates.
A positive `shift_xy_px=(dx, dy)` moves content toward larger indices.
This registration displacement is separate from the target pointing.

`exposure.layout` describes compatible trial shapes. A concrete
`exposure.acquisition_key()` also identifies time and roll modulo a turn.
The data key includes the cutout origin. Compare plans with `plan.matches`
to require exact values across numeric widths. For one image per band,
call `sampling.check_event(exposure, exact_bands=True)`. The default also
accepts a contiguous tiling for dispersed measurements.

Stack distinct exposures along `"event"`. Each event can have its own
pointing, time and mask, with a shared grid and band layout. Repeat draws
of the same exposure stack along `"draw"`, the outermost axis. Use `take`
to select an event before transforming sky coordinates, and keep filenames
and other per-row labels in an aligned `HostRecords` table.
For separately bound observations, use `stack_observations(items, axis="event")`
before stacking draws. Draws share the plan, pedestal and valid mask.
Rebind older stacks that lack a detector stamp.

```python
import jax.numpy as jnp

from hwoutils.epoch import Epoch

from optixstuff import (
    Band,
    Exposure,
    ExposureData,
    HostRecords,
    Image,
    Measure,
    PixelGrid,
    Pointing,
    Quadrature,
    stack_exposure_data,
)

grid = PixelGrid.regular((3, 3), 0.125, "arcsec")
rule = Quadrature.build((Band(500, 550),), order=2)
epoch = Epoch(2460000.5)
image = Image(jnp.ones((1, 3, 3)), grid, ("band",), Measure.integral(), "electrons")
first = ExposureData(
    image,
    Exposure(0.0, Pointing(0.0), epoch=epoch, instrument="eac1", bands=rule.bands),
)
mask = jnp.ones(grid.shape, dtype=bool).at[0, 0].set(False)
second = ExposureData(
    image,
    Exposure(1.0, Pointing(0.0), epoch=epoch, instrument="eac1", bands=rule.bands),
    valid=mask,
)

events = stack_exposure_data((first, second))
files = HostRecords("event", {"file": ("first.fits", "second.fits")})
files.require_aligned(events)
selected = events.take(1)
assert files.row(1)["file"] == "second.fits"
assert not selected.valid[0, 0, 0]
assert selected.sky_mapping(-1).sky_to_pixel(0.0, 0.125) == (1.0, 2.0)
assert selected.plane(quantity="electrons").data.shape == (3, 3)
```

### Fitting a grid and reading a field

A `Chart` fixes the array shape, coordinate unit, nominal center, sample
lattice, measure, reconstruction and zero extension. A `Pose` holds the
calibration as JAX array leaves. Bind them with `chart.grid(pose)` for
geometry or `chart.image(data, pose, quantity=...)` for samples. The
image's field convention is available as `image.chart`.

```python notest
import jax
import jax.numpy as jnp
from optixstuff import Chart, Frame, Measure, Pose, cell_average, evaluate

frame = Frame(550, 6, "circumscribed")
chart = Chart((7, 7), "lod", frame=frame, measure=Measure.density("grid"))
field = chart.image(jnp.ones(chart.shape), Pose(pitch=0.5), quantity="ph/s")
detector = Chart((3, 3), "lod", frame=frame)


@jax.jit
def read(image, pose):
    pixels = detector.grid(pose)
    points = evaluate(image, pixels)
    rates = cell_average(image, pixels) * pixels.pixel_area
    return points, rates


points, rates = read(field, Pose(pitch=0.25))
# Each interior center reads 1 ph/s per (lambda/D)^2.
# Each detector pixel collects 1/16 ph/s.
```

Pixel indices are (column, row) in a coordinate pair and [row, column] in
an array. A positive `shift_xy_px=(1, 0)` on the detector places the
optical axis one column to the right. Inverse sampling subtracts this
offset. A positive `rotation_deg` turns the lattice's +x axis toward +y.
Sky parity and roll act in `SkyOrientation` before registration. A pupil
`Placement` and a target `Pointing` also add a positive displacement
along their named axes, in meters and milliarcseconds respectively.
Apply a given registration once, either in the target pose or as a read
argument. A pose on the source grid specifies where the original samples
were taken.

For a fit, pass a `Pose` through the compiled function. To vary rotation,
supply an angle from the first call, including `0.0` for an aligned start.
Changing the values of pitch, registration and angle at fixed shape and
dtype reuses the trace. The default `rotation_deg=None` fixes the axes.
`PixelGrid.regular` with a Python pitch retains a fixed header calibration
at host precision. Passing a JAX scalar gives it a live pitch. When mapping
over a stack with a shared pose, map the sample array and leave the pose
unmapped.

Both reads return arrays with the original leading axes. Integral samples
first become densities per squared grid unit. A density per steradian keeps
that denominator, so multiply its average by `pixels.cell_area("sr")`.
The average uses the entire target area even where the field runs out.
For a smooth field the difference from the point value is second order
in pixel width.

Fixed aligned axes use analytic kernel integrals. The nearest, linear and
Keys cubic kernels each integrate to one over their support, so a grid
covering the full reconstruction conserves flux at any pitch. For rotated
or sheared cells and for fitted angles, these kernels use Gauss-Legendre
quadrature in target coordinates. A displaced cubic test field at 27 degrees
and a pitch ratio of 1.37 gave relative flux errors of 0.0157, 0.000253 and
0.00000564 at orders 2, 4 and 8 per axis in float64. The default is 8.
Refine `order` for the field of interest, especially for hard edges. Spline
and Fourier reads require aligned axes.

### Measures and conservative integration

An `Image` has a numerator unit and a spatial measure. For example, photon
radiance on an arcsec grid has quantity `"ph s^-1 m^-2 nm^-1"` and measure
`Measure.density("sr")`. Its `integrated()` method multiplies the center
sample by the cell's solid angle in steradians. A density with denominator
`"grid"` instead uses the squared coordinate unit. To use steradians with a
lambda/D grid, convert the grid through its frame at the relevant wavelength.
Carry cell integrals through the coordinate change, then call `density("sr")`
on the resulting arcsec image. Transmission and contrast use
`Measure.intensive()` and retain their values under center sampling.

Use explicit source and target geometry to integrate a PSF. Here `psf` is a
100 by 100 array of photon rates integrated over source pixels.

```python notest
from optixstuff.grids import (
    Image,
    Measure,
    PixelGrid,
    footprint_overlap,
    integrate_footprints,
)

source = PixelGrid.regular(psf.shape, 1.0, "arcsec")
target = PixelGrid.regular((40, 40), 2.5, "arcsec")
image = Image(psf, source, (), Measure.integral(), "ph/s")
overlap = footprint_overlap(source, target)
rebinned = integrate_footprints(image, overlap)
```

Each target cell receives the fraction of every source integral covered by
its footprint. Density samples use the midpoint rule within their cells.
The field is zero beyond the source. A target that tiles the source conserves
the total flux to floating-point precision. Rotation, shear, different
centers, and leading array dimensions are supported. Construct overlap
weights once on the host and reuse them with traced image values. To
collect several grids, pass a sequence of target grids. The result has a
final cell axis in grid order, with each grid flattened in row-major order.

### Reconstructions and the pixel read

An `Image` names the reconstruction that fills the space between its sample
centers. The table lists each name, its sampling margin in source cells, whether its reach is finite, and how `on_grid` reads a
density image that declares it.

| Name | Kernel | Margin | Finite reach | `on_grid` read of a density |
|---|---|---|---|---|
| `nearest` | value of the cell | 0 | yes | integral of the reconstruction over each pixel |
| `linear` | tent | 0.5 | yes | integral of the reconstruction over each pixel |
| `cubic` | Keys cubic convolution, a = -1/2 | 2 | yes | integral of the reconstruction over each pixel |
| `cubic_spline` | not-a-knot cubic B-spline | 2 | no | integral of the reconstruction over each pixel |
| `band_limited` | zero-padded Fourier interpolant | 2 | no | integral of the reconstruction over each pixel, by the box integral of `resample` |

The last column is for densities. An intensive map, such as a transmission, is
not integrated: `on_grid` samples its declared reconstruction at the pixel
centers with `resample`, for every name. Against the pixel mean, the center
sample of a coronagraph sky transmission differs by at most about 0.5 percent in
an aperture of radius 0.7 lambda/D on the public packages tested, and by much
more in single pixels on a steep occulter edge or a hard field stop.

Samples beyond the table are zero. The `nearest`, `linear` and `cubic` reads
integrate the zero-extended kernel sum and are not clipped to the table, so a
grid that covers the table collects the table sum, and pixels within the
kernel's reach beyond the table receive light: at the native pitch a linear
read puts up to 1/8 of an edge sample in the next pixel out. `coverage`
supports none of those pixels. The `cubic_spline` and `band_limited` reads are
restricted to the table footprint.

For a kernel of finite reach the margin is exact: a pixel whose footprint lies
that far inside the table never reads the zero beyond it. The cubic spline and
the band-limited interpolant have no finite reach, so for them the margin marks
the support boundary and is not an accuracy bound. `coverage` returns these
margins from the pixel corners. For the read of a density pass the density
measure to `coverage`: the integral measure of the `on_grid` output gives the
deposit rule for `nearest`, `linear` and `cubic`, which is never too small and
may be one ring too wide.

#### The pixel read of a density

A table that holds the intensity at each cell center, times the cell area, is a
set of point samples. A detector pixel measures the integral of the intensity
over its footprint, and the stored sample is not that integral, not even on the
native pitch. `on_grid` therefore reads every density as the integral of its
declared reconstruction over each target pixel, in one form at every pitch, and
returns a cell integral in the area the density is per (grid units squared of
the native grid, or steradians). For `nearest`, `linear`, `cubic` and
`cubic_spline` the read is two matrix products per image, one per axis, each
built from the closed-form antiderivative of the kernel (with the prefilter
folded in for the spline). It needs axis-aligned grids and raises
`NotImplementedError` for a rotated or sheared target, including a target whose
traced orientation angle differs from the source's. `resample` keeps its own
contract for the same image: it samples the reconstruction at the target centers,
on rotated grids too, and returns a density.

The read of a `linear` density smooths it: at the native pitch a pixel collects
1/8, 3/4 and 1/8 of three neighboring samples along each axis. A product that is
band-limited at its table pitch is read more accurately as `cubic_spline`.

#### The cubic spline

The spline interpolates the samples, with coefficients that are a linear map of
the table alone: the not-a-knot end condition makes the third derivative
continuous at the second and the second-to-last sample. It reproduces cubic
polynomials over the whole footprint. It suits products that are band-limited
at the table pitch, including tables cut off inside a bright field, such as a
coronagraph stellar map. On a pupil-limited speckle field with power up to the
band edge, read between 3 and 26 lambda/D from a table at 0.25 lambda/D, the
read is wrong by about 0.05 percent of the pixel value at the median and 0.3
percent at the 95th percentile, over pixel pitches from 0.125 to 0.75 lambda/D.
In float32 the read moves by less than 1e-6 of the pixel value, both when the
matrices are built on the host in float64 and cast, and when a traced pixel
scale (a wavelength node) builds them with JAX in float32.

Its limits:

- Every coefficient depends on every sample, with a weight that falls by about
  0.268 per cell, so pixels near the table edge depend on the end condition. On
  a public stellar map tabulated at 0.25 lambda/D, replacing the not-a-knot
  condition by a mirror or a zero closure changes a pixel by at most the
  amounts below (over pitches from 0.125 to 0.5 lambda/D; the largest values
  are at 0.125), and the sum over the supported pixels by up to 1.5e-4.

  | Distance from the table edge | Largest change |
  |---|---|
  | 2 to 3 cells | 13 percent |
  | 3 to 4 cells | 6.2 percent |
  | 4 to 6 cells | 4.6 percent |
  | 6 to 8 cells | 0.55 percent |
  | 8 to 12 cells | 0.09 percent |

- A hard edge rings. Across a step the spline overshoots by up to 8 percent of
  the step and, beyond 2 cells, is less accurate than the Keys cubic, which is
  exact there. A product with a hard edge or a zero-filled data mask declares
  `linear` or `cubic`, never `cubic_spline`: zero-filling a stellar map beyond a
  straight mask edge moves the spline read by 2.7 percent 2 to 3 cells from the
  mask and by 0.8 percent 3 to 4 cells from it, where the Keys read is unchanged.
- Like any cubic it can undershoot below zero next to a steep wall. A consumer
  that needs a positive value applies its own floor.
