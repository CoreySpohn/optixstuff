# Moving from 7.0 to 8.0

optixstuff 8.0 reshapes how hardware and observations are described. This page lists
each break with the replacement. Every old name is removed without an alias.

## One Observatory, one Telescope, named Instruments

An `Instrument` no longer holds the pupil. The pupil belongs to a shared `Telescope`,
and an `Observatory` holds the telescope and a tuple of named instrument
configurations. Hardware is read through the view returned by
`observatory.select(name)`, a `SelectedInstrument` that has the read methods the old
`Instrument` had.

```python notest
# 7.0
instrument = Instrument(
    primary=SimplePrimary(circumscribed_diameter_m=6.0, collecting_area_m2=28.0),
    attenuating_elements=(throughput,),
    coronagraph=coronagraph,
    detector=detector,
)
area = instrument.effective_area_m2(550.0)

# 8.0
pupil = SimplePupil(circumscribed_diameter_m=6.0, collecting_area_m2=28.0)
observatory = Observatory(
    Telescope(pupil),
    (
        Instrument(
            "imager",
            attenuating_elements=(throughput,),
            coronagraph=coronagraph,
            detector=detector,
        ),
    ),
)
selected = observatory.select("imager")
area = selected.effective_area_m2(550.0)
```

Renamed names:

```text
AbstractPrimary                 -> AbstractPupil
SimplePrimary, SegmentedPrimary -> SimplePupil, SegmentedPupil
check_primary_matches_frame     -> check_pupil_matches_frame
optixstuff.primary              -> optixstuff.pupil
Instrument.system_throughput    -> Instrument.throughput
                                   (the total is SelectedInstrument.system_throughput)
```

- `Instrument` takes a required `name` and takes its components by keyword.
- The pupil identity is `SimplePupil(..., pupil_id=...)`, not a `Telescope` argument.
- `ConstantThroughput.name` defaults to `None`.
- `Band.channels` is removed. Call `Band.split(n, spacing)`, which takes the same
  arguments and returns the same bands.

## Configuration hooks take the selected view

`Instrument.spectral_field_lod(band, *, selected)`, `spectral_breaks_nm(*, selected)`,
`effective_area_m2(wavelength_nm, *, selected)`,
`thermal_photon_rate_per_sr(wavelength_nm, *, selected)` and
`check_bands(bands, *, selected, allow_wide_bands=False)` replace the `telescope=`
and `detector=` keywords. A subclass override must take `selected` and read every
component from it. A value that is not a selected view is refused by
`require_selected`. `SelectedInstrument` gains an `attenuating_elements` property.

## Exposure is the commanded event

`Exposure` no longer holds a quadrature or a resolution, and it requires `epoch=`,
`instrument=` and `bands=`. The wavelength rule moves to `SpectralSampling`, passed
beside the exposure.

```python notest
# 7.0
exposure = Exposure(time_d, pointing, quadrature, plan, resolution)

# 8.0
exposure = Exposure(
    time_d, pointing, plan, epoch=scene.epoch, instrument="imager", bands=bands
)
sampling = SpectralSampling(quadrature, resolution)
```

- `time_d` is the start of collection in days from `exposure.epoch`. For scene days
  use `exposure.on_epoch(scene.epoch).time_d`. For a midpoint use
  `collection_midpoint_s(read_time_s=..., overlaps_read=...)`.
- Every speckle field takes a required `epoch=`, and `epoch_d` counts from it. Pass
  `epoch=scene.epoch` to keep the meaning a released field had.
- `SpectralSampling.check_event` takes `selected=` and `scene=` by keyword, takes only
  the view returned by `Observatory.select`, always compares the layout, and no longer
  treats a wrong object as unknown.

## Digests and build stamps

- `Quadrature.layout_digest` and `Quadrature.digest` are the full 64 hex digits (they
  were 16), and `digest` now includes the piece layout. Digests differ from 7.0.
  `Quadrature.key` is the 16-hex display form.
- `build_facts(quadrature, *, instrument, selected=None, scene=None, field_lod=None,
  **extra)` takes the `Quadrature` as a positional-only first argument in place of the
  bands, stamps the layout itself, and raises `ValueError` if `layout` or `quadrature`
  appears in `extra`.
- Stamp labels are renamed:

  ```text
  telescope_pupil_id            -> telescope.pupil_id
  coronagraph_pupil_id          -> coronagraph.pupil_id
  child{i}.coronagraph_pupil_id -> coronagraph.child{i}.pupil_id
  ```

  A new label `coronagraph.children` counts the child products, so a multiband product
  checked against a single one raises.
- A hand-built `Quadrature` (no `pieces`) has no layout, so `quadrature_facts` stamps
  `layout` as `absent`. Two hand-built rules agree on it, and a hand-built rule against
  one made by `Quadrature.build` raises `hwoutils.provenance.StampMismatchError`.
- New public names: `require_selected`, `hardware_facts`, `quadrature_facts`,
  `build_facts` and `check_pupil_forms`, which compares pupil stamps and leaves only a declared
  id against a digest unverified (a view with no coronagraph is a known value).
- `Telescope.spectral_breaks_nm` returns a sorted unique float64 array, not a tuple.
- `observatory.__all__` no longer lists `check_pupil_matches_frame`. It is still
  exported from `optixstuff` and `optixstuff.pupil`.
- Every `AbstractSpeckleField` checks `epoch` and a finite `epoch_d`.
- `Exposure.on_epoch` has no different-split branch, because `hwoutils.epoch.Epoch`
  stores one canonical split. Equal epochs return the event itself.

## Pupil diameters are structural

A pupil's diameters set the static lambda/D `Frame` and the sampled aperture, so they
are host values, not leaves. The collecting area is the one leaf of a pupil.

- `SimplePupil.circumscribed_diameter_m` and `inscribed_diameter_m`, and
  `SegmentedPupil.segment_point_to_point_m`, `segment_gap_m`, `circumscribed_diameter_m`
  and `inscribed_diameter_m` are static Python floats in float64. `pupil.diameter(...)`
  returns a float, `segment_pitch_m` and `segment_flat_to_flat_m` are floats, and
  `segment_centers_m` is a NumPy float64 array of shape `(n_segments, 2)`.
- A traced diameter, segment size or gap raises `TypeError` at construction, and an
  array one raises `ValueError`. Batch, differentiate or fit `collecting_area_m2`
  instead: a pupil with a scalar diameter and an array area still vmaps.
- `eqx.tree_at` cannot reach a diameter. Build a new pupil instead, which also gives the
  frame check a new diameter to test:

  ```python notest
  # 7.0
  pupil = eqx.tree_at(lambda p: p.circumscribed_diameter_m, pupil, 8.3)

  # 8.0
  pupil = dataclasses.replace(pupil, circumscribed_diameter_m=8.3)
  ```

- `dataclasses.replace` sets a diameter only on a `SimplePupil`. A `SegmentedPupil`
  derives its diameters from `n_rings`, the segment size and the gap, so
  `dataclasses.replace` refuses a diameter there (`TypeError`). Rebuild it with the size
  and gap scaled together. The resized pupil is another prescription, so it does not keep
  the old `pupil_id`:

  ```python
  from optixstuff import SegmentedPupil

  pupil = SegmentedPupil(
      n_rings=2, segment_point_to_point_m=1.2, segment_gap_m=0.01, pupil_id="example"
  )
  scale = 8.0 / pupil.circumscribed_diameter_m
  pupil = SegmentedPupil(
      n_rings=pupil.n_rings,
      segment_point_to_point_m=pupil.segment_point_to_point_m * scale,
      segment_gap_m=pupil.segment_gap_m * scale,
  )
  assert abs(pupil.circumscribed_diameter_m - 8.0) < 1e-12
  assert pupil.pupil_id is None
  ```

- Pupils of different diameters have different tree structures, so `jax.tree.map`
  cannot stack them and a jitted function of a pupil compiles once per diameter, as it
  already did for the coronagraph frame of that diameter. Pupils of one diameter and
  different areas share a structure and a compiled program.
- `check_pupil_matches_frame` no longer skips a traced diameter, since none exists.
- A `Frame` built from a pupil is the same in a float32 and a float64 tree, including
  after `canonical(pupil, precision="float32")`.

## Record axes are static host grids

The separation axis of a record fixes its interpolation knots, so it is part of the
record's structure and stays float64 in every process. `SampledProfile.separation_lod` and
`PerformanceCurves.separation_lod`, `stellar_diameters_lod` and `iwa_lod` are static host
values (a float64 `HostGrid`, or a float), not leaves. A traced axis raises `TypeError`
("must be concrete"), so build a record on the host and pass only its tables through
`jax.jit`. The tables and fits are working-precision JAX leaves, every read returns the
record's dtype, and the NumPy evaluation path is removed: a NumPy query no longer returns a
NumPy float64 result.

- Read an axis on the host with `np.asarray(record.separation_lod)` and rescale it there.
- Cast a query with `hwoutils.precision.like(query, record.throughput)` where its dtype
  matters.

```text
# 7.0
profile = SampledProfile(jnp.asarray(x), values, ...)  # a traced axis was a leaf
value = profile.evaluate(np.array([1.5]))  # NumPy in, NumPy float64 out
```

```python
import numpy as np
from hwoutils.precision import like

from optixstuff import SampledProfile
from optixstuff.grids import Frame

profile = SampledProfile(
    np.array([1.0, 2.0, 3.0]),
    np.array([0.1, 0.2, 0.25]),
    quantity="throughput",
    frame=Frame(500, 6, "circumscribed"),
    interpolation="linear",
)
axis = np.asarray(profile.separation_lod)  # the float64 host axis
value = profile.evaluate(like(np.array([1.5]), profile.values))
assert value.dtype == profile.values.dtype
```

## `Rates.stellar_companions` is `Rates.field_sources`

The component carries every unbound source in the field, background stars and resolved
galaxies as well as companions, so it is named for the field. Only the name changes.

```text
# 7.0
rates.stellar_companions
```

```python
import jax.numpy as jnp

from optixstuff import Band, Rates

rates = Rates((Band(500.0, 600.0),), "electron", field_sources=jnp.ones(1))
field = rates.field_sources
```

## Host steps return the precision of their image

A host preparation step now returns data at the precision of the image it was given, as
every other read does, so a float32 pipeline stays float32 end to end.

- `ring_symmetrized` still builds its map in float64, to retain faint stellar leakage, but
  returns the data at the precision of the input image. It returned float64 data in a
  float32 process.
- `Circular.weights` and `HalfMaximum.weights` return the dtype of the image they are laid
  on. A float32 image gave float64 weights.

A caller that relied on float64 output from a float32 image casts the image to float64
first, in a process with float64 enabled.

```text
# 7.0
ring_symmetrized(star).data.dtype           # float64
Circular(0.7).weights(star, (0.0, 0.0)).dtype  # float64
```

```python
import jax.numpy as jnp

from optixstuff import Circular, HalfMaximum, Image, Measure, PixelGrid
from optixstuff.grids import Frame
from optixstuff.performance import ring_symmetrized

grid = PixelGrid.focal(9, 0.5, Frame(500, 6, "circumscribed"))
x, y = grid.coordinates()
data = jnp.exp(-(x * x + y * y)).astype(jnp.float32)
star = Image(data, grid, (), Measure.integral(), "stellar_flux_fraction")

assert ring_symmetrized(star).data.dtype == jnp.float32
assert Circular(0.7).weights(star, (0.0, 0.0)).dtype == jnp.float32
assert HalfMaximum().weights(star, (0.0, 0.0)).dtype == jnp.float32
```

## The Observatory states its observer

The `Observatory` that replaces a 7.0 `Instrument` (first section) takes an optional
`observer`, the trajectory of the telescope (an orbix `AbstractObserver`), which the
parallax of field sources is measured from. It belongs to the observatory, since swapping
the telescope or an instrument leaves it unchanged. The default `None` means not stated,
and only a renderer that needs the observer, such as one given a scene with field sources,
refuses it, so a 7.0 model ported as in the first section needs nothing more. A value that
is not an `AbstractObserver` raises `TypeError`.

- Build the `Observatory` with `observer=`, or set it on an existing one with
  `dataclasses.replace(observatory, observer=...)`.
- Use `L2HaloObserver.from_default()` for a telescope at L2 and `GeocentricObserver()` for
  data taken from Earth orbit.
- A renderer refuses a concrete event time outside a tabulated observer, but it does not
  check a traced event time. Check it on the host with `observer.require_covers(scene.epoch,
  time_d, what)` before tracing.

```python
import dataclasses

import jax.numpy as jnp
from hwoutils.epoch import Epoch
from orbix.observatory import GeocentricObserver, L2HaloObserver

from optixstuff import Detector, Instrument, Observatory, SimplePupil, Telescope

pupil = SimplePupil(circumscribed_diameter_m=6.0, collecting_area_m2=28.0)
detector = Detector(pixel_scale_arcsec=0.01, shape=(1, 1), qe=0.9)
observatory = Observatory(
    Telescope(pupil),
    (Instrument("imager", detector=detector),),
    observer=L2HaloObserver.from_default(),
)

# Or on an existing observatory, with a host check of the event times.
observatory = dataclasses.replace(observatory, observer=GeocentricObserver())
observatory.observer.require_covers(
    Epoch(2451545.0), jnp.array([0.0, 10.0]), "the exposure times"
)
```

## Dependency floors

optixstuff 8.0 requires `hwoutils>=4.0.0` and, for the observer type, `orbix>=7.0.0`, a new
runtime dependency.
