# Moving from 7.x

optixstuff 8.0 reshapes how hardware and observations are described. This page lists
each break with the replacement. Every old name is removed without an alias.

## One Observatory, one Telescope, named Instruments

An `Instrument` no longer holds the pupil. The pupil belongs to a shared `Telescope`,
and an `Observatory` holds the telescope and a tuple of named instrument
configurations. Hardware is read through the view returned by
`observatory.select(name)`, a `SelectedInstrument` that has the read methods the old
`Instrument` had.

```python notest
# 7.x
instrument = Instrument(
    primary=SimplePrimary(circumscribed_diameter_m=6.0, collecting_area_m2=28.0),
    attenuating_elements=(throughput,),
    coronagraph=coronagraph,
    detector=detector,
)
area = instrument.effective_area_m2(550.0)

# 8.x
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
# 7.x
exposure = Exposure(time_d, pointing, quadrature, plan, resolution)

# 8.x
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
  were 16), and `digest` now includes the piece layout. Digests differ from 7.x.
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
- New public names: `require_selected`, `hardware_facts`, `quadrature_facts` and
  `build_facts`.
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
  # 7.x
  pupil = eqx.tree_at(lambda p: p.circumscribed_diameter_m, pupil, 8.3)

  # 8.x
  pupil = dataclasses.replace(pupil, circumscribed_diameter_m=8.3)
  ```

- Pupils of different diameters have different tree structures, so `jax.tree.map`
  cannot stack them and a jitted function of a pupil compiles once per diameter, as it
  already did for the coronagraph frame of that diameter. Pupils of one diameter and
  different areas share a structure and a compiled program.
- `check_pupil_matches_frame` no longer skips a traced diameter, since none exists.
- A `Frame` built from a pupil is the same in a float32 and a float64 tree, including
  after `canonical(pupil, precision="float32")`.
