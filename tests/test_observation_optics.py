"""The observation-optics contract, its runtime checks and the stamped surface."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from hwoutils.provenance import StampMismatchError, stamp_tree, stamp_value

import optixstuff as ox
from optixstuff.grids import Image, Measure, PixelGrid

GRID = PixelGrid.regular((4, 6), 0.5, "arcsec")
FACTOR = 2
CUTOFF = (0.2, 0.2)


def _outline():
    loop = [
        ox.Segment((0, 0), (2, 0)),
        ox.Segment((2, 0), (2, 1)),
        ox.Segment((2, 1), (0, 0)),
    ]
    return ox.Outline.from_loops([loop], unit="m", frame="stop")


class ToyOptics(ox.AbstractObservationOptics):
    """The smallest conforming optics: a registered Gaussian blob per source."""

    name: str = "toy"
    outline: ox.Outline = eqx.field(default_factory=_outline)
    parity: int = eqx.field(static=True, default=1)
    pupil_grid: PixelGrid = eqx.field(
        static=True, default=PixelGrid.regular((3, 3), 1, "meter")
    )
    path: str = ""
    ote_weight_digest: str = "digest"
    n_si_coeffs: int = eqx.field(static=True, default=2)
    n_si_drift_coeffs: int = eqx.field(static=True, default=0)
    placement_qualified: tuple = eqx.field(static=True, default=("shift_x", "shift_y"))
    wrong_margin: bool = eqx.field(static=True, default=False)

    def response_at(self, nodes_nm):
        return jnp.ones_like(nodes_nm)

    def reference_node_fractions(self, *, nodes_nm, state):
        return jnp.ones_like(nodes_nm)

    def node_fractions(
        self,
        *,
        nodes_nm,
        offsets_arcsec,
        registration_arcsec,
        grid,
        margin_px,
        opd_nm,
        si_coeffs,
        si_drift_coeffs,
        state,
    ):
        fine = grid.refined(FACTOR, 0 if self.wrong_margin else margin_px)
        y, x = fine.coordinates()
        data = []
        for dx, dy in offsets_arcsec:
            r2 = (x - dx - registration_arcsec[0]) ** 2 + (
                y - dy - registration_arcsec[1]
            ) ** 2
            blob = jnp.exp(-r2 / 0.5)
            data.append(blob / blob.sum() * jnp.ones((nodes_nm.size, 1, 1)))
        return Image(
            jnp.stack(data),
            fine,
            ("source", "node"),
            Measure.integral(),
            "1",
            "band_limited",
            cutoff_cycles_per_sample=CUTOFF,
        )


def _call(optics, margin=2, offsets=((0.1, -0.2), (0.3, 0.2))):
    nodes = jnp.array([1.0, 2.0, 3.0])
    return optics.node_fractions(
        nodes_nm=nodes,
        offsets_arcsec=jnp.asarray(offsets),
        registration_arcsec=jnp.zeros(2),
        grid=GRID,
        margin_px=margin,
        opd_nm=jnp.zeros((3, 3)),
        si_coeffs=jnp.zeros(2),
        si_drift_coeffs=jnp.zeros(0),
        state=None,
    )


def test_a_conforming_optics_passes_every_check():
    """Fails if the construction check rejects an implementer of the contract."""
    optics = ToyOptics()
    images = _call(optics)
    ox.check_node_images(images, n_sources=2, n_nodes=3, grid=GRID, margin_px=2)
    assert images.grid == GRID.refined(FACTOR, 2)


def test_the_contract_declares_the_members_the_forward_reads():
    """Fails if a member the keyed forward reads is dropped from the ABC."""
    abstract = {
        "placement_qualified",
        "ote_weight_digest",
        "n_si_coeffs",
        "n_si_drift_coeffs",
        "name",
        "outline",
        "parity",
        "pupil_grid",
        "path",
    }
    assert abstract <= set(ox.AbstractObservationOptics.__annotations__)
    with pytest.raises(TypeError):
        ox.AbstractObservationOptics()  # ty: ignore[missing-argument]


@pytest.mark.parametrize(
    ("change", "error", "text"),
    [
        ({"parity": 0}, ValueError, "parity"),
        ({"ote_weight_digest": ""}, ValueError, "ote_weight_digest"),
        ({"n_si_coeffs": -1}, ValueError, "n_si_coeffs"),
        ({"n_si_drift_coeffs": -1}, ValueError, "n_si_drift_coeffs"),
        ({"pupil_grid": GRID}, ValueError, "pupil_grid"),
    ],
)
def test_construction_refuses_a_nonconforming_optics(change, error, text):
    """Fails if a declared member is accepted that the forward cannot use.

    Each case breaks one member of an otherwise conforming optics.
    """
    with pytest.raises(error, match=text):
        ToyOptics(**change)


def test_node_images_must_sit_on_the_padded_refined_grid():
    """Fails if an optics that ignores the margin, or the grid, is accepted."""
    short = _call(ToyOptics(wrong_margin=True))
    with pytest.raises(ValueError, match="padded by margin_px=2"):
        ox.check_node_images(short, n_sources=2, n_nodes=3, grid=GRID, margin_px=2)
    ok = _call(ToyOptics())
    other = PixelGrid.regular((4, 6), 0.4, "arcsec")
    with pytest.raises(ValueError, match="padded by margin_px"):
        ox.check_node_images(ok, n_sources=2, n_nodes=3, grid=other, margin_px=2)


def test_the_margin_helper_is_the_contract_test():
    """Fails if the shared helper accepts a wrong margin or a non-integer factor.

    Truth: ``grid.refined(q, margin)`` is accepted for its own margin and
    refused for another margin, another native grid, or a rescaled pitch.
    """
    fine = GRID.refined(FACTOR, 2)
    assert ox.is_refined_with_margin(fine, GRID, 2)
    assert not ox.is_refined_with_margin(fine, GRID, 1)
    assert not ox.is_refined_with_margin(
        fine, PixelGrid.regular((4, 6), 0.4, "arcsec"), 2
    )
    assert not ox.is_refined_with_margin(GRID.refined(FACTOR, 0), GRID, 2)


def test_node_images_refuse_the_wrong_carrier_or_counts():
    """Fails if a bare array, other axes, a density or another count is accepted."""
    images = _call(ToyOptics())
    kwargs = {"grid": GRID, "margin_px": 2}
    with pytest.raises(TypeError, match=r"optixstuff\.Image"):
        ox.check_node_images(images.data, n_sources=2, n_nodes=3, **kwargs)
    with pytest.raises(ValueError, match="source"):
        ox.check_node_images(
            dataclasses.replace(images, leading_axes=("node", "source")),
            n_sources=2,
            n_nodes=3,
            **kwargs,
        )
    with pytest.raises(ValueError, match="source and node"):
        ox.check_node_images(images, n_sources=3, n_nodes=3, **kwargs)
    dense = Image(
        images.data, images.grid, ("source", "node"), Measure.density("grid"), "1"
    )
    with pytest.raises(ValueError, match="cell-integrated"):
        ox.check_node_images(dense, n_sources=2, n_nodes=3, **kwargs)


@pytest.mark.parametrize("cutoff", [None, (0.5, 0.2)])
def test_a_band_limited_image_must_declare_a_sub_nyquist_cutoff(cutoff):
    """Fails if a band-limited image with no or a Nyquist cutoff reaches a detector."""
    images = _call(ToyOptics())
    bad = Image(
        images.data,
        images.grid,
        images.leading_axes,
        images.measure,
        images.quantity,
        "band_limited",
        cutoff_cycles_per_sample=cutoff,
    )
    with pytest.raises(ValueError, match="cutoff"):
        ox.check_node_images(bad, n_sources=2, n_nodes=3, grid=GRID, margin_px=2)


class _Screen(ox.AbstractStampedOpdSurface):
    grid: PixelGrid = eqx.field(static=True)
    values: jax.Array
    digest: str = eqx.field(static=True, default="abc")

    @property
    def weight_digest(self):
        return self.digest

    def opd(self):
        return self.values


def test_a_stamped_surface_reads_through_the_contract():
    """Fails if a surface that cannot state its grid and digest is accepted."""
    meters = PixelGrid.regular((3, 3), 1.0, "meter")
    screen = _Screen(meters, jnp.zeros((3, 3)))
    assert ox.surface_stamp("telescope", screen) == "abc"
    with pytest.raises(ValueError, match="not meters"):
        ox.surface_stamp("telescope", _Screen(GRID, jnp.zeros((4, 6))))
    with pytest.raises(ValueError, match="no weight stamp"):
        ox.surface_stamp("telescope", _Screen(meters, jnp.zeros((3, 3)), ""))
    with pytest.raises(TypeError, match="AbstractStampedOpdSurface"):
        ox.surface_stamp("telescope", ox.AbstractSurface())


def test_pupil_grid_stamp_rejects_coordinate_digest():
    """Fails if a legacy coordinate digest or a displaced grid passes calibration."""
    optics = ToyOptics()
    grid = optics.pupil_grid
    xy = jnp.stack(grid.coordinates())
    assert jnp.array_equal(optics.pupil_xy_m, xy)
    old = stamp_tree(
        (optics.path, xy, optics.ote_weight_digest), label="optics", coverage="full"
    )
    band = ox.Band(500, 500)
    rule = ox.Quadrature.monochromatic(500)
    point = ox.ZeroPoint.build(
        band=band,
        aperture=ox.ReferenceAperture(
            kind="infinite",
            radius_arcsec=None,
            annulus_arcsec=None,
            configuration=optics.name,
        ),
        nodes_nm=rule.nodes_nm[0],
        weights_nm=rule.weights_nm[0],
        response=[1.0],
        reference_node_fractions=[1.0],
        pixel_solid_angle_sr=1e-12,
        electron_rate_per_jy_infinite=100.0,
        path=optics.hardware_stamp,
    )
    ox.check_zero_point(point, rule, [1.0], optics.hardware_stamp)
    moved = dataclasses.replace(
        optics, pupil_grid=dataclasses.replace(grid, center_x=0)
    )
    for stamp in (old, moved.hardware_stamp):
        stale = dataclasses.replace(
            point,
            built_at=tuple(
                (label, stamp_value(stamp) if label == "path" else value)
                for label, value in point.built_at
            ),
        )
        with pytest.raises(StampMismatchError, match="path"):
            ox.check_zero_point(stale, rule, [1.0], optics.hardware_stamp)
    surface = _Screen(grid, jnp.zeros(grid.shape), optics.ote_weight_digest)
    telescope = ox.Telescope(
        ox.SimplePupil(circumscribed_diameter_m=4, collecting_area_m2=10),
        surface=surface,
    )
    instrument = ox.Instrument(
        optics.name, detector=ox.IdealDetector(pixel_scale_arcsec=1, shape=GRID.shape)
    )
    ox.check_epoch_records(telescope, instrument, optics.outline, optics=optics)
    with pytest.raises(ValueError, match="pupil grid"):
        ox.check_epoch_records(telescope, instrument, optics.outline, optics=moved)
