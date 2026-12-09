"""The observation-optics contract, its runtime checks and the stamped surface."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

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
    pupil_xy_m: jax.Array = eqx.field(default_factory=lambda: jnp.zeros((2, 3, 3)))
    path: str = ""
    entrance_from_detector: tuple = eqx.field(
        static=True, default=((1.0, 0.0), (0.0, -1.0))
    )
    ote_weight_digest: str = "digest"
    n_si_coeffs: int = eqx.field(static=True, default=2)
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
        state=None,
    )


def test_a_conforming_optics_passes_every_check():
    """Fails if the shared check rejects an implementer of the contract."""
    optics = ToyOptics()
    ox.check_observation_optics(optics)
    images = _call(optics)
    ox.check_node_images(images, n_sources=2, n_nodes=3, grid=GRID, margin_px=2)
    assert images.grid == GRID.refined(FACTOR, 2)


def test_the_contract_declares_the_members_the_forward_reads():
    """Fails if a member the keyed forward reads is dropped from the ABC."""
    abstract = {
        "entrance_from_detector",
        "ote_weight_digest",
        "n_si_coeffs",
        "name",
        "outline",
        "parity",
        "pupil_xy_m",
        "path",
    }
    assert abstract <= set(ox.AbstractObservationOptics.__annotations__)
    with pytest.raises(TypeError):
        ox.AbstractObservationOptics()  # ty: ignore[missing-argument]


@pytest.mark.parametrize(
    ("change", "error", "text"),
    [
        (
            {"entrance_from_detector": ((1.0, 0.0), (0.0, 2.0))},
            ValueError,
            "orthonormal",
        ),
        ({"entrance_from_detector": ((1.0, 0.0),)}, ValueError, "orthonormal"),
        ({"parity": 0}, ValueError, "parity"),
        ({"ote_weight_digest": ""}, ValueError, "ote_weight_digest"),
        ({"n_si_coeffs": -1}, ValueError, "n_si_coeffs"),
        ({"pupil_xy_m": jnp.zeros((3, 3, 3))}, ValueError, "pupil_xy_m"),
    ],
)
def test_the_runtime_check_refuses_a_nonconforming_optics(change, error, text):
    """Fails if a declared member is accepted that the forward cannot use.

    Each case breaks one member of an otherwise conforming optics.
    """
    with pytest.raises(error, match=text):
        ox.check_observation_optics(ToyOptics(**change))


def test_a_traced_entrance_map_is_refused():
    """Fails if the reflection can be traced, since it is host data."""

    def run(matrix):
        optics = ToyOptics()
        object.__setattr__(optics, "entrance_from_detector", matrix)
        ox.check_observation_optics(optics)

    with pytest.raises(TypeError, match="traced"):
        jax.jit(run)(jnp.eye(2))


class _NoRegistration(ToyOptics):
    def node_fractions(  # ty: ignore[invalid-method-override]
        self, *, nodes_nm, offsets_arcsec, grid, margin_px, opd_nm, si_coeffs, state
    ):
        raise NotImplementedError


class _NoMargin(ToyOptics):
    def node_fractions(  # ty: ignore[invalid-method-override]
        self,
        *,
        nodes_nm,
        offsets_arcsec,
        registration_arcsec,
        grid,
        opd_nm,
        si_coeffs,
        state,
    ):
        raise NotImplementedError


@pytest.mark.parametrize(
    ("optics", "missing"),
    [(_NoRegistration, "registration_arcsec"), (_NoMargin, "margin_px")],
)
def test_a_node_fractions_without_the_new_inputs_is_refused(optics, missing):
    """Fails if an optics that cannot receive the registration or the margin passes."""
    with pytest.raises(ValueError, match=f"node_fractions takes no {missing}"):
        ox.check_observation_optics(optics())


def test_a_non_contract_object_is_refused():
    """Fails if duck typing replaces the contract class."""
    with pytest.raises(TypeError, match="AbstractObservationOptics"):
        ox.check_observation_optics(object())  # ty: ignore[invalid-argument-type]


def test_node_images_must_sit_on_the_padded_refined_grid():
    """Fails if an optics that ignores the margin, or the grid, is accepted."""
    short = _call(ToyOptics(wrong_margin=True))
    with pytest.raises(ValueError, match="padded by margin_px=2"):
        ox.check_node_images(short, n_sources=2, n_nodes=3, grid=GRID, margin_px=2)
    ok = _call(ToyOptics())
    other = PixelGrid.regular((4, 6), 0.4, "arcsec")
    with pytest.raises(ValueError, match="padded by margin_px"):
        ox.check_node_images(ok, n_sources=2, n_nodes=3, grid=other, margin_px=2)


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
