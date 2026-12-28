"""The star's field as a line in named modes."""

import dataclasses
import os
import subprocess
import sys
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.files import FileError, difference, load, save
from hwoutils.testing import ulps

from optixstuff.grids import PixelGrid
from optixstuff.light import Wavefront
from optixstuff.optics import AbstractOptics
from optixstuff.spectral import Band
from optixstuff.star_field import StarField
from optixstuff.toy_optics import ToyCoronagraph

pytestmark = pytest.mark.float64_only(reason="starlight at 1e-10 of the star")
NAMES = ("tip", "focus", "ripple")


def test_a_function_and_a_table_give_one_field():
    """Fails if a mode is taken by its place, or stays at the point when not named.

    A field that turns with the wavefront, about a point that is not zero. The table is
    written out by hand. ``at`` is the tangent, so a wavefront that leaves a mode out
    has that mode at zero and not at the point.
    """
    rng = np.random.default_rng(0)
    waves = rng.normal(size=(3, 2, 4, 5))
    start = rng.normal(size=(2, 4, 5)) + 1j * rng.normal(size=(2, 4, 5))
    point = np.array([0.3, -0.2, 0.5])

    def field_of(nm):
        return start * jnp.exp(1j * jnp.tensordot(nm, waves, axes=1))

    here = start * np.exp(1j * np.tensordot(point, waves, axes=1))
    table = 1j * waves * here
    live = StarField.linearize(field_of, NAMES, point)
    given = StarField.from_table(NAMES, point, here, table)
    wavefront = Wavefront(("ripple", "tip"), [0.7, -0.4])
    step = np.array([-0.4, 0.0, 0.7]) - point
    wanted = here + np.tensordot(step, table, axes=1)
    atol = float(ulps(64, np.abs(wanted).max()))
    for star in (live, given):
        np.testing.assert_allclose(star.at(wavefront), wanted, rtol=0, atol=atol)
        some = star.answers(("ripple", "focus"))
        np.testing.assert_allclose(some, table[[2, 1]], rtol=0, atol=atol)
    # It passes through a compiled loop as a tree, and its slope has a transpose.
    held = jax.jit(lambda star: star.at(wavefront))(live)
    np.testing.assert_allclose(held, wanted, rtol=0, atol=atol)
    back = jax.linear_transpose(lambda nm: live.slope(nm).real, jnp.zeros(3))
    np.testing.assert_allclose(
        back(jnp.asarray(start.real))[0],
        np.einsum("mcyx,cyx->m", table.real, start.real),
        rtol=1e-12,
    )


class Turning(eqx.Module):
    """A field that turns with the wavefront, as a tree that a file can hold."""

    start: jax.Array
    waves: jax.Array

    def __call__(self, nm):
        return self.start * jnp.exp(1j * jnp.tensordot(nm, self.waves, axes=1))


_FIELDS_OF_A_FILE = """
import sys
sys.path.insert(0, sys.argv[3])
import test_star_field
from hwoutils.files import load, save
stars, wavefront = load(sys.argv[1])
read = [(star.at(wavefront), star.answers(("ripple", "tip"))) for star in stars]
save(sys.argv[2], (stars, read))
"""


@pytest.mark.medium(reason="starts a second interpreter")
def test_a_file_holds_a_stars_field(tmp_path):
    """Fails if a star's field cannot be written, or another process differs.

    One from a function and one from a table. A plain function is refused by name.
    """
    rng = np.random.default_rng(0)
    waves = jnp.asarray(rng.normal(size=(3, 2, 4, 5)))
    start = jnp.asarray(rng.normal(size=(2, 4, 5)) + 0j)
    point = jnp.array([0.3, -0.2, 0.5])
    live = StarField.linearize(Turning(start, waves), NAMES, point)
    given = StarField.from_table(NAMES, point, live.field, 1j * waves * live.field)
    wavefront = Wavefront(("ripple", "tip"), [0.7, -0.4])
    stars = [live, given]
    save(tmp_path / "stars.fit", (stars, wavefront))
    x64 = str(int(jax.config.jax_enable_x64))
    here = str(Path(__file__).parent)
    subprocess.run(
        [sys.executable, "-c", _FIELDS_OF_A_FILE, "stars.fit", "read.fit", here],
        cwd=tmp_path,
        env=os.environ | {"JAX_ENABLE_X64": x64},
        check=True,
        timeout=300,
    )
    other, read = load(tmp_path / "read.fit")
    assert difference(stars, other) is None
    names = ("ripple", "tip")
    assert (
        difference(read, [(s.at(wavefront), s.answers(names)) for s in stars]) is None
    )
    closure = StarField.linearize(lambda nm: Turning(start, waves)(nm), NAMES, point)
    with pytest.raises(FileError, match="field_of"):
        save(tmp_path / "closure.fit", closure)


def test_what_a_field_refuses():
    """Fails if an unknown mode, a repeated one or an optic without a field passes."""
    field, table = jnp.zeros((1, 2, 2)), jnp.zeros((3, 1, 2, 2))
    star = StarField.from_table(NAMES, jnp.zeros(3), field, table)
    with pytest.raises(ValueError, match="does not answer the modes"):
        star.answers(("tip", "tilt"))
    with pytest.raises(ValueError, match="the wavefront has the modes"):
        star.at(Wavefront(("tilt",), [1.0]))
    with pytest.raises(ValueError, match="repeat"):
        StarField.from_table(("tip", "tip"), jnp.zeros(2), field, table[:2])
    with pytest.raises(ValueError, match="repeat"):
        star.answers(("tip", "tip"))
    with pytest.raises(ValueError, match="one coefficient per name"):
        StarField.from_table(NAMES, jnp.zeros(2), field, table)
    with pytest.raises(ValueError, match="expected a response"):
        StarField.from_table(NAMES, jnp.zeros(3), field, table.swapaxes(0, 1))
    with pytest.raises(ValueError, match="on the samples of the field"):
        dataclasses.replace(star, error=jnp.zeros((4, 2, 2, 2)))
    toy = ToyCoronagraph(Band(3300.0, 3310.0), 6.5, 1.4, stop=0.6, order=24)
    grid = PixelGrid.regular((3, 3), 0.05, "arcsec")
    # What an optic says that has no field, and so no fields.
    with pytest.raises(NotImplementedError, match="ToyCoronagraph has no focal field"):
        AbstractOptics.focal_field(toy, jnp.zeros(2), None, 3305.0, grid)
