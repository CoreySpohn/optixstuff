"""Source-centred circular aperture weights come from one compiled program."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testbudget import compiles

from optixstuff.apertures import Circular
from optixstuff.grids import Frame, Image, Measure, PixelGrid

FRAME = Frame(500, 6, "circumscribed")
#: (shape, pixel step in lambda/D, radius in lambda/D): a 3.5 pixel and a 7 pixel disk.
#: The last grid is larger than the source window, so sources move the window origin.
GEOMETRIES = [((13, 13), 0.2, 0.7), ((21, 17), 0.1, 0.7), ((61, 61), 0.2, 0.7)]
#: Bound as a fraction of the peak weight, the same form in both dtypes.
BOUND = {np.dtype(np.float64): 1e-12, np.dtype(np.float32): 2e-4}


def _image(shape, step, dtype):
    grid = PixelGrid.regular(shape, step, "lod", frame=FRAME)
    return Image(
        jnp.ones(shape, dtype=dtype),
        grid,
        (),
        Measure.integral(),
        "stellar_flux_fraction",
    )


def _offsets(step, n=24):
    """Source positions inside, on the edge of and far outside the grid."""
    rng = np.random.default_rng(3)
    inside = rng.uniform(-8, 8, (n, 2)) * step
    return [
        (0.0, 0.0),
        (-9.0 * step, 7.0 * step),
        (30.0 * step, 2.0 * step),
        (-40.0 * step, -40.0 * step),
        *map(tuple, inside),
    ]


def _lane_dtypes():
    """The dtypes this precision lane can run: float32 always, float64 under x64."""
    return (np.float32, np.float64) if jax.config.jax_enable_x64 else (np.float32,)


@pytest.mark.parametrize(("shape", "step", "radius"), GEOMETRIES)
def test_compiled_weights_match_the_op_by_op_body(shape, step, radius):
    """Fails if compiling the source-centred body changes the weights.

    Disabling jit runs the same body one operation at a time, which is the
    former per-source path; the two differ only by fusion and contraction of
    the exact circle-square primitive. The bound is a fraction of the peak
    weight. The float32 bound is 2e-4 (observed 5e-5): the primitive differences
    cancel near the circle edge, so the float32 weights themselves are only that
    close to the float64 ones, and the compiled body is no further from them than the
    op-by-op body (checked below against float64). Each lane runs the dtypes it
    supports, so no lane skips.
    """
    rule = Circular(radius)
    for dtype in _lane_dtypes():
        image = _image(shape, step, dtype)
        truth = _image(shape, step, np.float64 if jax.config.jax_enable_x64 else dtype)
        bound = BOUND[np.dtype(dtype)]
        worst = worst_truth_compiled = worst_truth_eager = 0.0
        for position in _offsets(step):
            compiled = np.asarray(rule.weights(image, position))
            with jax.disable_jit():
                eager = np.asarray(rule.weights(image, position))
            reference = np.asarray(rule.weights(truth, position), dtype=np.float64)
            scale = max(float(np.max(np.abs(eager))), 1e-300)
            worst = max(worst, float(np.max(np.abs(compiled - eager))) / scale)
            worst_truth_compiled = max(
                worst_truth_compiled, float(np.max(np.abs(compiled - reference)))
            )
            worst_truth_eager = max(
                worst_truth_eager, float(np.max(np.abs(eager - reference)))
            )
            assert compiled.dtype == np.dtype(dtype)
            assert compiled.shape == shape
        print(f"{np.dtype(dtype)}: max |compiled - op-by-op| / peak = {worst:.3e}")
        assert worst <= bound
        assert worst_truth_compiled <= 1.5 * worst_truth_eager + bound / 20


def test_sources_of_one_grid_share_one_program():
    """Fails if each source offset compiles its own eager programs.

    Cold, the weights of 28 source offsets on one grid cost a handful of
    compiles (the weights program and the host-side image arithmetic); the
    per-source path before compiling the body cost dozens. A second set of
    offsets, including ones that move the window origin, costs none.
    """
    shape, step, radius = GEOMETRIES[-1]
    rule = Circular(radius)
    image = _image(shape, step, jnp.zeros(()).dtype)
    compiles.install()
    jax.clear_caches()
    before = compiles.compile_count()
    for position in _offsets(step):
        jax.block_until_ready(rule.weights(image, position))
    cold = compiles.compile_count() - before
    print(f"cold compiles: {cold}")
    assert cold <= 4, f"{cold} compiles for one grid of sources"
    before = compiles.compile_count()
    for position in _offsets(step, n=40)[::-1]:
        jax.block_until_ready(rule.weights(image, position))
    assert compiles.compile_count() - before == 0
