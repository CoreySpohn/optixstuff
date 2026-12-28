"""A star whose light somebody else worked out, in front of a table for all other light.

A model of a whole observatory, or a data challenge, delivers the star's field behind
the coronagraph and how it answers the wavefront, and beside it a package of images for
planets, dust and sky. ``DeliveredStar`` is the two together as one optic::

    star = DeliveredStar(
        table, grid=grid, wavelengths_nm=[525, 550, 575], names=modes,
        field=field, response=response, reach_nm=0.1, diameter_arcsec=0.0,
    )
    print(star.compare())        # is it the right way up, and in the right unit?

What the wavefront did is another fact, a ``WavefrontHistory``. For a series of fields
or images without any modes, :func:`star_from_series` makes both. For a path that was
linearized here, :func:`star_of` makes the star.
"""

import math
from collections.abc import Iterable
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import (
    as_bulk_leaf,
    as_complex_leaf,
    as_float_leaf,
    is_concrete,
    require_range,
)
from hwoutils.linalg import eigh
from hwoutils.precision import precision_of, require_float64
from hwoutils.status import (
    BLUR_LEFT_OUT,
    OUT_OF_LINEAR_RANGE,
    PIXEL_UNKNOWN,
    is_unknown,
)
from jaxtyping import Array, ArrayLike

from optixstuff.focal_response import FocalResponse
from optixstuff.grids import Image as NativeImage
from optixstuff.grids import Measure, PixelGrid, can_reconstruct, coverage, resample
from optixstuff.history import WavefrontHistory
from optixstuff.light import BandRule, FocalField, Image, Lattice, Pose, Wavefront
from optixstuff.optics import AbstractOptics, Support
from optixstuff.placement import Placement
from optixstuff.spectral import Band, within_band

__all__ = ["DeliveredStar", "StarComparison", "star_from_series", "star_of"]

_SAME_ANGLE = 1e-3  # tol: physical, lambda/D between places or sizes that are one
_SAME_SIZE = 0.01  # tol: physical, one diameter written with two or three digits
_AS_LIKE = 1e-3  # tol: physical, likeness of orientations that nobody can tell apart
_ROOM = 1e-9  # tol: algorithm, rounding of the largest coefficient of a series

_DENSITY = Measure.density("grid")

_ORIENTATIONS = {
    "as it is": lambda image: image,
    "mirrored left to right": lambda image: image[:, ::-1],
    "mirrored up to down": lambda image: image[::-1],
    "turned by 180 degrees": lambda image: image[::-1, ::-1],
    "transposed": lambda image: image.T,
    "turned by 90 degrees": lambda image: image.T[:, ::-1],
    "turned by 270 degrees": lambda image: image.T[::-1],
    "transposed along the other diagonal": lambda image: image.T[::-1, ::-1],
}
"""What makes a delivery fit, by name. Each takes a square image with +y up."""


class StarComparison(eqx.Module):
    """The starlight of a delivery beside that of the table in front of which it stands.

    **It refuses nothing.** A delivered field may hold errors that the design of the
    table lacks, and then the two are not alike in any orientation. Where they are, the
    best one says how the delivery has to be turned. If the starlight of the two does
    not agree, it does not say which of them is wrong.

    Attributes:
        orientations: What was done to the delivery.
        likeness: How alike the two are then, 1 for the same pattern and 0 for nothing
            in common: the correlation of the roots of their light, pixel by pixel.
        ratio: Light of the delivery over that of the table, in the pixels that both
            know.
    """

    orientations: tuple[str, ...] = eqx.field(static=True)
    likeness: Array
    ratio: Array

    @property
    def best(self) -> tuple[str, ...]:
        """The orientations that fit best, more than one where nobody can tell them."""
        likeness = np.asarray(self.likeness)  # no number where an image is flat
        enough = likeness >= np.nanmax(likeness) - _AS_LIKE
        return tuple(np.array(self.orientations)[enough].tolist())

    def __str__(self) -> str:
        """Return a line for each orientation, and what follows from them."""
        rows = zip(self.orientations, self.likeness, self.ratio, strict=True)
        lines = [f"{'delivery':36s} likeness  light over that of the table"]
        lines += [f"{name:36s} {like:8.3f}  {ratio:.3g}" for name, like, ratio in rows]
        first = int(np.nanargmax(np.asarray(self.likeness)))
        verdict = f"It fits best {' or '.join(self.best)}"
        if len(self.best) > 1:
            verdict += ", and this starlight cannot tell which"
        lines.append(
            f"{verdict}. It has {float(self.ratio[first]):.3g} times the light."
        )
        return "\n".join(lines)


class DeliveredStar(AbstractOptics):
    """The star's light from a delivered field, and all other light from another optic.

    **The star.** Its field is a line in named modes of the wavefront: ``field`` where
    all of them are zero, plus the coefficients times ``response``. The mean light over
    the scatter of a wavefront is then exact for any scatter. The modes that are named
    here are those that a drift, a history and a mirror command may name.

    **Everything else** comes from ``rest``: planets, dust, the sky. These images do not
    follow the wavefront. At 0.03 nm in each of ten modes a planet is then wrong by 1e-3
    of its peak, and by 1e-2 at 1 nm. The starlight of ``rest`` is not used, so no leak
    counts twice, with one exception:

    **A star of another size** than the one that was delivered gets the difference
    between the two in ``rest``, and carries ``BLUR_LEFT_OUT``. Where the mask is
    sensitive to the size, that is right to 1e-4 of the light. But ``rest`` knows the
    design and not the errors. In a hole of 3e-10 behind a mask of the fourth order the
    light was too low by 5 percent at 0.05 lambda/D and by 17 percent at 0.1. A star
    that is delivered with its size is exact. Points on it are copies along ``C``, which
    do not interfere.

    **Marks.** ``OUT_OF_LINEAR_RANGE`` on the whole image of the star, if the rms of a
    mode over the wavefront is beyond ``reach_nm``. ``PIXEL_UNKNOWN`` where the
    delivered samples end. A star that is not on the optical axis, within 1e-3 lambda/D,
    has no place: in a dark hole such a step changes a pixel by 12 percent.

    **How fine the samples have to be.** The field is read at the pixels and then
    squared, because light has twice the detail. With samples 0.25 lambda/D apart a
    pixel in a hole of 3e-10 is right to 5e-3 of its light. A detector with slanted
    pixels is read with a kernel that is 20 times worse, and needs samples twice as
    fine. So is a star of which only a part is ``known``, such as its dark hole: this
    kernel looks no farther than two samples, and pixels closer than that to the edge
    of the data are unknown. A detector spreads that mark farther. Do not fill in zeros
    for what was left out: they make rings, and count as light.

    **Unit and orientation** cannot be seen in the numbers. Start with :meth:`compare`.

    Attributes:
        rest: The optic for all other light, such as a ``TableOptics`` of yippy.
        grid: Samples of the field in lambda/D at each wavelength, with the axes of the
            detector: +x to the right, +y up, and the optical axis at its center.
        wavelengths_nm: Wavelengths of the field, which grow, shape ``(L,)``.
        names: The modes that it answers.
        field: The field at a star of unit light, shape ``(L, C, ny, nx)``. Its square
            is the share of the photons on the entrance pupil that arrive per square
            lambda/D. A field in roots of contrast has to be multiplied by the root of
            the peak of a planet's image in that unit. For images, the light itself,
            with ``C`` = 1.
        response: Its change per nm of each mode, shape ``(M, L, C, ny, nx)``. It may be
            large, and keeps the precision in which it comes.
        reach_nm: Largest rms of each mode, with the others there too, up to which the
            line holds, shape ``(M,)``. Whoever delivers it has to say. As a guide, the
            worst pixel is wrong by 0.06 of the starlight per nm in each of ten modes at
            550 nm.
        diameter_arcsec: Diameter of the star that the field was made for, 0 for a
            point.
        band: Wavelengths that it serves. Between two of ``wavelengths_nm`` the field
            lies on a line, times 1/nm, as for an error of the optical path. Beyond the
            last one that field is used. Over a band of 9 percent one wavelength gave 27
            percent too little light in a still hole and 0.15 percent where the drift
            was the most of it. Three gave the mean to 1e-3, and five each pixel to 0.09
            and 0.008.
        is_light: Whether images were delivered and no field. Their light is linear in
            the modes, and nobody knows how it answers a wavefront that is not in the
            series.
        known: The samples of the grid that were delivered, shape ``(ny, nx)``, or None
            for all. ``field`` and ``response`` then have one axis ``P`` in place of
            ``(ny, nx)``: the known samples, row by row.
    """

    rest: AbstractOptics
    grid: PixelGrid = eqx.field(static=True)
    wavelengths_nm: Array
    names: tuple[str, ...] = eqx.field(static=True)
    field: Array
    response: Array = eqx.field(converter=as_bulk_leaf)
    reach_nm: Array
    diameter_arcsec: Array
    band: Band = eqx.field(static=True)
    is_light: bool = eqx.field(static=True)
    known: Array | None
    _nearest: Array | None = eqx.field(init=False, repr=False)

    def __init__(
        self,
        rest: AbstractOptics,
        *,
        grid: PixelGrid,
        wavelengths_nm: ArrayLike,
        names: Iterable[str],
        field: ArrayLike,
        response: ArrayLike,
        reach_nm: ArrayLike,
        diameter_arcsec: ArrayLike,
        band: Band | None = None,
        is_light: bool = False,
        known: ArrayLike | None = None,
    ):
        """Store a delivery, on the host.

        Args:
            rest: The optic for all light but the star's.
            grid: Samples of the field in lambda/D.
            wavelengths_nm: Wavelengths of the field.
            names: The modes that it answers.
            field: The field ``(L, C, ny, nx)``, or ``(L, C, P)`` with ``known``.
            response: Its change per nm ``(M, L, C, ny, nx)``, or ``(M, L, C, P)``.
            reach_nm: How far the line holds, one number for each mode or for all.
            diameter_arcsec: Diameter of the star that it was made for.
            band: Wavelengths to use it for. None is for those from the first to the
                last delivered one.
            is_light: Whether ``field`` and ``response`` are light and not a field.
            known: Mask ``(ny, nx)`` of the samples that were delivered, or None for all
                of the grid.
        """
        leaf = as_float_leaf if is_light else as_complex_leaf
        self.rest, self.grid, self.names = rest, grid, tuple(names)
        self.wavelengths_nm = as_float_leaf(wavelengths_nm)
        self.field, self.response = leaf(field), as_bulk_leaf(response)
        self.known = self._nearest = None
        if known is not None:
            self.known = jnp.asarray(known, dtype=bool)
            self._nearest = _nearest_known(self.known)
        self.reach_nm = jnp.broadcast_to(as_float_leaf(reach_nm), (len(self.names),))
        self.diameter_arcsec, self.is_light = as_float_leaf(diameter_arcsec), is_light
        if band is None:
            ends = np.asarray(self.wavelengths_nm).ravel()
            band = Band(float(ends[0]), float(ends[-1]))
        self.band = band

    def __check_init__(self):
        """Refuse arrays that do not fit each other, and samples that hold no field."""
        require_float64("a delivered star", self)
        if len(set(self.names)) < len(self.names):
            raise ValueError(f"the mode names {self.names} repeat")
        shape, samples, axes = self.field.shape, self.grid.shape, "ny, nx"
        if self.known is not None:
            if self.known.shape != samples:
                raise ValueError(
                    f"the known samples of this grid are a mask of the shape {samples}"
                    f", got {self.known.shape}"
                )
            samples, axes = (int(jnp.sum(self.known)),), "P"
        if (
            self.field.ndim != 2 + len(samples)
            or shape[0] != self.wavelengths_nm.size
            or shape[2:] != samples
            or (self.is_light and shape[1] != 1)
        ):
            wanted = self.wavelengths_nm.size, "C", *samples
            raise ValueError(
                f"the field of {wanted[0]} wavelengths on this grid has the shape "
                f"(L, C, {axes}) = {wanted}, with C = 1 for images, got {shape}"
            )
        if self.response.shape != (len(self.names), *shape):
            raise ValueError(
                f"{len(self.names)} modes of this field have a response of the shape "
                f"{(len(self.names), *shape)}, got {self.response.shape}"
            )
        if self.is_light and jnp.iscomplexobj(self.response):
            raise ValueError("the change of images is light too, and real")
        if self.grid.unit != "lod" or self.grid.basis[0][1] or self.grid.basis[1][0]:
            raise ValueError("the samples have to be on an upright grid in lambda/D")
        waves = 1.0 if self.is_light else 0.5
        if not can_reconstruct(waves * np.hypot(*np.asarray(self.grid.basis))):
            what = "images need" if self.is_light else "a field needs"
            raise ValueError(
                f"the samples are {self.grid.step:.3g} lambda/D apart, and {what} "
                f"{0.5 / waves:g} or less"
            )
        size, mine = self.rest.diameter_m, self.grid.frame.diameter_m
        if size is not None and abs(mine / size - 1) > _SAME_SIZE:
            raise ValueError(
                f"the field is delivered for a pupil of {mine:g} m, and all other "
                f"light for one of {size:g} m"
            )
        knots = self.wavelengths_nm
        require_range("wavelengths_nm", knots, 0.0, open_low=True)
        if is_concrete(knots) and np.any(np.diff(knots) <= 0):
            raise ValueError("wavelengths_nm have to grow")
        require_range("reach_nm", self.reach_nm, 0.0)
        require_range("diameter_arcsec", self.diameter_arcsec, 0.0)
        for name in ("field", "response"):
            values = getattr(self, name)
            if is_concrete(values) and not np.all(np.isfinite(values)):
                raise ValueError(
                    f"the {name} holds values that are not finite. A sample that "
                    "nobody worked out would spoil all others: say which are known"
                )

    @property
    def diameter_m(self) -> float | None:
        """Diameter in m that the optic for all other light is drawn for."""
        return self.rest.diameter_m

    @property
    def support(self) -> Support:
        """The reach of the light of a source without a place, as ``rest`` has it."""
        return self.rest.support

    @property
    def open_share(self) -> Array | float | None:
        """Open share of the pupil, as ``rest`` has it."""
        return self.rest.open_share

    def open_area_m2(self) -> float | None:
        """Return the open area of the pupil in m^2, as ``rest`` has it."""
        return self.rest.open_area_m2()

    def quick(self) -> "DeliveredStar":
        """Return the optic with the one for all other light as it is in 32 bits."""
        return eqx.tree_at(lambda optic: optic.rest, self, self.rest.quick())

    def lod_arcsec(self, wavelength_nm: float) -> float | None:
        """Return one lambda/D in arcsec, as ``rest`` has it."""
        return self.rest.lod_arcsec(wavelength_nm)

    @property
    def clock_rad(self) -> float:
        """Zero: the samples are upright, and slanted points are read less well."""
        return 0.0

    def pupil_axes_m(self):
        """Refuse, as :meth:`pupil_response` does."""
        self.pupil_response()

    def pupil_response(self, *_, **__):
        """Refuse: a delivery answers the modes that it names, and no others.

        An error that nobody names is a ripple of any kind across the pupil. To hold it
        a delivery needs the response of such ripples, as modes with names: sines and
        cosines, or the segments of a mirror. Their sizes and memories then go into the
        drift of the telescope, with an infinite memory for an error that stays.
        """
        raise NotImplementedError(
            f"this star was delivered with its answer to the modes {self.names}, and "
            "not to an error anywhere on the pupil, so no unknown error without a name "
            "reaches its image. Have the response of such errors delivered as more "
            "modes, and put their sizes into Telescope.drift, with tau_s=inf for one "
            "that stays. Or take an optic that propagates the field"
        )

    def lattice(self, grid: PixelGrid) -> Lattice:
        """Return the points on which ``rest`` takes extended light."""
        return self.rest.lattice(grid)

    def far_transmission(self, x_arcsec: ArrayLike, y_arcsec: ArrayLike) -> Array:
        """Return how much light from far out the masks of ``rest`` let through."""
        return self.rest.far_transmission(x_arcsec, y_arcsec)

    def passed_share(self, stop: Placement) -> Array:
        """Return the share of the light that passes the stops of ``rest``, mask out."""
        return self.rest.passed_share(stop)

    def coarse(self, rule: BandRule, n: int) -> BandRule:
        """Return a rule with fewer nodes, all of which ``rest`` can apply."""
        return self.rest.coarse(rule, n)

    def point_wavefront(self, wavefront: Wavefront | None) -> None:
        """Return None: planets do not follow the wavefront here."""
        return None

    def _match(self, wavefront) -> Wavefront:
        """Return a wavefront in the order of the modes, or refuse one of others."""
        if wavefront is None:
            return Wavefront(self.names, jnp.zeros(len(self.names)))
        strange = [name for name in wavefront.names if name not in self.names]
        if strange:
            raise ValueError(
                f"the wavefront has the modes {strange}, and this star was delivered "
                f"for {self.names}. A series without modes gets modes of its own, "
                "which no other camera has: give each camera its own observatory, or "
                "take the series of both apart in one call, joined along the copies"
            )
        return wavefront.match(self.names)

    def apply(
        self,
        light: ArrayLike,
        nodes_nm: ArrayLike,
        grid: PixelGrid,
        wavefront: Wavefront | None = None,
        pose: Pose | None = None,
        lattice: Lattice | None = None,
    ) -> Image:
        """Return the image of light on a lattice, from ``rest``."""
        self._match(wavefront)
        return self.rest.apply(light, nodes_nm, grid, None, pose, lattice)

    def uniform(
        self,
        light: ArrayLike,
        nodes_nm: ArrayLike,
        grid: PixelGrid,
        wavefront: Wavefront | None = None,
        pose: Pose | None = None,
    ) -> Image:
        """Return the image of an even sky, from ``rest``."""
        self._match(wavefront)
        return self.rest.uniform(light, nodes_nm, grid, None, pose)

    def apply_together(
        self,
        light: ArrayLike,
        even: ArrayLike,
        nodes_nm: ArrayLike,
        grid: PixelGrid,
        wavefront: Wavefront | None = None,
        pose: Pose | None = None,
        lattice: Lattice | None = None,
    ) -> tuple[Image, Image]:
        """Return the images of maps of light and of even skies, from ``rest``."""
        self._match(wavefront)
        rest = nodes_nm, grid, None, pose, lattice
        return self.rest.apply_together(light, even, *rest)

    def columns(
        self,
        offset_arcsec: ArrayLike,
        diameter_arcsec: ArrayLike | None,
        nodes_nm: ArrayLike,
        grid: PixelGrid,
        wavefront: Wavefront | None = None,
        pose: Pose | None = None,
    ) -> Image:
        """Return the image of one source of unit light at each wavelength.

        A point comes from ``rest``. A star, which has a diameter, is the delivered one.
        """
        wavefront = self._match(wavefront)
        if diameter_arcsec is None:
            return self.rest.columns(offset_arcsec, None, nodes_nm, grid, None, pose)
        offset, diameter = as_float_leaf(offset_arcsec), as_float_leaf(diameter_arcsec)
        nodes = self._check_nodes(nodes_nm, grid)
        return _columns(self, offset, diameter, nodes, grid, wavefront, pose)

    def _columns(self, offset, diameter, nodes, grid, wavefront, pose) -> Image:
        ways = self._expand(wavefront)

        def at_node(nm):
            seen, held = self._read(ways, nm, grid, pose)
            if not self.is_light:
                seen = jnp.sum(seen.real**2 + seen.imag**2, axis=(0, 1))
            return seen.reshape(grid.shape), held

        light, held = jax.lax.map(at_node, nodes)
        same = self._is_delivered_size(diameter)
        more, marks = jax.lax.cond(
            same,
            lambda: (jnp.zeros(light.shape), jnp.zeros(light.shape, jnp.int32)),
            lambda: self._grow(offset, diameter, nodes, grid, pose),
        )
        words = self._mark(held, offset, diameter, grid, wavefront, pose)
        words = words | marks | jnp.where(same, 0, BLUR_LEFT_OUT)
        data = jnp.where(self._is_delivered_place(offset), light + more, 0.0)
        shortest = self.grid.frame.lod_to_arcsec(self.band.low_nm)
        return Image(data, words, grid, ("node",), "density", 1 / shortest)

    def focal_field(
        self,
        offset_arcsec: ArrayLike,
        diameter_arcsec: ArrayLike | None,
        nm: ArrayLike,
        grid: PixelGrid,
        wavefront: Wavefront | None = None,
        pose: Pose | None = None,
    ) -> FocalField:
        """Return the delivered waves of the star, or those of a point in ``rest``.

        Each delivered copy comes once for the mean wavefront and once for each column
        of its spread. A star of another size is an error, because what :meth:`columns`
        adds for it is light and no wave.
        """
        wavefront = self._match(wavefront)
        if diameter_arcsec is None:
            return self.rest.focal_field(offset_arcsec, None, nm, grid, None, pose)
        if self.is_light:
            raise ValueError(
                "this star was delivered as images, and they do not say what its field "
                "is. A loop, a law of unknown starlight and a camera that reads the "
                "phase need the field"
            )
        offset, diameter = as_float_leaf(offset_arcsec), as_float_leaf(diameter_arcsec)
        nm = eqx.error_if(
            self._check_nodes(nm, grid),
            ~self._is_delivered_size(diameter),
            "the field was delivered for a star of another size",
        )
        seen, held = self._read(self._expand(wavefront), nm, grid, pose)
        words = self._mark(held, offset, diameter, grid, wavefront, pose)
        waves = jnp.where(self._is_delivered_place(offset), seen, 0.0)
        waves = waves.reshape(-1, *grid.shape)
        cutoff = 1 / self.grid.frame.lod_to_arcsec(self.band.low_nm)
        return FocalField(waves, np.ones(len(waves)), words, grid, cutoff)

    def _mark(self, held, offset, diameter, grid, wavefront, pose) -> Array:
        """Return the words of a star whose samples reach as far as ``held`` says."""
        placed = self._is_delivered_place(offset)
        words = jnp.where(held, 0, PIXEL_UNKNOWN)
        words = words | jnp.where(self._is_beyond(wavefront), OUT_OF_LINEAR_RANGE, 0)
        return words | self.mark_source(placed, offset, diameter, grid, pose)

    def compare(
        self, wavefront: Wavefront | None = None, nm: float | None = None
    ) -> StarComparison:
        """Compare the starlight of the delivery with that of ``rest``.

        This is the first thing to do with a delivery. Nothing else can show that it is
        mirrored, or in another unit: every image would be drawn, and be wrong.

        Args:
            wavefront: The wavefront of the delivery, or None for all modes at zero.
            nm: Wavelength, or None for the middle one that was delivered.

        Returns:
            For each orientation how alike the two are, and the ratio of their light.
            Print it for the verdict.

        Raises:
            ValueError: If ``rest`` has no starlight of its own.
        """
        frame, pitch = self.grid.frame, np.hypot(*np.asarray(self.grid.basis))
        if nm is None:
            nm = float(self.wavelengths_nm[self.wavelengths_nm.size // 2])
        # A square about the axis, which the eight orientations take to itself.
        reach = float(np.min(np.abs(self.grid.extent()))) - 2 * pitch.max()
        half = math.floor(reach / pitch.min())
        count = (2 * half + 1,) * 2
        square = PixelGrid.regular(count, float(pitch.min()), "lod", frame=frame)
        square = square.to_arcsec(nm)
        star = jnp.zeros(2), self.diameter_arcsec, jnp.array([nm]), square
        mine, its = self.columns(*star, wavefront), self.rest.columns(*star)
        mine, its = (
            np.where(is_unknown(x.status), np.nan, x.data).reshape(count)
            for x in (mine, its)
        )
        if not np.nansum(its) > 0:
            raise ValueError(
                "the optic for all other light has no starlight of its own here, so "
                "nothing can be compared: look at a planet in both, or ask who made "
                "them"
            )
        rows = [_liken(turn(mine), its) for turn in _ORIENTATIONS.values()]
        return StarComparison(tuple(_ORIENTATIONS), *jnp.asarray(rows).T)

    def _check_nodes(self, nodes_nm, grid) -> Array:
        """Return the nodes, from which an image must be made for the check to run."""
        if grid.unit != "arcsec":
            raise ValueError("expected a grid in arcsec")
        nodes, band = as_float_leaf(nodes_nm), self.band
        known = within_band(nodes, band.low_nm, band.high_nm, xp=jnp)
        return eqx.error_if(
            nodes,
            ~jnp.all(known),
            f"the star was delivered for {band}, and a node is not",
        )

    def _is_delivered_place(self, offset) -> Array:
        shortest = self.grid.frame.lod_to_arcsec(self.band.low_nm)
        return offset @ offset <= (_SAME_ANGLE * shortest) ** 2

    def _is_delivered_size(self, diameter) -> Array:
        shortest = self.grid.frame.lod_to_arcsec(self.band.low_nm)
        return jnp.abs(diameter - self.diameter_arcsec) <= _SAME_ANGLE * shortest

    def _is_beyond(self, wavefront) -> Array:
        """Say whether any mode is farther out than the line holds. NaN has its mark."""
        square = wavefront.mean_nm**2
        if wavefront.spread_nm is not None:
            square = square + jnp.sum(wavefront.spread_nm**2, axis=1)
        return jnp.any(square > self.reach_nm**2)

    def _expand(self, wavefront) -> Array:
        """Return the star at the mean, then its change along each column of the spread.

        Shape ``(1 + R, L, C, *samples)``. Light is linear in its modes, so for images
        the mean is all that counts.
        """
        columns = wavefront.mean_nm[None]
        if wavefront.spread_nm is not None and not self.is_light:
            columns = jnp.concatenate((columns, wavefront.spread_nm.T))
        # In the precision of the response, or there would be a second one of it.
        columns = columns.astype(precision_of(self.response))
        moves = jnp.tensordot(columns, self.response, 1).astype(self.field.dtype)
        return moves.at[0].add(self.field)

    def _read(self, ways, nm, grid, pose) -> tuple[Array, Array]:
        """Read samples ``(R, L, C, *samples)`` at a wavelength on a grid in arcsec.

        Returns:
            Values ``(R, C, y, x)``, per arcsec for a field and per square arcsec for
            light, and where the samples reach.
        """
        knots, frame, power = self.wavelengths_nm, self.grid.frame, 1 + self.is_light
        near = jax.vmap(lambda one: jnp.interp(nm, knots, one))(jnp.eye(knots.size))
        stack = jnp.tensordot(near * (knots / nm) ** power, ways, (0, 1))
        if self.known is not None:
            # What is unknown goes on smoothly. A step to zero there would ring in the
            # pixels of a detector, and by more the brighter the last sample is.
            stack = stack[..., self._nearest]
        target = replace(grid, orientation=self.grid.orientation).to_lod(nm, frame)
        upright = not (grid.basis[0][1] or grid.basis[1][0])
        # The spline has no end, and would take in samples that nobody knows.
        method = "cubic_spline" if upright and self.known is None else "cubic"
        shift = None if pose is None else grid.shift_to_pixels(pose.shift_arcsec)
        native = NativeImage(
            stack, self.grid, ("way", "copy"), _DENSITY, "share of the light", method
        )
        seen = resample(native, target, shift_xy_px=shift).data
        held = coverage(
            self.grid,
            target,
            reconstruction=method,
            measure=_DENSITY,
            valid=self.known,
            shift_xy_px=shift,
        )
        return seen / frame.lod_to_arcsec(nm) ** power, held

    def _grow(self, offset, diameter, nodes, grid, pose) -> tuple[Array, Array]:
        """Return what a star of this size adds to the delivered one, by ``rest``."""
        shape = nodes.size, *grid.shape
        wide, made_for = (
            self.rest.columns(offset, size, nodes, grid, None, pose)
            for size in (diameter, self.diameter_arcsec)
        )
        more = jnp.broadcast_to(wide.data - made_for.data, shape)
        return more, jnp.broadcast_to(wide.status | made_for.status, shape)


# By hand each operation is a program of its own, a hundred for one image. Inside of
# another program nothing changes.
_columns = eqx.filter_jit(DeliveredStar._columns, inline=jax.Inline.JAX_EARLY)


def _nearest_known(known) -> Array:
    """Return for each sample of a mask the place of a known one near it in their list.

    A known sample gets its own place. The others get that of a neighbor, step by step
    from the edge of the data.
    """
    known = np.asarray(known)
    if known.ndim != 2 or not known.any():
        raise ValueError("expected a mask (y, x) with at least one known sample")
    at = np.where(known, np.cumsum(known.ravel()).reshape(known.shape) - 1, -1)
    while np.any(at < 0):
        wide = np.pad(at, 1, constant_values=-1)
        beside = wide[1:-1, :-2], wide[1:-1, 2:], wide[:-2, 1:-1], wide[2:, 1:-1]
        for one in beside:
            at = np.where(at < 0, one, at)
    return jnp.asarray(at)


def _liken(mine, its) -> tuple[float, float]:
    """Return how alike two images are, and the ratio of their light."""
    both = np.isfinite(mine) & np.isfinite(its)
    if not both.any():
        raise ValueError("no pixel is known in both: is the wavefront within reach_nm?")
    mine, its = (np.clip(x[both], 0.0, None) for x in (mine, its))
    # The root keeps the brightest pixels from being all that counts.
    likeness = np.corrcoef(np.sqrt(mine), np.sqrt(its))[0, 1]
    return likeness, mine.sum() / its.sum()


def star_of(
    response: FocalResponse,
    rest: AbstractOptics,
    reach_nm: ArrayLike,
    *,
    band: Band | None = None,
) -> DeliveredStar:
    """Make the star of a camera from a linearized path.

    The response is one coherent field, so the star is a point on the axis. Its modes
    keep their names, and a history or a drift with these names moves it::

        response = linearize(path, field, basis, wavelength_nm=550.0).response
        star = star_of(response, rest, reach_nm=0.1)

    Its light is all that arrives, the leak of the still optics included, as a share of
    the light that entered the path.

    A response with a law for its wavelengths follows that law exactly over ``band``.
    One with planes at some wavelengths lies between them as :class:`DeliveredStar`
    says.

    Args:
        response: The field behind the path and its change for each mode.
        rest: The optic for all light but the star's.
        reach_nm: How far the line holds, one number for each mode or for all, in the
            unit of the modes. The ``remainder`` of the response is not read.
        band: Wavelengths to use it for. None is for those of the response, which for
            one with a law is the one that it was made at.
    """
    grid, knots = response.grid, response.wavelengths_nm
    field = response.e_nom.reshape((-1, *grid.shape))
    slopes = response.G.reshape((len(field), -1, *grid.shape))
    energy = jnp.broadcast_to(response.input_energy, (len(field),))
    if response.wavelength_law is not None and band is not None:
        # The star reads a line between two planes, times 1/nm. With the two ends of
        # the band this is a field that stays, and one that falls as 1/nm.
        ends = jnp.asarray(sorted({band.low_nm, band.high_nm}))
        falls = knots / ends if response.wavelength_law == "opd" else ends / ends
        knots, field = ends, jnp.repeat(field, ends.size, 0)
        slopes = falls[:, None, None, None] * slopes
        energy = jnp.repeat(energy, ends.size)
    root = jnp.sqrt(energy)[:, None, None]
    return DeliveredStar(
        rest,
        grid=grid,
        wavelengths_nm=knots,
        names=response.names,
        field=(field / root)[:, None],
        response=jnp.moveaxis(slopes / root[:, None], 1, 0)[:, :, None],
        reach_nm=reach_nm,
        diameter_arcsec=0.0,
        band=band,
    )


def star_from_series(
    rest: AbstractOptics,
    *,
    grid: PixelGrid,
    wavelengths_nm: ArrayLike,
    times_s: ArrayLike,
    held: str,
    diameter_arcsec: ArrayLike,
    fields: ArrayLike | None = None,
    images: ArrayLike | None = None,
    left_out: float = 1e-8,
    name: str = "series",
    band: Band | None = None,
    known: ArrayLike | None = None,
) -> tuple[DeliveredStar, WavefrontHistory]:
    """Turn the star's field or image at each time into an optic and a history.

    Any series is a mixture of a few patterns, with coefficients that change. The
    patterns become the modes of the optic, called ``"series 0"``, ``"series 1"`` and so
    on from the strongest, and the coefficients the history. One nm of such a mode is
    one standard deviation of it in the series. A walk of 10 modes in 200 fields was
    held by 12 patterns to 6e-4 of the light in the worst pixel, and its images by 39.

    **Images do not hold the field.** They give the light, the frames, the counts, and a
    law in which the series is known, or has an error that adds as light. They do not
    say how the starlight answers a mirror or another drift, nor how it adds to
    starlight that nobody predicts. These need the field, and are refused.

    **The series is all that is known.** A wavefront beyond its largest coefficients
    carries ``OUT_OF_LINEAR_RANGE``. For an error on top of it, or a scale that is
    fitted, say yourself how far it holds: ``dataclasses.replace(star, reach_nm=...)``.

    Args:
        rest: The optic for all light but the star's.
        grid: Samples in lambda/D at each wavelength.
        wavelengths_nm: Wavelengths, shape ``(L,)``.
        times_s: Time of each sample in seconds from the epoch of the scene, or with
            ``held="bins"`` the ``T + 1`` edges between them.
        held: As for :class:`~optixstuff.history.WavefrontHistory`: ``"linear"`` for
            samples at an instant, ``"bins"`` for means over a bin, such as the frames
            of a video.
        diameter_arcsec: Diameter of the star that they were made for.
        fields: Fields as :class:`DeliveredStar` has them, shape ``(T, L, C, ny, nx)``.
        images: In place of them, light per square lambda/D, shape ``(T, L, ny, nx)``.
        left_out: Share of the changes of the series that the modes may leave out.
        name: Name of the modes. Two cameras of one observatory cannot have a series
            each.
        band: As for :class:`DeliveredStar`.
        known: As for :class:`DeliveredStar`. The last two axes of the samples are then
            one, of the samples that are known.
    """
    if (fields is None) == (images is None):
        raise ValueError("give either fields or images")
    is_light, axes = fields is None, 5 if known is None else 4
    shape = np.shape(images if is_light else fields)
    if len(shape) != axes - is_light or shape[0] < 2:
        raise ValueError(
            "expected at least two samples, fields (T, L, C, ny, nx) or images "
            "(T, L, ny, nx), with one axis for the known samples in place of (ny, nx) "
            f"if there is a mask, got the shape {shape}"
        )
    samples = as_float_leaf(images)[:, :, None] if is_light else as_complex_leaf(fields)
    if not 0 < left_out < 1:
        raise ValueError("left_out is a share between 0 and 1")
    mean = jnp.mean(samples, axis=0)
    away = (samples - mean).reshape(len(samples), -1)
    # The coefficients are real, so the two parts of a field are two pixels.
    power, turn = eigh((away @ away.conj().T).real)
    power, turn = np.asarray(power)[::-1], np.asarray(turn)[:, ::-1]
    light = float(jnp.sum(jnp.abs(samples) ** 2))
    if not np.sum(power) > (8 * np.finfo(float).eps) ** 2 * light:
        raise ValueError("all samples of the series are the same: it has no history")
    missing = 1 - np.cumsum(power) / np.sum(power)
    missing[-1] = 0.0  # all modes leave out nothing, and rounding may not say so
    count = 1 + int(np.argmax(missing <= max(left_out, 4 * np.finfo(float).eps)))
    nm = np.sqrt(len(samples)) * turn[:, :count]
    response = jnp.tensordot(nm.T, away, 1) / len(samples)
    names = tuple(f"{name} {i}" for i in range(count))
    star = DeliveredStar(
        rest,
        grid=grid,
        wavelengths_nm=wavelengths_nm,
        names=names,
        field=mean,
        response=response.reshape(count, *mean.shape),
        reach_nm=(1 + _ROOM) * np.max(np.abs(nm), axis=0),
        diameter_arcsec=diameter_arcsec,
        band=band,
        is_light=is_light,
        known=known,
    )
    return star, WavefrontHistory(names, times_s, nm, held)
