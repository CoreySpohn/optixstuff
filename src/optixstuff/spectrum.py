"""A measured spectrum: what data say about a source, channel by channel.

``Spectrum`` holds what a fit of an atmosphere needs and nothing of how it was measured,
so a lenslet spectrograph, a slit and a set of filters all give one. Photometry is a
spectrum with few channels. ``SourceResponse`` is what the maker of the frames hands to
whoever measures one: what a source and the levels beside it add to an exposure.

**What the data expect from a model spectrum is formed by the record**, by
``Spectrum.expected`` and ``Spectrum.likelihood``. A camera sees neither the values of a
spectrum at the nodes of its wavelength rule nor its means in the channels: a line that
is narrower than the spacing of the nodes counts by where it falls between them, and by
what the filter passes there.

A model spectrum is the flux of the source in photons/s/m^2/nm at the telescope, given
as a function of wavelength in nm or as ``(wavelength_nm, flux)`` on a fine grid.
"""

import math
from collections.abc import Callable
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf
from hwoutils.precision import require_float64
from jaxtyping import Array, ArrayLike
from priorities import Factor

from optixstuff.light import BandRule, Image, Passband, as_passband
from optixstuff.spectral import Band, same_wavelength

__all__ = ["Measurement", "SourceResponse", "Spectrum", "at_nodes"]

_STEP_NM = 0.02  # tol: physical, a tenth of a line at a resolving power of 4000
"""Spacing at which a model that is a function of wavelength is taken as linear."""


def _as_levels(levels) -> dict[str, Array]:
    return {name: as_float_leaf(value) for name, value in levels.items()}


def at_nodes(
    passband: Passband | BandRule, model, knots_nm=None, degree: int = 1
) -> Array:
    """Return the values of a spectrum that a camera sees at its nodes.

    They are its moments behind the filter (:meth:`~optixstuff.light.Passband.moments`)
    and not its values there. It is for who makes a measurement: a fit asks the record.

    Args:
        passband: Passband of the instrument, or a rule for an ideal filter.
        model: A function of wavelength in nm, or ``(wavelength_nm, flux)``.
        knots_nm: Wavelengths between which a function is a polynomial, or None for a
            fine grid over the band.
        degree: Its degree there.

    Returns:
        The values, shape (Q,).
    """
    passband = as_passband(passband)
    low, high = passband.rule.band.low_nm, passband.rule.band.high_nm
    if callable(model):
        read = model
        if knots_nm is None:
            knots_nm = np.linspace(low, high, math.ceil((high - low) / _STEP_NM) + 1)
    else:
        wavelength, flux = model
        knots_nm, flux = np.asarray(wavelength, float), jnp.asarray(flux)
        if knots_nm.ndim != 1 or flux.shape != knots_nm.shape:
            raise ValueError("a model on a grid is (wavelength_nm, flux), both (M,)")
        if not np.all(np.isfinite(knots_nm)):
            raise ValueError("wavelength_nm of the model holds NaN or infinity")
        if not np.all((steps := np.diff(knots_nm)) > 0):
            turn = ": turn it around, wavelength_nm[::-1] and flux[::-1]"
            turn = turn if np.all(steps < 0) else ""
            raise ValueError(f"wavelength_nm of the model must increase{turn}")
        if knots_nm[0] > low or knots_nm[-1] < high:
            raise ValueError(f"the grid must cover {low:g} to {high:g} nm")
        inside = (knots_nm[1:] > low) & (knots_nm[:-1] < high)
        # One node tells no wavelengths apart, and needs the band resolved.
        gap = np.diff(passband.nodes_nm).min(initial=high - low)
        step = np.diff(knots_nm)[inside].max()
        if step > gap:
            raise ValueError(
                f"the model is sampled every {step:.3g} nm, and the camera tells "
                f"wavelengths {gap:.3g} nm apart: give it on a finer grid, or as a "
                "function of wavelength"
            )

        def read(at_nm):
            return jnp.interp(at_nm, knots_nm, flux)

    return passband.moments(read, knots_nm, degree)


class SourceResponse(eqx.Module):
    """What one exposure holds of a point source and of the levels beside it.

    The maker of the frames fills it in, such as ``source_response`` of
    ``coronagraphoto.observation``, so that nothing of it is typed again.

    Attributes:
        image: What 1 photon/s/m^2/nm at each node adds to the record, with the weight
            of the node in it, with the axis ``"node"``.
        passband: Passband of the instrument.
        window_s: Start and stop of the light in seconds from the epoch of the scene,
            shape (2,).
        parent: Identity of the exposure.
        target: Name of the source's target. One spectrum comes from one.
        star: Flux of the star in photons/s/m^2/nm as the camera sees it at the nodes,
            shape (Q,).
        held: The same for the light of this source that the mean of a law of the same
            sky holds already, shape (Q,). Zero for a source that the sky does not have.
        levels: What one level of the sky adds to the record, by name, each (ny, nx).
            One unit is the whole level of the sky that the response was made from.
    """

    image: Image
    passband: Passband = eqx.field(converter=as_passband)
    window_s: Array = eqx.field(converter=as_float_leaf)
    parent: str = eqx.field(static=True)
    target: str = eqx.field(static=True)
    star: Array = eqx.field(converter=as_float_leaf)
    held: Array = eqx.field(converter=as_float_leaf)
    levels: dict[str, Array] = eqx.field(converter=_as_levels)

    def __check_init__(self):
        """Refuse parts that do not belong to the nodes and pixels of the image."""
        nodes = self.passband.nodes_nm.size
        if self.image.axes != ("node",) or self.image.data.shape[0] != nodes:
            raise ValueError(f"the image needs the axis 'node' with {nodes} entries")
        if self.star.shape != (nodes,) or self.held.shape != (nodes,):
            raise ValueError(f"star and held must have shape ({nodes},)")
        if self.window_s.shape != (2,):
            raise ValueError("window_s must be start and stop")
        shape = self.image.data.shape[1:]
        if any(level.shape != shape for level in self.levels.values()):
            raise ValueError(f"each level must be an image of shape {shape}")


class Measurement(eqx.Module):
    """What one set of exposures says about one source in the channels of one band.

    The coordinates of ``factor`` are the fluxes in the channels, ``name.flux[i]``, and
    after them the levels of the sky that are unknown. A flux is what the frames give
    for the channel: a weighted sum of the spectrum that reaches into its neighbors and
    is negative in parts, because the measurement removed the width of the spots. A
    level counts as a fraction of its own value from the sky that the measurement was
    made with: 0.1 is 10 percent more of it.

    Attributes:
        name: Name of the measurement, which the channels carry.
        factor: What the data say about the coordinates: channels first, then levels.
        edges_nm: Edges of the channels, increasing, shape (C + 1,). Their centers
            are ``centers_nm``.
        windows_s: Start and stop of the light of each exposure, shape (E, 2), in
            seconds from the epoch of the scene.
        parents: Identities of the exposures.
        star: Flux of the star as the camera sees it at the nodes, shape (Q,). NaN
            where it is not known.
        assumed: What was taken for granted because it was not known, in words.
        held: Levels that the measurement took as known, by name. No measurement
            joined to it may find one of them.
        misfit: Weighted square of what the frames hold beyond the coordinates.
            Where the law is right it scatters about ``pixels`` less the number of
            coordinates. NaN where it is not known.
        pixels: Number of pixels that counted.
    """

    name: str = eqx.field(static=True)
    factor: Factor
    _passband: Passband = eqx.field(converter=as_passband)
    _responses: Array = eqx.field(converter=as_float_leaf)
    """Weight of the value at each node in each coordinate, shape (n, Q)."""
    edges_nm: tuple[float, ...] = eqx.field(
        static=True, converter=lambda edges: tuple(np.asarray(edges, float).tolist())
    )
    windows_s: Array = eqx.field(converter=as_float_leaf)
    parents: tuple[str, ...] = eqx.field(static=True, converter=tuple)
    star: Array = eqx.field(converter=as_float_leaf)
    assumed: tuple[str, ...] = eqx.field(static=True, converter=tuple, default=())
    held: tuple[str, ...] = eqx.field(static=True, converter=tuple, default=())
    misfit: Array = eqx.field(converter=as_float_leaf, default=math.nan)
    pixels: Array = eqx.field(
        converter=partial(jnp.asarray, dtype=jnp.int32), default=0
    )

    def __check_init__(self):
        """Refuse arrays that do not belong to the coordinates of the factor."""
        if not self.name or "[" in self.name or ":" in self.name:
            raise ValueError("a measurement needs a name without a bracket or a colon")
        if len(self.edges_nm) < 2 or not np.all(np.diff(self.edges_nm) > 0):
            raise ValueError("edges_nm must increase, shape (C + 1,)")
        count, nodes = len(self.factor.names), self._passband.nodes_nm.size
        channels = len(self.edges_nm) - 1
        if self.factor.names[:channels] != self.channels:
            raise ValueError(f"the factor must start with {list(self.channels)}")
        if self._responses.shape != (count, nodes) or self.star.shape != (nodes,):
            raise ValueError(
                f"responses must be ({count}, {nodes}) and the star ({nodes},)"
            )
        if self.windows_s.ndim != 2 or self.windows_s.shape[1] != 2:
            raise ValueError("windows_s must be start and stop of each exposure")
        if not self.parents:
            raise ValueError("parents must name the data that this came from")

    @property
    def channels(self) -> tuple[str, ...]:
        """Names of the channels."""
        return tuple(f"{self.name}.flux[{i}]" for i in range(len(self.edges_nm) - 1))

    @property
    def levels(self) -> tuple[str, ...]:
        """Names of the unknown levels."""
        return self.factor.names[len(self.edges_nm) - 1 :]

    @property
    def centers_nm(self) -> np.ndarray:
        """Centers of the channels, shape (C,)."""
        edges = np.asarray(self.edges_nm)
        return (edges[:-1] + edges[1:]) / 2


class Spectrum(eqx.Module):
    """One or more measurements of one source, with everything that their errors share.

    **Do not compare a channel with the mean of a model in it.** Where the spectrum is
    flat the two agree. A line of 4.7 nm that takes 80 percent of the light, seen in
    channels of 13 nm, lifts the channel next to it by 8 percent of the continuum. Ask
    the record what a model gives::

        expected = spectrum.expected(model)     # one value per row of every factor
        factor = spectrum.likelihood(model)     # over the unknown levels
        log_likelihood = factor.marginalize(()).constant  # where there are levels

    That is unbiased for every spectrum, however narrow its lines are against the
    channels.

    Levels of the sky that are unknown stay coordinates, and measurements that name one
    level share it. Two spectra are joined by ``add``, which keeps every channel and
    refuses the same name or the same data twice.

    Neighboring channels are correlated, so error bars alone do not say what a factor
    holds. ``as_arrays`` gives the values with their covariance.

    Attributes:
        measurements: The measurements.
    """

    measurements: tuple[Measurement, ...] = eqx.field(converter=tuple)

    def __check_init__(self):
        """Refuse one name twice, data in common, or a level both held and found."""
        if not self.measurements:
            raise ValueError("a spectrum needs a measurement")
        for what, values in (
            ("name", [one.name for one in self.measurements]),
            ("data", [p for one in self.measurements for p in one.parents]),
        ):
            twice = sorted({value for value in values if values.count(value) > 1})
            if twice:
                raise ValueError(
                    f"two measurements share the {what} {twice}: they cannot be "
                    "joined as independent spectra"
                )
        held = {name for one in self.measurements for name in one.held}
        if both := sorted(held & set(self.levels)):
            raise ValueError(
                f"{both} is held in one measurement and found in another: hold it "
                "in all or in none"
            )

    @classmethod
    def from_channels(
        cls,
        name: str,
        edges_nm: ArrayLike,
        flux: ArrayLike,
        covariance: ArrayLike,
    ) -> "Spectrum":
        """Return a spectrum from published values in channels without a gap.

        It does not know how the channels weigh a spectrum, which star was assumed or
        when the light arrived. It takes each value as the plain mean over its channel,
        holds NaN for the star and the window, and says so in ``assumed``.

        Args:
            name: Name of the measurement, which is also the name of its data.
            edges_nm: Edges of the channels in nm, increasing, shape (C + 1,).
            flux: Flux in each channel in photons/s/m^2/nm, shape (C,).
            covariance: Covariance of the fluxes, shape (C, C), both triangles.

        Returns:
            The spectrum.
        """
        require_float64("a spectrum")
        edges = np.asarray(edges_nm, float)
        flux, covariance = as_float_leaf(flux), np.asarray(covariance, float)
        count = edges.size - 1
        if flux.shape != (count,) or covariance.shape != (count, count):
            raise ValueError(f"{count} channels need flux ({count},) and ({count},) sq")
        if np.any(same_wavelength(edges[:-1], edges[1:])):
            raise ValueError("a channel is so narrow that its two edges are one")
        rows = np.linalg.inv(np.linalg.cholesky(covariance))
        constant = np.sum(np.log(np.diag(rows))) - count / 2 * math.log(2 * math.pi)
        names = tuple(f"{name}.flux[{i}]" for i in range(count))
        factor = Factor(names, flux, rows, jnp.zeros(count), constant)
        rule = BandRule.from_band(Band(edges[0], edges[-1]), breaks_nm=edges[1:-1])
        nodes, widths = rule.nodes_nm, np.diff(edges)
        inside = (nodes >= edges[:-1, None]) & (nodes < edges[1:, None])
        responses = inside * rule.weights_nm / widths[:, None]
        assumed = (
            "each value is the plain mean of the spectrum over its channel",
            "the star is not known",
            "the time of the light is not known",
        )
        one = Measurement(
            name,
            factor,
            Passband(rule),
            responses,
            edges,
            np.full((1, 2), np.nan),
            (name,),
            np.full(nodes.size, np.nan),
            assumed,
        )
        return cls((one,))

    def add(self, other: "Spectrum") -> "Spectrum":
        """Join with independent data about the same source.

        Args:
            other: A spectrum with other names and other data.

        Returns:
            Both, with their shared levels as one unknown each.
        """
        return Spectrum((*self.measurements, *other.measurements))

    @property
    def channels(self) -> tuple[str, ...]:
        """Names of all channels."""
        return tuple(name for one in self.measurements for name in one.channels)

    @property
    def levels(self) -> tuple[str, ...]:
        """Names of the unknown levels, each once."""
        return tuple(
            dict.fromkeys(name for one in self.measurements for name in one.levels)
        )

    def expected(self, model: Callable | tuple) -> Array:
        """Return what the data expect from a model spectrum.

        Args:
            model: Flux of the source, as in the description of this module.

        Returns:
            One value for each coordinate of each factor, in the order of the
            measurements, with the levels at the value that they were measured from.
        """
        return jnp.concatenate(
            [
                one._responses @ at_nodes(one._passband, model)
                for one in self.measurements
            ]
        )

    def likelihood(self, model: Callable | tuple) -> Factor:
        """Return what the data say about the levels, given a model spectrum.

        The constant and the misfit hold the likelihood of the model. With levels,
        integrate over them (``marginalize(())``), add a prior first, or hand the
        factor to a joint analysis that shares them.

        Args:
            model: Flux of the source, as in the description of this module.

        Returns:
            A factor in ``levels``, which count from the values that they had.
        """
        total = None
        for one in self.measurements:
            factor, channels = one.factor, len(one.edges_nm) - 1
            flux = one._responses @ at_nodes(one._passband, model)
            rest = factor.rhs - factor.rows @ (flux - factor.point)
            part = Factor(
                one.levels,
                jnp.zeros(len(one.levels)),
                factor.rows[:, channels:],
                rest,
                factor.constant,
            )
            total = part if total is None else total.add(part)
        return total

    def as_arrays(self, wavelength_nm: ArrayLike) -> dict[str, np.ndarray]:
        """Return all that a code outside needs, as plain NumPy arrays.

        **Your spectrum** ``f`` is the flux of the source in photons/s/m^2/nm arriving
        at the telescope, the star's part in it, at the vacuum wavelengths
        ``wavelength_nm``. A code that works with the planet-to-star flux ratio
        multiplies it by its own star on this fine grid first. Dividing the channels by
        ``star_flux_photon_per_s_m2_nm`` is not the same.

        **The data** are N values with Gaussian errors: the Nf channels of all
        measurements, ``flux_photon_per_s_m2_nm``, then the levels that each
        measurement found, ``level_fraction``. Their ``covariance`` is (N, N), in that
        order and in their units. They expect
        ``response @ f + level_design @ level``. ``response`` (N, M) holds the steps of
        the grid already: never multiply by a spacing. Its rows for channels have no
        unit, and its rows for levels are per photon/s/m^2/nm. A channel is not the
        mean of ``f`` in it.

        **A level** says how much dust or local zodiacal light there is, one entry of
        ``level`` for each of ``level_names``: 0 is the sky as believed when it was
        measured, 0.1 is 10 percent more, -1 is none of it. It is not known: fit it or
        integrate over it, and do not set it to 0.

        Args:
            wavelength_nm: Your grid in nm, increasing, shape (M,), over all bands,
                and no coarser than the camera tells wavelengths apart.

        Returns:
            Beside the arrays above, ``row_names`` (N,); ``level_names`` (K,);
            ``wavelength_nm`` (M,); ``channel_edges_nm`` (Nf, 2) and
            ``channel_center_nm`` (Nf,); ``star_flux_photon_per_s_m2_nm`` (Nf,), the
            assumed star as each channel sees it; ``window_s`` (N, 2), from the first
            start to the last stop of the measurement of the row, in seconds from the
            epoch of the scene; ``parents``; ``assumed``, what was taken for granted;
            and for each measurement ``frame_misfit`` and ``frame_pixels``: the
            weighted square of what its frames hold beyond the fit, which is far above
            the number of pixels where the sky or the instrument was believed wrong.
            A value that the data leave open, or that is not known, is NaN.

        The log likelihood of ``f`` with the levels integrated out, up to a constant
        that no ``f`` changes, where ``a`` is what this returns::

            values = np.r_[a["flux_photon_per_s_m2_nm"], a["level_fraction"]]
            seen = np.isfinite(values)
            low = np.linalg.cholesky(a["covariance"][seen][:, seen])
            x = np.linalg.solve(low, a["level_design"][seen])
            y = np.linalg.solve(low, (values - a["response"] @ f)[seen])
            rest = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
            log_likelihood = -0.5 * rest @ rest
        """
        grid = np.asarray(wavelength_nm, float)
        if refused := [
            one.name
            for one in self.measurements
            if not np.isfinite(one.factor.constant)
        ]:
            raise ValueError(
                f"the likelihood of {refused} is not finite: the law refused the score "
                "or holds NaN, and law.given(data, status).status says why"
            )
        levels = self.levels
        flux_rows, level_rows = [], []
        for one in self.measurements:
            belief = one.factor.gaussian()
            matrix = one._responses @ jax.jacrev(
                lambda f, seen=one._passband: at_nodes(seen, (grid, f))
            )(jnp.zeros(grid.size))
            channels = len(one.edges_nm) - 1
            edges = np.asarray(one.edges_nm)
            window = [one.windows_s[:, 0].min(), one.windows_s[:, 1].max()]
            covariance = np.asarray(belief.root @ belief.root.T)
            star = np.asarray(one._responses[:channels] @ one.star)
            star = np.where(np.isnan(belief.mean[:channels]), np.nan, star)
            for i, name in enumerate(one.factor.names):
                row = {
                    "name": name if i < channels else f"{one.name}:{name}",
                    "value": float(belief.mean[i]),
                    "block": (one.name, i, covariance),
                    "response": np.asarray(matrix[i]),
                    "design": [float(i >= channels and name == x) for x in levels],
                    "window": np.asarray(window),
                }
                if i < channels:
                    row |= {"edges": edges[i : i + 2], "star": star[i]}
                    flux_rows.append(row)
                else:
                    level_rows.append(row)
        rows = flux_rows + level_rows
        covariance = np.zeros((len(rows), len(rows)))
        for i, a in enumerate(rows):
            for j, b in enumerate(rows):
                (name, at, block), (other, to, _) = a["block"], b["block"]
                if name == other:  # measurements are independent of each other
                    covariance[i, j] = block[at, to]
        edges = np.array([row["edges"] for row in flux_rows])
        return {
            "row_names": np.array([row["name"] for row in rows]),
            "flux_photon_per_s_m2_nm": np.array([row["value"] for row in flux_rows]),
            "level_fraction": np.array([row["value"] for row in level_rows]),
            "covariance": covariance,
            "wavelength_nm": grid,
            "response": np.array([r["response"] for r in rows]),
            "level_names": np.array(levels, dtype=str),
            "level_design": np.array([row["design"] for row in rows]),
            "channel_edges_nm": edges,
            "channel_center_nm": edges.mean(axis=1),
            "star_flux_photon_per_s_m2_nm": np.array([r["star"] for r in flux_rows]),
            "window_s": np.array([row["window"] for row in rows]),
            "parents": np.array([p for one in self.measurements for p in one.parents]),
            "assumed": np.array(
                [
                    words
                    for one in self.measurements
                    for words in (
                        *one.assumed,
                        *(f"{level} is as the sky had it" for level in one.held),
                    )
                ],
                dtype=str,
            ),
            "frame_misfit": np.array([one.misfit for one in self.measurements]),
            "frame_pixels": np.array([one.pixels for one in self.measurements]),
        }
