"""The spectral sampling: what a build produced for one commanded event."""

import re
from collections.abc import Iterable

import equinox as eqx
import jax
import numpy as np
from hwoutils.provenance import (
    ABSENT,
    UNKNOWN,
    Digest,
    Stamps,
    build_stamps,
    check_stamps,
    merge_stamps,
    stamp_tree,
    stamp_value,
)

from optixstuff.coronagraph import MultiBandCoronagraph
from optixstuff.exposure import Exposure
from optixstuff.observatory import SelectedInstrument, require_selected
from optixstuff.spectral import Band, Quadrature, Resolution

_ABSENT_WORD = stamp_value(ABSENT)
_CHECKABLE = frozenset(
    ("pupil_id", "children", "breaks_nm", "field_lod", "scene_layout", "layout")
)
_READ = re.compile(r"[A-Za-z_]\w*(?:[.\[].*)?")


def _host(read):
    """Return ``read()`` or None when its inputs are traced or unavailable."""
    try:
        return read()
    except (TypeError, AttributeError):
        return None


def _pupil_geometry(pupil):
    """The pupil with every leaf removed: its type and static definition only.

    A sampling depends on the pupil's geometry (the diameters and, for a
    segmented pupil, the segment layout), all static fields. The collecting
    area and any other leaf is a per-value quantity a batch, a gradient or a
    sweep moves without changing the geometry, so it is left out. The result is
    readable under a trace and the same in every precision lane.
    """
    return jax.tree.map(lambda _: None, pupil)


def _coronagraph_pupil(coronagraph):
    """A coronagraph's pupil fact: its declared id, else its static frame.

    A view with no coronagraph is ``ABSENT``. A coronagraph that declares no id
    still has a pupil, known to the slot through its ``frame`` (reference
    wavelength, diameter and its convention), which is digested as a value.
    """
    if coronagraph is None:
        return ABSENT
    if coronagraph.pupil_id is not None:
        return coronagraph.pupil_id
    frame = coronagraph.frame
    return (
        frame.reference_wavelength_nm,
        frame.diameter_m,
        frame.diameter_convention,
        frame.coordinate_model,
    )


def check_pupil_forms(
    built: Stamps,
    current: Stamps,
    *,
    what: str,
    labels: Iterable[str] | None = None,
) -> tuple[str, ...]:
    """Compare build stamps, leaving a declared pupil id against a digest unverified.

    An undeclared id is a digest of the pupil's static definition. Against a
    declared id neither can say whether the pupil is the same, so that pair is
    reported unverified and never raises. Every other pair of pupil facts is a
    known value, ``ABSENT`` (no pupil) included: it matches only itself.

    Args:
        built: Stamps recorded when the product was built.
        current: Stamps of the owner in hand.
        what: Product or operation being checked, for error messages.
        labels: Optional selection, defaulting to the union of labels.

    Returns:
        Sorted labels missing or unknown on either side.

    Raises:
        hwoutils.provenance.StampMismatchError: If both sides know a fact and
            its values differ.
    """
    a, b = dict(built), dict(current)
    for label in a.keys() & b.keys():
        if (
            label.endswith("pupil_id")
            and a[label].startswith("str:") != b[label].startswith("str:")
            and _ABSENT_WORD not in (a[label], b[label])
        ):
            a[label] = b[label] = UNKNOWN
    return check_stamps(
        tuple(sorted(a.items())),
        tuple(sorted(b.items())),
        what=what,
        labels=labels,
    )


def hardware_facts(selected: SelectedInstrument) -> Stamps:
    """Stamp the hardware identity a selected view determines.

    The labels are ``instrument`` (the configuration name),
    ``telescope.pupil_id``, ``coronagraph.children`` (the number of children of
    a multiband product, ``int:0`` for a single product or none) and, for a
    single product or none, ``coronagraph.pupil_id`` or, for a multiband
    product, ``coronagraph.child{i}.pupil_id`` for every child. A view with no
    coronagraph is ``ABSENT``. A telescope pupil that declares no identifier
    is digested from its type and static fields (the diameters and segment
    layout) with every leaf, the collecting area included, left out: the
    digest is known under a trace and the same in every precision lane. A
    coronagraph that declares none is digested from its ``frame``, the one
    pupil-facing definition the slot carries. The stamps are computed from the
    view in hand, never copied from another product.

    Args:
        selected: The view returned by ``Observatory.select(name)``.

    Returns:
        Sorted build stamps.

    Raises:
        TypeError: If ``selected`` is not a ``SelectedInstrument``.
    """
    require_selected(selected)
    coronagraph = selected.coronagraph
    pupil_id = selected.pupil.pupil_id
    facts = {"instrument": selected.name}
    if pupil_id is not None:
        facts["telescope.pupil_id"] = pupil_id
    if isinstance(coronagraph, MultiBandCoronagraph):
        facts["coronagraph.children"] = len(coronagraph.coronagraphs)
        for i, child in enumerate(coronagraph.coronagraphs):
            facts[f"coronagraph.child{i}.pupil_id"] = _coronagraph_pupil(child)
    else:
        facts["coronagraph.children"] = 0
        facts["coronagraph.pupil_id"] = _coronagraph_pupil(coronagraph)
    stamps = build_stamps(**facts)
    if pupil_id is None:
        digest = stamp_tree(_pupil_geometry(selected.pupil), label="telescope.pupil")
        stamps = merge_stamps(stamps, (("telescope.pupil_id", digest),))
    return stamps


def quadrature_facts(quadrature: Quadrature, *, values: bool = False) -> Stamps:
    """Stamp the identity of a quadrature.

    ``layout`` is ``Quadrature.layout_digest`` (bands and pieces), static and
    readable under trace; it is ``ABSENT`` for a hand-built rule, which has no
    layout to digest. With
    ``values=True`` the result also holds ``quadrature``, ``Quadrature.digest``
    (adds nodes and weights), which is unknown when the leaves are traced. A
    product that holds its quadrature stamps ``layout`` only.

    Args:
        quadrature: The rule.
        values: Also stamp the value identity.

    Returns:
        Sorted build stamps with 64-hex SHA-256 digests.
    """
    layout = quadrature.layout_digest
    facts = {"layout": ABSENT if layout is None else Digest(layout)}
    if values:
        value = _host(lambda: quadrature.digest)
        facts["quadrature"] = None if value is None else Digest(value)
    return build_stamps(**facts)


def _view_facts(selected, bands) -> Stamps:
    """Stamp the breaks and derived field radius of a view over ``bands``."""
    return build_stamps(
        breaks_nm=_host(
            lambda: tuple(float(x) for x in np.asarray(selected.spectral_breaks_nm()))
        ),
        field_lod=_host(
            lambda: tuple(float(selected.spectral_field_lod(band)) for band in bands)
        ),
    )


def _scene_layout(scene):
    """Digest facts of the tabulated sources a scene hands to ``Resolution.build``."""
    tables = getattr(scene, "spectral_tables", None)
    if tables is None:
        return None
    return _host(
        lambda: tuple((t.knot_digest, int(t.spectral_degree)) for t in tables())
    )


def build_facts(
    quadrature, /, *, instrument, selected=None, scene=None, field_lod=None, **extra
) -> Stamps:
    """Encode the host facts that determine a sampling, as build stamps.

    A builder passes the result (merged with its own ``order``,
    ``allow_wide_bands``, ``precision`` and ``producer`` facts) as ``built_at``;
    ``SpectralSampling.check_event`` recomputes the same facts to compare. The
    ``layout`` stamp is written here, from the quadrature in hand.

    Args:
        quadrature: The rule the build produced; its bands are the commanded
            bands or a refinement of them (see ``check_event``), in order.
        instrument: Name of the configuration.
        selected: The view returned by ``Observatory.select(name)``, or None
            when unavailable. Its ``hardware_facts`` are stamped, with its
            ``spectral_breaks_nm()`` and ``spectral_field_lod(band)``.
        scene: The scene whose ``spectral_tables()`` the resolution read, or None.
        field_lod: An explicit per-band field radius the build used. It is
            stamped with ``field_lod_source`` set to explicit; None records the
            value the view derives.
        **extra: Further facts, such as ``order``.

    Returns:
        Sorted build stamps; a fact that is unavailable or traced is unknown.

    Raises:
        TypeError: If ``selected`` is neither None nor a ``SelectedInstrument``.
        ValueError: If ``layout`` or ``quadrature`` is in ``extra``, or the
            instrument name differs from the view's.
    """
    clash = {"layout", "quadrature"} & extra.keys()
    if clash:
        raise ValueError(
            f"{sorted(clash)} are stamped by build_facts from the quadrature; "
            "do not pass them"
        )
    bands = quadrature.bands
    facts = {"instrument": instrument, **extra}
    if field_lod is not None:
        facts["field_lod"] = tuple(
            float(x) for x in np.broadcast_to(np.asarray(field_lod, float), len(bands))
        )
        facts["field_lod_source"] = "explicit"
    if scene is not None:
        facts["scene_layout"] = _scene_layout(scene)
    parts = [build_stamps(**facts), quadrature_facts(quadrature)]
    if selected is not None:
        hardware = hardware_facts(selected)
        view = _view_facts(selected, bands)
        if field_lod is not None:
            view = tuple(item for item in view if item[0] != "field_lod")
        parts += [hardware, view]
    return merge_stamps(*parts)


def require_tiling(commanded: tuple[Band, ...], sampling: tuple[Band, ...]) -> None:
    """Raise unless ``sampling`` tiles each commanded band in order.

    Equality is the trivial tiling. Edges are host binary64 floats and must
    match exactly where sampling bands abut or meet a commanded edge, so the
    decision never depends on the compute precision. A zero-width commanded
    band (a monochromatic exposure) is tiled only by the same zero-width band;
    a zero-width sampling band inside a band of positive width tiles nothing
    and is refused.

    Args:
        commanded: The commanded bands of an event, in order.
        sampling: The bands of a spectral sampling, in order.

    Raises:
        ValueError: If a commanded band is not covered by contiguous sampling
            bands with shared edges, or a sampling band lies outside them or
            has zero width.
    """
    head = "the event bands differ from the sampling bands: "
    n = len(sampling)
    i = 0
    for k, band in enumerate(commanded):
        edges = f"commanded band {k} [{band.low_nm!r}, {band.high_nm!r}] nm"
        if i >= n:
            raise ValueError(f"{head}no sampling bands are left for {edges}")
        if sampling[i].low_nm != band.low_nm:
            raise ValueError(
                f"{head}the sampling band for {edges} starts at "
                f"{sampling[i].low_nm!r} nm, not at its low edge"
            )
        while True:
            piece = sampling[i]
            i += 1
            if piece.high_nm <= piece.low_nm and band.high_nm > band.low_nm:
                raise ValueError(
                    f"{head}a sampling band of zero width at {piece.low_nm!r} nm "
                    f"tiles nothing in {edges}"
                )
            if piece.high_nm > band.high_nm:
                raise ValueError(
                    f"{head}a sampling band ends at {piece.high_nm!r} nm, beyond "
                    f"the high edge of {edges}"
                )
            if piece.high_nm == band.high_nm:
                break
            if i >= n:
                raise ValueError(
                    f"{head}the sampling bands stop at {piece.high_nm!r} nm, "
                    f"short of the high edge of {edges}"
                )
            nxt = sampling[i].low_nm
            if nxt > piece.high_nm:
                raise ValueError(
                    f"{head}a gap in {edges} between {piece.high_nm!r} and {nxt!r} nm"
                )
            if nxt < piece.high_nm:
                raise ValueError(
                    f"{head}an overlap in {edges}: a band ends at "
                    f"{piece.high_nm!r} nm and the next starts at {nxt!r} nm"
                )
    if i != n:
        raise ValueError(
            f"{head}{n - i} sampling band(s) lie outside the commanded bands, "
            f"starting at {sampling[i].low_nm!r} nm"
        )


class SpectralSampling(eqx.Module):
    """What a build produced for one commanded event, passed beside it.

    The quadrature nodes and weights are JAX leaves, so a rule hand-built from
    tracers is a legal sampling and node gradients and priors keep working;
    ``SpectralSampling(quadrature)`` is the hand-built form. ``resolution``
    holds the operators that turn each tabulated source of the scene into
    node values on ``quadrature``; it is empty when the scene has none.

    ``reads`` names, as owner-qualified paths (``scene.<path>`` or
    ``observatory.<path>``), the fitted values the build froze. ``built_at``
    records the facts that determined the sampling as typed stamps (see
    ``build_facts``); a hand-built sampling has none.

    Attributes:
        quadrature: Per-band wavelength nodes and weights.
        resolution: Operators of the scene's tabulated sources on
            ``quadrature``; empty when the scene has none.
        reads: Owner-qualified paths of the values the build cached; static.
        built_at: Typed build facts, sorted by label; static.
    """

    quadrature: Quadrature
    resolution: Resolution = eqx.field(default_factory=Resolution)
    reads: tuple[str, ...] = eqx.field(
        default=(), static=True, converter=tuple, kw_only=True
    )
    built_at: Stamps = eqx.field(default=(), static=True, converter=tuple, kw_only=True)

    def __check_init__(self):
        """Require a resolution built for this quadrature and well-formed records."""
        built = self.resolution.quadratures
        if built and built[0].layout_digest != self.quadrature.layout_digest:
            raise ValueError("the resolution was built for another quadrature")
        for read in self.reads:
            if not isinstance(read, str) or _READ.fullmatch(read) is None:
                raise ValueError(f"reads must be owner-qualified paths, got {read!r}")
        if self.built_at != merge_stamps(self.built_at):
            raise ValueError("built_at must be sorted stamps with unique labels")

    @property
    def bands(self) -> tuple[Band, ...]:
        """The bands of the quadrature, in order."""
        return self.quadrature.bands

    def check_event(
        self,
        exposure: Exposure,
        *,
        selected=None,
        scene=None,
        exact_bands: bool = False,
    ) -> tuple[str, ...]:
        """Check that this sampling serves a commanded event.

        A host check on static facts, legal under trace. The ordered bands, the
        configuration name and the ``layout`` recomputed from the quadrature
        are always compared. The sampling bands are the commanded bands or a
        refinement of them: each commanded band must be tiled, in order, by
        contiguous sampling bands that share edges exactly (compared as host
        binary64 edges, so the decision does not depend on the compute
        precision). A dispersed exposure commands one band and the sampling
        carries its fine spectral grid. With ``selected`` the ``hardware_facts``, the
        spectral breaks and (when the build derived it) the per-band field
        radius are recomputed from the view and compared; with ``scene`` the
        scene layout is. With ``selected`` a commanded band with no overlap with a
        passband declared by an element of the view is refused. Unknown on
        either side is unverified; two known and different values raise. An
        explicit ``field_lod`` is a choice of the build with no derived value to
        compare, so it is neither compared nor reported. A label whose inputs are
        traced is unverified. A hand-built sampling is admitted with every label
        unverified.

        Args:
            exposure: The commanded event.
            selected: The view returned by ``Observatory.select(name)``, or
                None.
            scene: The scene the resolution was built for, or None.
            exact_bands: Require one image plane per commanded band in order.

        Returns:
            The labels that could not be verified, sorted.

        Raises:
            TypeError: If ``selected`` is neither None nor a
                ``SelectedInstrument``.
            ValueError: If the sampling bands do not tile the commanded bands (a gap,
                an overlap or a band outside them), or a band misses a declared
                passband.
            hwoutils.provenance.StampMismatchError: If a recorded fact differs
                from the current one.
        """
        if exact_bands and self.bands != exposure.bands:
            raise ValueError("sampling must match the exact ordered exposure bands")
        require_tiling(exposure.bands, self.bands)
        recorded = dict(self.built_at)
        facts = dict(quadrature_facts(self.quadrature))
        if selected is not None:
            require_selected(selected)
            selected.check_passbands(exposure.bands)
            facts |= dict(hardware_facts(selected)) | dict(
                _view_facts(selected, self.bands)
            )
        explicit = recorded.get("field_lod_source") == stamp_value("explicit")
        if explicit:
            facts.pop("field_lod", None)
        facts["instrument"] = stamp_value(exposure.instrument)
        if scene is not None:
            facts["scene_layout"] = stamp_value(_scene_layout(scene))
        current = tuple(sorted(facts.items()))
        compared = [label for label, _ in current]
        unverified = set(
            check_pupil_forms(
                self.built_at, current, what="spectral sampling", labels=compared
            )
        )
        unverified |= {
            label
            for label in recorded
            if label.split(".")[-1] in _CHECKABLE
            and label not in compared
            and not (explicit and label == "field_lod")
        }
        return tuple(sorted(unverified))
