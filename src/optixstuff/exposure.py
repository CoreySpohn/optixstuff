"""Where a telescope points in an exposure, and the frames that are taken."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.conversions import mas_to_arcsec
from hwoutils.leaves import (
    as_float_leaf,
    as_leaf,
    is_concrete,
    is_traced,
    optional,
    require_range,
)
from hwoutils.precision import promoted_dtype

from optixstuff.grids import SkyOrientation


def _band_shape(first, second):
    """Validate two scalar or per-band shapes and return their band shape."""
    if max(len(first), len(second)) > 1 or (first and second and first != second):
        raise ValueError(
            "FramePlan inputs must be scalar or (W,) with a shared W; "
            f"got shapes {first} and {second}"
        )
    return first or second


def _timing_arraylike(value):
    """Normalize sequences while retaining checked host integer conversion."""
    if isinstance(value, (tuple, list)):
        traced = not is_concrete(value)
        return jnp.asarray(value) if traced else np.asarray(value)
    return value


class FramePlan(eqx.Module):
    """Whole-frame integration plan with array-valued times and counts.

    ``frame_time_s`` is finite and strictly positive. ``n_frames`` is a
    nonnegative whole number, or NaN for an unreachable request. Integer
    counts retain their exact value until used in floating arithmetic.
    Each field is scalar or shape (W,), for one or for several exposures.

    ``frame_time_s`` is the time that collects light. Reads come on top of it,
    unless they overlap the collection, and add no dark charge.

    Attributes:
        frame_time_s: Finite positive seconds per frame, scalar or shape (W,).
        n_frames: Integer or floating count or NaN, scalar or shape (W,).
    """

    frame_time_s: jnp.ndarray
    n_frames: jnp.ndarray

    def __init__(self, frame_time_s, n_frames):
        """Store frame times and preserve integer counts.

        Args:
            frame_time_s: Finite positive seconds per frame, scalar or shape (W,).
            n_frames: Nonnegative whole count or NaN, scalar or shape (W,).
        """
        frame_time_s, n_frames = (
            _timing_arraylike(x) for x in (frame_time_s, n_frames)
        )
        if jnp.iscomplexobj(frame_time_s):
            raise ValueError("frame_time_s must be real")
        if jnp.iscomplexobj(n_frames):
            raise ValueError("n_frames must be real")
        dtype = promoted_dtype(frame_time_s, n_frames)
        self.frame_time_s = jnp.asarray(frame_time_s, dtype=dtype)
        self.n_frames = (
            as_leaf(n_frames)
            if jnp.issubdtype(jnp.result_type(n_frames), jnp.integer)
            else jnp.asarray(n_frames, dtype=dtype)
        )

    def __check_init__(self):
        """Validate field shapes and concrete values before the plan is used."""
        _band_shape(self.frame_time_s.shape, self.n_frames.shape)
        require_range("frame_time_s", self.frame_time_s, 0.0, open_low=True)
        if not is_traced(self.n_frames):
            count = np.asarray(self.n_frames)
            if np.iscomplexobj(count) or not np.all(
                np.isnan(count)
                | (np.isfinite(count) & (count >= 0) & (count == np.floor(count)))
            ):
                raise ValueError("n_frames must be a nonnegative whole number or NaN")

    @property
    def live_time_s(self) -> jnp.ndarray:
        """Total photon-collecting time.

        Returns:
            Seconds of collection, including the entire final frame.
        """
        dtype = promoted_dtype(self.frame_time_s, self.n_frames)
        return self.n_frames.astype(dtype) * self.frame_time_s

    def occupied_time_s(self, detector) -> jnp.ndarray:
        """Observatory seconds, adding read time when collection cannot overlap.

        Args:
            detector: Detector whose ``read_time_s`` and ``overlaps_read`` set the read
                overhead.

        Returns:
            Observatory seconds per band: frames times frame time plus read time when
            reads cannot overlap collection.
        """
        read_time_s = 0.0 if detector.overlaps_read else detector.read_time_s
        dtype = promoted_dtype(self.frame_time_s, self.n_frames, read_time_s)
        return self.n_frames.astype(dtype) * (self.frame_time_s + read_time_s)

    def collection_span_s(self, *, read_time_s, overlaps_read: bool) -> jnp.ndarray:
        """Seconds from the first gate opening to the last gate closing.

        Frame ``k`` collects on ``[k * (frame_time_s + r), k * (frame_time_s + r)
        + frame_time_s]``, with ``r`` zero when reads overlap collection and
        ``read_time_s`` otherwise. The caller states the gates: a simulation may
        pass its detector's values, and archived data passes the recorded
        values. A fitted read time is never the source for archived data.

        Args:
            read_time_s: Seconds of read between frames, scalar or shape (W,).
            overlaps_read: Whether collection continues during the read.

        Returns:
            Span in seconds, scalar or shape (W,). NaN for zero frames or a NaN
            count, which have no collection.
        """
        dtype = promoted_dtype(self.frame_time_s, self.n_frames, read_time_s)
        counts = self.n_frames.astype(dtype)
        frame = self.frame_time_s.astype(dtype)
        stride = frame if overlaps_read else frame + jnp.asarray(read_time_s, dtype)
        span = (counts - 1) * stride + frame
        return jnp.where(counts >= 1, span, jnp.asarray(jnp.nan, dtype))


def frames_for_time(time_s, frame_time_s) -> FramePlan:
    """Round requested collecting seconds up to a whole-frame plan.

    For positive finite requests, the frame count is at least one and its
    product with the frame duration covers the request in the working dtype.
    Zero seconds takes zero frames. Non-finite or negative requests give NaN
    counts and live times. Counts remain floating under JIT with zero derivative.

    Args:
        time_s: Requested collecting seconds, scalar or shape (W,).
        frame_time_s: Finite positive seconds per frame, scalar or shape (W,).

    Returns:
        Plan with the smallest whole number of frames covering ``time_s``.
    """
    time_s, frame_time_s = jnp.asarray(time_s), jnp.asarray(frame_time_s)
    _band_shape(time_s.shape, frame_time_s.shape)
    ratio = time_s / frame_time_s
    time_s, frame_time_s = time_s.astype(ratio.dtype), frame_time_s.astype(ratio.dtype)
    count = jnp.maximum(jnp.ceil(ratio), 1.0)
    # Division and multiplication round separately in this dtype.
    # Past the integer range of the dtype the neighbouring counts are its spacing away.
    infinity = count.dtype.type(np.inf)
    following = jnp.maximum(count + 1.0, jnp.nextafter(count, infinity))
    count = jnp.where(count * frame_time_s < time_s, following, count)
    previous = jnp.minimum(count - 1.0, jnp.nextafter(count, -infinity))
    count = jnp.where(
        (previous >= 1) & (previous * frame_time_s >= time_s), previous, count
    )
    count = jnp.where(time_s == 0, count.dtype.type(0), count)
    valid = jnp.isfinite(time_s) & (time_s >= 0)
    return FramePlan(
        frame_time_s,
        jax.lax.stop_gradient(jnp.where(valid, count, count.dtype.type(np.nan))),
    )


class Pointing(eqx.Module):
    """Tangent-plane attitude for an exposure.

    Roll is the position angle of detector +y, measured north through east.
    The offset is the target's position relative to the coronagraph optical
    axis at `PixelGrid.center_x, center_y`. Its components are sky-projected
    milliarcseconds along detector +x (columns) and +y (rows). A positive x
    offset moves every source toward higher columns at any roll.

    Source coordinates are east and north of the target, in arcseconds.
    Rotate about the target with `SkyOrientation`, then add the detector-frame
    offset in arcseconds. At parity -1 the rotation gives
    `x = -east * cos(roll) + north * sin(roll)` and
    `y = east * sin(roll) + north * cos(roll)`. The boresight is the target
    minus the inverse-rotated offset.

    The pointing offset carries the exact degeneracy with entrance-pupil
    tip/tilt for all sources. Keep that degree of freedom in `Pointing` when
    fitting. Noll tilt with RMS wavefront error `a` gives `4 * a / D` radians,
    where `D` is the pupil diameter in the same length units as `a`. Post-mask
    tip/tilt is a rigid image shift degenerate with the calibrated detector
    zero point, carried by `PixelGrid.center_x, center_y`.

    A roll that changes during an exposure is commanded like the roll itself, so
    it is a part of the pointing. It turns at a constant rate from ``roll_deg`` at
    the start to ``roll_stop_deg`` at the stop. What reads a pointing at one instant
    refuses such a one: take :meth:`at` first.

    Attributes:
        roll_deg: Position angle of detector +y in degrees, a traced float leaf.
            For a roll that changes, the one at the start.
        offset_mas: Detector (x, y) offset as a traced float leaf of shape
            (2,), or a structural None for on-axis pointing.
        roll_stop_deg: Roll at the stop, or a structural None for a roll that holds
            still. It is not wrapped: from 350 to 370 the telescope turns by 20.
        pitch_deg: Pitch against the Sun, or a structural None where nobody states it:
            90 degrees less the angle between the line of sight and the Sun, so it
            grows toward the Sun. Target and date fix it, and no image turns with it.
            Only what the Sun heats asks for it, such as an ``AttitudeResponse``.
    """

    roll_deg: jax.Array = eqx.field(converter=as_float_leaf)
    offset_mas: jax.Array | None = eqx.field(
        default=None,
        converter=optional(as_float_leaf),
    )
    roll_stop_deg: jax.Array | None = eqx.field(
        default=None,
        converter=optional(as_float_leaf),
    )
    pitch_deg: jax.Array | None = eqx.field(
        default=None, converter=optional(as_float_leaf), kw_only=True
    )

    def __check_init__(self):
        """Require a single detector offset pair."""
        if self.offset_mas is not None and self.offset_mas.shape != (2,):
            raise ValueError("offset_mas must have shape (2,)")

    def at(self, fraction) -> "Pointing":
        """Return the pointing at one instant of the exposure.

        Args:
            fraction: Time since the start over the time from start to stop.

        Returns:
            The pointing with the roll that holds then.
        """
        if self.roll_stop_deg is None:
            return self
        roll = self.roll_deg + fraction * (self.roll_stop_deg - self.roll_deg)
        return Pointing(roll, self.offset_mas, pitch_deg=self.pitch_deg)

    @property
    def offset_xy_arcsec(self) -> jax.Array | None:
        """Detector displacement of the target in arcseconds, or None on axis."""
        return None if self.offset_mas is None else mas_to_arcsec(self.offset_mas)

    def detector_offsets_arcsec(self, east_arcsec, north_arcsec, parity):
        """Map target-relative sky coordinates to optical-axis-relative offsets.

        Args:
            east_arcsec: East coordinate from the target, in arcseconds.
            north_arcsec: North coordinate from the target, in arcseconds.
            parity: Detector handedness, -1 or +1.

        Returns:
            Detector (x, y) offsets from the optical axis, in arcseconds.

        Raises:
            ValueError: An invalid parity or non-finite concrete roll was supplied, or
                the roll changes.
        """
        if self.roll_stop_deg is not None:
            raise ValueError("the roll changes: take the pointing at one instant")
        return SkyOrientation(self.roll_deg, parity).sky_to_detector(
            east_arcsec, north_arcsec, offset_xy=self.offset_xy_arcsec
        )
