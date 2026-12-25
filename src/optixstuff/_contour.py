"""The edge of a sampled opening as closed loops, on the host."""

import numpy as np

_CORNERS = np.array([(0, 0), (1, 0), (1, 1), (0, 1)])  # of a cell, (column, row)
_SHUT = 0.01  # tol: algorithm, a share that counts as none beside an edge


def contours(values):
    """Return the closed contours of a raster at one half, with nothing open beyond it.

    Every cell between four samples is cut by the line between two crossings of its
    sides (marching squares). A cell with two opposite bright corners joins them if its
    mean reaches one half.

    The samples hold open shares, so the sum of a row across an edge says where the
    edge crosses it. That is used where the row goes from shut to open within four
    samples. A straight edge is then right to rounding, where the line between the two
    values beside one half is wrong by up to 0.09 samples. Where the row runs nearly
    along the edge the values rise evenly, and that line is right.

    Args:
        values: Host array (ny, nx) from 0 to 1. A sample is open from one half on.

    Returns:
        A list of arrays (n, 2) of (column, row) points, the first one not repeated.
        The open side is on the left of the way.
    """
    t = np.pad(np.asarray(values, dtype=np.float64), 2)
    is_open = t >= 0.5
    count = sum(
        is_open[r : r + len(t) - 1, c : c + t.shape[1] - 1].astype(int)
        for c, r in _CORNERS
    )
    cells = np.argwhere((count > 0) & (count < 4))[:, ::-1]
    corners = cells[:, None] + _CORNERS
    value = t[corners[..., 1], corners[..., 0]]
    # The way enters a cell on the side where the walk around it goes from open to
    # shut, and leaves on the next side that goes from shut to open.
    step = (value >= 0.5).astype(int) - np.roll(value >= 0.5, -1, axis=1)
    apart = (np.abs(step).sum(axis=1) == 4) & (value.mean(axis=1) < 0.5)
    cell, side = np.nonzero(step == 1)
    exits = [step[cell, (side + k) % 4] == -1 for k in (1, 2, 3)]
    leave = (side + np.select(exits, (1, 2, 3))) % 4
    leave = np.where(apart[cell], (side + 3) % 4, leave)

    def crossing(side):
        """The two samples beside a crossing, the lower one first."""
        a, b = corners[cell, side], corners[cell, (side + 1) % 4]
        swap = np.any(a > b, axis=1)[:, None]
        return np.where(swap, b, a), np.where(swap, a, b)

    a, b = crossing(side)
    before, low, high, behind = (
        t[p[:, 1], p[:, 0]] for p in (2 * a - b, a, b, 2 * b - a)
    )
    rises = high > low
    dark, bright = np.where(rises, (before, behind), (behind, before))
    whole = (dark < _SHUT) & (bright > 1 - _SHUT)
    summed = np.where(rises, 1.5 - low - high, low + high - 0.5)
    at = np.where(whole, summed, (0.5 - low) / (high - low))
    points = a + at[:, None] * (b - a) - 2.0
    # A side of the raster is known by its lower sample and its direction.
    key = {key: i for i, key in enumerate(map(tuple, np.hstack((a, b)).tolist()))}
    follow = [key[tuple(k)] for k in np.hstack(crossing(leave)).tolist()]
    loops, unused = [], np.ones(len(points), dtype=bool)
    for first in range(len(points)):
        way, at = [], first
        while unused[at]:
            unused[at] = False
            way.append(at)
            at = follow[at]
        loop = points[way]
        # A contour through a sample crosses the sides around it at one point.
        loop = loop[np.any(loop != np.roll(loop, 1, axis=0), axis=1)]
        if len(loop) > 2:
            loops.append(loop)
    return loops


def straightened(loop, within):
    """Join the points of a closed loop into straight edges.

    The corners are the points that are needed for every other one to lie within a
    distance of the polygon (Douglas and Peucker 1973). Every edge is then the line of
    least squares through its points, and the corners move to where these lines meet.

    Args:
        loop: Points (n, 2) in travel order.
        within: The distance. Zero keeps the loop.

    Returns:
        The corners (m, 2) of the polygon.
    """
    if not within > 0:
        return loop
    n = len(loop)
    far = int(np.argmax(np.hypot(*(loop - loop[0]).T)))
    corners, todo = {0, far}, [(0, far), (far, n)]
    around = np.concatenate((loop, loop[:1]))
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        way = around[b] - around[a]
        off = around[a + 1 : b] - around[a]
        away = np.abs(way[0] * off[:, 1] - way[1] * off[:, 0]) / np.hypot(*way)
        k = int(np.argmax(away))
        if away[k] > within:
            corners.add(a + 1 + k)
            todo += [(a, a + 1 + k), (a + 1 + k, b)]
    at = sorted(corners)
    middles, ways = [], []
    for a, b in zip(at, [*at[1:], at[0] + n], strict=True):
        some = around[np.arange(a, b + 1) % n]
        middle = some.mean(axis=0)
        way = np.linalg.svd(some - middle, full_matrices=False)[2][0]
        middles.append(middle)
        ways.append(way * np.sign(way @ (some[-1] - some[0])))
    out = []
    for i, k in enumerate(at):
        (p, u), (q, v) = (middles[i - 1], ways[i - 1]), (middles[i], ways[i])
        # A point of the loop lies up to half a sample beside the edges, and those that
        # are kept lie outside. So a corner is on the lines: where they meet, or between
        # the nearest points of two that run on nearly straight and can meet far away.
        meet = sum(m + w * (w @ (loop[k] - m)) for m, w in ((p, u), (q, v))) / 2
        turn = u[0] * v[1] - u[1] * v[0]
        if turn != 0:
            gap = q - p
            cross = p + u * (gap[0] * v[1] - gap[1] * v[0]) / turn
            meet = cross if np.hypot(*(cross - loop[k])) <= 2 * within else meet
        out.append(meet)
    return np.array(out)
