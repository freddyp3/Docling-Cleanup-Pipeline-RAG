"""Groups pictures that look the same and sit in the same place on the page, across all documents.

Leader clustering on dHash: pictures are visited from the most common (hash, shape, position)
to the least, and each joins the first leader that is within `max_distance` bits, has a
similar aspect ratio, and has its centre within `max_shift` of the leader's (as a fraction of
the page width and height). Unlike union-find this never chains A~B~C into one group when A
and C are far apart.

The position check keeps a cover logo out of the group of the same logo in the page header:
same image, different place on the page.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

DEFAULT_MAX_DISTANCE = 5
DEFAULT_MAX_ASPECT_RATIO = 1.15  # members may differ in aspect ratio by at most 15%
DEFAULT_MAX_SHIFT = 0.05  # members' centres may differ by at most 5% of the page width and of the height

PicKey = tuple[str, int]  # (doc stem, picture index)
# (key, 64-bit hash, aspect ratio w/h, (x centre, y centre) as fractions of the page, origin top-left)
PicItem = tuple[PicKey, int, float, tuple[float, float]]


def group_pictures(
    items: list[PicItem],
    max_distance: int = DEFAULT_MAX_DISTANCE,
    max_aspect_ratio: float = DEFAULT_MAX_ASPECT_RATIO,
    max_shift: float = DEFAULT_MAX_SHIFT,
) -> list[list[PicKey]]:
    """Returns groups, largest first."""
    if not items:
        return []
    log_tol = math.log(max_aspect_ratio)

    # Identical (hash, aspect bucket, position bucket) items are visited together, most common first.
    def bucket(it):
        _, h, ar, (cx, cy) = it
        return (h, round(math.log(max(ar, 1e-6)) / 0.02), round(cx / 0.02), round(cy / 0.02))

    counts = Counter(bucket(it) for it in items)
    order = sorted(range(len(items)), key=lambda i: (-counts[bucket(items[i])], bucket(items[i]), i))

    leader_hash: list[int] = []
    leader_logar: list[float] = []
    leader_pos: list[tuple[float, float]] = []
    groups: list[list[PicKey]] = []
    lh = np.zeros(0, dtype=np.uint64)
    la = np.zeros(0, dtype=np.float64)
    lp = np.zeros((0, 2), dtype=np.float64)

    for i in order:
        key, h, ar, pos = items[i]
        logar = math.log(max(ar, 1e-6))
        gid = -1
        if len(lh):
            dist = np.bitwise_count(lh ^ np.uint64(h))
            near = np.all(np.abs(lp - np.asarray(pos, dtype=np.float64)) <= max_shift, axis=1)
            ok = (dist <= max_distance) & (np.abs(la - logar) <= log_tol) & near
            hits = np.flatnonzero(ok)
            if len(hits):
                gid = int(hits[np.argmin(dist[hits])])
        if gid < 0:
            gid = len(groups)
            groups.append([])
            leader_hash.append(h)
            leader_logar.append(logar)
            leader_pos.append(pos)
            lh = np.array(leader_hash, dtype=np.uint64)
            la = np.array(leader_logar, dtype=np.float64)
            lp = np.array(leader_pos, dtype=np.float64)
        groups[gid].append(key)

    groups.sort(key=lambda g: (-len(g), g[0]))
    return groups
