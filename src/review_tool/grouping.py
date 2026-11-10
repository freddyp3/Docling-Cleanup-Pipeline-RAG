"""Groups near-identical pictures across all documents.

Leader clustering on dHash: pictures are visited from the most common hash to
the least, and each joins the first leader within `max_distance` bits with a
similar aspect ratio. Unlike union-find this never chains A~B~C into one group
when A and C are far apart.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

DEFAULT_MAX_DISTANCE = 5
DEFAULT_MAX_ASPECT_RATIO = 1.15  # members may differ in aspect ratio by at most 15%

PicKey = tuple[str, int]  # (doc stem, picture index)


def group_pictures(
    items: list[tuple[PicKey, int, float]],
    max_distance: int = DEFAULT_MAX_DISTANCE,
    max_aspect_ratio: float = DEFAULT_MAX_ASPECT_RATIO,
) -> list[list[PicKey]]:
    """items: (key, 64-bit hash, aspect ratio w/h). Returns groups, largest first."""
    if not items:
        return []
    log_tol = math.log(max_aspect_ratio)

    # Identical (hash, aspect bucket) pairs are visited together, most common first.
    def bucket(it):
        return (it[1], round(math.log(max(it[2], 1e-6)) / 0.02))

    counts = Counter(bucket(it) for it in items)
    order = sorted(range(len(items)), key=lambda i: (-counts[bucket(items[i])], bucket(items[i]), i))

    leader_hash: list[int] = []
    leader_logar: list[float] = []
    groups: list[list[PicKey]] = []
    lh = np.zeros(0, dtype=np.uint64)
    la = np.zeros(0, dtype=np.float64)

    for i in order:
        key, h, ar = items[i]
        logar = math.log(max(ar, 1e-6))
        gid = -1
        if len(lh):
            dist = np.bitwise_count(lh ^ np.uint64(h))
            ok = (dist <= max_distance) & (np.abs(la - logar) <= log_tol)
            hits = np.flatnonzero(ok)
            if len(hits):
                gid = int(hits[np.argmin(dist[hits])])
        if gid < 0:
            gid = len(groups)
            groups.append([])
            leader_hash.append(h)
            leader_logar.append(logar)
            lh = np.array(leader_hash, dtype=np.uint64)
            la = np.array(leader_logar, dtype=np.float64)
        groups[gid].append(key)

    groups.sort(key=lambda g: (-len(g), g[0]))
    return groups
