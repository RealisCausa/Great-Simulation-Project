import numpy as np

from scipy.spatial import cKDTree


def local_density(r, m, k=32, indices=None):

    r = np.asarray(r, dtype=float)

    m = np.asarray(m, dtype=float)

    if r.ndim != 2 or r.shape[1] != 3 or m.shape != (len(r),):

        raise ValueError("Invalid positions or masses")

    if (not np.isfinite(r).all() or not np.isfinite(m).all() or np.any(m < 0)):

        raise ValueError("Invalid positions or masses")

    if not isinstance(k, (int, np.integer)) or k < 1:

        raise ValueError("k must be a positive integer")

    ids = (
        np.arange(len(r))
        if indices is None
        else np.asarray(indices))

    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any(ids < 0)or np.any(ids >= len(r))):

        raise ValueError("Invalid target indices")

    sources = np.flatnonzero(m > 0)

    if len(sources) < 2:

        raise ValueError("Density requires at least two massive particles")

    k = min(k, len(sources) - 1)

    tree = cKDTree(r[sources])

    density = np.empty(len(ids))

    batch = max(1, min(8192, 1_000_000 // (k + 1)))

    for start in range(0, len(ids), batch):

        target = ids[start:start + batch]

        d, j = tree.query(r[target], k=k + 1)

        neighbour_ids = sources[j]

        other = neighbour_ids != target[:, None]

        take = other & (np.cumsum(other, axis=1) <= k)

        radius = np.max(np.where(take, d, 0), axis=1)

        enclosed = np.sum(np.where(take, m[neighbour_ids], 0), axis=1)

        volume = (4 * np.pi / 3) * radius**3

        density[start:start + len(target)] = np.divide(
            enclosed,
            volume,
            out=np.full(len(target), np.nan),
            where=volume > 0
        )

    return density

