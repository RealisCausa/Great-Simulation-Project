import numpy as np
from numba import njit

def root_domain(r):

    lower = r.min(axis=0)
    upper = r.max(axis=0)

    centre = lower + (upper - lower) / 2

    size = float(2 * np.max(np.abs(r - centre)))

    if size == 0:
        size = 1.0

    return centre, np.nextafter(size, np.inf)


@njit(cache=True)
def morton_keys(r, centre, size, max_depth=21):

    if max_depth < 0 or max_depth > 21:
        raise ValueError("max_depth must be between 0 and 21")

    keys = np.empty(len(r), dtype=np.int64)

    for i in range(len(r)):

        x, y, z = r[i]

        cx, cy, cz = centre

        s = size

        key = 0

        for _ in range(max_depth):

            bx = int(x >= cx)
            by = int(y >= cy)
            bz = int(z >= cz)

            octant = bx + 2*by + 4*bz

            key = (key << 3) | octant
            offset = s / 4

            cx += (2*bx - 1) * offset
            cy += (2*by - 1) * offset
            cz += (2*bz - 1) * offset

            s /= 2
        keys[i] = key
    
    return keys

