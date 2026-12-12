import numpy as np
from numba import njit

from Nbody.Spatial.Morton import *


@njit(cache=True)
def _octant_end(keys, start, end, shift, octant):

    lo = start
    hi = end

    while lo < hi:

        mid = (lo + hi) // 2

        digit = (keys[mid] >> shift) & 7

        if digit <= octant:

            lo = mid + 1

        else:

            hi = mid

    return lo

@njit(cache=True)
def _build_topology(keys, leaf_capacity, max_depth):

    N = len(keys)

    records = np.empty(
        (max(1, N), 5),
        dtype=np.int64
    )

    # Root node
    records[0, 0] = 0
    records[0, 1] = N
    records[0, 2] = 0
    records[0, 3] = -1
    records[0, 4] = -1

    used = 1
    k = 0

    while k < used:

        start, end, depth, parent, octant = records[k]

        count = end - start

        # Subdivide if necessary
        if count > leaf_capacity and depth < max_depth:

            shift = 3 * (max_depth - depth - 1)

            p = start

            while p < end:

                # Identify the next occupied octant
                child_octant = (keys[p] >> shift) & 7

                # Find the end of its interval
                q = _octant_end(
                    keys,
                    p,
                    end,
                    shift,
                    child_octant
                )

                # Increase storage if necessary
                if used == len(records):

                    bigger = np.empty(
                        (2 * len(records), 5),
                        dtype=np.int64
                    )

                    bigger[:used] = records[:used]

                    records = bigger

                # Register the child
                records[used, 0] = p
                records[used, 1] = q
                records[used, 2] = depth + 1
                records[used, 3] = k
                records[used, 4] = child_octant

                used += 1

                # Proceed to the next occupied octant
                p = q

        k += 1

    return records[:used].copy()


@njit(cache=True)
def _build_arrays(records, order, r, m, root_center, root_size):

    K = len(records)

    # Allocate numerical tree arrays
    mass = np.zeros(K)

    com = np.zeros((K, 3))

    center = np.empty((K, 3))

    size = np.empty(K)

    children = np.full(
        (K, 8), -1, dtype=np.int64
    )

    leaf_start = np.full(
        K, -1, dtype=np.int64
    )

    leaf_count = np.zeros(
        K, dtype=np.int64
    )

    # -----------------------------------
    # 1. Root geometry
    # -----------------------------------

    center[0] = root_center
    size[0] = root_size

    # -----------------------------------
    # 2. Child geometry and connections
    # -----------------------------------

    for k in range(1, K):

        parent = records[k, 3]
        octant = records[k, 4]

        children[parent, octant] = k

        size[k] = size[parent] / 2

        offset = size[parent] / 4

        for axis in range(3):

            bit = (octant >> axis) & 1

            center[k, axis] = (
                center[parent, axis]
                + (2*bit - 1) * offset
            )

    # -----------------------------------
    # 3. Bottom-up mass aggregation
    # -----------------------------------

    for k in range(K - 1, -1, -1):

        start, end, depth, parent, octant = records[k]

        total = 0.0

        wx = 0.0
        wy = 0.0
        wz = 0.0

        is_leaf = True

        # Aggregate child properties
        for o in range(8):

            child = children[k, o]

            if child >= 0:

                is_leaf = False

                mc = mass[child]

                total += mc

                wx += mc * com[child, 0]
                wy += mc * com[child, 1]
                wz += mc * com[child, 2]

        # Calculate leaf properties
        if is_leaf:

            leaf_start[k] = start
            leaf_count[k] = end - start

            for p in range(start, end):

                j = order[p]

                mj = m[j]

                total += mj

                wx += mj * r[j, 0]
                wy += mj * r[j, 1]
                wz += mj * r[j, 2]

        mass[k] = total

        # Final centre of mass
        if total > 0:

            com[k, 0] = wx / total
            com[k, 1] = wy / total
            com[k, 2] = wz / total

        else:

            com[k] = center[k]

    return (
        mass,
        com,
        center,
        size,
        children,
        leaf_start,
        leaf_count
    )


class LinearOctree:

    def __init__(self, particles, leaf_capacity=8, max_depth=21):

        if (particles.N == 0
            or leaf_capacity < 1
            or not 0 <= max_depth <= 21):
            raise ValueError("Invalid tree parameters")

        self.particles = particles

        # -----------------------------------
        # 1. Root domain
        # -----------------------------------

        center, size = root_domain(particles.r)

        # -----------------------------------
        # 2. Generate Morton keys
        # -----------------------------------

        keys = morton_keys(particles.r, center, size, max_depth)

        # -----------------------------------
        # 3. Sort particles spatially
        # -----------------------------------

        order = np.argsort(
            keys,
            kind="stable"
        )

        self.particle_indices = order.astype(np.int64, copy=False)

        self.keys = keys[order]

        # -----------------------------------
        # 4. Build the tree topology
        # -----------------------------------

        records = _build_topology(self.keys, leaf_capacity, max_depth)

        # -----------------------------------
        # 5. Generate numerical tree arrays
        # -----------------------------------

        (
            self.mass,
            self.com,
            self.centre,
            self.size,
            self.children,
            self.leaf_start,
            self.leaf_count
        ) = _build_arrays(
            records,
            self.particle_indices,
            particles.r,
            particles.m,
            center,
            size
        )

        self.max_depth = int(records[:, 2].max())

        self.stack_capacity = 1 + 7 * self.max_depth

    @property
    def N_nodes(self):

        return len(self.mass)