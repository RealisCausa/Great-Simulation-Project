import numpy as np

from numba import njit, prange

from Nbody.Spatial.Linear_Octree import LinearOctree


@njit(nogil=True)
def specific_potential(r, m, G=1, epsilon=0.):

    N = len(m)

    phi = np.zeros(N)

    eps2 = epsilon**2

    for i in range(N):
        for j in range(1 + i, N):

            dx = r[i, 0] - r[j, 0]
            dy = r[i, 1] - r[j, 1]
            dz = r[i, 2] - r[j, 2]

            q = dx**2 + dy**2 + dz**2 + eps2

            if q == 0:
                if m[i] == 0 and m[j] == 0:
                    continue
                raise ValueError("Coincident particles without softening")
            
            factor = G / np.sqrt(q)

            phi[i] -= factor * m[j]

            phi[j] -= factor * m[i]


    return phi


@njit(nogil=True)
def _potential_at(i, r, m, mass, com, center, size, children, leaf_start, leaf_count, particle_indices, stack_capacity, G, theta2, eps2):

    nodes = np.empty(stack_capacity, dtype=np.int64)

    contains = np.empty(stack_capacity, dtype=np.bool_)

    nodes[0] = 0

    contains[0] = True

    top = 1
    phi = 0.

    while top > 0:
        top -= 1

        node = nodes[top]

        has_target = contains[top]

        if mass[node] == 0:
            continue
        start = leaf_start[node]

        if start >= 0:
            for k in range(start, start + leaf_count[node]):

                j = particle_indices[k]

                if i == j or m[j] == 0:
                    continue

                dx = r[i, 0] - r[j, 0]
                dy = r[i, 1] - r[j, 1]
                dz = r[i, 2] - r[j, 2]

                q = dx**2 + dy**2 + dz**2 + eps2

                if q == 0:
                    return np.nan
                
                phi -= m[j] / np.sqrt(q)
            
            continue
        
        dx = r[i, 0] - com[node, 0]
        dy = r[i, 1] - com[node, 1]
        dz = r[i, 2] - com[node, 2]

        d2 = dx**2 + dy**2 + dz**2

        if not has_target and size[node]**2 < theta2 * d2:

            phi -= mass[node] / np.sqrt(d2 + eps2)

            continue
        
        octant = 0

        if has_target:
            octant = (
                int(r[i, 0] >= center[node, 0])
                + 2*int(r[i, 1] >= center[node, 1])
                + 4*int(r[i, 2] >= center[node, 2])
            )

        for c in range(8):

            child = children[node, c]

            if child >= 0:
                nodes[top] = child
                contains[top] = has_target and c == octant

                top += 1

    return G * phi

@njit(parallel=True, nogil=True)
def _tree_potentials(r, m, mass, com, center, size, children, leaf_start, leaf_count, particle_indices, stack_capacity, G, theta2, eps2):

    phi = np.empty(len(m))

    for i in prange(len(m)):

        phi[i] = _potential_at(i, r, m, mass, com, center, size, children, leaf_start, leaf_count, particle_indices, stack_capacity, G, theta2, eps2)


    return phi

def tree_potential(particles, G=1., theta=0.3, epsilon=0., leaf_capacity=8, max_depth=21):

    if (
        not np.isfinite(G) or G <= 0
        or not np.isfinite(theta) or theta < 0
        or not np.isfinite(epsilon) or epsilon < 0
    ):

        raise ValueError("Invalid gravity parameters")

    tree = LinearOctree(particles, leaf_capacity=leaf_capacity, max_depth=max_depth)

    phi = _tree_potentials(
        particles.r,
        particles.m,
        tree.mass,
        tree.com,
        tree.centre,
        tree.size,
        tree.children,
        tree.leaf_start,
        tree.leaf_count,
        tree.particle_indices,
        tree.stack_capacity,
        G,
        theta**2,
        epsilon**2
    )

    if not np.isfinite(phi).all():

        raise ValueError("Nonfinite gravitational potential")
    return phi

@njit(parallel=True, nogil=True)
def specific_potential_selected(r, m, ids, G=1., epsilon=0.):

    phi = np.empty(len(ids))

    eps2 = epsilon**2

    for k in prange(len(ids)):

        i = ids[k]

        value = 0.

        for j in range(len(m)):

            if j == i or m[j] == 0:
                continue

            dx = r[i, 0] - r[j, 0]
            dy = r[i, 1] - r[j, 1]
            dz = r[i, 2] - r[j, 2]

            q = dx**2 + dy**2 + dz**2 + eps2
            if q == 0:
                value = np.nan
                break
            value -= m[j] / np.sqrt(q)

        phi[k] = G * value
    
    return phi
