import numpy as np

from numba import njit, prange

from Nbody.Spatial.Flat_Octree import FlatOctree
from Nbody.Spatial.Linear_Octree import LinearOctree
from Nbody.Gravity.Barnes_Hut import BarnesHutGravity


@njit(cache=True)
def _traverse_flat(i, r, m, mass, com, centre, size, children, leaf_start, leaf_count, particle_indices, stack_capacity, G, theta2, epsilon2):

    xi, yi, zi = r[i]

    ax = 0.0
    ay = 0.0
    az = 0.0

    # -----------------------------------
    # 1. Initialise the traversal stack
    # -----------------------------------

    stack = np.empty(
        stack_capacity,
        dtype=np.int64
    )

    contains = np.empty(
        stack_capacity,
        dtype=np.bool_
    )

    stack[0] = 0
    contains[0] = True

    top = 1

    while top > 0:

        top -= 1

        k = stack[top]
        has_target = contains[top]

        # -----------------------------------
        # 2. Skip massless nodes
        # -----------------------------------

        if mass[k] == 0:
            continue

        # -----------------------------------
        # 3. Leaf interactions
        # -----------------------------------

        start = leaf_start[k]

        if start >= 0:

            for p in range(start, start + leaf_count[k]):

                j = particle_indices[p]

                if j == i or m[j] == 0:
                    continue

                dx = r[j, 0] - xi
                dy = r[j, 1] - yi
                dz = r[j, 2] - zi

                d2 = dx*dx + dy*dy + dz*dz + epsilon2

                if d2 == 0:
                    return np.nan, np.nan, np.nan

                factor = G * m[j] / (d2 * np.sqrt(d2))

                ax += factor * dx
                ay += factor * dy
                az += factor * dz

            continue

        # -----------------------------------
        # 4. Barnes-Hut opening criterion
        # -----------------------------------

        dx = com[k, 0] - xi
        dy = com[k, 1] - yi
        dz = com[k, 2] - zi

        d2 = dx*dx + dy*dy + dz*dz

        if not has_target and size[k]*size[k] < theta2*d2:

            q = d2 + epsilon2

            factor = G * mass[k] / (q * np.sqrt(q))

            ax += factor * dx
            ay += factor * dy
            az += factor * dz

            continue

        # -----------------------------------
        # 5. Determine the target octant
        # -----------------------------------

        target_octant = -1

        if has_target:

            target_octant = (
                int(xi >= centre[k, 0])
                + 2 * int(yi >= centre[k, 1])
                + 4 * int(zi >= centre[k, 2])
            )

        # -----------------------------------
        # 6. Open the node
        # -----------------------------------

        for octant in range(8):

            child = children[k, octant]

            if child >= 0:

                stack[top] = child

                contains[top] = (
                    has_target
                    and octant == target_octant
                )

                top += 1

    return ax, ay, az


@njit(cache=True)
def _calculate_serial(
    r, m,
    mass, com, centre, size,
    children, leaf_start, leaf_count,
    particle_indices, stack_capacity,
    G, theta2, epsilon2):

    accelerations = np.empty_like(r)

    for i in range(len(m)):

        ax, ay, az = _traverse_flat(
            i, r, m,
            mass, com, centre, size,
            children, leaf_start, leaf_count,
            particle_indices, stack_capacity,
            G, theta2, epsilon2
        )

        accelerations[i, 0] = ax
        accelerations[i, 1] = ay
        accelerations[i, 2] = az

    return accelerations


@njit(cache=True, parallel=True)
def _calculate_parallel(
    r, m,
    mass, com, centre, size,
    children, leaf_start, leaf_count,
    particle_indices, stack_capacity,
    G, theta2, epsilon2):

    accelerations = np.empty_like(r)

    for i in prange(len(m)):

        ax, ay, az = _traverse_flat(
            i, r, m,
            mass, com, centre, size,
            children, leaf_start, leaf_count,
            particle_indices, stack_capacity,
            G, theta2, epsilon2
        )

        accelerations[i, 0] = ax
        accelerations[i, 1] = ay
        accelerations[i, 2] = az

    return accelerations

class BarnesHutNumba(BarnesHutGravity):

    def __init__(
        self,
        G=1.0,
        theta=0.5,
        epsilon=0.0,
        leaf_capacity=8,
        max_depth=32,
        parallel=True):

        super().__init__(
            G=G,
            theta=theta,
            epsilon=epsilon,
            leaf_capacity=leaf_capacity,
            max_depth=max_depth
        )

        self.parallel = parallel

    def calculate_tree(self, tree):

        flat = FlatOctree(tree)

        return self.calculate_flat(flat)

    def calculate_flat(self, flat):

        particles = flat.particles

        if self.parallel:
            solver = _calculate_parallel
        else:
            solver = _calculate_serial

        accelerations = solver(
            particles.r,
            particles.m,
            flat.mass,
            flat.com,
            flat.centre,
            flat.size,
            flat.children,
            flat.leaf_start,
            flat.leaf_count,
            flat.particle_indices,
            flat.stack_capacity,
            float(self.G),
            float(self.theta**2),
            float(self.epsilon**2)
        )

        if not np.isfinite(accelerations).all():

            raise FloatingPointError(
                "Non-finite gravitational acceleration. "
                "Check for coincident particles or numerical overflow."
            )

        return accelerations

class BarnesHutLinear(BarnesHutNumba):

    def __init__(
        self,
        G=1.0,
        theta=0.5,
        epsilon=0.0,
        leaf_capacity=8,
        max_depth=21,
        parallel=True
    ):

        super().__init__(
            G=G,
            theta=theta,
            epsilon=epsilon,
            leaf_capacity=leaf_capacity,
            max_depth=max_depth,
            parallel=parallel
        )

    def calculate(self, particles):

        tree = LinearOctree(
            particles,
            leaf_capacity=self.leaf_capacity,
            max_depth=self.max_depth
        )

        return self.calculate_flat(tree)