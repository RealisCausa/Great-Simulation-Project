import numpy as np

from Nbody.Gravity.Base import GravitySolver
from Nbody.Spatial.Octree import Octree

class BarnesHutGravity(GravitySolver):

    def __init__(self, G=1.0, theta=0.5, epsilon=0.0, leaf_capacity=8, max_depth=32):

        if not np.isfinite(theta) or theta < 0:
            raise ValueError("Invalid opening parameter")

        if not np.isfinite(epsilon) or epsilon < 0:
            raise ValueError("Invalid softening length")

        self.G = G
        self.theta = theta
        self.epsilon = epsilon

        self.leaf_capacity = leaf_capacity
        self.max_depth = max_depth


    def calculate(self, particles):

        tree = Octree(particles, leaf_capacity=self.leaf_capacity, max_depth=self.max_depth)

        return self.calculate_tree(tree)

    def calculate_tree(self, tree):
        particles = tree.particles

        accelerations = np.zeros_like(particles.r)

        for i in range(particles.N):

            accelerations[i] = self._traverse(tree, i)
    
        return accelerations

    def _leaf_acceleration(self, node, particles, i):

        indices = node.indices

        indices = indices[(indices != i) & (particles.m[indices] > 0)]

        if len(indices) == 0:
            return np.zeros(3)
        
        dr = particles.r[indices] - particles.r[i]

        d2 = np.sum(dr**2, axis=1)

        d2 += self.epsilon**2

        if np.any(d2 == 0):
            raise ZeroDivisionError("Coincident particles without softening. AKA, particles at the same place...")
        
        factors = particles.m[indices] / (d2 * np.sqrt(d2))

        return self.G * (factors @ dr)
    
    def _traverse(self, tree, i):

        particles = tree.particles

        ri = particles.r[i]

        a = np.zeros(3)

        theta2 = self.theta**2
        epsilon2 = self.epsilon**2

        stack = [(tree.root, True)]

        while stack:

            node, contains_target = stack.pop()

            if node.mass == 0:
                continue

            if node.is_leaf:

                a += self._leaf_acceleration(node, particles, i)

                continue

            dr = node.com - ri

            d2 = np.dot(dr, dr)

            if (not contains_target and node.size**2 < theta2 * d2):

                softened_d2 = d2 + epsilon2

                a += (self.G * node.mass * dr / (softened_d2 * np.sqrt(softened_d2)))

                continue
            
            if contains_target:

                k_target = (int(ri[0] >= node.centre[0]) + 2 * int(ri[1] >= node.centre[1]) + 4 * int(ri[2] >= node.centre[2]))
            
            else:
                k_target = -1
            
            for k, child in enumerate(node.children):

                if child is not None:
                    stack.append((child, contains_target and k == k_target))
        
        return a