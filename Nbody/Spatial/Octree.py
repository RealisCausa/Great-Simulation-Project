import numpy as np

class OctreeNode:
    def __init__(self, centre, size, depth):

        # Geometrical properties
        self.centre = centre
        self.size = size
        self.depth = depth

        # Tree properties
        self.children = [None] * 8
        self.indices = None
        self.count = 0

        # Physical properties
        self.mass = 0.0
        self.com = centre.copy()

    @property
    def is_leaf(self):
        return self.indices is not None


def get_octants(positions, centre):

    bits = (positions >= centre).astype(np.intp)

    return bits @ np.array([1, 2, 4])


class Octree:

    def __init__(self, particles, leaf_capacity=8, max_depth=12):

        self.particles = particles
        self.leaf_capacity = leaf_capacity
        self.max_depth = max_depth

        if leaf_capacity < 1 or max_depth < 0:
            raise ValueError("Invalid tree parameters")
        
        if particles.N == 0:
            raise ValueError("Cannot build an empty tree")
        
        # Root domain
        r = particles.r

        lower = r.min(axis=0)
        upper = r.max(axis=0)

        centre = lower + (upper - lower)/2

        size = float(2 * np.max(np.abs(r - centre)))

        if size == 0:
            size = 1.0
        
        size = np.nextafter(size, np.inf)

        # Tree
        indices = np.arange(particles.N)

        self.root = self._build(indices, centre, size, depth=0)

    def _build(self, indices, centre, size, depth):

        node = OctreeNode(centre, size, depth)
        node.count = len(indices)

        if (node.count <= self.leaf_capacity or depth >= self.max_depth):
            node.indices = indices

            masses = self.particles.m[indices]
            positions = self.particles.r[indices]

            node.mass = masses.sum()

            if node.mass > 0:
                node.com = (masses @ positions) / node.mass
            
            return node
        
        positions = self.particles.r[indices]

        octants = get_octants(positions, centre)

        for k in range(8):
            child_indices = indices[octants == k]

            if len(child_indices) == 0:
                continue

            bits = np.array([
                k & 1, 
                (k >> 1) & 1, 
                (k >> 2) & 1
                ])
            
            child_centre = centre + (2 * bits - 1) * size / 4

            child = self._build(child_indices, child_centre, size / 2, depth + 1)

            node.children[k] = child

        weighted_com = np.zeros(3)

        for child in node.children:

            if child is None:
                continue

            node.mass += child.mass

            weighted_com += child.mass * child.com

        if node.mass > 0:
            node.com = weighted_com / node.mass

        return node
    
    def iter_nodes(self):

        stack = [self.root]

        while stack:

            node = stack.pop()

            yield node

            for child in node.children:

                if child is not None:
                    stack.append(child)

