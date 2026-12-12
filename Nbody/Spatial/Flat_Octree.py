from numpy import dtype
import numpy as np


class FlatOctree:

    def __init__(self, tree):

        self.particles = tree.particles

        nodes = list(tree.iter_nodes())

        K = len(nodes)
        N = self.particles.N

        node_ids = {
            id(node):i for i, node in enumerate(nodes)
        }


        self.mass = np.empty(K, dtype=np.float64)
        self.size = np.empty(K, dtype=np.float64)


        self.com = np.empty((K, 3), dtype=np.float64)
        self.centre = np.empty((K, 3), dtype=np.float64)

        self.children = np.full((K, 8), -1, dtype=np.int64)

        self.leaf_start = np.full(K, -1, dtype=np.int64)

        self.leaf_count = np.zeros(K, dtype=np.int64)

        self.particle_indices = np.empty(N, dtype=np.int64)



        cursor = 0

        for i, node in enumerate(nodes):

            self.mass[i] = node.mass
            self.size[i] = node.size
            self.com[i] = node.com
            self.centre[i] = node.centre

            if node.is_leaf:
                count = len(node.indices)

                self.leaf_start[i] = cursor
                self.leaf_count[i] = count

                self.particle_indices[cursor:cursor + count] = node.indices

                cursor += count
            else:

                for k, child in enumerate(node.children):

                    if child is not None:

                        self.children[i, k] = (node_ids[id(child)])

        if cursor != N:
            raise ValueError("Incorrect number of leaf particle indices")
        
        self.max_depth = max(node.depth for node in nodes)

        self.stack_capacity = 1 + 7 * self.max_depth

    @property
    def N_nodes(self):
        return len(self.mass)