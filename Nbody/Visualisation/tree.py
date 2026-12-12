import numpy as np
import matplotlib.pyplot as plt

from mpl_toolkits.mplot3d.art3d import Line3DCollection

# Coords of unit cube centred at origin
CUBE_Vertices = np.array([
    [-1, -1, -1],
    [1, -1, -1],
    [-1, 1, -1],
    [1, 1, -1],
    [-1, -1, 1],
    [1, -1, 1],
    [-1, 1, 1],
    [1, 1, 1]
], dtype=np.float64) / 2


# Connections between vertices
CUBE_edges = np.array([
    [0, 1], [2, 3], [4, 5], [6, 7],
    [0, 2], [1, 3], [4, 6], [5, 7],
    [0, 4], [1, 5], [2, 6], [3, 7]
])

def cube_edges(centre, size):

    vertices = centre + size * CUBE_Vertices

    return vertices[CUBE_edges]

def select_nodes(tree, mode="leaves", depth=None):

    modes = ("all", "leaves", "depth", "frontier")

    if mode not in modes:
        raise ValueError(f"Unknown mode: {mode}")
    
    if mode in ("depth", "frontier"):
        if depth is None or depth < 0:
            raise ValueError("A non-negative depth is required")

    for node in tree.iter_nodes():

        if mode == "all":
            yield node
        
        elif mode == "leaves":
            if node.is_leaf:
                yield node

        elif mode == "depth":
            if node.depth == depth:
                yield node

        elif mode == "frontier":
            if node.depth == depth:
                yield node

            elif node.is_leaf and node.depth < depth:
                yield node


def plot_octree(tree, mode="leaves", depth=None, show_particles=True, show_com=False, color_by_depth=True, particle_size=2, alpha=0.4, linewidth=0.5, figsize=(10, 10), ax=None):


    nodes = list(select_nodes(tree, mode, depth))

    if not nodes:
        raise ValueError("No nodes match the selection")

    if ax is None:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection="3d")
    else:
        fig = ax.figure

    segments = np.concatenate([cube_edges(node.centre, node.size) for node in nodes], axis=0)

    collection = Line3DCollection(segments, linewidth=linewidth, alpha=alpha)

    if color_by_depth:

        depths = np.repeat([node.depth for node in nodes], 12)

        collection.set_array(depths)
        collection.set_cmap("viridis")
        collection.set_clim(0, max(1, max(node.depth for node in nodes)))

        fig.colorbar(collection, ax=ax, label="Tree Depth", shrink=0.6, pad=0.1)

    else:
        collection.set_color("grey")

    ax.add_collection3d(collection)


    if show_particles:

        r = tree.particles.r

        ax.scatter(r[:, 0], r[:, 1], r[:, 2], s=particle_size, color="royalblue", depthshade=False, label="Particles")

    if show_com:

        com = np.array([node.com for node in nodes if node.mass > 0]).reshape(-1, 3)

        ax.scatter(com[:, 0], com[:, 1], com[:, 2], s=20, color="red", marker="x", depthshade=False, label="Centres of mass")

    centre = tree.root.centre
    half_size = tree.root.size / 2

    ax.set_xlim(centre[0] - half_size, centre[0] + half_size)
    ax.set_ylim(centre[1] - half_size, centre[1] + half_size)
    ax.set_zlim(centre[2] - half_size, centre[2] + half_size)

    ax.set_box_aspect((1, 1, 1))

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    ax.set_title(f"Octree | {mode} | {len(nodes)} nodes")

    if show_particles or show_com:
        ax.legend()

    return fig, ax