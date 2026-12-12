import numpy as np
import csv
import gc


from pathlib import Path
from time import perf_counter

from Nbody.Core.Particles import Particles
from Nbody.Spatial.Octree import Octree

from Nbody.Initial_Conditions.Distribution import *


Distributions = {

    "Uniform cube": lambda N, seed:
        uniform_cube(N, seed=seed),

    "Uniform sphere": lambda N, seed:
        uniform_sphere(N, seed=seed),

    "Gaussian": lambda N, seed:
        gaussian(N, sigma=0.3, seed=seed),

    "Plummer": lambda N, seed:
        plummer_sphere(N, a=0.3, r_max=3, seed=seed),

    "Exponential disk": lambda N, seed:
        exp_stellar_disk(N, R_d=0.3, h_z=0.05, seed=seed),

    "Multiple clusters": lambda N, seed:
        clusters(
            N,
            centres=[[-1, 0, 0], [1, 0, 0]],
            sigma=0.2,
            seed=seed
        )
}


def tree_statistics(tree):
    nodes = list(tree.iter_nodes())

    leaves = [node for node in nodes if node.is_leaf]

    n_nodes = len(nodes)
    n_leaves = len(leaves)
    n_internal = n_nodes - n_leaves

    max_depth = max(node.depth for node in nodes)

    return {
        "nodes": n_nodes,
        "leaves": n_leaves,
        "internal_nodes": n_internal,
        "max_depth": max_depth,
        "root_size": tree.root.size,
        "min_cell_size": tree.root.size / 2**max_depth,
        "mean_leaf_occupancy": np.mean([node.count for node in leaves]),
        "mean_branching_factor": (n_nodes - 1)/n_internal if n_internal > 0 else 0
    }

def benchmark_tree(particles, leaf_capacity=8, max_depth=32, repeats=3):

    times = []

    for _ in range(repeats):
        gc.collect()

        start = perf_counter()

        tree = Octree(particles, leaf_capacity=leaf_capacity, max_depth=max_depth)

        elapsed = perf_counter() - start

        times.append(elapsed)

        stats = tree_statistics(tree)

        del tree
    
    times = np.asarray(times)

    return {
        "N": particles.N,
        "leaf_capacity": leaf_capacity,
        "time": np.median(times),
        "time_mean": np.mean(times),
        "time_std": np.std(times),
        "time_min": np.min(times),
        "time_max": np.max(times),
        **stats
    }

def run_benchmark(particle_counts, leaf_capacities, distribition_names=None, repeats=3, seed=1):

    results = []

    if distribition_names is None:
        distribition_names = list(Distributions)
    
    for name in distribition_names:
        
        generator = Distributions[name]

        for N in particle_counts:
            r = generator(N, seed)
            v = np.zeros_like(r)
            m = np.ones(N) / N

            P = Particles(r, v, m)

            for capacity in leaf_capacities:

                result = benchmark_tree(P, leaf_capacity=capacity, repeats=repeats)

                result["distribution"] = name

                results.append(result)

                print(
                    f"{name:20s} | "
                    f"N = {N:>7,d} | "
                    f"Capacity = {capacity:>2d} | "
                    f"Time = {result['time']:.6f} s | "
                    f"Nodes = {result['nodes']:,}"
                    )
        return results

def save_results(results, filename):

    if not results:
        raise ValueError("No benchmark results")
    
    filename = Path(filename)

    filename.parent.mkdir(parents=True, exist_ok=True)

    with filename.open("w", newline="") as file:

        writer = csv.DictWriter(file, fieldnames=list(results[0]))

        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":

    # Experiment 1: Scaling with N

    scaling = run_benchmark(
        particle_counts=[
            100,
            500,
            1000,
            5000,
            10000,
            50000
        ],
        leaf_capacities=[8],
        repeats=3
    )

    save_results(
        scaling,
        "Outputs/octree_scaling.csv"
    )

    # Experiment 2: Leaf capacity

    capacities = run_benchmark(
        particle_counts=[10000],
        leaf_capacities=[
            1, 2, 4, 8, 16, 32, 64
        ],
        repeats=3
    )

    save_results(
        capacities,
        "Outputs/octree_capacity.csv"
    )