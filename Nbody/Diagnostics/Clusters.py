import numpy as np
from numba import njit

from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from Nbody.Core.Particles import Particles
from Nbody.Gravity.Potential import specific_potential, tree_potential, specific_potential_selected


def friends_of_friends(r, linking_length, min_particles=20):

    r = np.asarray(r, dtype=float)

    if r.ndim != 2 or r.shape[1] != 3:
        raise ValueError("Invalid particle positions")
    
    if not np.isfinite(r).all():
        raise ValueError("Nonfinite particle positions")
    
    if not np.isfinite(linking_length) or linking_length <= 0:
        raise ValueError("Invalid linking length")
    
    if not isinstance(min_particles, int) or min_particles < 1:
        raise ValueError("Invalid minimum particle count")

    N = len(r)

    if N == 0:
        return np.empty(0, dtype=int)
    
    tree = cKDTree(r)

    pairs = tree.query_pairs(linking_length, output_type="ndarray")

    graph = coo_matrix((np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])), shape=(N, N)).tocsr()

    n_groups, labels = connected_components(graph, directed=False)

    counts = np.bincount(labels, minlength=n_groups)

    keep = np.flatnonzero(counts >= min_particles)

    keep = keep[np.argsort(-counts[keep], kind="stable")]

    remap = np.full(n_groups, -1, dtype=int)

    remap[keep] = np.arange(len(keep))

    return remap[labels]


def lagrangian_radii(r, m, fractions=(0.1, 0.5, 0.9), center=None):

    r = np.asarray(r, dtype=float)

    m = np.asarray(m, dtype=float)

    fractions = np.asarray(fractions, dtype=float)

    if r.ndim != 2 or r.shape[1] != 3 or m.shape != (len(r),):
        raise ValueError("Invalid positions or mass")
    
    if not np.isfinite(r).all() or not np.isfinite(m).all() or np.any(m < 0) or m.sum() <= 0:
        raise ValueError("Invalid positions or masses")
    
    if fractions.ndim != 1 or not np.isfinite(fractions).all() or np.any(fractions <= 0) or np.any(fractions > 1):
        raise ValueError("Fractions must lie in (0, 1)")
    

    if center is None:
        center = m @ r / m.sum()
    
    center = np.asarray(center, dtype=float)

    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("Invalid center")
    
    positive = m > 0

    radii = np.linalg.norm(r[positive] - center, axis=1)

    masses = m[positive]

    order = np.argsort(radii)

    cumulative = np.cumsum(masses[order])

    cumulative /= cumulative[-1]

    indices = np.searchsorted(cumulative, fractions, side="left")

    return radii[order][indices]

def clusters_properties(r, m, cluster_ids, v=None, fractions=(0.1, 0.5, 0.9)):

    r = np.asarray(r, dtype=float)

    m = np.asarray(m, dtype=float)

    cluster_ids = np.asarray(cluster_ids)

    N = len(r)

    if r.shape != (N, 3) or m.shape != (N,) or cluster_ids.shape != (N,):

        raise ValueError("Incompatible array shapes")

    if (not np.isfinite(r).all() or not np.isfinite(m).all() or np.any(m < 0)):

        raise ValueError("Invalid positions or masses")

    if (cluster_ids.dtype.kind not in "iu" or np.any(cluster_ids < -1)):

        raise ValueError("Invalid cluster IDs")
    
    if v is not None:

        v = np.asarray(v, dtype=float)

        if v.shape != r.shape or not np.isfinite(v).all():
            raise ValueError("Invalid velocities")
        
    fractions = np.asarray(fractions, dtype=float)

    result = {}

    for cid in np.unique(cluster_ids[cluster_ids >= 0]):

        ids = np.flatnonzero(cluster_ids == cid)

        ri = r[ids]

        mi = m[ids]

        M = mi.sum()

        if M <= 0:
            raise ValueError(f"Cluster {cid} has zero mass")
        
        R = mi @ ri / N

        dr = ri - R

        radii = lagrangian_radii(ri, mi, np.r_[fractions, 0.5], center=R)

        info = {
            "count": len(ids),
            "mass": M,
            "center_of_mass": R,
            "mass_fractions": fractions.copy(),
            "lagrangian_radii": radii[::-1],
            "half_mass_radius": radii[-1]
        }

        if v is not None:

            vi = v[ids]

            V = mi @ vi / M

            dv = vi - V

            variance = mi @ (dv**2) / M

            info.update({

                "center_of_mass_velocity": V,

                "velocity_dispersion_xyz": np.sqrt(variance),

                "velocity_dispersion_3d": np.sqrt(variance.sum()),

                "velocity_dispersion_1d": np.sqrt(variance.mean()),

                "internal_kinetic_energy": (0.5 * M * variance.sum()),

                "internal_angular_momentum": np.cross(dr, mi[:, None]* dv).sum(axis=0)
            })

        result[int(cid)] = info
    
    return result

def unbind_cluster(r, v, m, G=1., epsilon=0., min_particles=20, method="exact", theta=0.3, eta=0.05):

    r = np.asarray(r, dtype=float)

    v = np.asarray(v, dtype=float)

    m = np.asarray(m, dtype=float)

    N = len(m)

    if r.shape != (N, 3) or v.shape != (N, 3):
        raise ValueError("Invalid array shapes")

    if (not np.isfinite(r).all() or not np.isfinite(v).all() or not np.isfinite(m).all() or np.any(m < 0)):

        raise ValueError("Invalid particle properties")

    if (not np.isfinite(G) or G <= 0 or not np.isfinite(epsilon) or epsilon < 0):

        raise ValueError("Invalid gravity parameters")

    if min_particles < 1:

        raise ValueError("Invalid minimum particle count")
    
    ids = np.arange(N)

    while len(ids) >= min_particles:

        ri = r[ids]

        vi = v[ids]

        mi = m[ids]

        M = mi.sum()

        if M <= 0:
            break

        energy = binding_energies(ri, vi, mi, G, epsilon, method, theta, eta)

        bound = energy < 0

        if np.all(bound):
            return ids
        
        ids = ids[bound]
    
    return ids


def unbind_clusters(r, v, m, clusters_id, G=1., epsilon=0., min_particles=20, method="exact", theta=0.3, eta=0.05):

    clusters_id = np.asarray(clusters_id)

    result = np.full(len(clusters_id), -1, dtype=np.int64)

    groups = np.unique(clusters_id[clusters_id >= 0])
    

    for cid in groups:
        ids = np.flatnonzero(clusters_id == cid)

        bound = unbind_cluster(r[ids], v[ids], m[ids], G, epsilon, min_particles, method, theta, eta)

        result[ids[bound]] = cid
    
    return result

def binding_energies(r, v, m, G=1., epsilon=0., method="exact", theta=0.3, eta=0.05, return_info=False):

    r = np.asarray(r, dtype=float)

    v = np.asarray(v, dtype=float)

    m = np.asarray(m, dtype=float)

    if (m.ndim != 1 or r.shape != (len(m), 3) or v.shape != r.shape):

        raise ValueError("Invalid array shapes")

    if (not np.isfinite(r).all() or not np.isfinite(v).all() or not np.isfinite(m).all() or np.any(m < 0)):

        raise ValueError("Invalid particle properties")

    if (not np.isfinite(G) or G <= 0 or not np.isfinite(epsilon) or epsilon < 0):

        raise ValueError("Invalid gravity parameters")

    if method not in ("exact", "tree", "hybrid"):

        raise ValueError("Unknown potential method")

    if not np.isfinite(eta) or eta < 0:

        raise ValueError("Invalid hybrid tolerance")

    M = m.sum()

    if M <= 0:

        raise ValueError("Total mass must be positive")
    
    V = m @ v / M

    kinetic = 1/2 * np.sum((v - V)**2, axis=1)

    n_refined = 0

    if method == "exact":

        phi = specific_potential(r, m, G, epsilon)

    else:
        P = Particles(r, v, m)

        phi = tree_potential(P, G, theta, epsilon)


    energy = kinetic + phi

    if method == "hybrid":

        uncertain = np.flatnonzero(np.abs(energy) <= eta * np.abs(phi))

        n_refined = len(uncertain)

        if n_refined > 0:
            phi[uncertain] = specific_potential_selected(r, m, uncertain, G, epsilon)

            energy[uncertain] = kinetic[uncertain] + phi[uncertain]

    
    if not np.isfinite(energy).all():
        raise ValueError("Nonfinite binding energies")

    if return_info:
        return energy, n_refined
    
    return energy
