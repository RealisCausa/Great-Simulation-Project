import numpy as np
from numba import njit


def _selection(data, indices):
    
    ids = np.asarray(indices)

    if (ids.ndim != 1 or ids.size == 0 or ids.dtype.kind not in "iu"):
        raise ValueError("Select a nonempty one-dimensional integer array")

    if np.any(ids < 0) or np.any(ids >= data.N):
        raise ValueError("Invalid particle index")
    
    return np.unique(ids).astype(np.int64)

@njit(nogil=True)
def _selected_potential(r, m, ids, G, epsilon):

    F, N, _ = r.shape

    result = np.zeros(F)

    eps2 = epsilon**2

    for f in range(F):

        for i in ids:

            if m[i] == 0:
                continue
            for j in range(N):

                if i == j or m[j]==0:
                    continue
                
                dx = r[f, i, 0] - r[f, j, 0]
                dy = r[f, i, 1] - r[f, j, 1]
                dz = r[f, i, 2] - r[f, j, 2]

                q = dx**2 + dy**2 + dz**2 + eps2

                if q == 0:
                    raise ValueError("Coincident massive particles without softening")

                result[f] -= (0.5 * G * m[i] * m[j] / np.sqrt(q))

    return result

def selected_potential(data, indices, G=None, epsilon=None):

    ids = _selection(data, indices)

    if G is None:
        G = data.metadata.get("G")

    if epsilon is None:
        epsilon = data.metadata.get("epsilon")

    if G is None or epsilon is None:
        raise ValueError("Need recorded G and epsilon (or explicit code-unit values)")
    
    G, epsilon = float(G), float(epsilon)

    if (not np.isfinite(G) or G <= 0 or not np.isfinite(epsilon) or epsilon < 0):
        raise ValueError("Invalid G or softening")

    
    return _selected_potential(data.r, data.m, ids, G, epsilon)

def particle_diagnostics(data, indices, potential=False, G=None, epsilon=None):

    ids = _selection(data, indices)

    m = data.m[ids]

    M = m.sum()

    F = data.N_frames

    result = {
        "mass": np.full(F, M)
    }

    if M > 0:

        result["center_of_mass"] = np.empty((F, 3))

    if data.v is not None:

        result["kinetic_energy"] = np.empty(F)

        result["linear_momentum"] = np.empty((F, 3))

        result["angular_momentum"] = np.empty((F, 3))

        if M > 0:

            result["center_of_mass_velocity"] = np.empty((F, 3))

            result["internal_kinetic_energy"] = np.empty(F)

    for f in range(F):

        r = data.r[f, ids]

        if M > 0:

            result["center_of_mass"][f] = m @ r / M

        if data.v is not None:

            v = data.v[f, ids]

            momentum = m[:, None] * v

            P = momentum.sum(axis=0)

            result["linear_momentum"][f] = P

            result["angular_momentum"][f] = np.cross(r, momentum).sum(axis=0)

            result["kinetic_energy"][f] = (0.5 * np.sum(momentum * v))

            if M > 0:

                V = P / M

                result["center_of_mass_velocity"][f] = V

                result["internal_kinetic_energy"][f] = (0.5 * np.sum(m[:, None] * (v - V)**2))

    if potential:

        result["potential_energy"] = selected_potential(data, ids, G, epsilon)

        if "kinetic_energy" in result:

            result["total_energy"] = (result["kinetic_energy"] + result["potential_energy"])

    return result

