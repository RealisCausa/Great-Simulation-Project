import numpy as np

from numba import njit

def total_mass(particles):
    return particles.m.sum()

def kinetic_energy(particles):

    v2 = np.sum(particles.v**2, axis=1)

    return 0.5 * np.sum(particles.m * v2)


def linear_momentum(particles):

    return particles.m @ particles.v

def angular_momentum(particles):

    angular = np.cross(particles.r, particles.v)

    return particles.m @ angular


def COM(particles):

    return (particles.m @ particles.r / total_mass(particles))

def COM_v(particles):

    return (linear_momentum(particles) / total_mass(particles))



def internal_kinetic(particles):

    v_com = COM_v(particles)

    dv = particles.v - v_com

    v2 = np.sum(dv**2, axis=1)

    return 0.5 * np.sum(particles.m * v2)

@njit(cache=True)
def _gravitational_terms(r, m, G, epsilon):

    N = len(m)

    U = 0.0
    W = 0.0

    epsilon2 = epsilon**2

    for i in range(N):

        if m[i] == 0:
            continue

        for j in range(i + 1, N):

            if m[j] == 0:
                continue

            dx = r[j, 0] - r[i, 0]
            dy = r[j, 1] - r[i, 1]
            dz = r[j, 2] - r[i, 2]

            d2 = dx*dx + dy*dy + dz*dz

            q = d2 + epsilon2

            if q == 0:
                raise ZeroDivisionError(
                    "Coincident particles without softening"
                )

            pair_energy = -G * m[i] * m[j] / np.sqrt(q)

            U += pair_energy

            W += pair_energy * d2 / q

    return U, W


def conservation(particles, G=1.0, epsilon=0.0):

    M = total_mass(particles)

    if M <= 0:
        raise ValueError("Total mass must be positive")

    K = kinetic_energy(particles)

    K_internal = internal_kinetic(particles)

    U, W = _gravitational_terms(
        particles.r,
        particles.m,
        G,
        epsilon)

    E = K + U

    Q = (2 * K_internal / abs(W)if W != 0 else np.nan)

    return {
        "mass": M,
        "kinetic_energy": K,
        "internal_kinetic_energy": K_internal,
        "potential_energy": U,
        "total_energy": E,
        "linear_momentum": linear_momentum(particles),
        "angular_momentum": angular_momentum(particles),
        "center_of_mass": COM(particles),
        "center_of_mass_velocity": COM_v(particles),
        "virial_term": W,
        "virial_ratio": Q
    }

def record_diagnostics(simulation):

    diag = conservation(
        simulation.particles,
        G=simulation.gravity.G,
        epsilon=simulation.gravity.epsilon
    )

    diag["time"] = simulation.time

    return diag