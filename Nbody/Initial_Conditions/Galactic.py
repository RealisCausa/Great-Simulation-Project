import numpy as np

from scipy.special import ive, kve

from Nbody.Core.Particles import Particles
from Nbody.Initial_Conditions.Distribution import exp_stellar_disk
from Nbody.Initial_Conditions.Stellar import plummer_equi


def disk_circular_velocity(R, M_d, R_d, G=1.0):

    R = np.asarray(R, dtype=np.float64)

    y = R / (2 * R_d)

    v2 = np.zeros_like(y)

    mask = y > 0

    x = y[mask]

    bessel = (ive(0, x) * kve(0, x) - ive(1, x) * kve(1, x))

    v2[mask] = (2 * G * M_d / R_d * x**2 * bessel)

    return np.sqrt(np.maximum(v2, 0))


def halo_circ_vel(R, M_h, a_h, G=1.0):

    return np.sqrt(G * M_h * R**2 / (R**2 + a_h**2)**1.5)

def galactic_rotation_curve(R, M_d, R_d, M_h, a_h, G=1.0):

    v_disk = disk_circular_velocity(R, M_d, R_d, G)

    v_halo = halo_circ_vel(R, M_h, a_h, G)

    return np.sqrt(v_disk**2 + v_halo**2)


def disk_galaxy(N_disk=5000, N_halo=10000, M_disk=0.2, M_halo=0.8, R_d=1.0, h_z=0.05, a_halo=5.0, dispersion=0.1, G=1.0, seed=None):

    if N_disk < 1 or N_halo < 0:
        raise ValueError("Invalid particle counts")
    
    if M_disk <= 0 or M_halo < 0:
        raise ValueError("Invalid component masses")

    if (N_halo == 0) != (M_halo == 0):
        raise ValueError("Halo mass and particle count must be consistent")
    
    if R_d <= 0 or a_halo <= 0 or h_z < 0:
        raise ValueError("Invalid scale length")
    
    if dispersion < 0 or G <= 0:
        raise ValueError("Invalid physical parameters")

    
    rng = np.random.default_rng(seed)

    r_disk = exp_stellar_disk(N_disk, R_d=R_d, h_z=h_z, seed=rng)

    R = np.linalg.norm(r_disk[:, :2], axis=1)

    phi = np.arctan2(r_disk[:, 1], r_disk[:, 0])

    v_c = galactic_rotation_curve(R, M_d=M_disk, R_d=R_d, M_h=M_halo, a_h=a_halo, G=G)

    sigma = dispersion * v_c

    v_R = rng.normal(0, sigma)

    v_phi = v_c + rng.normal(0, 0.7 * sigma)

    v_z = rng.normal(0, 0.5 * sigma)

    v_disk = np.column_stack((

        v_R * np.cos(phi) - v_phi * np.sin(phi),

        v_R * np.sin(phi) + v_phi * np.cos(phi),

        v_z
    ))

    m_disk = np.full(N_disk, M_disk / N_disk)

    labels = np.full(N_disk, "Disk")



    if N_halo > 0:

        halo = plummer_equi(N_halo, a_halo, M_halo, G, False, rng)

        r = np.concatenate((r_disk, halo.r))

        v = np.concatenate((v_disk, halo.v))

        m = np.concatenate((m_disk, halo.m))

        labels = np.concatenate((labels, np.full(N_halo, "Halo")))

    else:
        r = r_disk
        v = v_disk
        m = m_disk
    
    r -= np.average(r, weights=m, axis=0)
    v -=np.average(v, weights=m, axis=0)

    return Particles(r, v, m), labels

