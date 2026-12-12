import numpy as np
from dataclasses import dataclass

from Nbody.Core.Particles import Particles


@dataclass
class Orbit:

    mass: float
    a: float

    e:float = 0.0
    i:float = 0.0

    Omega: float = 0.0
    omega: float = 0.0

    nu: float = 0.0

    name: str = "Planet"

def _rotation_z(angle):

    c = np.cos(angle)
    s = np.sin(angle)

    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def _rotation_x(angle):

    c = np.cos(angle)
    s = np.sin(angle)

    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def orbital_state(orbit, M_star, G=1.0):

    if orbit.a <= 0 or not 0 <= orbit.e <1:
        raise ValueError("Only bound elliptical orbits supported")
    
    if orbit.mass < 0 or M_star <= 0 or G <= 0:
        raise ValueError("Ivalid masses or gravitational constant")
    
    a = orbit.a
    e = orbit.e
    nu = orbit.nu

    mu = G * (M_star + orbit.mass)

    p = a * (1 - e**2)

    radius = p / (1 + e * np.cos(nu))

    r = radius * np.array([np.cos(nu), np.sin(nu), 0])

    v = np.sqrt(mu / p) * np.array([-np.sin(nu), e + np.cos(nu), 0])

    rotation = _rotation_z(orbit.Omega) @ _rotation_x(orbit.i) @ _rotation_z(orbit.omega)

    return rotation @ r, rotation @ v


def planetary_system(orbits, M_star=1.0, G=1.0, recenter=True):

    if M_star <= 0 or G <= 0:
        raise ValueError("Invalid central star parameters")

    N = len(orbits) + 1

    r = np.zeros((N, 3))
    v = np.zeros((N, 3))

    m = np.zeros(N)
    m[0] = M_star
    

    labels = ["Star"]

    for i, orbit in enumerate(orbits, start=1):
        r[i], v[i] = orbital_state(orbit, M_star, G)

        m[i] = orbit.mass

        labels.append(orbit.name)

    if recenter:

        r -= np.average(r, weights=m, axis=0)
        v -= np.average(v, weights=m, axis=0)

    return Particles(r, v, m), np.asarray(labels)

