import numpy as np

from Nbody.Core.Particles import Particles

from Nbody.Initial_Conditions.Distribution import (plummer_sphere, _random_direction)



def plummer_velocities(r, a=1.0, M=1.0, G=1.0, seed=None):

    rng = np.random.default_rng(seed)

    N = len(r)

    radius = np.linalg.norm(r, axis=1)

    v_esc = np.sqrt(2*G*M/np.sqrt(radius**2 + a**2))

    q = np.sqrt(rng.beta(1.5, 4.5, size=N))

    speed = q * v_esc

    directions = _random_direction(N, rng)

    v = speed[:, None] * directions

    return v

def plummer_equi(N, a=1.0, M=1.0, G=1.0, recenter=True, seed=None):

    if N < 1:
        raise ValueError("N must be positive")

    if not all(np.isfinite(x) and x > 0 for x in (a, M, G)):
        raise ValueError("Invalid Plummer parameters")

    rng = np.random.default_rng(seed)

    r = plummer_sphere(N, a=a, seed=rng)

    v = plummer_velocities(r, a=a, M=M, G=G, seed=rng)

    m = np.full(N, M / N)

    if recenter:

        r -= np.average(r, axis=0, weights=m)

        v -= np.average(v, axis=0, weights=m)

    return Particles(r, v, m)