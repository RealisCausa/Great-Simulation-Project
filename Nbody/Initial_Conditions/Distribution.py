import numpy as np

def _random_direction(N, rng):

    phi = rng.uniform(0, 2 * np.pi, N)

    cos_theta = rng.uniform(-1, 1,N)
    sin_theta = np.sqrt(1 - cos_theta**2)

    return np.column_stack((sin_theta * np.cos(phi), sin_theta * np.sin(phi), cos_theta))


def uniform_cube(N, size=2.0, centre=(0, 0, 0), seed=None):

    rng = np.random.default_rng(seed)

    r = rng.uniform(- size / 2, size / 2, (N, 3))

    return r + np.asarray(centre)

def uniform_sphere(N, radius=1.0, centre=(0, 0, 0), seed=None):

    rng = np.random.default_rng(seed)

    u = rng.random(N)

    radii = radius * np.cbrt(u)

    directions = _random_direction(N, rng)
    
    r = radii[:, None] * directions

    return r + np.asarray(centre)

def gaussian(N, sigma=1.0, centre=(0, 0, 0), seed=None):

    rng = np.random.default_rng(seed)

    r = rng.normal(0, sigma, (N, 3))

    return r + np.asarray(centre)

# Astrophysical objects of interest -----------------------

def plummer_sphere(N, a=1.0, centre=(0, 0, 0), r_max=None, seed=None):

    rng = np.random.default_rng(seed)

    if r_max is None:
        u_max = 1.0
    else:
        u_max = r_max**3 / (r_max**2 + a**2)**(3/2)
    
    u = rng.uniform(0, u_max, N)

    radii = a * np.cbrt(u) / np.sqrt(1 - u**(2/3))

    directions = _random_direction(N, rng)

    r = radii[:, None] * directions

    return r + np.asarray(centre)


def exp_stellar_disk(N, R_d=1.0, h_z=0.1, centre=(0, 0, 0), seed=None):

    rng = np.random.default_rng(seed)

    R = rng.gamma(shape=2, scale=R_d, size=N)

    phi = rng.uniform(0, 2 * np.pi, N)

    z = rng.laplace(0, h_z, N)

    r = np.column_stack((R * np.cos(phi), R * np.sin(phi), z))

    return r + np.asarray(centre)


def clusters(N, centres, sigma=0.2, weights=None, seed=None):

    rng = np.random.default_rng(seed)

    centres = np.asarray(centres, dtype=np.float64)

    K = len(centres)

    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64)
        weights /= weights.sum()

    cluster_ids = rng.choice(K, size=N, p=weights)

    r = rng.normal(0, sigma, (N, 3))

    return r + centres[cluster_ids]