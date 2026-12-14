import numpy as np
from numba import njit, prange

def radial_density_profile(r, m, radial_edges, center=None):

    r = np.asarray(r, dtype=float)
    m = np.asarray(m, dtype=float)
    edges = np.asarray(radial_edges, dtype=float)

    if m.ndim != 1 or r.shape != (len(m), 3):

        raise ValueError("Invalid positions or masses")

    if (
        not np.isfinite(r).all()
        or not np.isfinite(m).all()
        or np.any(m < 0)
        or m.sum() <= 0
    ):

        raise ValueError("Invalid particle properties")

    if (
        edges.ndim != 1
        or len(edges) < 2
        or not np.isfinite(edges).all()
        or edges[0] < 0
        or np.any(np.diff(edges) <= 0)
    ):

        raise ValueError("Invalid radial edges")

    positive = m > 0

    r = r[positive]
    m = m[positive]

    M = m.sum()

    if center is None:
        center = m @ r / M

    center = np.asarray(center, dtype=float)

    if center.shape != (3,) or not np.isfinite(center).all():

        raise ValueError("Invalid center")
    
    d = np.linalg.norm(r - center, axis=1)

    count = np.histogram(d, bins=edges)[0]

    shell_mass = np.histogram(d, bins=edges, weights=m)[0]

    volume = 4 * np.pi / 3 * np.diff(edges**3)

    radius = np.cbrt((edges[:-1]**3 + edges[1:]**3) / 2)

    density = shell_mass / volume
    number_density = count / volume

    mean_mass = np.divide(shell_mass, count, out=np.full(len(count), np.nan), where=count > 0)

    inside = d < edges[0]
    outside = d > edges[-1]

    enclosed_mass = m[inside].sum() + np.cumsum(shell_mass)

    enclosed_count = np.count_nonzero(inside) + np.cumsum(count)


    return {

        "radial_edges": edges.copy(),

        "radius": radius,

        "center": center,

        "count": count,

        "shell_mass": shell_mass,

        "density": density,

        "number_density": number_density,

        "mean_mass": mean_mass,

        "enclosed_mass": enclosed_mass,

        "enclosed_count": enclosed_count,

        "enclosed_fraction": enclosed_mass / M,

        "total_mass": M,

        "inner_mass": m[inside].sum(),

        "outer_mass": m[outside].sum()

    }


def plummer_density(r, M=1, a=1.):
    
    r = np.asarray(r, dtype=float)

    return 3 * M / (4 * np.pi * a**3) + (1 + (r/a)**2)**(-2/5)

def plummer_enclosed_mass(r, M=1, a=1.):

    r = np.asarray(r, dtype=float)

    return M * r**3 / (r**2 + a**2)**1.5

def plummer_shell_density(edges, M=1., a=1.):

    edges = np.asarray(edges, dtype=float)

    mass = plummer_enclosed_mass(edges, M=M, a=a)

    volume = 4 * np.pi / 3 * np.diff(edges**3)

    return np.diff(mass) / volume

def spherical_velocity_components(x, u):

    x = np.asarray(x, dtype=float)
    u = np.asarray(u, dtype=float)

    d = np.linalg.norm(x, axis=1)

    if np.any(d == 0):

        raise ValueError("Spherical basis undefined at r=0")
    
    er = x / d[:, None]

    R = np.hypot(x[:, 0], x[:, 1])

    ephi = np.zeros_like(x)

    off_axis = R > 0

    ephi[off_axis, 0] = -x[off_axis, 1] / R[off_axis]

    ephi[off_axis, 1] = x[off_axis, 0] / R[off_axis]

    ephi[~off_axis, 1] = 1.

    etheta = np.cross(ephi, er)

    return np.column_stack([np.einsum("ij,ij->i", u, e) for e in (er, etheta, ephi)])

def radial_velocity_profile(
    r,
    v,
    m,
    radial_edges,
    center=None,
    bulk_velocity=None,
    weighting="mass",
    min_particles=5):

    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)
    m = np.asarray(m, dtype=float)

    edges = np.asarray(radial_edges, dtype=float)

    # Validation

    if (
        m.ndim != 1
        or r.shape != (len(m), 3)
        or v.shape != r.shape
    ):

        raise ValueError("Invalid particle dimensions")

    if (
        not np.isfinite(r).all()
        or not np.isfinite(v).all()
        or not np.isfinite(m).all()
        or np.any(m < 0)
        or m.sum() <= 0
    ):

        raise ValueError("Invalid particle properties")

    if (
        edges.ndim != 1
        or len(edges) < 2
        or not np.isfinite(edges).all()
        or edges[0] < 0
        or np.any(np.diff(edges) <= 0)
    ):

        raise ValueError("Invalid radial edges")

    if weighting not in ("mass", "number"):

        raise ValueError("Invalid weighting method")

    if (not isinstance(min_particles, (int, np.integer)) or min_particles < 2):

        raise ValueError("Invalid minimum particle count")

    # Reference position and velocity

    if center is None:

        center = m @ r / m.sum()

    if bulk_velocity is None:

        bulk_velocity = m @ v / m.sum()

    center = np.asarray(center, dtype=float)

    bulk_velocity = np.asarray(
        bulk_velocity,
        dtype=float
    )

    if (
        center.shape != (3,)
        or bulk_velocity.shape != (3,)
        or not np.isfinite(center).all()
        or not np.isfinite(bulk_velocity).all()
    ):

        raise ValueError("Invalid reference frame")

    # Relative coordinates

    x = r - center

    d = np.linalg.norm(x, axis=1)

    B = len(edges) - 1

    # Exclude massless particles, the exact centre
    # and particles outside the radial range

    mask = ((m > 0) & (d > 0) & (d >= edges[0]) & (d <= edges[-1]))

    d = d[mask]

    x = x[mask]

    u = v[mask] - bulk_velocity

    if weighting == "mass":

        w = m[mask]

    else:

        w = np.ones(len(d))

    # Assign radial bin indices

    b = np.searchsorted(edges, d, side="right") - 1

    # Include particles on the final outer boundary

    b = np.minimum(b, B - 1)

    # Spherical velocity components

    components = spherical_velocity_components(x, u)

    # Total particle count and weight per shell

    count = np.bincount(
        b,
        minlength=B
    )

    W = np.bincount(b, weights=w,minlength=B)

    valid = count >= min_particles

    mean = np.full((B, 3), np.nan)

    variance = np.full((B, 3), np.nan)

    # Calculate mean and variance of each component

    for k in range(3):

        q = components[:, k]

        S = np.bincount(b, weights=w * q, minlength=B)

        mean[valid, k] = (S[valid] / W[valid])

        # Deviations from the shell mean

        delta = q - mean[b, k]

        take = valid[b]

        S2 = np.bincount(b[take], weights=w[take] * delta[take]**2, 
            minlength=B)

        variance[valid, k] = (S2[valid] / W[valid])

    # Velocity dispersions

    sigma_r, sigma_theta, sigma_phi = (np.sqrt(variance).T)

    sigma_t = np.sqrt(variance[:, 1] + variance[:, 2])

    sigma_t_1d = sigma_t / np.sqrt(2.)

    # Anisotropy

    beta = np.full(B, np.nan)

    ok = valid & (variance[:, 0] > 0)

    beta[ok] = 1 - (variance[ok, 1] + variance[ok, 2]) / (2 * variance[ok, 0])

    return {

        "kinematic_count": count,

        "mean_radial_velocity": mean[:, 0],

        "mean_polar_velocity": mean[:, 1],

        "mean_azimuthal_velocity": mean[:, 2],

        "sigma_r": sigma_r,

        "sigma_theta": sigma_theta,

        "sigma_phi": sigma_phi,

        "sigma_t": sigma_t,

        "sigma_t_1d": sigma_t_1d,

        "beta": beta

    }


def plummer_velocity_dispersion(r, M=1., a=1., G=1.):

    r = np.asarray(r, dtype=float)

    return np.sqrt(G * M / (6 * np.sqrt(r**2 + a**2)))

def spherical_circular_speed(radius, enclosed_mass, G=1.):

    radius = np.asarray(radius, dtype=float)
    enclosed_mass = np.asarray(enclosed_mass, dtype=float)

    if (
        radius.shape != enclosed_mass.shape
        or not np.isfinite(radius).all()
        or not np.isfinite(enclosed_mass).all()
        or np.any(radius <= 0)
        or np.any(enclosed_mass < 0)
        or not np.isfinite(G)
        or G <= 0
    ):
        raise ValueError("Invalid circular velocity parameters")

    return np.sqrt(
        G * enclosed_mass / radius
    )


@njit(parallel=True, nogil=True)
def _ring_radial_acceleration(x, m, radii, G, epsilon, n_angles):

    out = np.empty((len(radii), n_angles))

    for i in prange((len(radii))):

        R = radii[i]

        for j in range(n_angles):

            phi = 2 * np.pi * j / n_angles

            c = np.cos(phi)
            s = np.sin(phi)

            ax = 0.
            ay = 0.
            
            for k in range(len(m)):

                dx = x[k, 0] - R*c
                dy = x[k, 1] - R*s
                dz = x[k, 2]

                q = dx**2 + dy**2 + dz**2 + epsilon**2

                if q == 0:
                    ax = np.nan
                    ay = np.nan
                    break

                f = G * m[k] / (q * np.sqrt(q))

                ax += f * dx
                ay += f * dy

            out[i, j] = ax * c + ay * s
    return out


def force_circular_speed(r, m, radii, center=None, G=1., epsilon=0., n_angles=32):

    r = np.asarray(r, dtype=float)
    m = np.asarray(m, dtype=float)
    radii = np.asarray(radii, dtype=float)

    if (
        m.ndim != 1
        or r.shape != (len(m), 3)
        or not np.isfinite(r).all()
        or not np.isfinite(m).all()
        or np.any(m < 0)
        or m.sum() <= 0
    ):
        raise ValueError("Invalid gravitational sources")

    if (
        radii.ndim != 1
        or not np.isfinite(radii).all()
        or np.any(radii <= 0)
    ):
        raise ValueError("Invalid measurement radii")

    if (
        not np.isfinite(G)
        or G <= 0
        or not np.isfinite(epsilon)
        or epsilon < 0
        or not isinstance(n_angles, (int, np.integer))
        or n_angles < 4
    ):
        raise ValueError("Invalid gravitational parameters")

    if center is None:

        center = m @ r / m.sum()

    center = np.asarray(center, dtype=float)

    if (center.shape != (3,) or not np.isfinite(center).all()):
        raise ValueError("Invalid center")

    positive = m > 0

    acceleration = _ring_radial_acceleration(

        r[positive] - center,

        m[positive],

        radii,

        G,

        epsilon,

        n_angles

    )

    mean_acceleration = acceleration.mean(axis=1)

    v2 = -radii * mean_acceleration

    return np.sqrt(np.where(v2 >= 0, v2, np.nan))


def cylindrical_rotation_profile(
    r,
    v,
    m,
    radial_edges,
    center,
    bulk_velocity=None,
    weighting="mass",
    min_particles=5):

    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)
    m = np.asarray(m, dtype=float)

    edges = np.asarray(radial_edges, dtype=float)
    center = np.asarray(center, dtype=float)

    if (
        m.ndim != 1
        or r.shape != (len(m), 3)
        or v.shape != r.shape
        or not np.isfinite(r).all()
        or not np.isfinite(v).all()
        or not np.isfinite(m).all()
        or np.any(m < 0)
        or m.sum() <= 0
    ):
        raise ValueError("Invalid particles")

    if (
        edges.ndim != 1
        or len(edges) < 2
        or not np.isfinite(edges).all()
        or edges[0] < 0
        or np.any(np.diff(edges) <= 0)
    ):
        raise ValueError("Invalid radial edges")

    if (
        weighting not in ("mass", "number")
        or not isinstance(min_particles, (int, np.integer))
        or min_particles < 1
    ):
        raise ValueError("Invalid rotation settings")

    if bulk_velocity is None:

        bulk_velocity = m @ v / m.sum()

    bulk_velocity = np.asarray(bulk_velocity, dtype=float)

    if (
        center.shape != (3,)
        or bulk_velocity.shape != (3,)
        or not np.isfinite(center).all()
        or not np.isfinite(bulk_velocity).all()
    ):
        raise ValueError("Invalid reference frame")

    x = r - center
    u = v - bulk_velocity

    R = np.hypot(x[:, 0], x[:, 1])

    keep = (m > 0) & (R > 0)

    R = R[keep]
    x = x[keep]
    u = u[keep]

    vphi = (
        x[:, 0]*u[:, 1]
        - x[:, 1]*u[:, 0]
    ) / R

    if weighting == "mass":

        w = m[keep]

    else:

        w = np.ones(len(R))

    count = np.histogram(
        R,
        bins=edges
    )[0]

    W = np.histogram(R, bins=edges, weights=w)[0]

    S = np.histogram(R, bins=edges, weights=w*vphi)[0]

    mean = np.divide(S, W, out=np.full(len(count), np.nan), where=(count >= min_particles) & (W > 0))

    return {

        "rotation_radius": np.sqrt(
            (edges[:-1]**2 + edges[1:]**2) / 2
        ),

        "rotation_count": count,

        "mean_rotation_velocity": mean

    }