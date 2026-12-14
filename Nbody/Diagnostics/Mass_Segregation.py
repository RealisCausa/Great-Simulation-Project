import numpy as np
from numba import njit

from Nbody.Diagnostics.Clusters import lagrangian_radii

def mass_population_properties(r, m, mass_edges, v=None, fractions=(0.1, 0.5, 0.9), min_particles=5):


    r = np.asarray(r, dtype=float)
    m = np.asarray(m, dtype=float)
    mass_edges = np.asarray(mass_edges, dtype=float)
    fractions = np.asarray(fractions, dtype=float)

    N = len(m)

    if m.shape != (N,) or r.shape != (N, 3):
        raise ValueError("Invalid positions or masses")

    if (
        not np.isfinite(r).all()
        or not np.isfinite(m).all()
        or np.any(m < 0)
        or m.sum() <= 0
    ):
        raise ValueError("Invalid particle properties")

    if (
        mass_edges.ndim != 1
        or len(mass_edges) < 2
        or not np.isfinite(mass_edges).all()
        or mass_edges[0] <= 0
        or np.any(np.diff(mass_edges) <= 0)
    ):
        raise ValueError("Invalid mass bins")

    if (
        fractions.ndim != 1
        or not np.isfinite(fractions).all()
        or np.any(fractions <= 0)
        or np.any(fractions > 1)
    ):
        raise ValueError("Invalid mass fractions")

    if min_particles < 2:
        raise ValueError("Invalid minimum particle count")

    if v is not None:

        v = np.asarray(v, dtype=float)

        if v.shape != r.shape or not np.isfinite(v).all():
            raise ValueError("Invalid velocities")

    # Common centre for all populations
    R = m @ r / m.sum()

    B = len(mass_edges) - 1

    counts = np.zeros(B, dtype=int)
    total_mass = np.zeros(B)

    mean_mass = np.full(B, np.nan)
    half_mass = np.full(B, np.nan)
    median_radius = np.full(B, np.nan)

    radii = np.full(
        (B, len(fractions)),
        np.nan
    )

    dispersion = np.full(B, np.nan)

    for b in range(B):

        lower = mass_edges[b]
        upper = mass_edges[b + 1]

        mask = (m >= lower) & (m < upper)

        # Include the upper boundary of the final bin
        if b == B - 1:
            mask |= m == upper

        ri = r[mask]
        mi = m[mask]

        counts[b] = len(mi)
        total_mass[b] = mi.sum()

        if len(mi) == 0:
            continue

        mean_mass[b] = mi.mean()

        if len(mi) < min_particles:
            continue

        lr = lagrangian_radii(
            ri,
            mi,
            fractions=np.r_[fractions, 0.5],
            center=R
        )

        radii[b] = lr[:-1]
        half_mass[b] = lr[-1]

        median_radius[b] = np.median(
            np.linalg.norm(ri - R, axis=1)
        )

        if v is not None:

            vi = v[mask]

            # Number-weighted dispersion around
            # this population's mean velocity
            dv = vi - vi.mean(axis=0)

            dispersion[b] = np.sqrt(
                np.mean(
                    np.sum(dv**2, axis=1)
                ) / 3
            )

    return {

        "mass_edges": mass_edges,
        "mass_fractions": fractions,

        "count": counts,
        "total_mass": total_mass,
        "mean_mass": mean_mass,

        "half_mass_radius": half_mass,
        "median_radius": median_radius,
        "lagrangian_radii": radii,

        "velocity_dispersion_1d": dispersion

    }

@njit(nogil=True)
def mst_length(r):

    N = len(r)

    if N < 2:
        return 0.
    
    used = np.zeros(N, dtype=np.bool_)

    best = np.full(N, np.inf)

    best[0] = 0.

    length = 0.

    for _ in range(N):
        i = -1
        distance2 = np.inf

        for j in range(N):

            if not used[j] and best[j] < distance2:
                i = j
                distance2 = best[j]

        used[i] = True

        length += np.sqrt(distance2)

        for j in range(N):

            if used[j]:
                continue
            
            dx = r[i, 0] - r[j, 0]
            dy = r[i, 1] - r[j, 1]
            dz = r[i, 2] - r[j, 2]

            d2 = dx**2 + dy**2 + dz**2

            if d2 < best[j]:
                best[j] = d2

    return length

def mass_segregation_ratio(r, m, top_counts=(10, 20, 50, 100), n_random=50, seed=None):

    r = np.asarray(r, dtype=float)
    m = np.asarray(m, dtype=float)
    top_counts = np.asarray(top_counts)

    if (
        m.ndim != 1
        or r.shape != (len(m), 3)
        or not np.isfinite(r).all()
        or not np.isfinite(m).all()
        or np.any(m < 0)
    ):

        raise ValueError("Invalid particle properties")

    if (
        top_counts.ndim != 1
        or top_counts.dtype.kind not in "iu"
        or np.any(top_counts < 2)
    ):

        raise ValueError("Invalid massive-star counts")

    if (not isinstance(n_random, (int, np.integer)) or n_random < 2):

        raise ValueError("Invalid number of random samples")

    # Exclude massless test particles
    positive = m > 0

    r = r[positive]
    m = m[positive]

    N = len(m)

    rng = np.random.default_rng(seed)

    order = np.argsort(-m, kind="stable")

    B = len(top_counts)

    ratios = np.full(B, np.nan)

    lower = np.full(B, np.nan)
    upper = np.full(B, np.nan)

    massive_lengths = np.full(B, np.nan)

    random_lengths = np.full(B, np.nan)

    minimum_mass = np.full(B, np.nan)

    for b, K in enumerate(top_counts):

        if K >= N:
            continue

        # No unique massive-star selection
        # when the threshold cuts through equal masses
        if m[order[K - 1]] == m[order[K]]:
            continue

        ids = order[:K]

        L_massive = mst_length(r[ids])

        if L_massive <= 0:
            continue

        samples = np.empty(n_random)

        for j in range(n_random):

            random_ids = rng.choice(N, size=K, replace=False)

            samples[j] = mst_length(r[random_ids])

        mean = samples.mean()

        q16, q84 = np.percentile(samples, [16, 84])

        ratios[b] = mean / L_massive

        lower[b] = q16 / L_massive
        upper[b] = q84 / L_massive

        massive_lengths[b] = L_massive
        random_lengths[b] = mean

        minimum_mass[b] = m[ids].min()

    return {

        "top_counts": top_counts,

        "lambda_msr": ratios,

        "lambda_lower": lower,
        "lambda_upper": upper,

        "massive_mst_length": massive_lengths,
        "random_mst_length": random_lengths,

        "minimum_mass": minimum_mass

    }