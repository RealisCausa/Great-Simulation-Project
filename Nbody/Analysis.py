import numpy as np

from Nbody.Diagnostics.Cluster_Tracking import track_cluster_history, cluster_series

from Nbody.Diagnostics.Core_Tracking import track_core_history

from Nbody.Io.Analysis import save_cluster_analysis, load_cluster_analysis

from Nbody.Diagnostics.Mass_Segregation import mass_segregation_ratio, mass_population_properties

from Nbody.Diagnostics.Radial_Profiles import radial_density_profile, radial_velocity_profile

def analyse_clusters(
    data,

    # FoF
    linking_length = 0.2,
    min_particles = 20,

    # Membership Tracking
    min_shared = 5,
    min_fraction = 0.2,

    # Gravitational unbinding
    unbind = True,
    method = "hybrid",
    theta = 0.5,
    eta = 0.05,

    # Sampling
    frame_stride = 1,

    # Physical properties
    fractions = (0.1, 0.25, 0.5, 0.75, 0.9),

    # Core tracking
    track_cores = True,
    core_size = 32,
    min_host_fraction = 0.6,
    core_theta = 0.3
    ):

    frames, membership, history = track_cluster_history(
        data,
        linking_length=linking_length,
        min_particles=min_particles,
        min_shared=min_shared,
        min_fraction=min_fraction,
        unbind=unbind,
        method=method,
        theta=theta,
        eta=eta,
        frame_stride=frame_stride,
        fractions=fractions
    )
    cores = {}

    core_history = []

    if track_cores:

        cores, core_history = track_core_history(
            data,
            frames,
            membership,
            core_size,
            min_host_fraction,
            core_theta
        )

    return {
        "frames": frames,
        "membership": membership,
        "history": history,
        "cores": cores,
        "core_history": core_history,
        "options": {
            "linking_length": linking_length,
            "min_particles": min_particles,
            "min_shared": min_shared,
            "min_fraction": min_fraction,
            "unbind": unbind,
            "method": method,
            "theta": theta,
            "eta": eta,
            "frame_stride": frame_stride,
            "fractions": fractions,
            "track_cores": track_cores,
            "core_size": core_size,
            "min_host_fraction": min_host_fraction,
            "core_theta": core_theta}
    }

def analyse_mass_segregation(
    data, 
    analysis, mass_edges, 
    cluster_ids=None,
    fractions=(0.1, 0.5, 0.9),
    top_counts=(10, 20, 50, 100),
    n_random=50,
    min_particles=5,
    frame_stride=1,
    seed=1):

    frames = analysis["frames"]
    membership = analysis["membership"]

    if (not isinstance(frame_stride, (int, np.integer)) or frame_stride < 1):
        raise ValueError("Invalid frame stride")

    selected = (
        None if cluster_ids is None
        else set(np.atleast_1d(cluster_ids))
    )

    rng = np.random.default_rng(seed)

    indices = np.arange(
        0,
        len(frames),
        frame_stride
    )

    if indices[-1] != len(frames) - 1:

        indices = np.append(indices, len(frames) - 1)

    history = []

    for k in indices:

        frame = frames[k]

        labels = membership[k]

        properties = {}

        for cid in np.unique(labels[labels >= 0]):

            if selected is not None and cid not in selected:

                continue

            ids = np.flatnonzero(labels == cid)

            r = data.r[frame, ids]

            m = data.m[ids]

            v = (None if data.v is None else data.v[frame, ids])

            population = mass_population_properties(

                r,
                m,

                mass_edges=mass_edges,

                v=v,

                fractions=fractions,

                min_particles=min_particles

            )

            segregation = mass_segregation_ratio(

                r,
                m,

                top_counts=top_counts,

                n_random=n_random,

                seed=rng

            )

            properties[int(cid)] = {

                **population,

                **segregation

            }

        history.append({

            "frame": int(frame),

            "time": data.time[frame],

            "properties": properties

        })

    return {

        "frames": frames[indices],

        "history": history,

        "options": {

            "mass_edges": mass_edges,

            "cluster_ids": cluster_ids,

            "fractions": fractions,

            "top_counts": top_counts,

            "n_random": n_random,

            "min_particles": min_particles,

            "frame_stride": frame_stride,

            "seed": seed

        }

    }


def analyse_radial_profiles(data, analysis, radial_edges, cluster_ids=None, frame_stride=1, velocities=True, weighting="mass", min_particles=5):

    frames = np.asarray(analysis["frames"])
    membership = np.asarray(analysis["membership"])

    if (
        len(frames) == 0
        or np.any(frames < 0)
        or np.any(frames >= data.N_frames)
        or membership.shape != (len(frames), data.N)
    ):

        raise ValueError("Cluster analysis is incompatible with simulation")

    if (not isinstance(frame_stride, (int, np.integer)) or frame_stride < 1):

        raise ValueError("Invalid frame stride")

    if velocities and data.v is None:
        raise ValueError("Velocity profiles requie saved velocities")

    selected = (None if cluster_ids is None else set(np.atleast_1d(cluster_ids)))

    indices = np.arange(
        0,
        len(frames),
        frame_stride
    )

    if indices[-1] != len(frames) - 1:

        indices = np.append(indices, len(frames) - 1)

    history = []

    for k in indices:

        frame = frames[k]

        labels = membership[k]

        properties = {}

        for cid in np.unique(labels[labels >= 0]):

            if selected is not None and cid not in selected:

                continue

            ids = np.flatnonzero(labels == cid)

            if data.m[ids].sum() <= 0:

                continue

            r = data.r[frame, ids]

            m = data.m[ids]

            p = radial_density_profile(r, m, radial_edges=radial_edges)

            if velocities:

                p.update(

                    radial_velocity_profile(

                        r,

                        data.v[frame, ids],

                        m,

                        radial_edges=radial_edges,

                        center=p["center"],

                        weighting=weighting,

                        min_particles=min_particles

                    )
                )

            properties[int(cid)] = p

        history.append({

            "frame": int(frame),

            "time": data.time[frame],

            "properties": properties

        })

    return {

        "frames": frames[indices],

        "history": history,

        "options": {

            "radial_edges": np.asarray(radial_edges),

            "cluster_ids": cluster_ids,

            "frame_stride": frame_stride,

            "velocities": velocities,

            "weighting": weighting,

            "min_particles": min_particles

        }}