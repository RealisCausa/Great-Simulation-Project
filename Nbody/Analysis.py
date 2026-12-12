from Nbody.Diagnostics.Cluster_Tracking import track_cluster_history, cluster_series

from Nbody.Diagnostics.Core_Tracking import track_core_history

from Nbody.Io.Analysis import save_cluster_analysis, load_cluster_analysis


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

