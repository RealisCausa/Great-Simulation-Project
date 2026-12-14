import numpy as np
import matplotlib.pyplot as plt

from Nbody.Diagnostics.Cluster_Tracking import cluster_series

Quantities = {
    "count": ("Particle count", None),

    "mass": ("Mass", "mass"),

    "half_mass_radius": ("Half-mass radius", "length"),

    "lagrangian_radii": ("Lagrangian radii", "length"),

    "velocity_dispersion_1d": ("1D velocity dispersion", "velocity"),

    "velocity_dispersion_3d": ("3D velocity dispersion", "velocity"),

    "velocity_dispersion_xyz": ("Velocity dispersion", "velocity"),

    "internal_kinetic_energy": ("Internal kinetic energy", "energy"),

    "internal_angular_momentum": ("Internal angular momentum", "angular_momentum"),

    "center_of_mass": ("Centre of mass", "length"),

    "center_of_mass_velocity": ("Bulk velocity", "velocity"),

    # Core properties

    "center": ("Core centre", "length"),

    "velocity": ("Core velocity", "velocity"),

    "rms_radius": ("Core RMS radius", "length"),

    "dispersion_3d": ("Core velocity dispersion", "velocity")
}

Vector_Quantities = {
    "center_of_mass",

    "center_of_mass_velocity",

    "internal_angular_momentum",

    "velocity_dispersion_xyz",

    "center",

    "velocity"
}


Radial_Quantities = {

    "density": ("Mass density", "density", False),

    "number_density": ("Number density", "number_density", False),

    "mean_mass": ("Mean stellar mass", "mass", False),

    "count": ("Particle count per shell", None, False),

    "shell_mass": ("Mass per shell", "mass", False),

    "enclosed_mass": ("Enclosed mass", "mass", True),

    "enclosed_count": ("Enclosed particle count", None, True),

    "enclosed_fraction": ("Enclosed mass fraction", None, True),

    "sigma_r": ("Radial velocity dispersion", "velocity", False),

    "sigma_theta": ("Polar velocity dispersion", "velocity", False),

    "sigma_phi": ("Azimuthal velocity dispersion", "velocity",False),

    "sigma_t": ("Tangential dispersion (2D)", "velocity", False),

    "sigma_t_1d": ("Tangential dispersion (1D)", "velocity",False),

    "beta": (r"Velocity anisotropy $\beta$", None, False),

    "mean_radial_velocity": ("Mean radial velocity", "velocity", False),

    "mean_polar_velocity": ("Mean polar velocity", "velocity", False),

    "mean_azimuthal_velocity": ("Mean azimuthal velocity", "velocity", False)

}


Kinematic_Quantities = {

    "sigma_r",

    "sigma_theta",

    "sigma_phi",

    "sigma_t",

    "sigma_t_1d",

    "beta",

    "mean_radial_velocity",

    "mean_polar_velocity",

    "mean_azimuthal_velocity"

}

def _convert(data, values, dimension, units):

    values = np.asarray(values)

    if dimension is None:
        return values, ""

    if units is None or dimension not in units:
        return values, "code units"
    
    if data.units is None:
        raise ValueError("Simulation has no physical unit system")

    physical = data.units.from_code(values, dimension, units[dimension])

    return physical.value, str(physical.unit)

def _get_history(analysis, source):

    sources = {
        "clusters": "history",
        "cores": "core_history"
    }

    if source not in sources:
        raise ValueError("Unkown analysis source")
    
    history = analysis[sources[source]]

    if len(history) == 0:
        raise ValueError("Empty analysis history")
    
    ids = sorted({cid for h in history for cid in h["properties"]})

    return history, ids

def plot_cluster_history(
    data,
    analysis,

    quantities=(
        "mass",
        "half_mass_radius",
        "velocity_dispersion_1d",
        "lagrangian_radii"
    ),

    cluster_ids=None,

    source="clusters",

    units=None,

    component="Magnitude",

    relative=(),

    log_scale=(),

    columns=2,

    figsize=None,

    dark=False
):

    history, available = _get_history(
        analysis, source
    )

    if isinstance(quantities, str):

        quantities = [quantities]

    if isinstance(relative, str):

        relative = [relative]

    if isinstance(log_scale, str):

        log_scale = [log_scale]

    quantities = list(quantities)

    if not quantities or columns < 1:

        raise ValueError("Invalid figure configuration")

    ids = (

        available if cluster_ids is None

        else np.atleast_1d(cluster_ids)

    )

    if len(ids) == 0:

        raise ValueError("No clusters or cores selected")

    if any(cid not in available for cid in ids):

        raise ValueError("Unknown cluster or core ID")

    columns = min(columns, len(quantities))

    rows = int(np.ceil(
        len(quantities) / columns
    ))

    if figsize is None:

        figsize = (6*columns, 4*rows)

    style = ["dark_background"] if dark else []

    colors = plt.get_cmap("tab20")

    prefix = "Cluster" if source == "clusters" else "Core"

    with plt.style.context(style):

        fig, axes = plt.subplots(

            rows, columns,

            figsize=figsize,

            squeeze=False,

            layout="constrained"

        )

        for ax, quantity in zip(
            axes.flat, quantities
        ):

            name, dimension = Quantities.get(

                quantity,

                (quantity.replace("_", " ").capitalize(), None)

            )

            plotted = False

            for cid in ids:

                try:

                    t, values = cluster_series(
                        history,
                        cid,
                        quantity
                    )

                except ValueError:

                    continue

                t, time_label = _convert(
                    data, t, "time", units
                )

                values, unit_label = _convert(
                    data, values, dimension, units
                )

                # Vector quantities

                if quantity in Vector_Quantities:

                    if component == "Magnitude":

                        values = np.linalg.norm(
                            values, axis=1
                        )

                    elif component in ("X", "Y", "Z"):

                        values = values[:, "XYZ".index(component)]

                    else:

                        raise ValueError("Invalid component")

                # Convert to a column for scalar quantities

                if values.ndim == 1:

                    values = values[:, None]

                # Lagrangian mass fractions

                if quantity == "lagrangian_radii":

                    _, fractions = cluster_series(
                        history,
                        cid,
                        "mass_fractions"
                    )

                    valid = np.isfinite(fractions).all(axis=1)

                    fractions = fractions[valid][0]

                    labels = [

                        f"{prefix} {cid} - {100*f:g}%"

                        for f in fractions

                    ]

                elif values.shape[1] == 1:

                    labels = [f"{prefix} {cid}"]

                else:

                    raise ValueError(
                        f"Unsupported array quantity: {quantity}"
                    )

                # Plot every curve

                for j, label in enumerate(labels):

                    y = values[:, j].copy()

                    if quantity in relative:

                        valid = np.isfinite(y)

                        if not np.any(valid):

                            continue

                        initial = y[valid][0]

                        if initial == 0:

                            continue

                        y /= initial

                    ax.plot(

                        t,

                        y,

                        color=colors(int(cid) % 20),

                        linestyle=["-", "--", "-.", ":"][j % 4],

                        label=label

                    )

                    plotted = True

            if not plotted:

                raise ValueError(
                    f"No plottable data for {quantity}"
                )

            ax.set_title(name)

            ax.set_xlabel(
                f"Time ({time_label})"
            )

            if quantity in relative:

                ax.set_ylabel(
                    f"{name} / Initial value"
                )

            else:

                ax.set_ylabel(

                    f"{name} ({unit_label})"

                    if unit_label else name

                )

            if quantity in log_scale:

                ax.set_yscale("log")

            ax.grid(alpha=0.2)

            ax.legend()

        # Hide unused subplot positions

        for ax in list(axes.flat)[len(quantities):]:

            ax.set_visible(False)

    return fig, axes


def plot_cluster_trajectories(
    data,
    analysis,

    source="clusters",

    cluster_ids=None,

    projection="XY",

    units=None,

    show_start=True,

    show_end=True,

    dark=False,

    figsize=(10, 8)
):

    history, available = _get_history(
        analysis, source
    )

    ids = (

        available if cluster_ids is None

        else np.atleast_1d(cluster_ids)

    )

    projections = {

        "XY": (0, 1),

        "XZ": (0, 2),

        "YZ": (1, 2),

        "3D": (0, 1, 2)

    }

    projection = projection.upper()

    if projection not in projections:

        raise ValueError("Invalid projection")

    axes = projections[projection]

    quantity = (

        "center_of_mass"

        if source == "clusters"

        else "center"

    )

    prefix = "Cluster" if source == "clusters" else "Core"

    colors = plt.get_cmap("tab20")

    with plt.style.context(
        ["dark_background"] if dark else []
    ):

        fig = plt.figure(figsize=figsize)

        ax = fig.add_subplot(

            111,

            projection="3d" if projection == "3D" else None

        )

        for cid in ids:

            t, R = cluster_series(
                history, cid, quantity
            )

            R, label = _convert(
                data, R, "length", units
            )

            coordinates = R[:, axes]

            color = colors(int(cid) % 20)

            ax.plot(

                *coordinates.T,

                color=color,

                label=f"{prefix} {cid}"

            )

            valid = np.flatnonzero(
                np.isfinite(coordinates).all(axis=1)
            )

            if len(valid) == 0:

                continue

            if show_start:

                ax.scatter(

                    *coordinates[valid[0]],

                    color=color,

                    marker="o"

                )

            if show_end:

                ax.scatter(

                    *coordinates[valid[-1]],

                    color=color,

                    marker="x"

                )

        names = "XYZ"

        ax.set_xlabel(
            f"{names[axes[0]]} ({label})"
        )

        ax.set_ylabel(
            f"{names[axes[1]]} ({label})"
        )

        if projection == "3D":

            ax.set_zlabel(
                f"{names[axes[2]]} ({label})"
            )

        ax.set_aspect("equal")

        ax.legend()

        ax.grid(alpha=0.2)

    return fig, ax

def plot_core_separation(
    data,
    analysis,
    core_ids,
    units=None,
    ax=None,
    dark=False
    ):

    history, available = _get_history(analysis, "cores")

    A, B = core_ids

    t, R_A = cluster_series(history, A, "center")

    _, R_B = cluster_series(history, B, "center")

    distance = np.linalg.norm(R_A - R_B, axis=1)

    t, time_label = _convert(data, t, "time", units)

    distance, length_label = _convert(data, distance, "length", units)

    with plt.style.context(["dark_background"] if dark else []):

        if ax is None:

            fig, ax = plt.subplots(
                figsize=(10, 5)
            )

        ax.plot(

            t,

            distance,

            label=f"Core {A} - Core {B}"

        )

        ax.set_xlabel(
            f"Time ({time_label})"
        )

        ax.set_ylabel(
            f"Separation ({length_label})"
        )

        ax.grid(alpha=0.2)

        ax.legend()

    return ax.figure, ax



def plot_mass_segregation(data, analysis, cluster_id, frame=None, units=None, dark=True):

    history = analysis["mass_segregation"]["history"]

    candidates = [
        h for h in history
        if cluster_id in h["properties"]
    ]

    if not candidates:
        raise ValueError(
            f"Cluster {cluster_id} was never analysed"
        )

    available = np.array([
        h["frame"] for h in candidates
    ])

    if frame is None:

        entry = candidates[-1]

    else:

        matches = np.flatnonzero(
            available == frame
        )

        if len(matches) == 0:

            nearest = available[
                np.argmin(np.abs(available - frame))
            ]

            raise ValueError(
                f"Cluster {cluster_id} is unavailable "
                f"at frame {frame}. "
                f"Nearest available frame: {nearest}"
            )

        entry = candidates[matches[0]]

    p = entry["properties"][cluster_id]


    mass, mass_label = _convert(
        data,
        p["mean_mass"],
        "mass",
        units
    )

    radius, radius_label = _convert(
        data,
        p["half_mass_radius"],
        "length",
        units
    )

    median, _ = _convert(
        data,
        p["median_radius"],
        "length",
        units
    )

    sigma, velocity_label = _convert(
        data,
        p["velocity_dispersion_1d"],
        "velocity",
        units
    )

    with plt.style.context(
        ["dark_background"] if dark else []
    ):

        fig, axes = plt.subplots(
            2, 2,
            figsize=(13, 9),
            layout="constrained"
        )

        # Stellar population

        axes[0, 0].plot(
            mass,
            p["count"],
            "o-"
        )

        axes[0, 0].set_ylabel("Particle count")
        axes[0, 0].set_xscale("log")
        axes[0, 0].set_yscale("log")

        # Spatial segregation

        axes[0, 1].plot(
            mass,
            radius,
            "o-",
            label="Half-mass radius"
        )

        axes[0, 1].plot(
            mass,
            median,
            "s--",
            label="Median stellar radius"
        )

        axes[0, 1].set_xscale("log")

        axes[0, 1].set_ylabel(
            f"Radius ({radius_label})"
        )

        axes[0, 1].legend()

        # Kinematic segregation

        axes[1, 0].plot(
            mass,
            sigma,
            "o-"
        )

        axes[1, 0].set_xscale("log")
        axes[1, 0].set_yscale("log")

        axes[1, 0].set_ylabel(
            f"1D dispersion ({velocity_label})"
        )

        # Mass segregation ratio

        K = p["top_counts"]

        axes[1, 1].plot(
            K,
            p["lambda_msr"],
            "o-"
        )

        axes[1, 1].fill_between(

            K,

            p["lambda_lower"],

            p["lambda_upper"],

            alpha=0.2,

            label="Random 16–84% interval"

        )

        axes[1, 1].axhline(
            1,
            color="gray",
            linestyle="--"
        )

        axes[1, 1].set_xlabel(
            "Number of most massive stars"
        )

        axes[1, 1].set_ylabel(
            r"$\Lambda_{\rm MSR}$"
        )

        axes[1, 1].legend()

        for ax in (
            axes[0, 0],
            axes[0, 1],
            axes[1, 0]
        ):

            ax.set_xlabel(
                f"Mean stellar mass ({mass_label})"
            )

        for ax in axes.flat:

            ax.grid(alpha=0.2)

        fig.suptitle(
            f"Cluster {cluster_id} — Frame {entry['frame']}"
        )

    return fig, axes

def plot_mass_segregation_history(data, analysis, cluster_id, units=None, dark=True):

    history = analysis["mass_segregation"]["history"]

    t, radii = cluster_series(
        history,
        cluster_id,
        "half_mass_radius"
    )

    _, sigma = cluster_series(
        history,
        cluster_id,
        "velocity_dispersion_1d"
    )

    _, ratios = cluster_series(
        history,
        cluster_id,
        "lambda_msr"
    )

    first = next(

        h["properties"][cluster_id]

        for h in history

        if cluster_id in h["properties"]

    )

    edges, mass_label = _convert(

        data,

        first["mass_edges"],

        "mass",

        units

    )

    t, time_label = _convert(
        data, t, "time", units
    )

    radii, length_label = _convert(
        data, radii, "length", units
    )

    sigma, velocity_label = _convert(
        data, sigma, "velocity", units
    )

    with plt.style.context(
        ["dark_background"] if dark else []
    ):

        fig, axes = plt.subplots(

            3, 1,

            figsize=(12, 12),

            sharex=True,

            layout="constrained"

        )

        for b in range(len(edges) - 1):

            label = (

                f"{edges[b]:.3g}–"
                f"{edges[b+1]:.3g} {mass_label}"

            )

            axes[0].plot(
                t,
                radii[:, b],
                label=label
            )

            axes[1].plot(
                t,
                sigma[:, b],
                label=label
            )

        for j, K in enumerate(first["top_counts"]):

            axes[2].plot(
                t,
                ratios[:, j],
                label=f"Top {K}"
            )

        axes[2].axhline(
            1,
            color="gray",
            linestyle="--"
        )

        axes[0].set_ylabel(
            f"Half-mass radius ({length_label})"
        )

        axes[1].set_ylabel(
            f"1D dispersion ({velocity_label})"
        )

        axes[2].set_ylabel(
            r"$\Lambda_{\rm MSR}$"
        )

        axes[2].set_xlabel(
            f"Time ({time_label})"
        )

        for ax in axes:

            ax.legend()
            ax.grid(alpha=0.2)

        fig.suptitle(
            f"Mass segregation evolution — Cluster {cluster_id}"
        )

    return fig, axes


def plot_radial_profiles(
    data,
    analysis,
    cluster_id,

    quantities=(
        "density",
        "enclosed_mass",
        "mean_mass",
        "number_density"
    ),

    frames=None,

    units=None,

    log_x=True,

    log_y=("density", "number_density"),

    min_particles=1,

    columns=2,

    dark=False
):

    history = analysis["radial_profiles"]["history"]

    candidates = [

        h for h in history

        if cluster_id in h["properties"]

    ]

    if not candidates:

        raise ValueError("Cluster not found")

    available = {
        h["frame"]: h for h in candidates
    }

    if frames is None:

        entries = [candidates[-1]]

    else:

        entries = []

        for frame in np.atleast_1d(frames):

            if frame not in available:

                raise ValueError(
                    f"Cluster unavailable at frame {frame}"
                )

            entries.append(available[frame])

    if isinstance(quantities, str):

        quantities = [quantities]

    if isinstance(log_y, str):

        log_y = [log_y]

    if not quantities or columns < 1:

        raise ValueError("Invalid plot configuration")

    columns = min(columns, len(quantities))

    rows = int(np.ceil(
        len(quantities) / columns
    ))

    with plt.style.context(
        ["dark_background"] if dark else []
    ):

        fig, axes = plt.subplots(

            rows, columns,

            figsize=(6*columns, 4*rows),

            squeeze=False,

            layout="constrained"

        )

        for ax, quantity in zip(
            axes.flat, quantities
        ):

            name, dimension, cumulative = (
                Radial_Quantities[quantity]
            )

            plotted = False

            for entry in entries:

                p = entry["properties"][cluster_id]

                if quantity not in p:

                    raise ValueError(f"Quantity {quantity} is unavailable. " "Recalculate the radial profiles.")

                radius = (

                    p["radial_edges"][1:]

                    if cumulative

                    else p["radius"]

                )

                radius, length_label = _convert(
                    data,
                    radius,
                    "length",
                    units
                )

                # Number density needs inverse volume units
                if dimension == "number_density":

                    factor, length_label = _convert(
                        data, 1., "length", units
                    )

                    values = p[quantity] / factor**3

                    unit_label = f"({length_label})⁻³"

                else:

                    values, unit_label = _convert(
                        data,
                        p[quantity],
                        dimension,
                        units
                    )

                time, time_label = _convert(
                    data,
                    entry["time"],
                    "time",
                    units
                )

                valid = (
                    np.isfinite(radius)
                    & np.isfinite(values)
                )

                if not cumulative:

                    count_key =("kinematic_count" if quantity in Kinematic_Quantities else "count")

                    valid &= (p[count_key] >= min_particles)

                    

                if log_x:

                    valid &= radius > 0

                if quantity in log_y:

                    valid &= values > 0

                if not np.any(valid):

                    continue

                # Preserve gaps between missing measurements
                y = np.where(valid, values, np.nan)

                ax.plot(

                    radius,

                    y,

                    "o-",

                    markersize=3,

                    label=f"t = {time:.3g} {time_label}"

                )

                plotted = True

            ax.set_title(name)

            ax.set_xlabel(
                f"Radius ({length_label})"
            )

            ax.set_ylabel(

                f"{name} ({unit_label})"

                if unit_label else name

            )

            if plotted:

                if log_x:

                    ax.set_xscale("log")

                if quantity in log_y:

                    ax.set_yscale("log")

                ax.legend()

            else:

                ax.text(
                    0.5,
                    0.5,
                    "No valid measurements",
                    transform=ax.transAxes,
                    ha="center",
                    va="center"
                )

            if quantity in ("beta", "mean_radial_velocity", "mean_polar_velocity", "mean_azimuthal_velocity"):

                ax.axhline(0, color="gray", linestyle="--", alpha=0.7)

            ax.grid(alpha=0.2)

        for ax in list(axes.flat)[len(quantities):]:

            ax.set_visible(False)

        fig.suptitle(
            f"Radial profiles — Cluster {cluster_id}"
        )

    return fig, axes