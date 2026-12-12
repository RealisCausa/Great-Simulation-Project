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