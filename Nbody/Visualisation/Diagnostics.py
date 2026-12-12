import numpy as np
import matplotlib.pyplot as plt

from Nbody.Visualisation.Renderer import (scale, centre_of_mass)


Diag_Scales = {

    "mass": ("mass", "solMass"),

    "kinetic_energy": ("energy", "J"),
    "internal_kinetic_energy": ("energy", "J"),
    "potential_energy": ("energy", "J"),
    "total_energy": ("energy", "J"),
    "virial_term": ("energy", "J"),

    "linear_momentum": ("momentum", "kg m / s"),

    "angular_momentum": ("angular_momentum", "kg m2 / s"),

    "center_of_mass": ("length", None),

    "center_of_mass_velocity": ("velocity", "km / s"),

    "COM residual": ("length", None),

    "COM position": ("length", None)
}


Diagnostic_Units = {
    key: pair[0] for key, pair in Diag_Scales.items()
}


def plot_diagnostic(data, quantities, time_unit=None, unit=None, relative=False, ax=None):

    if isinstance(quantities, str):
        quantities = [quantities]

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5))
    else:
        fig = ax.figure

    
    time = data.physical("time", time_unit)

    if data.units is not None:
        ax.set_xlabel(f"Time ({time.unit})")

        time = time.value
    
    else:
        ax.set_xlabel("Time (code units)")
    
    for quantity in quantities:

        if quantity not in data.diagnostics:

            raise ValueError(f"{quantity} was not recorded")
        
        values = data.diagnostics[quantity]

        if values.ndim == 2:

            values = np.linalg.norm(values, axis=1)

        
        label = quantity.replace("_", " ").capitalize()

        if relative:

            if values[0] == 0:
                raise ValueError("Relative deviation undefined for zero initial value")
            
            values = (100 * (values - values[0]) / abs(values[0]))

        
        elif (data.units is not None and quantity in Diagnostic_Units):
            values = data.units.from_code(values, Diagnostic_Units[quantity], unit)

            label += f" ({values.unit})"

            values = values.value

        elif unit is not None:

            raise ValueError(f"No physical conversion available for {quantity}")
        
        ax.plot(time, values, label=label)
    
    ax.set_ylabel("Relative deviation (%)" if relative else "Value")

    ax.grid(alpha=0.3)
    ax.legend()

    return fig, ax


def diagnostic_series(data, com):

    result = dict(data.diagnostics)

    if com is not None:

        result["COM position"] = com

        if data.v is not None:

            v0 = (data.m @ data.v[0] / data.m.sum())

        elif "center_of_mass_velocity" in result:

            v0 = result["center_of_mass_velocity"][0]

        else:

            v0 = None

        if v0 is not None:

            expected = (com[0] + (data.time - data.time[0])[:, None]* v0)

            result["COM residual"] = com - expected

    return result


def draw_diagnostics(
    ax,
    data,
    quantities,
    *,
    time_unit=None,
    unit=None,
    relative=False,
    component="Magnitude",
    length_unit=None,
    series=None,
    default_physical=False,
    strict=True):

    if isinstance(quantities, str):

        quantities = [quantities]

    if series is None:

        com = (centre_of_mass(data) if data.m.sum() > 0 else None)

        series = diagnostic_series(data, com)

    T, time_label = scale(data, "time", time_unit)

    times = data.time * T

    ax.clear()

    ax.set_xlabel(f"Time ({time_label})")

    curves = []
    skipped = []

    for key in quantities:

        try:

            if key not in series:

                raise ValueError(f"{key} was not recorded")

            values = np.asarray(series[key])

            label = key.replace("_", " ")

            # Vector quantities
            if (
                values.ndim == 2
                and values.shape[1] == 3
            ):

                if component == "Magnitude":

                    values = np.linalg.norm(values, axis=1)

                else:

                    values = values[:, "XYZ".index(component)]

                label += f" [{component}]"

            if (values.ndim != 1 or len(values) != data.N_frames):

                raise ValueError(f"{key}: unsupported shape")

            # Relative deviations
            if relative:

                if (values[0] == 0 or not np.isfinite(values[0])):

                    raise ValueError(f"{key}: zero/nonfinite initial value")

                values = (100 * (values - values[0]) / abs(values[0]))

                dimension = "relative"
                name = "%"

            # Physical quantities
            elif key in Diag_Scales:

                dimension, preferred = Diag_Scales[key]

                target = (
                    unit
                    if unit is not None
                    else (
                        preferred or length_unit
                        if default_physical
                        else None
                    )
                )

                factor, name = scale(
                    data,
                    dimension,
                    target
                )

                values = values * factor

            # Dimensionless quantities
            elif key == "virial_ratio":

                if unit is not None:

                    raise ValueError("Virial ratio is dimensionless")

                dimension = "dimensionless"
                name = ""

            # Additional unknown quantities
            else:

                if unit is not None:

                    raise ValueError(f"No physical conversion available for {key}")

                dimension = f"unknown:{key}"
                name = "code units"

            curves.append((label, values, dimension, name))

        except (ValueError, TypeError) as exc:

            if strict:

                raise

            skipped.append(str(exc))

    # No quantities available
    if not curves:

        ax.set_title("No plottable selected diagnostics" if quantities
            else "Select one or more diagnostics")

        return times, skipped

    # Check compatibility of physical dimensions
    if len({(d, n) for _, _, d, n in curves}) > 1:

        message = (
            "Different dimensions cannot share an absolute y-axis. "
            "Select compatible quantities or enable relative deviation."
        )

        if strict:

            raise ValueError(message)

        ax.set_title("Select quantities with the same physical units")

        skipped.append(message)

        return times, skipped

    # Draw the curves
    for label, values, _, _ in curves:

        ax.plot(times, values, label=label)

    dimension, name = curves[0][2:]

    ylabel = (
        "Relative deviation (%)"
        if relative
        else (curves[0][0] if dimension.startswith("unknown:") else dimension.replace("_", " ").capitalize()))

    if not relative and name:

        ylabel += f" ({name})"

    ax.set_ylabel(ylabel)

    ax.grid(alpha=0.25)

    ax.legend(loc="best")

    return times, skipped


def plot_diagnostic(
    data,
    quantities,
    time_unit=None,
    unit=None,
    relative=False,
    ax=None,
    component="Magnitude"):

    if ax is None:

        fig, ax = plt.subplots(figsize=(10, 5))

    else:

        fig = ax.figure

    if data.units is None and (time_unit is not None or unit is not None):

        raise ValueError("No physical unit system available")

    draw_diagnostics(
        ax,
        data,
        quantities,

        time_unit=time_unit,
        unit=unit,
        relative=relative,
        component=component)

    return fig, ax