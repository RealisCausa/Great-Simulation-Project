import numpy as np
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation

from Nbody.Visualisation.Renderer import (ParticleRenderer, reference_positions, scale as _display_scale, Dark_Style, View_Projections)

def animate(
    data,
    projection="xy",
    colour_by=None,
    reference="origin",
    length_unit=None,
    time_unit=None,
    limit=None,
    particle_size=3,
    cmap="viridis",
    fps=30,
    frame_stride=1,
    indices=None,
    trails=None,
    trail_length=100,
    dark=False, density_k=32):

    if fps <= 0 or frame_stride < 1:

        raise ValueError("Invalid animation parameters")

    if data.N_frames < 1:

        raise ValueError("Empty snapshot series")

    if data.units is None and any(x not in (None, "Code units") for x in (length_unit, time_unit)):

        raise ValueError("No physical unit system available")

    frames = np.arange(0, data.N_frames, frame_stride)

    if frames[-1] != data.N_frames - 1:

        frames = np.append(frames, data.N_frames - 1)

    with plt.style.context(["dark_background", Dark_Style] if dark else []):

        n_views = len(
            View_Projections[projection.upper()]
        )

        fig = plt.figure(
            figsize=(9, 8) if n_views == 1 else (6 * n_views, 6),
            layout="constrained"
        )

        renderer = ParticleRenderer(
            data,
            fig,

            projection=projection,
            colour_by=colour_by,
            reference=reference,

            length_unit=length_unit,
            time_unit=time_unit,

            limit=limit,
            particle_size=particle_size,
            cmap=cmap,

            indices=indices,

            trails=trails,
            trail_length=trail_length,
            density_k=density_k)

    animation = FuncAnimation(
        fig,
        renderer.render,

        frames=frames,

        interval=1000 / fps,

        blit=False,
        cache_frame_data=False)

    return fig, animation