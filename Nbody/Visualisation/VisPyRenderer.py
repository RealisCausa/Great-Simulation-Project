"""OpenGL particle renderer. No Qt widgets or playback timer are managed here."""
import numpy as np
from matplotlib import colormaps
from matplotlib.colors import to_rgba
from vispy import scene
from Nbody.Visualisation.Renderer import (
    ParticleDisplayData, PROJECTIONS, projection_axes, fit_limit,
)


class VisPyRenderer(ParticleDisplayData):
    def __init__(self, data, canvas, projection='xy', colour_by=None,
                 reference='origin', length_unit=None, time_unit=None,
                 limit=None, particle_size=3, cmap='viridis', indices=None,
                 trails=None, trail_length=100, frame=0, com=None,
                 robust_fit=False, density_k=32):
        super().__init__(data, projection, colour_by, reference, length_unit,
                         time_unit, indices, com, density_k)
        self.canvas = canvas
        self.cmap, self.norm, self.colour_label = self.colour_mapping(cmap)
        if isinstance(self.cmap, str):
            self.cmap = colormaps[self.cmap]
        self.views = []
        self.marker_area = particle_size
        self.frame = frame
        self.grid = canvas.central_widget.add_grid(spacing=4)
        for j, plane in enumerate(self.planes):
            axes = PROJECTIONS[plane]
            col = 2*j
            view = self.grid.add_view(row=1, col=col+1, border_color='#555555')
            title = scene.Label(f'{plane} ({self.L_unit})', color='white', font_size=11)
            title.height_max = 28
            self.grid.add_widget(title, row=0, col=col+1)
            if plane == '3D':
                view.camera = scene.TurntableCamera(fov=0, elevation=25, azimuth=35, up='+z')
                #scene.visuals.XYZAxis(parent=view.scene)
            else:
                view.camera = scene.PanZoomCamera(aspect=1)
                x = scene.AxisWidget(orientation='bottom', axis_label=f'XYZ'[axes[0]],
                                     axis_color='white', text_color='white', tick_color='white')
                y = scene.AxisWidget(orientation='left', axis_label=f'XYZ'[axes[1]],
                                     axis_color='white', text_color='white', tick_color='white')
                x.height_max = 48
                y.width_max = 65
                self.grid.add_widget(x, row=2, col=col+1)
                self.grid.add_widget(y, row=1, col=col)
                x.link_view(view)
                y.link_view(view)
            line = scene.visuals.Line(parent=view.scene, method='gl', width=1)
            line.visible = False
            markers = scene.visuals.Markers(parent=view.scene)
            # Depth testing for 3D; use opaque markers to avoid alpha sorting.
            markers.set_gl_state('opaque', depth_test=(plane == '3D'))
            self.views.append((view, axes, markers, line))
        self.select_trails(trails, trail_length)
        self.set_limit(fit_limit(data, self.indices, self.origin,
                                 projection_axes(projection), self.L, robust_fit)
                       if limit is None else limit)
        self.render(frame)

    def rgba(self, values, n, alpha=1.):
        if values is None:
            return np.tile(np.array([.35, .68, 1., alpha], dtype=np.float32), (n, 1))
        colours = np.asarray(self.cmap(self.norm(values)), dtype=np.float32)
        # Unresolved density is visibly grey, rather than misleadingly zero.
        colours[~np.isfinite(values)] = (.5, .5, .5, 1.)
        colours[:, 3] = alpha
        return colours

    def set_limit(self, width):
        if not np.isfinite(width) or width <= 0:
            raise ValueError('View half-width must be positive')
        for view, axes, _, _ in self.views:
            if len(axes) == 3:
                view.camera.set_range(x=(-width, width), y=(-width, width),
                                      z=(-width, width), margin=0)
            else:
                view.camera.rect = (-width, -width, 2*width, 2*width)
        self.canvas.update()

    def set_size(self, size):
        self.marker_area = size
        self.render(self.frame)

    def set_trails(self, trails=None, length=100):
        self.select_trails(trails, length)

    def render(self, frame):
        if not 0 <= frame < self.data.N_frames:
            raise IndexError('Invalid frame')
        self.frame = frame
        r = self.positions(frame)
        values = self.values(frame, self.indices)
        rgba = self.rgba(values, len(self.indices))
        paths = None
        if len(self.trail_ids) and frame > 0 and self.trail_length != 1:
            # Bound historical samples per particle for large populations.
            paths = self.trail_paths(frame, max_vertices=2_000_000).transpose(1, 0, 2)
            n, f, _ = paths.shape
            if f >= 2:
                # Explicit vertex-pair indices prevent connecting different bodies.
                starts = np.arange(n*f, dtype=np.uint32).reshape(n, f)[:, :-1].ravel()
                connect = np.column_stack((starts, starts + 1))
                if np.array_equal(self.trail_ids, self.indices):
                    trail_values = values
                else:
                    trail_values = self.values(frame, self.trail_ids)
                trail_rgba = np.repeat(self.rgba(trail_values, n, .65), f, axis=0)
        for _, axes, markers, line in self.views:
            markers.set_data(np.ascontiguousarray(r[:, axes], dtype=np.float32),
                             face_color=rgba, edge_width=0,
                             size=max(1., np.sqrt(self.marker_area) * 96/72))
            line.visible = paths is not None and paths.shape[1] >= 2
            if line.visible:
                line.set_data(pos=np.ascontiguousarray(paths[:, :, axes].reshape(-1, len(axes)), dtype=np.float32),
                              color=trail_rgba, connect=connect)
        self.canvas.update()
