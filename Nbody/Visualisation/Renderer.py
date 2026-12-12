"""Shared, backend-independent Matplotlib particle rendering."""
import numpy as np
from matplotlib import colormaps, style
from matplotlib.colors import Normalize, BoundaryNorm, LogNorm
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from Nbody.Diagnostics.Density import local_density

PROJECTIONS = {'XY': (0, 1), 'XZ': (0, 2), 'YZ': (1, 2), '3D': (0, 1, 2)}
VIEW_PROJECTIONS = {
    **{name: (name,) for name in PROJECTIONS},
    'XY + XZ': ('XY', 'XZ'),
    'XY + YZ': ('XY', 'YZ'),
    'XY + XZ + YZ': ('XY', 'XZ', 'YZ'),
}


def projection_axes(projection):
    """All coordinates covered by the requested view, for common limits."""
    return tuple(sorted({axis for name in VIEW_PROJECTIONS[projection.upper()]
                         for axis in PROJECTIONS[name]}))


DARK_STYLE = {'figure.facecolor': '#181818', 'axes.facecolor': '#181818',
              'savefig.facecolor': '#181818', 'grid.alpha': .2}

def apply_dark_style():
    style.use(['dark_background', DARK_STYLE])

def scale(data, quantity, unit):
    """One code unit in the requested display unit."""
    if unit == 'Code units' or data.units is None:
        return 1.0, 'code units'
    q = data.units.from_code(1.0, quantity, unit)
    return float(q.value), str(q.unit)


def centre_of_mass(data):
    if data.m.sum() <= 0:
        raise ValueError('Centre of mass is undefined for zero total mass')
    return np.einsum('n,fnc->fc', data.m, data.r) / data.m.sum()


def reference_positions(data, reference='origin', com=None):
    if isinstance(reference, (int, np.integer)):
        if not 0 <= reference < data.N:
            raise ValueError('Invalid reference particle')
        return data.r[:, reference]
    if reference.lower() in ('com', 'centre of mass', 'center of mass'):
        return centre_of_mass(data) if com is None else com
    if reference.lower() == 'origin':
        return np.zeros((data.N_frames, 3))
    raise ValueError('Unknown reference frame')


def fit_limit(data, indices, origin, axes, factor, robust=False):
    coords = (data.r[0, indices] - origin[0]) * factor
    extent = np.max(np.abs(coords[:, axes]), axis=1)
    width = 1.1 * (np.percentile(extent, 95) if robust and len(extent) > 100 else extent.max())
    return float(width) if width > 0 else 1.0


class ParticleDisplayData:
    """Shared display data and colour scaling, independent of graphical artists."""
    def __init__(self, data, projection='xy', colour_by=None, reference='origin',
                 length_unit=None, time_unit=None, indices=None, com=None, density_k=32):
        self.data = data
        if data.N_frames < 1 or data.N < 1:
            raise ValueError('Empty snapshot series')
        self.planes = VIEW_PROJECTIONS[projection.upper()]
        self.axes = PROJECTIONS[self.planes[0]]  # primary view (compatibility)
        self.is_3d = self.planes == ('3D',)
        self.density_k = density_k
        self._density_cache = None
        self.indices = self._ids(np.arange(data.N) if indices is None else indices)
        if not len(self.indices):
            raise ValueError('No particles selected')
        self.origin = reference_positions(data, reference, com)
        self.L, self.L_unit = scale(data, 'length', length_unit)
        self.set_time_unit(time_unit)
        self.mode = 'Uniform' if colour_by is None else colour_by.capitalize()
        if self.mode not in ('Uniform', 'Mass', 'Speed', 'Acceleration', 'Radius', 'Component', 'Density'):
            raise ValueError(f'Unknown colour mode: {colour_by}')
        if self.mode == 'Speed' and data.v is None:
            raise ValueError('Velocities were not recorded')
        if self.mode == 'Acceleration' and data.a is None:
            raise ValueError('Accelerations were not recorded')
        if self.mode == 'Component':
            if data.labels is None:
                raise ValueError('Particle labels were not recorded')
            self.categories, self.category_ids = np.unique(data.labels, return_inverse=True)
        self.colour_factor = None
        physical = {'Mass': ('mass', 'solMass'), 'Speed': ('velocity', 'km / s'),
                    'Acceleration': ('acceleration', 'm / s2')}
        if self.mode in physical:
            self.colour_factor, self.colour_unit = scale(data, *physical[self.mode])
        elif self.mode == 'Radius':
            self.colour_factor, self.colour_unit = self.L, self.L_unit
        elif self.mode == 'Density':
            if data.units is None or length_unit == 'Code units':
                self.colour_factor, self.colour_unit = 1.0, 'code units'
            else:
                mass_factor, mass_unit = scale(data, 'mass', 'solMass')
                self.colour_factor = mass_factor / self.L**3
                self.colour_unit = f'{mass_unit}/{self.L_unit}³'

    def colour_mapping(self, cmap):
        data = self.data
        if self.mode != "Uniform":
            if self.mode == 'Component':
                n = len(self.categories)
                norm = BoundaryNorm(np.arange(n + 1) - .5, n)
                cmap = colormaps['tab20'].resampled(n)
                label = 'Component'
            else:
                frames = np.unique(np.linspace(0, data.N_frames - 1, min(8 if self.mode == 'Density' else 32, data.N_frames), dtype=int))
                ids = self.indices[::max(1, (len(self.indices) + 3999) // 4000)]
                sample = np.concatenate([self.values(f, ids) for f in frames])
                if self.mode == 'Density':
                    sample = sample[np.isfinite(sample) & (sample > 0)]
                    if not len(sample):
                        raise ValueError('No resolved positive densities in sampled frames')
                    lo, hi = np.percentile(sample, [1, 99])
                    if hi <= lo:
                        hi = lo * (1 + 1e-6)
                    norm = LogNorm(lo, hi, clip=True)
                else:
                    lo, hi = np.percentile(sample, [0, 99])
                    if hi <= lo:
                        hi = lo + max(1, abs(lo)) * 1e-12
                    norm = Normalize(lo, hi, clip=True)
                label = f'{self.mode} ({self.colour_unit})'
            return cmap, norm, label
        return None, None, None

    def _ids(self, ids):
        ids = np.asarray(ids, dtype=int)
        if ids.ndim != 1 or np.any(ids < 0) or np.any(ids >= self.data.N):
            raise ValueError('Invalid particle indices')
        return ids

    def positions(self, frame):
        return (self.data.r[frame, self.indices] - self.origin[frame]) * self.L

    def values(self, frame, ids):
        if self.mode == 'Uniform':
            return None
        if self.mode == 'Component':
            return self.category_ids[ids]
        if self.mode == 'Mass':
            return self.data.m[ids] * self.colour_factor
        if self.mode == 'Density':
            cached = self._density_cache
            if cached is not None and cached[0] == frame and np.array_equal(cached[1], ids):
                return cached[2]
            rho = local_density(self.data.r[frame], self.data.m,
                                k=self.density_k, indices=ids) * self.colour_factor
            self._density_cache = (frame, np.array(ids, copy=True), rho)
            return rho
        source = {'Speed': self.data.v, 'Acceleration': self.data.a, 'Radius': self.data.r}[self.mode]
        vectors = source[frame, ids]
        if self.mode == 'Radius':
            vectors = vectors - self.origin[frame]
        return np.linalg.norm(vectors, axis=1) * self.colour_factor

    def set_time_unit(self, unit):
        self.T, self.T_unit = scale(self.data, 'time', unit)

    def select_trails(self, trails, length):
        if length < 0:
            raise ValueError('Trail length must be nonnegative')
        self.trail_length = int(length)
        if isinstance(trails, str):
            if trails.lower() != 'all':
                raise ValueError('Unknown trail mode')
            self.trail_ids = self.indices
        elif trails is None:
            self.trail_ids = np.empty(0, dtype=int)
        else:
            self.trail_ids = self._ids(trails)

    def trail_paths(self, frame, max_vertices=None):
        start = 0 if self.trail_length == 0 else max(0, frame - self.trail_length + 1)
        frames = np.arange(start, frame + 1)
        if max_vertices is not None and len(self.trail_ids):
            keep = max(2, max_vertices // len(self.trail_ids))
            if len(frames) > keep:
                frames = np.linspace(start, frame, keep, dtype=int)
        return (self.data.r[frames[:, None], self.trail_ids[None, :], :]
                - self.origin[frames, None, :]) * self.L


class ParticleRenderer(ParticleDisplayData):
    """Matplotlib renderer, sharing data preparation with the GPU renderer."""
    def __init__(self, data, fig, projection='xy', colour_by=None,
                 reference='origin', length_unit=None, time_unit=None,
                 limit=None, particle_size=3, cmap='viridis', indices=None,
                 trails=None, trail_length=100, frame=0, com=None,
                 robust_fit=False, density_k=32):
        super().__init__(data, projection, colour_by, reference, length_unit,
                         time_unit, indices, com, density_k)
        self.fig = fig
        fig.clear()
        self.views = []
        r = self.positions(frame)
        kwargs = {'s': particle_size, 'alpha': .8}
        values = self.values(frame, self.indices)
        cmap, norm, label = self.colour_mapping(cmap)
        if values is not None:
            kwargs.update(c=values, cmap=cmap, norm=norm)
        for j, plane in enumerate(self.planes):
            axes = PROJECTIONS[plane]
            ax = fig.add_subplot(1, len(self.planes), j + 1,
                                 projection='3d' if plane == '3D' else None)
            if plane == '3D':
                scatter = ax.scatter(*r.T, depthshade=False, **kwargs)
                ax.set_box_aspect((1, 1, 1))
                for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                    axis.set_pane_color(ax.get_facecolor())
                ax.set_zlabel(f'Z ({self.L_unit})')
            else:
                scatter = ax.scatter(r[:, axes[0]], r[:, axes[1]], **kwargs)
                ax.set_aspect('equal')
            names = 'XYZ'
            ax.set_xlabel(f'{names[axes[0]]} ({self.L_unit})')
            ax.set_ylabel(f'{names[axes[1]]} ({self.L_unit})')
            ax.set_title(plane)
            self.views.append({'ax': ax, 'axes': axes, 'scatter': scatter, 'trail': None})

        self.ax = self.views[0]['ax']
        self.scatter = self.views[0]['scatter']
        if values is not None:
            cbar = fig.colorbar(self.scatter, ax=[view['ax'] for view in self.views],
                               label=label, shrink=.8)
            if self.mode == 'Component':
                cbar.set_ticks(np.arange(len(self.categories)), labels=self.categories)
        self.title = fig.suptitle('')
        self.set_trails(trails, trail_length)
        self.set_limit(fit_limit(data, self.indices, self.origin,
                                 projection_axes(projection), self.L, robust_fit)
                       if limit is None else limit)
        self.render(frame)

    def set_limit(self, width):
        if not np.isfinite(width) or width <= 0:
            raise ValueError('View half-width must be positive')
        for view in self.views:
            ax = view['ax']
            ax.set_xlim(-width, width)
            ax.set_ylim(-width, width)
            if len(view['axes']) == 3:
                ax.set_zlim(-width, width)

    def set_size(self, size):
        for view in self.views:
            view['scatter'].set_sizes([size])

    def set_trails(self, trails=None, length=100):
        self.select_trails(trails, length)
        ids = self.trail_ids
        for view in self.views:
            if len(ids) and view['trail'] is None:
                cls = Line3DCollection if len(view['axes']) == 3 else LineCollection
                view['trail'] = cls([], linewidths=.9, alpha=.65)
                view['ax'].add_collection(view['trail'], autolim=False)
            if view['trail'] is not None:
                view['trail'].set_visible(bool(len(ids)))
        self.trail_collection = self.views[0]['trail']  # compatibility

    def update_trails(self, frame):
        if not len(self.trail_ids):
            return
        ids = self.trail_ids
        paths = self.trail_paths(frame)
        values = self.values(frame, ids)
        colours = 'tab:orange' if values is None else self.scatter.to_rgba(values)
        for view in self.views:
            segments = paths[:, :, view['axes']].transpose(1, 0, 2)
            view['trail'].set_segments(segments)
            view['trail'].set_color(colours)

    def render(self, frame):
        if not 0 <= frame < self.data.N_frames:
            raise IndexError('Invalid frame')
        r = self.positions(frame)
        values = self.values(frame, self.indices)
        artists = []
        for view in self.views:
            scatter, axes = view['scatter'], view['axes']
            if len(axes) == 3:
                scatter.set_offsets(r[:, :2])
                scatter.set_3d_properties(r[:, 2], zdir='z')
            else:
                scatter.set_offsets(r[:, axes])
            if values is not None:
                scatter.set_array(values)
            artists.append(scatter)
            if view['trail'] is not None:
                artists.append(view['trail'])
        self.update_trails(frame)
        self.title.set_text(f't = {self.data.time[frame] * self.T:.5g} {self.T_unit}')
        return [*artists, self.title]
