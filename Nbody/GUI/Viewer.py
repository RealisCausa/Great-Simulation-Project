"""Desktop snapshot viewer for the Nbody project (PySide6 + Matplotlib).

Run from the project root: python -m Nbody.GUI.Viewer [snapshot.npz]
"""
import sys
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtWidgets as QW
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from Nbody.Visualisation.Renderer import (
    ParticleRenderer, VIEW_PROJECTIONS, projection_axes, apply_dark_style, scale,
    centre_of_mass, reference_positions, fit_limit,
)
from Nbody.Visualisation.Diagnostics import diagnostic_series, draw_diagnostics
from .RunPanel import RunPanel
from Nbody.Visualisation.ParticleDiagnostics import particle_diagnostics, selected_potential

apply_dark_style()

def load_snapshot(path):
    # Support the two spellings used in the project history.
    try:
        from Nbody.Io.Snapshots import SnapshotSeries
    except ModuleNotFoundError as exc:
        if exc.name not in ('Nbody.Io', 'Nbody.Io.Snapshots'):
            raise
        from Nbody.IO.Snapshots import SnapshotSeries
    return SnapshotSeries.load(path)


def default_units(data):
    if data.units is None:
        return 'Code units', 'Code units'
    L, _ = scale(data, 'length', 'pc')
    duration = abs(float(data.time[-1] - data.time[0]))
    years = duration * scale(data, 'time', 'yr')[0]
    length = 'kpc' if L >= 1000 else ('pc' if L >= .01 else 'AU')
    time = 'Gyr' if years >= 1e9 else ('Myr' if years >= 1e6 else ('yr' if years >= 1 else 'day'))
    return length, time


class SnapshotViewer(QW.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Great N-body Simulator')
        self.resize(1250, 820)
        self.data = None
        self.ready = False
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.advance)

        self.open_button = QW.QPushButton('Open simulation…')
        self.open_button.clicked.connect(self.open_file)
        self.info = QW.QLabel('Open an NPZ snapshot series to begin.')
        self.info.setWordWrap(True)

        def combo(items):
            c = QW.QComboBox()
            c.addItems(items)
            return c

        self.backend = combo(['Matplotlib (CPU)', 'VisPy (GPU)'])
        self.projection = combo(list(VIEW_PROJECTIONS))
        self.reference = combo(['Origin', 'Centre of mass', 'Selected particle'])
        self.component = combo(['All particles'])
        self.colour = combo(['Uniform'])
        self.density_k = QW.QSpinBox()
        self.density_k.setRange(1, 256)
        self.density_k.setValue(32)
        self.density_k.setKeyboardTracking(False)
        self.density_k.setEnabled(False)
        self.density_k.setToolTip('Nearest massive neighbours; calculated in 3D across the whole system.')
        self.length = combo(['Code units', 'AU', 'pc', 'kpc', 'km', 'm'])
        self.time_unit = combo(['Code units', 'day', 'yr', 'Myr', 'Gyr'])
        self.cmap = combo(['viridis', 'plasma', 'magma', 'inferno', 'cividis', 'turbo'])
        self.limit = QW.QDoubleSpinBox()
        self.limit.setDecimals(6)
        self.limit.setRange(1e-6, 1e15)
        self.limit.setValue(5)
        self.limit.setKeyboardTracking(False)
        self.size = QW.QDoubleSpinBox()
        self.size.setRange(.1, 100)
        self.size.setValue(3)
        self.particle = QW.QSpinBox()
        self.particle.setRange(0, 0)
        self.trail = combo(['Off', 'Selected particle', 'All visible particles'])
        self.trail_length = QW.QSpinBox()
        self.trail_length.setRange(0, 2147483647)
        self.trail_length.setSpecialValueText('Full history')
        self.trail_length.setValue(200)
        self.trail_length.setKeyboardTracking(False)
        self.trail_length.setToolTip('Number of saved snapshots per trail; 0 shows full history.')
        self.fit_button = QW.QPushButton('Fit view to initial frame')
        self.fit_button.clicked.connect(self.fit_view)
        self.fps = QW.QSpinBox()
        self.fps.setRange(1, 60)
        self.fps.setValue(20)
        self.fps.valueChanged.connect(self.update_timer)

        form = QW.QFormLayout()
        for name, widget in [('Renderer', self.backend), ('Projection', self.projection), ('Reference', self.reference),
                             ('Population', self.component), ('Colour by', self.colour),
                             ('Density neighbours', self.density_k), ('Colour map', self.cmap), ('Length unit', self.length),
                             ('Time unit', self.time_unit), ('View half-width', self.limit),
                             ('Marker area (pt²)', self.size), ('Particle ID', self.particle),
                             ('Playback FPS', self.fps), ('Trails', self.trail),
                             ('Trail length (frames)', self.trail_length)]:
            form.addRow(name, widget)
        controls = QW.QWidget()
        side = QW.QVBoxLayout(controls)
        side.addWidget(self.open_button)
        side.addWidget(self.info)
        side.addLayout(form)
        side.addWidget(self.fit_button)
        side.addStretch()
        controls.setMinimumWidth(255)
        controls.setMaximumWidth(360)

        self.fig = Figure(layout='constrained')
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.gpu_canvas = None
        self.gpu_legend = None
        self.ax = self.fig.add_subplot()
        self.ax.set_title('No simulation loaded')
        view = QW.QWidget()
        view_layout = QW.QVBoxLayout(view)
        self.view_stack = QW.QStackedWidget()
        mpl_view = QW.QWidget()
        mpl_layout = QW.QVBoxLayout(mpl_view)
        mpl_layout.setContentsMargins(0, 0, 0, 0)
        mpl_layout.addWidget(NavigationToolbar2QT(self.canvas, self))
        mpl_layout.addWidget(self.canvas)
        self.view_stack.addWidget(mpl_view)
        self.gpu_view = QW.QWidget()
        self.gpu_layout = QW.QVBoxLayout(self.gpu_view)
        self.gpu_layout.setContentsMargins(0, 0, 0, 0)
        self.gpu_note = QW.QLabel('GPU: drag to pan/rotate; scroll to zoom. Long trails may be sampled.')
        self.gpu_note.setWordWrap(True)
        self.gpu_layout.addWidget(self.gpu_note)
        self.view_stack.addWidget(self.gpu_view)
        view_layout.addWidget(self.view_stack)

        self.diagnostic = QW.QListWidget()
        self.diagnostic.setSelectionMode(QW.QAbstractItemView.SelectionMode.NoSelection)
        self.diagnostic.setMaximumHeight(155)
        self.energy_button = QW.QPushButton('Kinetic + potential + total energy')
        self.energy_button.clicked.connect(self.select_energies)
        self.energy_button.setEnabled(False)
        self.clear_diagnostics_button = QW.QPushButton('Clear selection')
        self.clear_diagnostics_button.clicked.connect(lambda: self.set_diagnostics([]))
        self.diagnostic_status = QW.QLabel('')
        self.diagnostic_status.setWordWrap(True)
        self.vector = combo(['Magnitude', 'X', 'Y', 'Z'])
        self.analysis_scope = combo(['Entire system'])
        self.analysis_scope.addItem('Selected particle', 'particle')
        self.analysis_scope.setItemData(0, 'system')
        self.analysis_particle = QW.QSpinBox()
        self.analysis_particle.setRange(0, 0)
        self.analysis_particle.setEnabled(False)
        self.analysis_particle.setKeyboardTracking(False)
        self.analysis_body = QW.QLabel('')
        self.scope_potential = QW.QPushButton('Calculate potential energy')
        self.scope_potential.setEnabled(False)
        self.scope_info = QW.QLabel('')
        self.scope_info.setWordWrap(True)
        self.relative = QW.QCheckBox('Relative deviation (%)')
        self.dfig = Figure(layout='constrained')
        self.dcanvas = FigureCanvasQTAgg(self.dfig)
        self.dax = self.dfig.add_subplot()
        self.cursor = None
        analysis = QW.QWidget()
        analysis_layout = QW.QVBoxLayout(analysis)
        dcontrols = QW.QHBoxLayout()
        selection_panel = QW.QVBoxLayout()
        selection_panel.addWidget(QW.QLabel('Diagnostics — check curves to display'))
        selection_panel.addWidget(self.diagnostic)
        presets = QW.QHBoxLayout()
        presets.addWidget(self.energy_button)
        presets.addWidget(self.clear_diagnostics_button)
        presets.addStretch()
        selection_panel.addLayout(presets)
        scope_row = QW.QHBoxLayout()
        scope_row.addWidget(QW.QLabel('Analysis scope'))
        scope_row.addWidget(self.analysis_scope, 1)
        scope_row.addWidget(QW.QLabel('Particle ID'))
        scope_row.addWidget(self.analysis_particle)
        scope_row.addWidget(self.analysis_body)
        scope_row.addWidget(self.scope_potential)
        analysis_layout.addLayout(scope_row)
        analysis_layout.addWidget(self.scope_info)
        analysis_layout.addLayout(selection_panel)
        dcontrols.addWidget(self.vector)
        dcontrols.addWidget(self.relative)
        analysis_layout.addLayout(dcontrols)
        analysis_layout.addWidget(self.diagnostic_status)
        analysis_layout.addWidget(NavigationToolbar2QT(self.dcanvas, self))
        analysis_layout.addWidget(self.dcanvas)

        self.tabs = QW.QTabWidget()
        self.tabs.addTab(view, 'Visualisation')
        self.tabs.addTab(analysis, 'Analysis')
        self.tabs.currentChanged.connect(self.render_frame)

        self.play_button = QW.QPushButton('Play')
        self.play_button.clicked.connect(self.toggle_play)
        self.back_button = QW.QPushButton('◀')
        self.back_button.clicked.connect(lambda: self.slider.setValue(self.slider.value() - 1))
        self.next_button = QW.QPushButton('▶')
        self.next_button.clicked.connect(lambda: self.slider.setValue(self.slider.value() + 1))
        self.slider = QW.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.valueChanged.connect(self.render_frame)
        self.frame_label = QW.QLabel('Frame —')
        playback = QW.QHBoxLayout()
        for w in (self.play_button, self.back_button, self.next_button):
            playback.addWidget(w)
        playback.addWidget(self.slider, 1)
        playback.addWidget(self.frame_label)
        right = QW.QWidget()
        right_layout = QW.QVBoxLayout(right)
        right_layout.addWidget(self.tabs)
        right_layout.addLayout(playback)
        split = QW.QSplitter()
        split.addWidget(controls)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        self.setCentralWidget(split)

        self.backend.currentIndexChanged.connect(self.rebuild_view)
        for w in (self.projection, self.reference, self.component, self.length):
            w.currentIndexChanged.connect(self.fit_view)
        for w in (self.colour, self.cmap):
            w.currentIndexChanged.connect(self.rebuild_view)
        self.density_k.valueChanged.connect(self.rebuild_view)
        self.time_unit.currentIndexChanged.connect(self.change_time_unit)
        self.limit.valueChanged.connect(self.apply_limits)
        self.size.valueChanged.connect(self.change_size)
        self.particle.valueChanged.connect(self.change_particle)
        self.trail.currentIndexChanged.connect(self.refresh_trails)
        self.trail_length.valueChanged.connect(self.refresh_trails)
        self.diagnostic.itemChanged.connect(self.rebuild_diagnostic)
        self.vector.currentIndexChanged.connect(self.rebuild_diagnostic)
        self.relative.toggled.connect(self.rebuild_diagnostic)
        self.analysis_scope.currentIndexChanged.connect(self.change_analysis_scope)
        self.analysis_particle.valueChanged.connect(self.change_analysis_scope)
        self.scope_potential.clicked.connect(self.calculate_scope_potential)

        self.run_panel = RunPanel(self)
        self.tabs.addTab(self.run_panel, 'Simulation')
        self.run_panel.result_ready.connect(self.open_result)
        self.tabs.currentChanged.connect(self.change_tab)

    def change_tab(self, index):
        if index == 2:
            self.stop()

    @QtCore.Slot(str)
    def open_result(self, path):
        if self.load_file(path):
            self.tabs.setCurrentIndex(0)

    def closeEvent(self, event):
        worker = self.run_panel.worker
        if worker is not None and worker.isRunning():
            event.ignore()
            answer = QW.QMessageBox.question(
                self, 'Simulation running',
                'Cancel the current simulation and close when it stops?',
                QW.QMessageBox.StandardButton.Yes | QW.QMessageBox.StandardButton.No,
                QW.QMessageBox.StandardButton.No)
            if answer == QW.QMessageBox.StandardButton.Yes:
                worker = self.run_panel.worker
                if worker is not None and worker.isRunning():
                    worker.finished.connect(self.close, QtCore.Qt.ConnectionType.QueuedConnection)
                    self.run_panel.cancel()
                    if not worker.isRunning():
                        QtCore.QTimer.singleShot(0, self.close)
                else:
                    QtCore.QTimer.singleShot(0, self.close)
            return
        self.stop()
        self.dispose_gpu()
        super().closeEvent(event)

    def open_file(self):
        path, _ = QW.QFileDialog.getOpenFileName(self, 'Open simulation', '', 'NumPy snapshots (*.npz)')
        if path:
            self.load_file(path)

    def load_file(self, path):
        self.stop()
        try:
            data = load_snapshot(path)
            if data.N_frames < 1 or data.N < 1 or data.r.shape != (data.N_frames, data.N, 3):
                raise ValueError('Invalid or empty snapshot series')
            com = centre_of_mass(data) if data.m.sum() > 0 else None
            series = diagnostic_series(data, com)
            L, T = default_units(data)
        except Exception as exc:
            QW.QMessageBox.critical(self, 'Unable to open simulation', str(exc))
            return False
        self.ready = False
        self.data, self.com, self.series = data, com, series
        self.system_series = series
        self.scope_ids = None
        self.scope_cache = None
        self.scope_info.setText('Entire system — recorded diagnostics')
        self.scope_potential.setEnabled(False)
        self.analysis_body.clear()
        self.analysis_particle.setEnabled(False)
        with QtCore.QSignalBlocker(self.analysis_scope), QtCore.QSignalBlocker(self.analysis_particle):
            self.analysis_scope.clear()
            self.analysis_scope.addItem('Entire system', 'system')
            self.analysis_scope.addItem('Selected particle', 'particle')
            if data.labels is not None:
                for name in np.unique(data.labels):
                    self.analysis_scope.addItem(f'Population: {name}', ('label', str(name)))
            self.analysis_particle.setRange(0, data.N - 1)
            self.analysis_particle.setValue(0)
        self.info.setText(f'{Path(path).name}\n{data.N:,} particles · {data.N_frames:,} frames')
        self.component.clear()
        self.component.addItem('All particles', None)
        self.categories = None
        if data.labels is not None:
            self.categories = np.unique(data.labels)
            for name in self.categories:
                self.component.addItem(str(name), str(name))
        self.colour.clear()
        self.colour.addItems(['Uniform', 'Mass', 'Radius'])
        if np.count_nonzero(data.m > 0) >= 2:
            self.colour.addItem('Density')
        if data.v is not None:
            self.colour.addItem('Speed')
        if data.a is not None:
            self.colour.addItem('Acceleration')
        if self.categories is not None:
            self.colour.addItem('Component')
        self.reference.setCurrentText('Centre of mass' if com is not None else 'Origin')
        self.length.setCurrentText(L)
        self.time_unit.setCurrentText(T)
        self.particle.setRange(0, data.N - 1)
        self.particle.setValue(0)
        self.slider.setRange(0, data.N_frames - 1)
        self.slider.setValue(0)
        self.populate_diagnostics(preserve=False)
        self.ready = True
        self.fit_view()
        self.rebuild_diagnostic()
        return True

    def reference_id(self):
        ref = self.reference.currentText()
        if ref == 'Selected particle':
            return self.particle.value()
        if ref == 'Centre of mass' and self.com is not None:
            return 'com'
        return 'origin'

    def selection(self):
        component = self.component.currentData()
        if component is None:
            return np.arange(self.data.N)
        return np.flatnonzero(self.data.labels == component)

    def trail_selection(self):
        mode = self.trail.currentText()
        if mode == 'All visible particles':
            return 'all'
        if mode == 'Selected particle':
            return [self.particle.value()]
        return None

    def fit_view(self, *_):
        if not self.ready:
            return
        origin = reference_positions(self.data, self.reference_id(), self.com)
        L, _ = scale(self.data, 'length', self.length.currentText())
        width = fit_limit(self.data, self.selection(), origin,
                          projection_axes(self.projection.currentText()), L, robust=True)
        with QtCore.QSignalBlocker(self.limit):
            self.limit.setValue(max(width, 1e-6))
        self.rebuild_view()
        self.rebuild_diagnostic()

    def dispose_gpu(self):
        if self.gpu_canvas is not None:
            native = self.gpu_canvas.native
            self.gpu_layout.removeWidget(native)
            self.gpu_canvas.close()
            native.deleteLater()
            self.gpu_canvas = None
        if self.gpu_legend is not None:
            self.gpu_layout.removeWidget(self.gpu_legend)
            self.gpu_legend.deleteLater()
            self.gpu_legend = None

    def draw_gpu_legend(self):
        renderer = self.renderer
        if renderer.norm is None:
            return
        from matplotlib.cm import ScalarMappable
        fig = Figure(figsize=(6, .9), layout='constrained')
        cax = fig.add_subplot(111)
        mappable = ScalarMappable(norm=renderer.norm, cmap=renderer.cmap)
        cb = fig.colorbar(mappable, cax=cax, orientation='horizontal', label=renderer.colour_label)
        if renderer.mode == 'Component':
            cb.set_ticks(np.arange(len(renderer.categories)), labels=renderer.categories)
        self.gpu_legend = FigureCanvasQTAgg(fig)
        self.gpu_legend.setFixedHeight(85)
        self.gpu_layout.addWidget(self.gpu_legend)
        self.gpu_legend.draw_idle()

    def redraw_view(self):
        if self.backend.currentIndex() == 0:
            self.canvas.draw_idle()
        elif self.gpu_canvas is not None:
            self.gpu_canvas.update()

    def rebuild_view(self, *_):
        if not self.ready:
            return
        self.density_k.setEnabled(self.colour.currentText() == 'Density')
        gpu = self.backend.currentIndex() == 1
        self.dispose_gpu()
        try:
            args = dict(projection=self.projection.currentText(),
                reference=self.reference_id(), com=self.com,
                indices=self.selection(), colour_by=self.colour.currentText(),
                cmap=self.cmap.currentText(), length_unit=self.length.currentText(),
                time_unit=self.time_unit.currentText(), limit=self.limit.value(),
                particle_size=self.size.value(), trails=self.trail_selection(),
                trail_length=self.trail_length.value(), frame=self.slider.value(),
                density_k=self.density_k.value())
            if gpu:
                import vispy
                vispy.use(app='pyside6')
                from vispy import scene
                from Nbody.Visualisation.VisPyRenderer import VisPyRenderer
                self.gpu_canvas = scene.SceneCanvas(show=False, bgcolor='#181818', keys=None)
                self.gpu_layout.addWidget(self.gpu_canvas.native, 1)
                self.renderer = VisPyRenderer(self.data, self.gpu_canvas, **args)
                self.draw_gpu_legend()
                self.view_stack.setCurrentIndex(1)
                self.gpu_canvas.native.show()
            else:
                self.renderer = ParticleRenderer(self.data, self.fig, **args)
                self.view_stack.setCurrentIndex(0)
        except Exception as exc:
            self.stop()
            if gpu:
                self.dispose_gpu()
                QW.QMessageBox.warning(self, 'GPU renderer unavailable', f'{exc}\nReturning to Matplotlib.')
                self.backend.setCurrentIndex(0)
            else:
                QW.QMessageBox.warning(self, 'Cannot render view', str(exc))
                if self.colour.currentText() != 'Uniform':
                    self.colour.setCurrentText('Uniform')
            return
        self.render_frame(force=True)

    def apply_limits(self, *_):
        if self.ready and hasattr(self, 'renderer'):
            self.renderer.set_limit(self.limit.value())
            self.redraw_view()

    def change_size(self, *_):
        if self.ready and hasattr(self, 'renderer'):
            self.renderer.set_size(self.size.value())
            self.redraw_view()

    def change_particle(self, *_):
        if self.ready:
            if self.reference.currentText() == 'Selected particle':
                self.fit_view()
            else:
                self.refresh_trails()

    def change_time_unit(self, *_):
        if self.ready:
            self.renderer.set_time_unit(self.time_unit.currentText())
            self.rebuild_diagnostic()
            self.render_frame(force=True)

    def refresh_trails(self, *_):
        if self.ready:
            self.renderer.set_trails(self.trail_selection(), self.trail_length.value())
            self.render_frame(force=True)

    def render_frame(self, *_, force=False):
        if not self.ready or not hasattr(self, 'renderer'):
            return
        f = self.slider.value()
        t = self.data.time[f] * self.renderer.T
        self.frame_label.setText(f'{f + 1}/{self.data.N_frames} | {t:.5g} {self.renderer.T_unit}')
        if self.tabs.currentIndex() == 0 or force:
            self.renderer.render(f)
            self.redraw_view()
        if self.cursor is not None:
            self.cursor.set_xdata([t, t])
            if self.tabs.currentIndex() == 1 or force:
                self.dcanvas.draw_idle()

    def populate_diagnostics(self, preserve=True):
        previous = set(self.selected_diagnostics()) if preserve else set()
        keys = set(self.series)
        checked = previous & keys
        if not checked and keys and (not preserve or previous):
            checked = {next(k for k in ('total_energy', 'kinetic_energy', 'mass', *sorted(keys)) if k in keys)}
        with QtCore.QSignalBlocker(self.diagnostic):
            self.diagnostic.clear()
            for key in sorted(keys):
                item = QW.QListWidgetItem(key.replace('_', ' '))
                item.setData(QtCore.Qt.ItemDataRole.UserRole, key)
                item.setFlags(item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(QtCore.Qt.CheckState.Checked if key in checked else QtCore.Qt.CheckState.Unchecked)
                self.diagnostic.addItem(item)
        self.energy_button.setEnabled(all(k in keys for k in ('kinetic_energy', 'potential_energy', 'total_energy')))

    def change_analysis_scope(self, *_):
        if not self.ready:
            return
        self.stop()
        scope = self.analysis_scope.currentData()
        self.analysis_particle.setEnabled(scope == 'particle')
        self.analysis_body.clear()
        self.scope_potential.setEnabled(False)
        if scope == 'system':
            self.scope_ids = None
            self.series = self.system_series
            self.scope_info.setText('Entire system — recorded diagnostics')
        else:
            if scope == 'particle':
                i = self.analysis_particle.value()
                ids = np.array([i], dtype=np.int64)
                name = str(self.data.labels[i]) if self.data.labels is not None else f'Particle {i}'
                self.analysis_body.setText(name)
            else:
                name = scope[1]
                ids = np.flatnonzero(self.data.labels == name)
            self.scope_ids = ids
            # Cache only the most recent scope, not every particle's history.
            key = tuple(ids.tolist())
            try:
                if self.scope_cache is not None and self.scope_cache[0] == key:
                    self.series = self.scope_cache[1]
                else:
                    self.series = particle_diagnostics(self.data, ids)
                    self.scope_cache = (key, self.series)
                work = self.data.N_frames * len(ids) * self.data.N
                note = f'{name} — {len(ids):,} particle(s); original simulation frame. Energy uses half of each pair interaction.'
                if 'potential_energy' not in self.series and work <= 2_000_000:
                    try:
                        self.add_scope_potential()
                    except Exception as exc:
                        note += f' Potential unavailable: {exc}'
                if 'potential_energy' not in self.series:
                    self.scope_potential.setEnabled(True)
                    note += ' Calculate potential energy to enable potential and total energy.'
                self.scope_info.setText(note)
            except Exception as exc:
                self.series = {}
                self.scope_cache = None
                self.scope_info.setText(f'Cannot calculate selected diagnostics: {exc}')
        self.populate_diagnostics()
        self.rebuild_diagnostic()

    def add_scope_potential(self):
        U = selected_potential(self.data, self.scope_ids)
        self.series['potential_energy'] = U
        if 'kinetic_energy' in self.series:
            self.series['total_energy'] = self.series['kinetic_energy'] + U

    def calculate_scope_potential(self, *_):
        if not self.ready or self.scope_ids is None:
            return
        work = self.data.N_frames * len(self.scope_ids) * self.data.N
        if work > 2_000_000:
            answer = QW.QMessageBox.question(self, 'Exact potential energy',
                f'Approximately {work:,} pair evaluations. The viewer will be busy until this finishes. Continue?',
                QW.QMessageBox.StandardButton.Yes | QW.QMessageBox.StandardButton.No,
                QW.QMessageBox.StandardButton.No)
            if answer != QW.QMessageBox.StandardButton.Yes:
                return
        self.stop()
        QW.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            self.add_scope_potential()
        except Exception as exc:
            QW.QMessageBox.warning(self, 'Potential energy unavailable', str(exc))
            return
        finally:
            QW.QApplication.restoreOverrideCursor()
        self.scope_potential.setEnabled(False)
        self.scope_info.setText(self.scope_info.text().split(' Calculate potential energy')[0] + ' Exact potential calculated.')
        self.populate_diagnostics()
        self.rebuild_diagnostic()

    def selected_diagnostics(self):
        return [
            item.data(QtCore.Qt.ItemDataRole.UserRole)
            for i in range(self.diagnostic.count())
            if (item := self.diagnostic.item(i)).checkState() == QtCore.Qt.CheckState.Checked
        ]

    def set_diagnostics(self, keys):
        with QtCore.QSignalBlocker(self.diagnostic):
            for i in range(self.diagnostic.count()):
                item = self.diagnostic.item(i)
                key = item.data(QtCore.Qt.ItemDataRole.UserRole)
                item.setCheckState(QtCore.Qt.CheckState.Checked if key in keys else QtCore.Qt.CheckState.Unchecked)
        self.rebuild_diagnostic()

    def select_energies(self):
        with QtCore.QSignalBlocker(self.relative):
            self.relative.setChecked(False)
        self.set_diagnostics(['kinetic_energy', 'potential_energy', 'total_energy'])

    def rebuild_diagnostic(self, *_):
        if not self.ready:
            return
        self.cursor = None
        times, skipped = draw_diagnostics(
            self.dax, self.data, self.selected_diagnostics(),
            time_unit=self.time_unit.currentText(),
            length_unit=self.length.currentText(),
            relative=self.relative.isChecked(),
            component=self.vector.currentText(), series=self.series,
            default_physical=True, strict=False)
        self.diagnostic_status.setText('; '.join(skipped))
        if self.dax.lines:
            if self.scope_ids is not None:
                scope = self.analysis_scope.currentText()
                if self.analysis_scope.currentData() == 'particle':
                    scope = f'{self.analysis_body.text()} (ID {self.analysis_particle.value()})'
                self.dax.set_title(scope)
            self.cursor = self.dax.axvline(times[self.slider.value()], color='0.8',
                                          ls='--', lw=1, label='_nolegend_')
        self.dcanvas.draw_idle()

    def update_timer(self, *_):
        self.timer.setInterval(max(1, round(1000 / self.fps.value())))

    def toggle_play(self):
        if not self.ready:
            return
        if self.timer.isActive():
            self.stop()
        else:
            if self.slider.value() == self.slider.maximum():
                self.slider.setValue(0)
            self.update_timer()
            self.timer.start()
            self.play_button.setText('Pause')

    def advance(self):
        if self.slider.value() >= self.slider.maximum():
            self.stop()
        else:
            self.slider.setValue(self.slider.value() + 1)

    def stop(self):
        self.timer.stop()
        self.play_button.setText('Play')


def main():
    app = QW.QApplication(sys.argv[:1])
    window = SnapshotViewer()
    if len(sys.argv) > 1:
        window.load_file(sys.argv[1])
    window.show()
    return app.exec()


if __name__ == '__main__':
    raise SystemExit(main())
