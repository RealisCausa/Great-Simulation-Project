"""Qt simulation configuration; numerical work delegates to existing Nbody modules."""
from __future__ import annotations

import ast
import operator
import importlib
import inspect
import math
import os
import tempfile
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtWidgets as QW
from Nbody.GUI.PlanetPresets import PlanetPresetControls

ROOT = Path(__file__).resolve().parents[2]

Output_Folder = ROOT / "Outputs" / "Simulations"


_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def evaluate_number(text):
    """Evaluate real arithmetic only; never execute arbitrary Python code."""
    text = text.strip().replace('^', '**')
    if not text or len(text) > 256:
        raise ValueError('Enter a numeric expression of at most 256 characters')
    try:
        tree = ast.parse(text, mode='eval')
        if sum(1 for _ in ast.walk(tree)) > 100:
            raise ValueError('Expression is too complex')

        def visit(node):
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                value = float(node.value)
            elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
                value = _BINARY_OPERATORS[type(node.op)](visit(node.left), visit(node.right))
            elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
                value = _UNARY_OPERATORS[type(node.op)](visit(node.operand))
            else:
                raise ValueError('Only numbers and arithmetic operators are allowed')
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError('Result must be a finite real number')
            return value

        return float(visit(tree.body))
    except (SyntaxError, ArithmeticError, RecursionError, TypeError) as exc:
        raise ValueError('Invalid arithmetic expression') from exc


def _module(*names):
    for name in names:
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as e:
            if not (e.name == name or name.startswith(e.name + '.')):
                raise
    raise ImportError('Cannot find ' + ' or '.join(names))


def _function(module, *names):
    for name in names:
        fn = getattr(module, name, None)
        if callable(fn):
            return fn
    raise ImportError(f'{module.__name__}: expected one of {names}')


class Cancelled(Exception):
    pass


class RunControl:
    """Cooperative controls; no Qt objects accessed by the numerical thread."""
    def __init__(self):
        self.condition = threading.Condition()
        self.paused = False
        self.cancelled = False

    def set_paused(self, paused):
        with self.condition:
            self.paused = paused
            self.condition.notify_all()

    def cancel(self):
        with self.condition:
            self.cancelled = True
            self.condition.notify_all()

    def checkpoint(self):
        with self.condition:
            while self.paused and not self.cancelled:
                self.condition.wait()
            if self.cancelled:
                raise Cancelled()


class ControlledSimulation:
    """Recorder-compatible proxy. It delegates all actual integration."""
    def __init__(self, simulation, control, total, progress):
        self._simulation = simulation
        self._control = control
        self._total = total
        self._progress = progress
        self._done = 0
        self._last = 0.0

    def __getattr__(self, name):
        return getattr(self._simulation, name)

    def step(self):
        self.run(1)

    def run(self, steps):
        self._control.checkpoint()
        remaining = int(steps)
        while remaining > 0:
            self._control.checkpoint()
            chunk = min(remaining, 8)
            self._simulation.run(chunk)
            remaining -= chunk
            self._done += chunk
            now = time.monotonic()
            if now - self._last >= .12 or self._done >= self._total:
                self._progress(self._done, self._total)
                self._last = now
        self._control.checkpoint()


def prepare(config):
    from astropy import units as u
    from Nbody.Core.Units import UnitSystem
    from Nbody.Core.Simulation import Simulation
    from Nbody.Gravity.Barnes_Hut_Numba import BarnesHutLinear
    from Nbody.Integrators.Leapfrog import LeapfrogIntegrator

    kind = config['kind']
    p = config['physical']
    labels = None
    if kind == 'Stellar cluster':
        units = UnitSystem(p['a'] * u.pc, p['mass'] * u.Msun)
        stellar = _module('Nbody.Initial_Conditions.Stellar')
        plummer = _function(stellar, 'plummer_equi', 'plummer_equilibrium')
        P = plummer(p['N'], seed=config['seed'])
        labels = np.full(P.N, 'Star')
        if p['Q'] == 0:
            P.v[:] = 0
        else:
            conservation = _function(_module('Nbody.Diagnostics.Conservation'), 'conservation')
            eps = units.to_code(config['epsilon'] * u.pc, 'length')
            q = conservation(P, G=units.G_code, epsilon=eps)['virial_ratio']
            if not np.isfinite(q) or q <= 0:
                raise ValueError('Initial virial ratio is undefined or zero')
            P.v *= np.sqrt(p['Q'] / q)
        length_unit, time_unit = u.pc, u.yr
    elif kind == 'Planetary system':
        units = UnitSystem(1 * u.AU, p['mass'] * u.Msun)
        planetary = _module('Nbody.Initial_Conditions.Planetary')
        orbits = [planetary.Orbit(name=o[0], mass=units.to_code(o[1]*u.Mearth, 'mass'),
                  a=units.to_code(o[2]*u.AU, 'length'), e=o[3], i=np.deg2rad(o[4]),
                  Omega=np.deg2rad(o[5]), omega=np.deg2rad(o[6]), nu=np.deg2rad(o[7]))
                  for o in p['orbits']]
        P, labels = planetary.planetary_system(orbits, M_star=1., G=units.G_code)
        length_unit, time_unit = u.AU, u.day
    else:
        mass = p['M_disk'] + p['M_halo']
        units = UnitSystem(p['R_d'] * u.kpc, mass * u.Msun)
        galactic = _module('Nbody.Initial_Conditions.Galactic')
        P, labels = galactic.disk_galaxy(
            N_disk=p['N_disk'], N_halo=p['N_halo'],
            M_disk=p['M_disk']/mass, M_halo=p['M_halo']/mass,
            R_d=1., h_z=p['h_z']/p['R_d'], a_halo=p['a_halo']/p['R_d'],
            dispersion=p['dispersion'], G=units.G_code, seed=config['seed'])
        length_unit, time_unit = u.kpc, u.Myr
    epsilon = units.to_code(config['epsilon'] * length_unit, 'length')
    dt = units.to_code(config['actual_dt'] * time_unit, 'time')
    gravity = BarnesHutLinear(G=units.G_code, theta=config['theta'], epsilon=epsilon,
                             leaf_capacity=config['leaf_capacity'], max_depth=config['max_depth'],
                             parallel=config['parallel'])
    sim = Simulation(P, gravity, LeapfrogIntegrator(), dt=dt)
    return sim, labels, units


def record(config, sim, labels, units, control, progress):
    snapshots = _module('Nbody.Io.Snapshots', 'Nbody.IO.Snapshots')
    recorder = _function(snapshots, 'record_sim', 'record_simulation')
    proxy = ControlledSimulation(sim, control, config['steps'], progress)
    # Both versions of the existing recorder share this positional order.
    args = (proxy, config['steps'], config['save_every'], config['save_v'],
            config['save_a'], config['diagnostics'], labels, units)
    kwargs = {}
    if 'metadata' in inspect.signature(recorder).parameters:
        kwargs['metadata'] = {'configuration': config}
    result = recorder(*args, **kwargs)
    control.checkpoint()
    return result


def save_atomic(data, path, control):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.' + path.stem + '-', suffix='.npz', dir=path.parent)
    os.close(fd)
    try:
        control.checkpoint()
        data.save(tmp)
        control.checkpoint()
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


class SimulationThread(QtCore.QThread):
    progress = QtCore.Signal(int, int)
    phase = QtCore.Signal(str)
    completed = QtCore.Signal(str)
    failed = QtCore.Signal(str)
    cancelled = QtCore.Signal()

    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.config = config
        self.control = RunControl()

    def run(self):
        try:
            self.phase.emit('Initialising particles and gravity (first call may compile Numba)…')
            self.control.checkpoint()
            sim, labels, units = prepare(self.config)
            self.control.checkpoint()
            self.phase.emit('Integrating and recording snapshots…')
            data = record(self.config, sim, labels, units, self.control, self.progress.emit)
            self.phase.emit('Saving snapshots to disk…')
            save_atomic(data, self.config['path'], self.control)
            self.completed.emit(self.config['path'])
        except Cancelled:
            self.cancelled.emit()
        except Exception:
            self.failed.emit(traceback.format_exc())


class RunPanel(QW.QWidget):
    result_ready = QtCore.Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.worker = None
        self._paused = False
        layout = QW.QVBoxLayout(self)
        self.config_widget = QW.QWidget()
        content = QW.QVBoxLayout(self.config_widget)
        self.kind = QW.QComboBox()
        self.kind.addItems(['Stellar cluster', 'Planetary system', 'Galaxy'])
        content.addWidget(QW.QLabel('Physical system'))
        content.addWidget(self.kind)
        self.stack = QW.QStackedWidget()
        content.addWidget(self.stack)
        self.stellar = self._form_page([
            ('N', 'Number of stars', '5000'), ('mass', 'Total mass (solar masses)', '1e4'),
            ('a', 'Plummer radius (pc)', '1'), ('Q', 'Target initial virial ratio', '1')])
        self._planet_page()
        self.galaxy = self._form_page([
            ('N_disk', 'Disk particles', '5000'), ('N_halo', 'Halo particles', '10000'),
            ('M_disk', 'Disk mass (solar masses)', '2e10'), ('M_halo', 'Halo mass (solar masses)', '8e10'),
            ('R_d', 'Disk scale radius (kpc)', '3'), ('h_z', 'Disk vertical scale (kpc)', '0.15'),
            ('a_halo', 'Halo scale radius (kpc)', '15'), ('dispersion', 'Relative velocity dispersion', '0.1')],
            'Approximate initial conditions, not a fully equilibrated galaxy.')
        num = QW.QGroupBox('Integration and recording')
        form = QW.QFormLayout(num)
        self.fields = {}
        for key, label, value in [
            ('duration', 'Duration', '1.5e6'), ('dt', 'Requested timestep', '750'),
            ('epsilon', 'Softening length', '0.03'), ('theta', 'Barnes–Hut θ', '0.3'),
            ('leaf_capacity', 'Leaf capacity', '8'), ('max_depth', 'Maximum depth (0–21)', '21'),
            ('seed', 'Random seed', '42'), ('save_every', 'Save every N steps', '20')]:
            edit = QW.QLineEdit(value)
            edit.setToolTip("Arithmetic supported: e.g. 365.25 * 100, 1e6, 2**16")
            self.fields[key] = edit
            form.addRow(label, edit)
        self.duration_label = form.labelForField(self.fields['duration'])
        self.dt_label = form.labelForField(self.fields['dt'])
        self.eps_label = form.labelForField(self.fields['epsilon'])
        self.parallel = QW.QCheckBox('Parallel gravity')
        self.parallel.setChecked(True)
        self.save_v = QW.QCheckBox('Save velocities')
        self.save_v.setChecked(True)
        self.save_a = QW.QCheckBox('Save accelerations')
        self.diagnostics = QW.QCheckBox('Exact conservation diagnostics at each saved frame (O(N²))')
        self.diagnostics.setChecked(True)
        for w in (self.parallel, self.save_v, self.save_a, self.diagnostics):
            form.addRow(w)
        content.addWidget(num)
        self.path = QW.QLineEdit()
        self.path.setPlaceholderText(f'Automatic filename in {Output_Folder}')
        browse = QW.QPushButton('Browse…')
        browse.clicked.connect(self.browse)
        path_row = QW.QHBoxLayout()
        path_row.addWidget(self.path, 1)
        path_row.addWidget(browse)
        content.addWidget(QW.QLabel('Output NPZ file'))
        content.addLayout(path_row)
        self.auto_open = QW.QCheckBox('Open completed simulation in viewer')
        self.auto_open.setChecked(True)
        content.addWidget(self.auto_open)
        content.addStretch()
        scroll = QW.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.config_widget)
        layout.addWidget(scroll, 1)
        self.estimate = QW.QLabel('')
        self.estimate.setWordWrap(True)
        layout.addWidget(self.estimate)
        self.status = QW.QLabel('Ready')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.bar = QW.QProgressBar()
        self.bar.setRange(0, 1000)
        layout.addWidget(self.bar)
        buttons = QW.QHBoxLayout()
        self.start_button = QW.QPushButton('Start simulation')
        self.pause_button = QW.QPushButton('Pause')
        self.cancel_button = QW.QPushButton('Cancel')
        for w in (self.start_button, self.pause_button, self.cancel_button):
            buttons.addWidget(w)
        layout.addLayout(buttons)
        self.start_button.clicked.connect(self.start)
        self.pause_button.clicked.connect(self.pause)
        self.cancel_button.clicked.connect(self.cancel)
        self.kind.currentIndexChanged.connect(self.change_kind)
        for w in list(self.fields.values()) + list(self.stellar.values()) + list(self.galaxy.values()) + [self.star_mass]:
            w.textChanged.connect(self.refresh_estimate)
        for w in (self.save_v, self.save_a, self.diagnostics):
            w.toggled.connect(self.refresh_estimate)
        self.planets.itemChanged.connect(self.refresh_estimate)
        self.change_kind(0)
        self._busy(False)

    def _form_page(self, rows, note=None):
        page = QW.QWidget()
        form = QW.QFormLayout(page)
        fields = {}
        for key, label, value in rows:
            edit = QW.QLineEdit(value)
            form.addRow(label, edit)
            fields[key] = edit
        if note:
            label = QW.QLabel(note)
            label.setWordWrap(True)
            form.addRow(label)
        self.stack.addWidget(page)
        return fields

    def _planet_page(self):
        page = QW.QWidget()
        v = QW.QVBoxLayout(page)
        form = QW.QFormLayout()
        self.star_mass = QW.QLineEdit('1')
        form.addRow('Central star mass (solar masses)', self.star_mass)
        v.addLayout(form)
        self.planets = QW.QTableWidget(0, 8)
        self.planets.setHorizontalHeaderLabels(['Name', 'Mass (Earth)', 'a (AU)', 'e', 'i (°)', 'Ω (°)', 'ω (°)', 'ν (°)'])
        self.planets.horizontalHeader().setSectionResizeMode(QW.QHeaderView.ResizeMode.Stretch)
        self.planets.setMinimumHeight(155)
        v.addWidget(self.planets)
        for values in [('Earth',1,1,.0167,0,0,0,0), ('Mars',.1074,1.524,.0934,1.85,0,0,90),
                       ('Jupiter',317.83,5.203,.0489,1.3,0,0,180)]:
            self.add_planet(values)
        row = QW.QHBoxLayout()
        add = QW.QPushButton('Add planet')
        remove = QW.QPushButton('Remove selected rows')
        add.clicked.connect(lambda: self.add_planet())
        remove.clicked.connect(self.remove_planets)
        row.addWidget(add); row.addWidget(remove)
        v.addLayout(row)

        v.addWidget(PlanetPresetControls(self, page))

        self.stack.addWidget(page)

    def add_planet(self, values=None):
        i = self.planets.rowCount()
        self.planets.insertRow(i)
        if values is None:
            values = (f'Planet {i+1}', 1, i+1, 0, 0, 0, 0, 0)
        for j, value in enumerate(values):
            self.planets.setItem(i, j, QW.QTableWidgetItem(str(value)))

    def remove_planets(self):
        rows = {i.row() for i in self.planets.selectedIndexes()}
        for i in sorted(rows, reverse=True):
            self.planets.removeRow(i)
        self.refresh_estimate()

    def change_kind(self, index):
        self.stack.setCurrentIndex(index)
        t, l, duration, dt, eps, theta, every, parallel, diag = [
            ('yr', 'pc', '1.5e6', '750', '0.03', '0.3', '20', True, True),
            ('day', 'AU', '4383', '1', '0', '0', '10', False, True),
            ('Myr', 'kpc', '100', '0.05', '0.15', '0.5', '20', True, False)][index]
        self.duration_label.setText(f'Duration ({t})')
        self.dt_label.setText(f'Requested timestep ({t})')
        self.eps_label.setText(f'Softening ({l})')
        for key, val in [('duration', duration), ('dt', dt), ('epsilon', eps), ('theta', theta), ('save_every', every)]:
            self.fields[key].setText(val)
        self.parallel.setChecked(parallel)
        self.diagnostics.setChecked(diag)
        self.refresh_estimate()

    @staticmethod
    def number(text, name, minimum=0, integer=False, strict=False):
        try:
            val = evaluate_number(text)
        except ValueError as exc:
            raise ValueError(f'{name}: {exc}') from None
        if not math.isfinite(val) or val < minimum or (strict and val == minimum):
            raise ValueError(f'{name}: must be {">" if strict else "≥"} {minimum}')
        if integer:
            if not val.is_integer():
                raise ValueError(f'{name}: must be an integer')
            return int(val)
        return val

    def configuration(self):
        def field(key, minimum=0, integer=False, strict=False):
            return self.number(self.fields[key].text(), key, minimum, integer, strict)
        kind = self.kind.currentText()
        if kind == 'Stellar cluster':
            p = {k:self.number(w.text(), k, 1 if k=='N' else 0, k=='N', k in ('a','mass'))
                 for k,w in self.stellar.items()}
            if p['N'] < 2 and p['Q'] > 0:
                raise ValueError('At least two stars are needed for a positive virial ratio')
            N = p['N']
        elif kind == 'Galaxy':
            p = {k:self.number(w.text(), k, 1 if k=='N_disk' else 0, k.startswith('N_'),
                               k in ('M_disk','R_d','a_halo')) for k,w in self.galaxy.items()}
            if (p['N_halo']==0) != (p['M_halo']==0):
                raise ValueError('Halo count and mass must both be zero or both positive')
            N = p['N_disk'] + p['N_halo']
        else:
            p = {'mass': self.number(self.star_mass.text(),'Star mass',strict=True), 'orbits': []}
            for i in range(self.planets.rowCount()):
                row = [self.planets.item(i,j).text() if self.planets.item(i,j) else '' for j in range(8)]
                if not row[0].strip():
                    raise ValueError(f'Planet row {i+1}: enter a name')
                values = [self.number(row[j], f'Planet {i+1}, column {j+1}', minimum=-math.inf if j>=4 else 0, strict=j==2) for j in range(1,8)]
                if not 0 <= values[2] < 1:
                    raise ValueError('Eccentricity must be in [0, 1)')
                p['orbits'].append([row[0].strip(), *values])
            N = len(p['orbits']) + 1
        duration, dt = field('duration',strict=True), field('dt',strict=True)
        ratio = duration / dt
        if not math.isfinite(ratio) or ratio > 2_000_000_000:
            raise ValueError('Too many timesteps')
        steps = max(1, math.ceil(ratio - 1e-12))
        every = field('save_every',1,True)
        depth = field('max_depth',0,True)
        if depth > 21:
            raise ValueError('Maximum depth must not exceed 21')
        seed = field('seed',0,True)
        if seed > 2**53-1:
            raise ValueError('Seed exceeds supported range')
        frames = (steps+every-1)//every + 1
        config = dict(kind=kind, physical=p, N=N, duration=duration, requested_dt=dt,
                      actual_dt=duration/steps, steps=steps, save_every=every, frames=frames,
                      epsilon=field('epsilon'), theta=field('theta'), leaf_capacity=field('leaf_capacity',1,True),
                      max_depth=depth, seed=seed, parallel=self.parallel.isChecked(),
                      save_v=self.save_v.isChecked(), save_a=self.save_a.isChecked(),
                      diagnostics=self.diagnostics.isChecked())
        config['bytes'] = frames*N*3*8*(1+int(config['save_v'])+int(config['save_a']))
        return config

    def refresh_estimate(self, *_):
        try:
            c = self.configuration()
            self.estimate.setText(f"{c['N']:,} particles · {c['steps']:,} steps · {c['frames']:,} frames · "
                                  f"actual dt = {c['actual_dt']:.8g} · arrays ≈ {c['bytes']/2**20:,.1f} MiB")
        except (ValueError, OverflowError) as e:
            self.estimate.setText(str(e))

    def browse(self):
        path,_ = QW.QFileDialog.getSaveFileName(self,'Save simulation',str(Output_Folder / 'Simulation.npz'),'NumPy snapshots (*.npz)')
        if path:
            self.path.setText(path)

    def _busy(self, busy):
        self.config_widget.setEnabled(not busy)
        self.start_button.setEnabled(not busy)
        self.pause_button.setEnabled(busy)
        self.cancel_button.setEnabled(busy)
        if not busy:
            self._paused = False
            self.pause_button.setText('Pause')

    def start(self):
        if self.worker is not None:
            return
        try:
            c = self.configuration()
            path = Path(self.path.text().strip()).expanduser() if self.path.text().strip() else (Output_Folder/f"{c['kind'].replace(' ','_')}_{datetime.now():%Y%m%d_%H%M%S_%f}.npz")
            if not path.is_absolute():
                path = ROOT/path
            if path.suffix.lower() != '.npz':
                path = path.with_suffix('.npz')
            c['path'] = str(path)
        except (ValueError, OverflowError) as e:
            QW.QMessageBox.warning(self,'Invalid configuration',str(e)); return
        warnings = []
        if path.exists():
            warnings.append(f'Overwrite {path} on successful completion?')
        if c['bytes'] > 512*2**20:
            warnings.append(f"Snapshot arrays alone require ~{c['bytes']/2**30:.2f} GiB RAM. Saving/viewing may need more.")
        if c['diagnostics'] and c['N'] > 10000:
            warnings.append('Exact diagnostics scale quadratically in particle count and may dominate runtime.')
        if c['kind'] == 'Stellar cluster' and c['physical']['Q'] > 0 and c['N'] > 10000:
            warnings.append('Setting the initial virial ratio requires one exact pairwise energy/virial calculation.')
        if warnings and QW.QMessageBox.question(self,'Confirm simulation','\n\n'.join(warnings)+'\n\nContinue?',
                QW.QMessageBox.StandardButton.Yes | QW.QMessageBox.StandardButton.No,
                QW.QMessageBox.StandardButton.No) != QW.QMessageBox.StandardButton.Yes:
            return
        self._open_result = self.auto_open.isChecked()
        self.worker = SimulationThread(c,self)
        self.worker.progress.connect(self.on_progress)
        self.worker.phase.connect(self.status.setText)
        self.worker.completed.connect(self.completed)
        self.worker.failed.connect(self.failed)
        self.worker.cancelled.connect(self.cancelled)
        self.worker.finished.connect(self.finished)
        self.bar.setValue(0)
        self._busy(True)
        self.status.setText('Starting…')
        self.worker.start()

    @QtCore.Slot(int,int)
    def on_progress(self, done, total):
        self.bar.setValue(round(1000*done/total))
        if self._paused:
            return
        self.status.setText(f'Integrated {done:,} / {total:,} steps (recording diagnostics may take additional time)')

    def pause(self):
        if self.worker is None:
            return
        self._paused = not self._paused
        self.worker.control.set_paused(self._paused)
        self.pause_button.setText('Resume' if self._paused else 'Pause')
        self.status.setText('Pause requested; stops at next checkpoint.' if self._paused else 'Resuming…')

    def cancel(self):
        if self.worker is None:
            return
        self.worker.control.cancel()
        self.pause_button.setEnabled(False)
        self.cancel_button.setEnabled(False)
        self.status.setText('Cancelling at next checkpoint…')

    @QtCore.Slot(str)
    def completed(self, path):
        self.bar.setValue(1000)
        self.status.setText(f'Saved: {path}')
        if self._open_result:
            self.result_ready.emit(path)

    @QtCore.Slot(str)
    def failed(self, trace):
        self.status.setText('Simulation failed. No new output committed.')
        msg = QW.QMessageBox(self)
        msg.setIcon(QW.QMessageBox.Icon.Critical)
        msg.setWindowTitle('Simulation failed')
        msg.setText(trace.strip().splitlines()[-1])
        msg.setDetailedText(trace)
        msg.exec()

    @QtCore.Slot()
    def cancelled(self):
        self.status.setText('Cancelled. No partial simulation saved.')

    @QtCore.Slot()
    def finished(self):
        worker = self.worker
        self.worker = None
        self._busy(False)
        if worker is not None:
            worker.deleteLater()
