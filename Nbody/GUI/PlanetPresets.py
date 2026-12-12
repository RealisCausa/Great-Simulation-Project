"""Persistent planetary-system and individual-body presets for the Qt RunPanel."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from PySide6 import QtWidgets as QW

PRESET_FILE = Path(__file__).resolve().parents[2] / 'Presets' / 'Planetary.json'


class PresetStore:
    """Store editable input strings, not evaluated floats or simulation snapshots."""

    def __init__(self, path=PRESET_FILE):
        self.path = Path(path)

    @staticmethod
    def _row_ok(row):
        return isinstance(row, list) and len(row) == 8 and all(isinstance(x, str) for x in row)

    def read(self):
        try:
            with self.path.open(encoding='utf-8') as f:
                data = json.load(f)
        except FileNotFoundError:
            return {'version': 1, 'systems': {}, 'bodies': {}}
        if not isinstance(data, dict) or data.get('version') != 1:
            raise ValueError('Unsupported planetary preset file format')
        systems, bodies = data.get('systems'), data.get('bodies')
        if not isinstance(systems, dict) or not isinstance(bodies, dict):
            raise ValueError('Invalid planetary preset file')
        for name, system in systems.items():
            if not name.strip() or not isinstance(system, dict) or not isinstance(system.get('star_mass'), str):
                raise ValueError('Invalid system preset')
            rows = system.get('orbits')
            if not isinstance(rows, list) or not all(self._row_ok(row) for row in rows):
                raise ValueError(f'Invalid orbit table in {name}')
        if not all(name.strip() and self._row_ok(row) for name, row in bodies.items()):
            raise ValueError('Invalid individual-body preset')
        return data

    def write(self, data):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix='.planetary-', suffix='.json', dir=self.path.parent)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
                f.write('\n')
            os.replace(tmp, self.path)
        finally:
            Path(tmp).unlink(missing_ok=True)


class PlanetPresetControls(QW.QGroupBox):
    def __init__(self, panel, parent=None, path=PRESET_FILE):
        super().__init__('Reusable planetary presets', parent)
        self.panel = panel
        self.store = PresetStore(path)
        layout = QW.QVBoxLayout(self)
        self.systems = QW.QComboBox()
        self.bodies = QW.QComboBox()
        self.systems.setToolTip('Named initial-condition tables, including the central star mass.')
        self.bodies.setToolTip('Saved individual bodies; adding one appends a copy to the current table.')
        self.load_button = QW.QPushButton('Load system')
        self.save_system_button = QW.QPushButton('Save current system…')
        self.delete_system_button = QW.QPushButton('Delete')
        self.add_button = QW.QPushButton('Add saved body')
        self.save_body_button = QW.QPushButton('Save selected body…')
        self.delete_body_button = QW.QPushButton('Delete')
        for label, combo, buttons in [
            ('System presets', self.systems, (self.load_button, self.save_system_button, self.delete_system_button)),
            ('Body presets', self.bodies, (self.add_button, self.save_body_button, self.delete_body_button)),
        ]:
            layout.addWidget(QW.QLabel(label))
            row = QW.QHBoxLayout()
            row.addWidget(combo, 1)
            for button in buttons:
                row.addWidget(button)
            layout.addLayout(row)
        self.load_button.clicked.connect(self.load_system)
        self.save_system_button.clicked.connect(self.save_system)
        self.delete_system_button.clicked.connect(lambda: self.delete('systems'))
        self.add_button.clicked.connect(self.add_body)
        self.save_body_button.clicked.connect(self.save_body)
        self.delete_body_button.clicked.connect(lambda: self.delete('bodies'))
        self.systems.currentIndexChanged.connect(self.update_buttons)
        self.bodies.currentIndexChanged.connect(self.update_buttons)
        self.refresh()

    def _read(self):
        try:
            return self.store.read()
        except (OSError, ValueError) as exc:
            QW.QMessageBox.warning(self, 'Cannot read presets', f'{self.store.path}\n\n{exc}')
            return None

    def _write(self, data):
        try:
            self.store.write(data)
        except (OSError, ValueError) as exc:
            QW.QMessageBox.warning(self, 'Cannot save presets', f'{self.store.path}\n\n{exc}')
            return False
        return True

    def _combo(self, kind):
        return self.systems if kind == 'systems' else self.bodies

    def update_buttons(self, *_):
        for combo, buttons in ((self.systems, (self.load_button, self.delete_system_button)),
                               (self.bodies, (self.add_button, self.delete_body_button))):
            for button in buttons:
                button.setEnabled(combo.currentIndex() >= 0)

    def refresh(self, data=None, selected_kind=None, selected_name=None):
        if data is None:
            data = self._read()
        if data is None:
            data = {'systems': {}, 'bodies': {}}
        for kind in ('systems', 'bodies'):
            combo = self._combo(kind)
            name = selected_name if kind == selected_kind else combo.currentText()
            old = combo.blockSignals(True)
            try:
                combo.clear()
                combo.addItems(sorted(data[kind], key=str.casefold))
                if name in data[kind]:
                    combo.setCurrentText(name)
            finally:
                combo.blockSignals(old)
        self.update_buttons()

    def _row(self, i):
        return [self.panel.planets.item(i, j).text() if self.panel.planets.item(i, j) else ''
                for j in range(8)]

    def _confirm(self, title, text):
        return QW.QMessageBox.question(self, title, text,
            QW.QMessageBox.StandardButton.Yes | QW.QMessageBox.StandardButton.No,
            QW.QMessageBox.StandardButton.No) == QW.QMessageBox.StandardButton.Yes

    def _save(self, kind, value, default=''):
        data = self._read()
        if data is None:
            return
        name, ok = QW.QInputDialog.getText(self, 'Save preset', 'Preset name:', text=default)
        name = name.strip()
        if not ok or not name:
            return
        if name in data[kind] and not self._confirm('Replace preset?', f'Replace "{name}"?'):
            return
        data[kind][name] = value
        if self._write(data):
            self.refresh(data, kind, name)

    def save_system(self):
        value = {'star_mass': self.panel.star_mass.text(),
                 'orbits': [self._row(i) for i in range(self.panel.planets.rowCount())]}
        self._save('systems', value, self.systems.currentText())

    def load_system(self):
        data = self._read()
        name = self.systems.currentText()
        if data is None or name not in data['systems']:
            return
        value = data['systems'][name]
        current = {'star_mass': self.panel.star_mass.text(),
                   'orbits': [self._row(i) for i in range(self.panel.planets.rowCount())]}
        if current == value:
            return
        if not self._confirm('Load system', f'Load "{name}" and replace the current star mass and orbit table?'):
            return
        widgets = (self.panel.star_mass, self.panel.planets)
        previous = [w.blockSignals(True) for w in widgets]
        try:
            self.panel.star_mass.setText(value['star_mass'])
            self.panel.planets.setRowCount(0)
            for row in value['orbits']:
                self.panel.add_planet(row)
        finally:
            for w, state in zip(widgets, previous):
                w.blockSignals(state)
        self.panel.refresh_estimate()

    def save_body(self):
        rows = {index.row() for index in self.panel.planets.selectedIndexes()}
        if len(rows) != 1:
            QW.QMessageBox.information(self, 'Select a body', 'Select any cell or cells in exactly one body row first.')
            return
        value = self._row(next(iter(rows)))
        if not value[0].strip():
            QW.QMessageBox.warning(self, 'Missing name', 'Give the body a name first.')
            return
        self._save('bodies', value, value[0].strip())

    def add_body(self):
        data = self._read()
        name = self.bodies.currentText()
        if data is None or name not in data['bodies']:
            return
        self.panel.add_planet(data['bodies'][name])
        self.panel.refresh_estimate()

    def delete(self, kind):
        data = self._read()
        name = self._combo(kind).currentText()
        if data is None or name not in data[kind]:
            return
        if not self._confirm('Delete preset', f'Permanently delete "{name}" from the preset library?'):
            return
        del data[kind][name]
        if self._write(data):
            self.refresh(data)
