import json
import numpy as np

from dataclasses import dataclass, field
from pathlib import Path
from astropy import units as u

from Nbody.Core.Units import UnitSystem
from Nbody.Diagnostics.Conservation import conservation


@dataclass
class SnapshotSeries:

    time: np.ndarray
    r: np.ndarray
    m: np.ndarray

    v: np.ndarray | None = None
    a: np.ndarray | None = None

    labels: np.ndarray | None = None

    units: UnitSystem | None = None

    diagnostics: dict= field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    @property
    def N(self):
        return len(self.m)
    
    @property
    def N_frames(self):
        return len(self.time)

    def physical(self, field_name, unit=None):

        value = getattr(self, field_name)

        if value is None:
            raise ValueError(f"{field_name} was not recorded")
        
        if self.units is None:
            if unit is not None:
                raise ValueError("No physical unit system available")
        
            return value
        
        quantities = {
            "r": "length",
            "v": "velocity",
            "a": "acceleration",
            "m": "mass",
            "time": "time"
        }

        return self.units.from_code(value, quantities[field_name], unit)
    

    def save(self, filename, compressed=True):

        filename = Path(filename)

        filename.parent.mkdir(parents=True, exist_ok=True)

        arrays = {
            "time": self.time,
            "r": self.r,
            "m": self.m
        }

        if self.v is not None:
            arrays["v"] = self.v
        
        if self.a is not None:
            arrays["a"] = self.a
        
        if self.labels is not None:
            arrays["labels"] = np.asarray(self.labels, dtype=str)
        
        for key, value in self.diagnostics.items():

            arrays[f"diag_{key}"] = value
        
        unit_info = None

        if self.units is not None:
            unit_info = {
                "length_m": float(self.units.length.to_value(u.m)),
                "mass_kg": float(self.units.mass.to_value(u.kg))
            }

        info = {
            "format_version": 1,
            "units": unit_info,
            "metadata": self.metadata
        }

        arrays["info"] = np.asarray(json.dumps(info))

        save_function = (np.savez_compressed if compressed else np.savez)

        with filename.open("wb") as file:
            save_function(file, **arrays)
        
    @classmethod
    def load(cls, filename):

        with np.load(filename, allow_pickle=False) as data:

            info = json.loads(data["info"].item())

            if info["format_version"] != 1:
                raise ValueError
            
            unit_info = info["units"]

            units = None

            if unit_info is not None:

                units = UnitSystem(unit_info["length_m"] * u.m, unit_info["mass_kg"] * u.kg)
            
            diagnostics = {
                key.removeprefix("diag_"): data[key] for key in data.files if key.startswith("diag_")
            }

            return cls(
                time = data["time"],
                r = data["r"],
                m = data["m"],
                v = data["v"] if "v" in data else None,
                a = data["a"] if "a" in data else None,
                labels = (data["labels"] if "labels" in data else None),
                units = units,
                diagnostics = diagnostics,
                metadata = info["metadata"]
            )

def record_sim(Sim, steps, save_every=10, save_v=True, save_a=False, diagnostics=False, labels=None, units=None, metadata=None):

    if steps < 0 or save_every < 1:
        raise ValueError("Invalid recording parameters")
    
    P = Sim.particles

    if labels is not None:

        labels = np.asarray(labels, dtype=str)

        if labels.shape != (P.N,):
            raise ValueError
        
    frame_steps = list(range(0, steps + 1, save_every))

    if frame_steps[-1] != steps:
        frame_steps.append(steps)
    
    F = len(frame_steps)

    r = np.empty((F, P.N, 3))

    v = (np.empty_like(r) if save_v else None)

    a = (np.empty_like(r) if save_a else None)

    time = np.empty(F)

    history = []

    previous_step = 0

    for frame, target_step in enumerate(frame_steps):

        Sim.run(target_step - previous_step)

        time[frame] = Sim.time

        r[frame] = P.r

        if v is not None:
            v[frame] = P.v
        
        if a is not None:
            a[frame] = P.a
        
        if diagnostics:

            diag = conservation(P, Sim.gravity.G, Sim.gravity.epsilon)

            history.append(diag)

        previous_step = target_step
    
    if history:
        
        history = {
            key: np.asarray([entry[key] for entry in history]) for key in history[0]
        }
    else:

        history = {}
    
    info = {
        "gravity": type(Sim.gravity).__name__,
        "integrator": type(Sim.integrator).__name__,
        "dt": Sim.dt,
        "G": Sim.gravity.G,
        "epsilon": Sim.gravity.epsilon,
        "save_every": save_every
    }

    if hasattr(Sim.gravity, "theta"):
        info["theta"] = Sim.gravity.theta
    
    if metadata is not None:
        info["user"] = metadata
    
    return SnapshotSeries(time, r, P.m.copy(), v, a, labels, units, history, info)


