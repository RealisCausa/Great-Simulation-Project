import hashlib
import json
import numpy as np

from pathlib import Path

Format_Version = 1

def simulation_fingerprint(data):

    digest = hashlib.sha256()

    for name in ("time", "m", "r", "v"):

        values = getattr(data, name)

        digest.update(name.encode())

        if values is None:

            digest.update(b"None")
            continue
        
        values = np.asarray(values)

        digest.update(str(values.shape).encode())

        digest.update(values.dtype.str.encode())

        if name in ("r", "v"):
            for frame in values:
                digest.update(np.ascontiguousarray(frame).tobytes())

        else:
            digest.update(np.ascontiguousarray(values).tobytes())

    
    for key, default in (("G", 1), ("epsilon", 0.)):

        value = float(data.metadata.get(key, default))

        digest.update(np.float64(value).tobytes())

    
    return digest.hexdigest()

def _json_default(obj):

    if isinstance(obj, np.ndarray):

        if obj.dtype.kind == "f":

            return np.where(np.isnan(obj), None, obj).tolist()

        return obj.tolist()

    if isinstance(obj, np.generic):

        return obj.item()

    raise TypeError(f"Cannot serialise {type(obj)}")

def _restore_history(history):

    for snapshot in history:

        properties = {}

        for cid, info in snapshot["properties"].items():

            for key, value in info.items():

                if isinstance(value, list):
                    info[key] = np.asarray(value)

                    if array.dtype.kind == "O":

                        array = array.astype(float)

                    info[key] = array
                
                elif key == "host_fractions":

                    info[key] = {
                        int(k): v for k, v in value.items()
                    }

            properties[int(cid)] = info
        snapshot["properties"] = properties

        if "events" in snapshot:

            events = snapshot["events"]

            for key in ("mergers", "splits"):
                events[key] = {
                    int(k): v for k, v in events[key].items()
                }
    return history

def _validate_analysis(analysis, data=None):

    frames = np.asarray(analysis["frames"])

    membership = np.asarray(analysis["membership"])

    if (
        frames.ndim != 1
        or frames.dtype.kind not in "iu"
        or len(frames) == 0
        or np.any(frames < 0)
        or np.any(frames[1:] <= frames[:-1])
    ):

        raise ValueError("Invalid analysis frames")

    if (
        membership.ndim != 2
        or membership.dtype.kind != "i"
        or membership.shape[0] != len(frames)
        or np.any(membership < -1)
    ):

        raise ValueError("Invalid cluster membership")

    if len(analysis["history"]) != len(frames):

        raise ValueError("Invalid cluster history length")

    if len(analysis["core_history"]) not in (0, len(frames)):

        raise ValueError("Invalid core history length")

    for key in ("history", "core_history"):

        for frame, entry in zip(frames, analysis[key]):

            if entry["frame"] != frame:

                raise ValueError(f"Inconsistent frame in {key}")

    if data is not None:

        if membership.shape[1] != data.N:

            raise ValueError("Particle count mismatch")

        if frames[-1] >= data.N_frames:

            raise ValueError("Snapshot count mismatch")

def save_cluster_analysis(path, data, analysis, options=None):

    path = Path(path)

    if path.suffix != ".npz":
        raise ValueError("Expected an .npz file")
    
    _validate_analysis(analysis, data)

    path.parent.mkdir(parents=True, exist_ok=True)

    metadata = {
        "format_version": Format_Version,

        "simulation_fingerprint": (simulation_fingerprint(data)),

        "options": (analysis.get("options", {}) if options is None else options),

        "history": analysis["history"],

        "cores": analysis["cores"],

        "core_history": analysis["core_history"],

        "mass_segregation": analysis.get("mass_segregation"),

        "radial_profiles": analysis.get("radial_profiles")
    }

    encoded = json.dumps(metadata, default=_json_default, allow_nan=False, separators=(",", ":"))

    np.savez_compressed(path, frames=analysis["frames"], membership=analysis["membership"], metadata=np.array(encoded))

    return path

def load_cluster_analysis(path, data=None):

    with np.load(path, allow_pickle=False) as archive:

        frames = archive["frames"]

        membership = archive["membership"]

        metadata = json.loads(archive["metadata"].item())

        if metadata["format_version"] != Format_Version:
            raise ValueError("Unsupported analysis format version")
        
        analysis = {
            "frames": frames,

            "membership": membership,

            "history": _restore_history(metadata["history"]),

            "cores": {
                int(cid): np.asarray(ids, dtype=np.int64) for cid, ids in metadata["cores"].items()
            },

            "core_history": _restore_history(metadata["core_history"]),

            "options": metadata["options"]
        }

        _validate_analysis(analysis, data)

        if data is not None:
            expected = metadata["simulation_fingerprint"]

            actual = simulation_fingerprint(data)

            if expected != actual:
                raise ValueError("Analysis belongs to a different simulation")

        segregation = metadata.get("mass_segregation")

        if segregation is not None:

            segregation["frames"] = np.asarray(segregation["frames"], dtype=np.int64)

            segregation["history"] = _restore_history(segregation["history"])

            analysis["mass_segregation"] = segregation
        
        profiles = metadata.get("radial_profiles")

        if profiles is not None:

            profiles["frames"] = np.asarray(profiles["frames"], dtype=np.int64)

            profiles["history"] = _restore_history(profiles["history"])

            analysis["radial_profiles"] = profiles

        return analysis

