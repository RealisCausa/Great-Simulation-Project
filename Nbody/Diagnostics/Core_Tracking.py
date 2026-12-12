import numpy as np

from Nbody.Diagnostics.Clusters import binding_energies


class CoreTracker:

    def __init__(self, core_size=32, min_host_fraction=0.6, G=1., epsilon=0., theta=0.3):

        if (not isinstance(core_size, (int, np.integer)) or core_size < 2):

            raise ValueError("Invalid core size")

        if not 0.5 < min_host_fraction <= 1:

            raise ValueError("Invalid host threshold")

        self.core_size = core_size

        self.min_host_fraction = min_host_fraction

        self.G = G

        self.epsilon = epsilon

        self.theta = theta

        self.cores = {}

        self.next_id = 0

        self.N = None
    
    def _measure(self, r, v, m, labels, ids):

        w = m[ids]

        M = w.sum()

        R = w @ r[ids] / M

        V = w @ v[ids] / M

        radius = np.sqrt(w @ np.sum((r[ids] - R)**2, axis=1) / M)

        sigma = np.sqrt(w @ np.sum((v[ids] - V)**2, axis=1) / M)

        hosts, counts = np.unique(labels[ids], return_counts=True)

        fractions = {

            int(h): float(n / len(ids))

            for h, n in zip(hosts, counts)

            if h >= 0

        }

        host = (
            max(fractions, key=fractions.get)
            if fractions
            else None
        )

        if (host is not None and fractions[host] < self.min_host_fraction):

            host = None

        return {
            "host": host,
            "host_fractions": fractions,
            "center": R,
            "velocity": V,
            "rms_radius": radius,
            "dispersion_3d": sigma
        }
    
    def update(self, r, v, m, labels):

        r = np.asarray(r, dtype=float)

        v = np.asarray(v, dtype=float)

        m = np.asarray(m, dtype=float)

        labels = np.asarray(labels)

        N = len(m)

        if (
            m.shape != (N,)
            or r.shape != (N, 3)
            or v.shape != r.shape
            or labels.shape != (N,)
            or labels.dtype.kind != "i"
            or np.any(labels < -1)
        ):

            raise ValueError("Invalid shapes or labels")

        if (
            not all(np.isfinite(a).all() for a in (r, v, m))
            or np.any(m < 0)
        ):

            raise ValueError("Invalid particle properties")

        if self.N is None:

            self.N = N

        if N != self.N:

            raise ValueError("Particle population changed")

        # Measure all existing cores
        result = {

            cid: self._measure(r, v, m, labels, ids)

            for cid, ids in self.cores.items()

        }

        # Clusters already containing an identified core
        claimed = {

            info["host"]

            for info in result.values()

            if info["host"] is not None

        }

        # Prevent a tracer from belonging to multiple cores
        occupied = np.zeros(N, dtype=bool)

        for ids in self.cores.values():

            occupied[ids] = True

        # Search for newly identified cores
        for host in np.unique(labels[labels >= 0]):

            if host in claimed:

                continue

            ids = np.flatnonzero(labels == host)

            if m[ids].sum() <= 0:

                continue

            energy = binding_energies(
                r[ids],
                v[ids],
                m[ids],
                G=self.G,
                epsilon=self.epsilon,
                method="tree",
                theta=self.theta
            )

            eligible = np.flatnonzero(
                (energy < 0)
                & (m[ids] > 0)
                & ~occupied[ids]
            )

            if len(eligible) < 2:

                continue

            order = np.argsort(
                energy[eligible],
                kind="stable"
            )

            core = ids[
                eligible[order[:self.core_size]]
            ]

            cid = self.next_id

            self.next_id += 1

            self.cores[cid] = core

            occupied[core] = True

            result[cid] = self._measure(
                r, v, m, labels, core
            )

        return result
    
def track_core_history(
    data,
    frames,
    membership,
    core_size=32,
    min_host_fraction=0.6,
    theta=0.3):

    if data.v is None:

        raise ValueError("Core tracking requires saved velocities")

    frames = np.asarray(frames)

    membership = np.asarray(membership)

    if membership.shape != (len(frames), data.N):

        raise ValueError("Invalid membership shape")

    tracker = CoreTracker(

        core_size=core_size,

        min_host_fraction=min_host_fraction,

        G=data.metadata.get("G", 1.),

        epsilon=data.metadata.get("epsilon", 0.),

        theta=theta

    )

    history = []

    for k, frame in enumerate(frames):

        properties = tracker.update(

            data.r[frame],

            data.v[frame],

            data.m,

            membership[k]

        )

        history.append({

            "frame": int(frame),

            "time": data.time[frame],

            "properties": properties

        })

    return tracker.cores, history