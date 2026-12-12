import numpy as np

from Nbody.Diagnostics.Clusters import friends_of_friends, unbind_clusters, clusters_properties

class ClusterTracker:

    def __init__(self, min_shared=5, min_fraction=0.2):

        if not isinstance(min_shared, (int, np.integer)) or min_shared < 1 or not 0 <= min_fraction <= 1:
            raise ValueError("Invalid tracking thresholds")
        
        self.min_shared = min_shared

        self.min_fraction = min_fraction

        self.previous = None

        self.next_id = 0

    def update(self, local_ids):

        local_ids = np.asarray(local_ids)

        if (local_ids.ndim != 1 or local_ids.dtype.kind != "i" or np.any(local_ids < -1)):

            raise ValueError("Invalid cluster IDs")

        # First snapshot
        if self.previous is None:

            self.previous = np.full(len(local_ids), -1, dtype=np.int64)

        old = self.previous

        if old.shape != local_ids.shape:

            raise ValueError("Particle population changed")

        # Previous cluster populations
        old_groups, old_counts = np.unique(old[old >= 0], return_counts=True)

        # Current cluster populations
        valid = local_ids >= 0

        groups, inverse, counts = np.unique(
            local_ids[valid],
            return_inverse=True,
            return_counts=True
        )

        old_sizes = dict(zip(old_groups, old_counts))

        new_sizes = dict(zip(groups, counts))

        # Only particles assigned in both snapshots
        common = (old >= 0) & valid

        pairs, shared = np.unique(
            np.column_stack((
                old[common],
                local_ids[common]
            )),
            axis=0,
            return_counts=True
        )

        links = []

        for (a, b), n in zip(pairs, shared):

            fa = n / old_sizes[a]

            fb = n / new_sizes[b]

            if (n >= self.min_shared and max(fa, fb) >= self.min_fraction):

                links.append({
                    "source": int(a),
                    "local_target": int(b),
                    "shared": int(n),
                    "retained": float(fa),
                    "inherited": float(fb),
                    "merit": float(fa * fb)
                })

        # Strongest matches first
        links.sort(
            key=lambda x: (
                -x["merit"],
                -x["shared"],
                x["source"],
                x["local_target"]
            )
        )

        # Assign persistent identities
        mapping = {}

        used = set()

        for link in links:

            a = link["source"]

            b = link["local_target"]

            if a not in used and b not in mapping:

                mapping[b] = a

                used.add(a)

        # Assign new IDs to unmatched groups
        for b in groups:

            if b not in mapping:

                mapping[b] = self.next_id

                self.next_id += 1

        # Translate local IDs into persistent IDs
        tracked = np.full(
            len(local_ids),
            -1,
            dtype=np.int64
        )

        tracked[valid] = np.array(
            [mapping[b] for b in groups],
            dtype=np.int64
        )[inverse]

        # Convert links to persistent IDs
        for link in links:

            link["target"] = mapping[link.pop("local_target")]

            link["continuation"] = (link["source"] == link["target"])

        self.previous = tracked.copy()

        return tracked, links

def cluster_events(previous, current, links):

    old = {
        int(x)
        for x in np.unique(previous)
        if x >= 0
    }

    new = {
        int(x)
        for x in np.unique(current)
        if x >= 0
    }

    parents = {
        b: [] for b in sorted(new)
    }

    children = {
        a: [] for a in sorted(old)
    }

    for link in links:

        a = link["source"]

        b = link["target"]

        parents[b].append(a)

        children[a].append(b)

    return {

        "births": [
            b for b, p in parents.items()
            if not p
        ],

        "disappearances": [
            a for a, c in children.items()
            if not c
        ],

        "mergers": {
            b: sorted(p)
            for b, p in parents.items()
            if len(p) > 1
        },

        "splits": {
            a: sorted(c)
            for a, c in children.items()
            if len(c) > 1
        }

    }

def track_cluster_history(
    data,
    linking_length,
    min_particles=20,
    min_shared=5,
    min_fraction=0.2,
    unbind=True,
    method="hybrid",
    theta=0.5,
    eta=0.05,
    frame_stride=1,
    fractions=(0.1, 0.5, 0.9)
):

    if (not isinstance(frame_stride, (int, np.integer)) or frame_stride < 1):

        raise ValueError("Invalid frame stride")

    if unbind and data.v is None:

        raise ValueError(
            "Unbinding requires saved velocities"
        )

    tracker = ClusterTracker(
        min_shared=min_shared,
        min_fraction=min_fraction
    )

    frames = np.arange(
        0,
        data.N_frames,
        frame_stride
    )

    # Always include the final snapshot
    if frames[-1] != data.N_frames - 1:

        frames = np.append(
            frames,
            data.N_frames - 1
        )

    membership = np.empty(
        (len(frames), data.N),
        dtype=np.int64
    )

    history = []

    previous = np.full(
        data.N,
        -1,
        dtype=np.int64
    )

    G = data.metadata.get("G", 1.)

    epsilon = data.metadata.get("epsilon", 0.)

    for k, frame in enumerate(frames):

        r = data.r[frame]

        v = (
            None if data.v is None
            else data.v[frame]
        )

        # Spatial identification
        local_ids = friends_of_friends(
            r,
            linking_length,
            min_particles
        )

        # Gravitational unbinding
        if unbind:

            local_ids = unbind_clusters(
                r,
                v,
                data.m,
                local_ids,
                G=G,
                epsilon=epsilon,
                min_particles=min_particles,
                method=method,
                theta=theta,
                eta=eta
            )

        # Persistent cluster identification
        tracked, links = tracker.update(
            local_ids
        )

        # Detect structural changes
        events = cluster_events(
            previous,
            tracked,
            links
        )

        # Calculate physical properties
        properties = clusters_properties(
            r,
            data.m,
            tracked,
            v,
            fractions=fractions
        )

        membership[k] = tracked

        history.append({
            "frame": int(frame),
            "time": data.time[frame],
            "properties": properties,
            "links": links,
            "events": events
        })

        previous = tracked

    return frames, membership, history

def cluster_series(history, cluster_id, quantity):

    time = np.array([h["time"] for h in history])

    sample = next(
        (
            h["properties"][cluster_id][quantity]
            for h in history
            if cluster_id in h["properties"]
            and quantity in h["properties"][cluster_id]
        ),
        None
    )

    if sample is None:

        raise ValueError("Cluster or quantity not found")

    values = np.full((len(history),) + np.shape(sample), np.nan)

    for i, h in enumerate(history):

        properties = h["properties"].get(cluster_id)

        if (properties is not None and quantity in properties):

            values[i] = properties[quantity]

    return time, values

