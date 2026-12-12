import numpy as np

from Nbody.Core.Particles import Particles


def body(mass, position=(0, 0, 0), velocity=(0, 0, 0), name="object"):
    """
    This is used to place a single body in space at a given position and velocity with its name as well as its mass.

    Input :
        - mass = float: This is the mass of the object, either in code units or in physical units converted to code units.
        - position = tuple[float]: Position of the object to place it into the space, in code units as well.
        - velocity = tuple[float]: Velocity of the object, idem as position.
        - name = str: Name of the object to be used to label it and know its name afterwards.
    
    Ouput :
        - Class Particles : Class of Particles that has all the information necessary to put into the simulation.
        - labels = np.ndarray[str]: Array of the label.
    """

    r = np.asarray(position, dtype=float).reshape(1, 3)

    v = np.asarray(velocity, dtype=float).reshape(1, 3)

    m = np.array([mass], dtype=float)

    labels = np.array([name], dtype=str)


    return Particles(r, v, m), labels


def _unpack(system, label=None):
    """
    Used to unpack a system, returning the class Particles and its labels.
    The input of this function is the output of the body and place_system functions.
    The main goal of this is that when we combine each system, we make them standard with a label and coordinates, it's not very important in terms of real labeling, it's just to standardized.
    Input :
        - system = Particles(): Particles class object that contains one of the desired object or objects, can also be a tuple containing (Particles, labels).
        - label = str or None: Name of the object.
    Output :
        - P = Particles class: Particles class that contains all the desired informations.
        - labels = str: Name of the objects/object.
    """

    if isinstance(system, Particles):
        P = system

        labels = np.full(P.N, "Particle")

    
    else:
        P, labels = system
        labels = np.asarray(labels, dtype=str)

    
    if labels.shape != (P.N,):
        raise ValueError("Invalid particle labels")

    if label is not None:
        labels = np.full(P.N, label, dtype=str)

    return P, labels


def rotation_matrix(angle, axis="z"):

    c = np.cos(angle)

    s = np.sin(angle)

    if axis.lower() == "x":

        return np.array([
            [1, 0, 0],
            [0, c, -s],
            [0, s, c]
        ])

    elif axis.lower() == "y":

        return np.array([
            [c, 0, s],
            [0, 1, 0],
            [-s, 0, c]
        ])

    elif axis.lower() == "z":

        return np.array([
            [c, -s, 0],
            [s, c, 0],
            [0, 0, 1]
        ])

    raise ValueError("Unknown rotation axis")

def place_system(system, position=(0, 0, 0), velocity=(0, 0, 0), rotation=None, label=None, center=False):

    P, labels = _unpack(system, label)

    r = P.r.copy()

    v = P.v.copy()

    m = P.m.copy()

    position = np.asarray(position, dtype=float)

    velocity = np.asarray(velocity, dtype=float)

    if position.shape != (3,) or velocity.shape != (3,):

        raise ValueError("Expected three-dimensional vectors")

    if center:

        M = m.sum()

        if M <= 0:

            raise ValueError("Cannot centre a massless system")

        r -= m @ r / M

        v -= m @ v / M

    if rotation is not None:

        R = np.asarray(rotation, dtype=float)

        if (R.shape != (3, 3) or not np.allclose(R.T @ R, np.eye(3))or not np.isclose(np.linalg.det(R), 1)):

            raise ValueError("Invalid rotation matrix")

        r = r @ R.T

        v = v @ R.T

    r += position

    v += velocity

    return Particles(r, v, m), labels.copy()

def combine_systems(*systems, recenter=True):

    if len(systems) == 0:

        raise ValueError("No systems provided")

    positions = []

    velocities = []

    masses = []

    labels = []

    for system in systems:

        P, names = _unpack(system)

        positions.append(P.r)

        velocities.append(P.v)

        masses.append(P.m)

        labels.append(names)

    r = np.concatenate(positions, axis=0)

    v = np.concatenate(velocities, axis=0)

    m = np.concatenate(masses)

    labels = np.concatenate(labels)

    if recenter:

        M = m.sum()

        if M <= 0:

            raise ValueError("Total mass must be positive")

        r -= m @ r / M

        v -= m @ v / M

    return Particles(r, v, m), labels