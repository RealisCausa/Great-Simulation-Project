import numpy as np


class Particles:
    def __init__(self, r, v, m):

        self.r = np.array(r, dtype=np.float64, copy=True)
        self.v = np.array(v, dtype=np.float64, copy=True)
        self.m = np.array(m, dtype=np.float64, copy=True)

        if self.r.ndim != 2 or self.r.shape[1] != 3:
            raise ValueError("Positions must have shape (N, 3) !")
        
        if self.v.shape != self.r.shape:
            raise ValueError("Positions and Velocities don't have the same shape !")

        if self.m.shape != (len(self.r),):
            raise ValueError("Masses must have shapes (N,)")
        
        if not all(np.isfinite(x).all() for x in (self.r, self.v, self.m)):
            raise ValueError("Particle properties must be finite")
        
        if np.any(self.m < 0):
            raise ValueError("Masses cannot be negative")

        self.a = np.zeros_like(self.r)

    @property
    def N(self):
        return len(self.m)
    
    @property
    def dim(self):
        return self.r.shape[1]

    