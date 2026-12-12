import numpy as np

from astropy.constants import G
from astropy import units as u

class UnitSystem:

    def __init__(self, length, mass):

        self.length =u.Quantity(length)
        self.mass = u.Quantity(mass)

        length_si = self.length.to_value(u.m)
        mass_si = self.mass.to_value(u.kg)

        if (not np.isscalar(length_si) or not np.isfinite(length_si) or length_si <= 0):
            raise ValueError("Invalid characteristic length")

        
        if (not np.isscalar(mass_si) or not np.isfinite(mass_si) or mass_si <= 0):
            raise ValueError("Invalid characteristic mass")

        self.time = np.sqrt(self.length**3 / (G * self.mass)).to(u.s)

        self.velocity = self.length / self.time

        self.acceleration = self.length / self.time**2

        self.energy = self.mass * self.velocity**2

        self.momentum = self.mass * self.velocity

        self.angular_momentum = (self.mass * self.length * self.velocity)

        self.density = self.mass / self.length**3

        self.force = self.mass * self.acceleration

        self.G_code = 1.0

        self._scales = {
            "length": self.length,
            "mass": self.mass,
            "time": self.time,
            "velocity": self.velocity,
            "acceleration": self.acceleration,
            "energy": self.energy,
            "momentum": self.momentum,
            "angular_momentum": self.angular_momentum,
            "density": self.density,
            "force": self.force
        }

    def to_code(self, value, quantity):

        scale = self._scales[quantity]

        value = u.Quantity(value)

        return (value / scale).to_value(u.one)
    
    def from_code(self, value, quantity, unit=None):

        scale = self._scales[quantity]

        if isinstance(value, u.Quantity):
            raise TypeError("Expected dimensionless code values")

        physical = np.asarray(value) * scale

        if unit is not None:
            physical = physical.to(unit)

        return physical

    def summary(self):

        print("Characteristic scales")
        print("-" * 40)

        print(f"Length       : {self.length:.6g}")
        print(f"Mass         : {self.mass:.6g}")
        print(f"Time         : {self.time.to(u.yr):.6g}")

        print(f"Velocity     : " f"{self.velocity.to(u.km/u.s):.6g}")

        print(f"Acceleration : " f"{self.acceleration.to(u.m/u.s**2):.6g}")

        print(f"Energy       : {self.energy.to(u.J):.6g}")

        print(f"Density      : {self.density.si:.6g}")

        print(f"G (code)     : {self.G_code}")
