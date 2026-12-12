import numpy as np

class Simulation:

    def __init__(self, particles, gravity, integrator, dt):

        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Timestep must be positive or not infinite.")

        self.particles = particles
        self.gravity = gravity
        self.integrator = integrator

        self.dt = float(dt)

        self.time = 0.0
        self.step_count = 0


        self.initialize_acceleration()
    
    def initialize_acceleration(self):

        self.particles.a[:] = self.gravity.calculate(self.particles)


    def step(self):

        self.integrator.step(self.particles, self.gravity, self.dt)

        self.time += self.dt
        self.step_count += 1

    def run(self, steps):
        for _ in range(steps):
            self.step()