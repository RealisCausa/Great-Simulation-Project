from Nbody.Integrators.Base import Integrator

class LeapfrogIntegrator(Integrator):

    def step(self, particles, gravity, dt):

        particles.v += 0.5 * dt * particles.a

        particles.r += dt * particles.v

        particles.a[:] = gravity.calculate(particles)

        particles.v += 0.5 * dt * particles.a
        