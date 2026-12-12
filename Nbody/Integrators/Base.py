from abc import ABC, abstractmethod

class Integrator(ABC):
    @abstractmethod
    def step(self, particles, gravity, dt):

        pass