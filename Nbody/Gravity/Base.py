from abc import ABC, abstractmethod


class GravitySolver(ABC):

    @abstractmethod
    def calculate(self, particles):
        """
        Returns gravitational accelerations.

        shape (N, 3)
        """
        pass