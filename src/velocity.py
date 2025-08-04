import numpy as np


class Velocity:
    def __init__(self, initial_velocity: np.ndarray = np.zeros(3)):
        self.velocity = initial_velocity

    def update_velocity(self, acceleration: np.ndarray, delta_time: float):
        self.velocity += acceleration * delta_time
        
    def get_velocity(self) -> np.ndarray:
        return self.velocity