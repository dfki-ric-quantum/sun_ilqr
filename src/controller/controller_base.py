from abc import ABC, abstractmethod

import jax.numpy as jnp
from flax import struct


@struct.dataclass
class Trajectory:
    x_traj: jnp.ndarray  # (T, n_x)
    u_traj: jnp.ndarray  # (T-1, n_u)
    running_cost: float
    final_cost: float

    def copy(self):
        """
        Args:
            None:
        Returns:
            copy of reference_trajectory:
        """
        return Trajectory(
            self.x_traj.copy(),
            self.u_traj.copy(),
            self.running_cost.copy(),
            self.final_cost.copy(),
        )


class ControllerBase(ABC):
    def __init__(self, N: int = 10):
        self.N: int = N

    @abstractmethod
    def run(self, trajectory: Trajectory) -> Trajectory:
        """
        Args:
            reference_trajectory:
        Returns:
            new_trajectory:
        """
        raise NotImplementedError()
