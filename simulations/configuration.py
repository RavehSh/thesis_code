from dataclasses import dataclass
import numpy as np


@dataclass
class SimulationConfig:
    max_generations: int = 1000
    max_generation_size: int = 1


    """Numerical values taken from adder per origin article, in minutes"""
    # global_times
    double_time: float = 100.0
    C_D: float = 70.0
    growth_rate: float = None

    # adder_per_origin_params
    delta_per_origin: float = None
    # temporal noise from initiation to initiation/division
    sig_tii: float = 20.0


    def __post_init__(self):
        if self.growth_rate is None:
            self.growth_rate = np.log(2) / self.double_time
