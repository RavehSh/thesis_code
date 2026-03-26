from dataclasses import dataclass
import numpy as np
from .names import *


@dataclass
class SimulationConfig:
    """ A dataclass for the simulation configuration """

    """Cell number regulations and index management"""
    cell_manager_type: ManagerType = ManagerType.LINEAGE
    max_generations: int = 1000
    max_generation_size: int = 1

    """Numerical values taken from adder per origin article, in minutes"""
    # global_times
    double_time: float = 100.0
    C_D: float = 70.0
    sig_CD: float = 0.0

    """ Adder per origin params"""
    delta_per_origin: float = None
    # temporal noise from initiation to initiation/division
    sig_tii: float = 20.0

    """Concurrent process params"""
    delta_bd: float = 1.0
    sig_tbd: float = 1.0

    """ Simple Constriction params """
    a_bc: float = None
    b_bc: float = None
    s_bc: float = None

    a_cd: float = None
    b_cd: float = None
    s_cd: float = None

    a_ic: float = None
    b_ic: float = None
    s_ic: float = None

    a_ii: float = None
    b_ii: float = None
    s_ii: float = None

    vb_0: float =None
    vi_0: float = None

    @property
    def growth_rate(self):
        return np.log(2) / self.double_time
