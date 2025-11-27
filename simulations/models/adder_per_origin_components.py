from dataclasses import dataclass
import numpy as np
from typing import Tuple
from cell import Cell, register_cell_type
from cell_manager import ICellManager
from event import Event, Actions, register_event_type
from configuration import SimulationConfig
from names import *


@register_cell_type(CellType.APO)
class ApoCell(Cell):
    """ An adder-per-origin model cell"""

    def __init__(self, size, birth_time: float, growth_rate, num_origins,
                 index: Tuple[int, int], cell_manager: ICellManager,
                 **kwargs):
        super().__init__(size, birth_time, growth_rate,
                         index=index, cell_manager=cell_manager)

        self.num_origins = num_origins
        # number of initiations that occurred in cell
        self.num_initiations = 0

    def generate_daughter(self, daughter_index):
        return ApoCell(self.size / 2, self.time, self.growth_rate, self.num_origins / 2,
                       index=daughter_index, cell_manager=self.indexer)

    def initiate_replication(self):
        self.num_initiations += 1
        self.sizes[f"{VI}_{self.num_initiations}"] = self.size
        self.num_origins *= 2

    def time_to_next_initiation(self, params: SimulationConfig) -> float:
        """
        Compute the time to next initiation
        :param params: the simulation parameters
        :return: time to next initiation
        """
        d = params.delta_per_origin
        o = self.num_origins
        v = self.size
        s = params.sig_tii
        gr = self.growth_rate

        # Handle extreme negative noise (todo discuss with group) - maybe just run again
        return max(0, 1 / gr * np.log(1 + o * d / v) + np.random.normal(scale=s))

    def time_from_initiation_to_division(self, sim_params: SimulationConfig) -> float:
        """ Calculate the time until the division corresponding to the current initiation"""
        while True:
            time = sim_params.C_D + np.random.normal(scale=sim_params.sig_CD)
            if time > 0:
                return time

        return sim_params.C_D  # in the basic model - a constant time.


@register_cell_type(CellType.APO_SIZE_ADDITIVE_NOISE)
class ApoSizeAdditiveCell(ApoCell):
    def generate_daughter(self, daughter_index):
        return ApoSizeAdditiveCell(self.size / 2, self.time, self.growth_rate, self.num_origins / 2,
                                   index=daughter_index, cell_manager=self.indexer)

    def time_to_next_initiation(self, params: SimulationConfig) -> float:
        """
        Compute the time to next initiation
        :param params: the simulation parameters
        :return: time to next initiation
        """
        d = params.delta_per_origin
        o = self.num_origins
        v = self.size
        s = params.sig_tii * d / params.double_time  # changing from time noise to size noise.  todo this is bad
        gr = self.growth_rate

        # Handle extreme negative noise (todo discuss with group) - maybe just run again
        while True:
            time = (1 / gr) * np.log(1 + (o * d + np.random.normal(scale=s)) / v)
            if time > 0:
                return time


@register_event_type(EventType.APO_DIV)
@dataclass
class ApoDivisionEvent(Event):
    """Division event in adder-per-origin model"""
    cell: ApoCell

    def execute(self):
        new_cells = self.cell.divide()

        return Actions(
            add_cells=new_cells,
            remove_cells=[self.cell],
            copy_events={self.cell: new_cells}  # IMPORTANT - continuation of division, initiation, etc. processes
        )


@register_event_type(EventType.APO_INIT)
@dataclass
class ApoInitiationEvent(Event):
    """Initiation event in adder-per-origin model"""
    cell: ApoCell

    def execute(self):
        self.cell.initiate_replication()

        # determine next times according to the Adder Per Origin model
        ti = self.event_time + self.cell.time_to_next_initiation(self.config)
        td = self.event_time + self.cell.time_from_initiation_to_division(self.config)

        initiation_event = ApoInitiationEvent(event_time=ti, cell=self.cell, config=self.config)
        division_event = ApoDivisionEvent(event_time=td, cell=self.cell, config=self.config)

        return Actions(add_events=[initiation_event, division_event])
