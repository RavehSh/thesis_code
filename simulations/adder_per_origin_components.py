from dataclasses import dataclass
import numpy as np
from typing import Tuple
from cell import Cell
from cell_indexer import ICellIndexer
from event import Event, Actions
from configuration import SimulationConfig
from names import *


class ApoCell(Cell):
    def __init__(self, size, birth_time: float, growth_rate, num_origins,
                 index: Tuple[int, int], indexer: ICellIndexer):
        super().__init__(size, birth_time, growth_rate,
                         index=index, indexer=indexer)

        self.num_origins = num_origins
        # number of initiations that occurred in cell
        self.num_initiations = 0

    def generate_daughter(self, daughter_index):
        return ApoCell(self.size / 2, self.time, self.growth_rate, self.num_origins / 2,
                       index=daughter_index, indexer=self.indexer)

    def initiate_replication(self):
        self.num_initiations += 1
        self.sizes[f"{VI}_{self.num_initiations}"] = self.size
        self.num_origins *= 2

    def time_to_next_initiation(self, params: SimulationConfig) -> float:
        d = params.delta_per_origin
        o = self.num_origins
        v = self.size
        s = params.sig_tii
        gr = self.growth_rate

        # Handle extreme negative noise (todo discuss with group)
        return max(0, np.log((1 + o * d / v)) / gr + np.random.normal(s))

    def time_to_next_division(self, sim_params: SimulationConfig) -> float:
        return sim_params.C_D


@dataclass(order=True)
class ApoDivisionEvent(Event):
    cell: ApoCell

    def execute(self):
        new_cells = self.cell.divide()

        return Actions(
            add_cells=new_cells,
            remove_cells=[self.cell],
            copy_events={self.cell: new_cells}
        )


@dataclass(order=True)
class ApoInitiationEvent(Event):
    cell: ApoCell

    def execute(self):
        self.cell.initiate_replication()

        # determine next times according to the Adder Per Origin model
        ti = self.event_time + self.cell.time_to_next_initiation(self.config)
        td = self.event_time + self.cell.time_to_next_division(self.config)

        initiation_event = ApoInitiationEvent(event_time=ti, cell=self.cell, config=self.config)
        division_event = ApoDivisionEvent(event_time=td, cell=self.cell, config=self.config)

        return Actions(add_events=[initiation_event, division_event])
