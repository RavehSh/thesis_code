from typing import Tuple

import numpy as np

from cell import register_cell_type, Cell
from cell_manager import ICellManager
from configuration import SimulationConfig
from names import *
from event import Event, register_event_type, Actions


def calc_time_to_next_event(gr: float, size: float, a: float, b: float, s: float):
    """
    calculate next event time based on linear size addition model:
    new_size = a*size + b + noise(s)
    parameters:
    gr: float - growth rate
    size: float - size of event
    """
    while True:
        new_size = a * size + b + np.random.normal(scale=s)
        if new_size > size:  # cropping negative times
            return np.log(new_size / size) / gr

@register_cell_type(CellType.SC)
class ScCell(Cell):
    def generate_daughter(self, daughter_index) -> "ScCell":
        return ScCell(size=self.size / 2, birth_time=self.time, growth_rate=self.growth_rate,
                      index=daughter_index, cell_manager=self.indexer)

    def constriction(self):
        """ Cell constricts - just record the size."""
        self.sizes[VC] = self.size

@register_event_type(EventType.SC_CONS)
class ScConstrictionEvent(Event):
    cell: ScCell

    def execute(self) -> "Actions":
        self.cell.constriction()
        a,b,s = self.config.a_cd, self.config.b_cd, self.config.s_cd
        td = self.event_time + calc_time_to_next_event(self.cell.growth_rate, self.cell.size,a,b,s)
        return Actions(
            add_events=[ScDivisionEvent(event_time=td, cell=self.cell, config=self.config)]
        )

@register_event_type(EventType.SC_DIV)
class ScDivisionEvent(Event):
    cell: ScCell
    def execute(self) -> "Actions":
        new_cells = self.cell.divide()
        bd_events = []
        a,b,s = self.config.a_bc, self.config.b_bc, self.config.s_bc
        for new_cell in new_cells:
            t_bc = self.event_time + calc_time_to_next_event(self.cell.growth_rate, new_cell.size,a,b,s)
            bd_events.append(ScConstrictionEvent(event_time=t_bc, cell=new_cell, config=self.config))

        return Actions(
            add_cells=new_cells,
            remove_cells=[self.cell],
            add_events=bd_events
        )
