from typing import List, Dict
from dataclasses import dataclass, field
from cell import Cell
from configuration import SimulationConfig
from copy import copy


@dataclass
class Event:
    event_time: float
    cell: Cell
    config: SimulationConfig

    def execute(self) -> "Actions":
        pass

    def copy_to_cell(self, cell: Cell) -> "Event":
        """
        Copy event to new cell.
        Used mainly for 'inheriting' events, e.g. initiation that was determined by mother cell
        """
        new_event = copy(self)
        new_event.cell = cell
        return new_event


@dataclass
class Actions:
    add_cells: List[Cell] = field(default_factory=list)
    remove_cells: List[Cell] = field(default_factory=list)
    add_events: List[Event] = field(default_factory=list)

    # In division - should the events of one cell be copied to the added cells?
    copy_events: Dict[Cell, List[Cell]] = field(default_factory=dict)
