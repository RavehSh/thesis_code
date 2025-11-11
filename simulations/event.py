from typing import List, override
from dataclasses import dataclass, field
from cell import Cell
from configuration import SimulationConfig


@dataclass(order=True)
class Event:
    event_time: float = field(compare=True)
    cell: Cell = field(compare=False)
    config: SimulationConfig = field(compare=False)

    def execute(self) -> List["Event"]:
        pass