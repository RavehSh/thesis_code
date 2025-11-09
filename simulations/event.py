from typing import List
from dataclasses import dataclass, field
from cell import Cell


@dataclass(order=True)
class Event:
    event_time: float = field(compare=True)
    cell: Cell = field(compare=False)

    def execute(self) -> List["Event"]:
        pass
