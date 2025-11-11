from typing import List
import heapq
from cell import Cell
from event import Event
from configuration import SimulationConfig


class Simulation():
    def __init__(self, config: SimulationConfig):
        self.cells: List[Cell] = []
        self.events: List[Event] = []
        self.time: float = 0.0
        self.config: SimulationConfig = config


    def run(self):
        while self.events: # todo add another stop condition
            event = self.events.pop(0)

            # Update simulation time and cell size
            self.time = event.event_time
            event.cell.grow(self.time)

            # execute event
            new_events = event.execute()

            for new_event in new_events:
                self.add_event(new_event)

    def add_cell(self, cell: Cell):
        self.cells.append(cell)

    def add_event(self, event: Event):
        heapq.heappush(self.events, event)
