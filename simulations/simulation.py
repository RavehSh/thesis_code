from typing import List, Dict, Tuple
import heapq
import numpy as np
import itertools

from cell import Cell
from event import Event
from configuration import SimulationConfig


class Simulation:
    """ A Class that runs the cell simulation """

    def __init__(self, config: SimulationConfig):
        self.time: float = 0.0
        self.config: SimulationConfig = config

        # Cells array for the simulation output - tracks ALL generated cells during the simulation.
        self.cells_log = np.full(shape=[config.max_generations, config.max_generation_size],
                                 dtype=Cell, fill_value=np.nan)

        # maps cells to their events; list of CURRENT cells is given by the keys
        self.cells_event_dict: Dict[Cell, List[Event]] = dict()

        # list of future events, with (time, index, event).
        # index is needed to allow heapq compare same-time events, and is given by _counter.
        self.events: List[Tuple[float, int, Event]] = list()
        self._counter = itertools.count()  # needed for comparing events

    def run(self):
        """
        Run the simulation
        return: np.array of all simulated cells
        """
        while self.events:
            # get the earliest incoming event and remove from simulation (from both events and cells_event_dict)
            event_time, _, event = heapq.heappop(self.events)
            self.cells_event_dict[event.cell].remove(event)
            # Update simulation time and cell size+time
            self.time = event_time
            event.cell.update_time_and_size(self.time)

            # execute event
            actions = event.execute()

            # Perform follow-up actions returned by event
            for cell in actions.add_cells:
                self.add_cell(cell)

            for event in actions.add_events:
                self.add_event(event)

            for from_cell, to_cells in actions.copy_events.items():
                events = self.cells_event_dict[from_cell]
                for cell in to_cells:
                    for event in events:
                        self.add_event(event.copy_to_cell(cell))

            for cell in actions.remove_cells:
                self.remove_cell(cell)

        return self.cells_log

    def add_cell(self, cell: Cell):
        """Add cell to the simulation"""
        self.cells_event_dict[cell] = list()
        self.cells_log[cell.index] = cell

    def add_event(self, event: Event):
        """Add event to the simulation - both to incoming events and cells-event dict."""
        heapq.heappush(self.events, (event.event_time, next(self._counter), event))
        self.cells_event_dict[event.cell].append(event)

    def remove_cell(self, cell: Cell):
        """Remove cell from the simulation"""
        # remove the cell from the dict (pop) and get the events to remove
        events_to_remove = self.cells_event_dict.pop(cell, [])
        # remove events relevant to the cell
        self.events = [x for x in self.events if x[2] not in events_to_remove]
        # reorder heap
        heapq.heapify(self.events)
