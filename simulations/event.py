from abc import abstractmethod, ABC
from typing import List, Dict
from dataclasses import dataclass, field
from copy import copy

from .names import EventType
from .cell import Cell
from .configuration import SimulationConfig

EVENT_TYPE_REGISTRY = {}


def register_event_type(event_type: EventType):
    def wrapper(cls):
        EVENT_TYPE_REGISTRY[event_type] = cls
        return cls

    return wrapper


@dataclass
class Event(ABC):
    """
    A class representing cell events;
    Consists of an event time, a Cell on which the event occurs,
    and a configuration for additional parameters.
    """

    event_time: float
    cell: Cell
    config: SimulationConfig

    @abstractmethod
    def execute(self) -> "Actions":
        """
        execute the cellular event
        :return:
        A list of actions for the simulation to perform (mainly add/remove cells/events).
        for more info - see the Actions class below.
        """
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
    """
    A data class for the actions that can be returned by an event.
    Mainly consists of lists of cells/events for the simulation to add/remove/copy.
    """
    add_cells: List[Cell] = field(default_factory=list)
    remove_cells: List[Cell] = field(default_factory=list)
    add_events: List[Event] = field(default_factory=list)

    # Copy events from 👇🏼 to 👇🏼. In practice - usually from removed (mother) cell to added (daughter) cells.
    copy_events: Dict[Cell, List[Cell]] = field(default_factory=dict)
