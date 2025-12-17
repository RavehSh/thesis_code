from typing import Tuple

from .cell import Cell, CELL_TYPE_REGISTRY
from .event import Event, EVENT_TYPE_REGISTRY
from .cell_manager import ICellManager, MANAGER_TYPE_REGISTRY
from .simulation import Simulation
from .names import *
from .configuration import SimulationConfig


def create_cell(
        cell_type: CellType,
        size: float, birth_time: float, growth_rate: float,
        index: Tuple[int, int], cell_manager: ICellManager,
        **kwargs) -> Cell:
    cls = CELL_TYPE_REGISTRY[cell_type]
    return cls(size=size, birth_time=birth_time, growth_rate=growth_rate, index=index, cell_manager=cell_manager, **kwargs)


def create_event(
        event_type: EventType,
        event_time: float, cell: Cell, config: SimulationConfig) -> Event:
    cls = EVENT_TYPE_REGISTRY[event_type]
    return cls(event_time, cell, config)


# todo in the future maybe change to kwargs - depending on future cell_managers
def create_cell_manager(
        manager_type: ManagerType,
        max_generations: int,
        max_generation_size: int
):
    cls = MANAGER_TYPE_REGISTRY[manager_type]
    return cls(max_generations, max_generation_size)


def create_sim(
        config: SimulationConfig,
        initial_cell_kwargs=None,
        initial_event_kwargs=None,
) -> Simulation:
    # create cell manager
    cell_manager = create_cell_manager(
        manager_type=config.cell_manager_type,
        max_generations=config.max_generations,
        max_generation_size=config.max_generation_size,
    )

    # create initial cell
    # Copy so we don’t mutate the caller’s dict
    cell_kwargs = dict(initial_cell_kwargs)

    cell_type: CellType = cell_kwargs.pop("cell_type")
    size: float = cell_kwargs.pop("size")
    birth_time: float= cell_kwargs.pop("birth_time")
    # Possibly add default growth_rate here if needed

    cell = create_cell(
        cell_type=cell_type,
        size=size,
        birth_time=birth_time,
        growth_rate=config.growth_rate,
        index=(0, 0),
        cell_manager=cell_manager,
        **cell_kwargs
    )

    # create initial event
    event = create_event(
        event_type=initial_event_kwargs["event_type"],
        event_time=initial_event_kwargs.get("event_time", 1.0),
        cell=cell,
        config=config
    )

    # initialize simulation
    sim = Simulation(config)
    sim.add_cell(cell)
    sim.add_event(event)

    return sim
