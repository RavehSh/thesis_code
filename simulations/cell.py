from typing import List, Tuple, TypeVar
import numpy as np
from .cell_manager import ICellManager
from .configuration import SimulationConfig
from .names import *

T = TypeVar("T", bound="Cell")

CELL_TYPE_REGISTRY = {}


def register_cell_type(cls_name: CellType):
    def wrapper(cls):
        CELL_TYPE_REGISTRY[cls_name] = cls
        return cls

    return wrapper


class Cell:
    def __init__(self, size: float, birth_time: float, growth_rate: float,
                 index: Tuple[int, int], cell_manager: ICellManager,
                 **kwargs) -> None:
        """
        Create a new cell
        :param size: size at birth
        :param birth_time: time of birth
        :param growth_rate: growth rate
        :param index: cell index - generally (generation, index_in_generation)
        :param cell_manager: cell manager - responsible for cell indexing and deciding on lineage continuity.
        """
        self.size: float = size
        self.time: float = birth_time
        self.growth_rate: float = growth_rate
        self.is_alive: bool = True

        self.index: Tuple[int, int] = index
        self.indexer: ICellManager = cell_manager

        # initiate a size dict with the size at birth
        self.sizes: dict[str, float] = {VB: size}

    def generate_daughter(self, daughter_index) -> "Cell":
        return Cell(self.size / 2, self.time, self.growth_rate,
                    index=daughter_index, cell_manager=self.indexer)

    def divide(self: T) -> List[T]:
        """
        Divide the cell
        :return: (Possibly empty) List of daughter cells, depending on the cell_manager.
        """
        self.is_alive = False  # Kill cell
        self.sizes[VD] = self.size  # record cell size

        daughters: List[Cell] = []
        for i in range(2):
            daughter_index = self.indexer.generate_index(self.index, i)
            if self.indexer.keep_cell_by_index(daughter_index):
                daughters.append(self.generate_daughter(daughter_index))

        return daughters

    def update_time_and_size(self, time):
        """ updates cell time and size - according to growth rate and time that elapsed since last update"""
        self.size *= np.exp(self.growth_rate * (time - self.time))
        self.time = time

    def __repr__(self):
        return f"Cell({self.index} - size={self.size:.2f}, time={self.time:.2f})"
