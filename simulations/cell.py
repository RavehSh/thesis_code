from typing import List, Tuple
import numpy as np
from cell_indexer import ICellIndexer
from names import *


class Cell:
    def __init__(self, size: float, birth_time: float, growth_rate: float,
                 index: Tuple[int, int], indexer: ICellIndexer) -> None:
        self.size: float = size
        self.time: float = birth_time
        self.growth_rate: float = growth_rate
        self.is_alive: bool = True

        self.index: Tuple[int, int] = index
        self.indexer: ICellIndexer = indexer

        # initiate a size dict with the size at birth
        self.sizes: dict[str, float] = {VB: size}

    def generate_daughter(self, daughter_index) -> "Cell":
        return Cell(self.size / 2, self.time, self.growth_rate,
                    index=daughter_index,indexer=self.indexer)

    def divide(self) -> List["Cell"]:
        self.is_alive = False
        self.sizes[VD] = self.size

        daughters: List[Cell] = []
        for i in range(2):
            daughter_index = self.indexer.generate_index(self.index, i)
            if self.indexer.keep_cell_by_index(daughter_index):
                daughters.append(self.generate_daughter(daughter_index))

        return daughters

    def grow(self, time):
        """ updates cell size and time """
        # self.time is the last time the cell was updated
        self.size *= np.exp(self.growth_rate * (time - self.time))
        self.time = time

    def __repr__(self):
        return f"Cell({self.index} - size={self.size:.2f}, time={self.time:.2f}"
