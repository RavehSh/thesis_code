from typing import List
import numpy as np
from names import *


class Cell:
    def __init__(self, size: float, birth_time: float, growth_rate: float) -> None:
        self.size: float = size
        self.time: float = birth_time
        self.growth_rate: float = growth_rate
        self.is_alive: bool = True

        # initiate a size dict with the size at birth
        self.sizes: dict[str, float] = {VB: size}

    def generate_daughter(self) -> "Cell":
        return Cell(self.size / 2, self.time, self.growth_rate)

    def divide(self, keep_both=False) -> List["Cell"]:
        self.is_alive = False
        self.sizes[VD] = self.size
        if keep_both:
            return [self.generate_daughter(), self.generate_daughter()]
        else:
            return [self.generate_daughter()]

    def grow(self, time):
        """ updates cell size and time """
        # self.time is the last time the cell was updated
        self.size *= np.exp(self.growth_rate * (time - self.time))
        self.time = time
