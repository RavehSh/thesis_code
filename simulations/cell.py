from typing import Tuple
import numpy as np


class Cell:
    def __init__(self, size: int, birth_time: float, growth_rate: float) -> None:
        self.size = size
        self.last_update_time: float = birth_time
        self.growth_rate: float = growth_rate

    def divide(self) -> Tuple["Cell", "Cell"]:
        pass

    def grow(self, time):
        self.size *= np.exp(self.growth_rate * (time - self.last_update_time))
        self.last_update_time = time
