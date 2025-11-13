from typing import Tuple


class ICellIndexer:
    def generate_index(self, mother_index: Tuple[int, int], daughter_param: int) -> Tuple[int, int]:
        pass

    def keep_cell_by_index(self, index: Tuple[int, int]) -> bool:
        pass


class LineageCellIndexer(ICellIndexer):
    def __init__(self, max_generations, max_generation_size):
        self.max_generations = max_generations
        self.max_generation_size = max_generation_size

    def generate_index(self, mother_index: Tuple[int, int], daughter_param: int) -> tuple[int, int]:
        generation = mother_index[0] + 1
        num_in_generation = mother_index[1] * 2 + daughter_param
        return generation, num_in_generation

    def keep_cell_by_index(self, index: Tuple[int, int]) -> bool:
        generation = index[0]
        num_in_generation = index[1]
        return (generation < self.max_generations) and (num_in_generation < self.max_generation_size)
