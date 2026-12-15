from typing import Tuple

from .names import ManagerType

MANAGER_TYPE_REGISTRY = {}


def register_manager_type(manager_type: ManagerType):
    def wrapper(cls):
        MANAGER_TYPE_REGISTRY[manager_type] = cls
        return cls

    return wrapper


class ICellManager:
    """
     Interface for a cell manager.
     This class has 2 primary functionalities:
        1.  Generate indices for cells - a pair of the form (generation_num, index_in_generation)
        2.  Decide when a cell should or should not be born based on its designated index.
            for example - if it exceeded the maximal allowed number of cells.
     the latter is essentially THE STOPPING MECHANISM for the simulation.
     Without it cells and events would keep on generating.
    """

    def generate_index(self, mother_index: Tuple[int, int], daughter_param: int) -> Tuple[int, int]:
        """ Generate index for a daughter cell based on the mother index and an additional parameter"""
        pass

    def keep_cell_by_index(self, index: Tuple[int, int]) -> bool:
        """ Decide whether a cell should or should not be born based on its designated index."""
        pass


@register_manager_type(ManagerType.LINEAGE)
class LineageCellManager(ICellManager):
    """
     A manager for lineages - where relations between cells are of importance.
     Organizes the cells in a tree structure - like so (indices refer to in-generation indices):
     0 ----.
     |     |
     0--.  1--.
     |  |  |  |
     0  1  2  3
     ...

     For this indexing method, we have the following indices relation - assuming we're at index (i,j):
        - mother : (i-1, j << 1)
        - sister : (i  , j ^ 1)
        - cousin : (i, j ^ 2)
        - nth degree cousin: (i, j ^ (1 << n))
     """

    def __init__(self, max_generations, max_generation_size):
        """
        :param max_generations: maximum number of generations
        :param max_generation_size: maximum number of cells in a single generation
        """
        self.max_generations = max_generations
        self.max_generation_size = max_generation_size

    def generate_index(self, mother_index: Tuple[int, int], daughter_param: int) -> Tuple[int, int]:
        """
        Assign daughter cell index based on mother index.

        :param mother_index: index of the mother cell
        :param daughter_param: 0 for first daughter, 1 for the second.
        :return: index of the daughter cell.
        """
        generation = mother_index[0] + 1
        num_in_generation = mother_index[1] * 2 + daughter_param
        return generation, num_in_generation

    def keep_cell_by_index(self, index: Tuple[int, int]) -> bool:
        """ Check we don't exceed either the number of generations and the generation size """
        generation = index[0]
        num_in_generation = index[1]
        return (generation < self.max_generations) and (num_in_generation < self.max_generation_size)
