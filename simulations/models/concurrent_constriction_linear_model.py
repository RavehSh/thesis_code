from typing import Tuple
import numpy as np

from ..cell import register_cell_type
from ..cell_manager import ICellManager
from ..configuration import SimulationConfig
from ..names import *
from ..event import Event, register_event_type, Actions
from ..size_helper import additive_size_linear
from .adder_per_origin_components import ApoCell


@register_cell_type(CellType.CCL)
class CclCell(ApoCell):

    def __init__(self, size, birth_time: float, growth_rate, num_origins,
                 index: Tuple[int, int], cell_manager: ICellManager,
                 spare_initiations: int = 0,
                 **kwargs):

        super().__init__(size, birth_time, growth_rate, num_origins, index, cell_manager, **kwargs)

        self.spare_initiations = spare_initiations
        self.birth_to_constriction_ready = False

    def time_from_birth_to_constriction(self, params: SimulationConfig) -> float:
        v = self.size
        a = params.a_bc
        b = params.b_bc
        sig = params.s_bc

        gr = self.growth_rate

        while True:
            v_new = additive_size_linear(v, a, b, sig)
            if v_new > v:
                return 1 / gr * np.log(v_new / v)

    def time_from_constriction_to_division(self, params: SimulationConfig) -> float:
        v = self.size
        a = params.a_cd
        b = params.b_cd
        sig = params.s_cd

        gr = self.growth_rate

        while True:
            v_new = additive_size_linear(v, a, b, sig)
            if v_new > v:
                return 1 / gr * np.log(v_new / v)

    def time_from_initiation_to_constriction(self, params: SimulationConfig) -> float:
        v = self.size
        a = params.a_ic
        b = params.b_ic
        sig = params.s_ic

        gr = self.growth_rate

        while True:
            v_new = additive_size_linear(v, a, b, sig)
            if v_new > v:
                return 1 / gr * np.log(v_new / v)

    def time_to_next_initiation(self, params: SimulationConfig) -> float:
        v = self.size
        a = params.a_ii
        b = params.b_ii
        s = params.s_ii
        gr = self.growth_rate

        while True:
            v_new = additive_size_linear(v, a, b, s)
            if v_new > v:
                return 1 / gr * np.log(v_new / v)

    def generate_daughter(self, daughter_index) -> "CclCell":
        return CclCell(size=self.size / 2, birth_time=self.time, growth_rate=self.growth_rate,
                       num_origins=self.num_origins / 2, spare_initiations=self.spare_initiations - 1,
                       index=daughter_index, cell_manager=self.indexer)

    def trigger_birth_to_constriction(self):
        self.birth_to_constriction_ready = True
        self.sizes["bc_size"] = self.size

    def trigger_initiation_to_constriction(self):
        self.spare_initiations += 1
        self.sizes["ic_size"] = self.size # todo can be problem if 2 triggers

    def ready_to_constrict(self) -> bool:
        return (self.spare_initiations > 0) and self.birth_to_constriction_ready

    def constrict(self):
        self.sizes[VC] = self.size


@register_event_type(EventType.CCL_INITIATE)
class CclInitiationEvent(Event):
    cell: CclCell

    def execute(self) -> "Actions":
        self.cell.initiate_replication()
        ti = self.event_time + self.cell.time_to_next_initiation(self.config)
        t_ic = self.event_time + self.cell.time_from_initiation_to_constriction(self.config)

        initiation_event = CclInitiationEvent(event_time=ti, cell=self.cell, config=self.config)
        i_to_c_event = CclInitiationToConstrictionTriggerEvent(event_time=t_ic, cell=self.cell, config=self.config)

        return Actions(
            add_events=[initiation_event, i_to_c_event]
        )

    def __repr__(self):
        return f"I:\t {self.event_time:.2f} {self.cell.index}"


@register_event_type(EventType.CCL_BC_TRIGGER)
class CclBirthToConstrictionTriggerEvent(Event):
    cell: CclCell

    def execute(self) -> "Actions":
        self.cell.trigger_birth_to_constriction()
        events = []

        if self.cell.ready_to_constrict():
            # print(f"B {self.event_time:.2f} {self.cell.index}")
            self.cell.sizes[REPLICATION_LIMITING] = 0
            events.append(CclConstrictionEvent(event_time=self.event_time, cell=self.cell, config=self.config))

        return Actions(add_events=events)

    def __repr__(self):
        return f"BD:\t {self.event_time:.2f} {self.cell.index}"


@register_event_type(EventType.CCL_IC_TRIGGER)
class CclInitiationToConstrictionTriggerEvent(Event):
    cell: CclCell

    def execute(self) -> "Actions":
        self.cell.trigger_initiation_to_constriction()
        events = []

        if self.cell.ready_to_constrict():
            self.cell.sizes[REPLICATION_LIMITING] = 1
            events.append(CclConstrictionEvent(event_time=self.event_time, cell=self.cell, config=self.config))

        return Actions(add_events=events)

    def __repr__(self):
        return f"ID:\t {self.event_time:.2f} {self.cell.index}"


@register_event_type(EventType.CCL_CONSTRICT)
class CclConstrictionEvent(Event):
    cell: CclCell

    def execute(self) -> "Actions":
        self.cell.constrict()
        td = self.event_time + self.cell.time_from_constriction_to_division(self.config)
        division_event = CclDivisionEvent(event_time=td, cell=self.cell, config=self.config)

        return Actions(add_events=[division_event])


@register_event_type(EventType.CCL_DIVISION_EVENT)
class CclDivisionEvent(Event):
    cell: CclCell

    def execute(self) -> "Actions":
        new_cells = self.cell.divide()
        bd_events = []
        for new_cell in new_cells:
            t_bd = self.event_time + new_cell.time_from_birth_to_constriction(self.config)
            bd_events.append(CclBirthToConstrictionTriggerEvent(event_time=t_bd, cell=new_cell, config=self.config))

        return Actions(
            add_cells=new_cells,
            remove_cells=[self.cell],
            add_events=bd_events,
            copy_events={self.cell: new_cells}
        )

    def __repr__(self):
        return f"D:\t {self.event_time:2f} {self.cell.index}"


@register_event_type(EventType.CCL_BOOTSTRAP)
class CclBootstrapEvent(Event):
    cell: CclCell

    def execute(self) -> "Actions":
        gr = self.config.growth_rate

        if self.config.vi_0 is not None:
            ti = self.event_time + 1 / gr * np.log(self.config.vi_0 / self.cell.size)
        else:
            ti = self.event_time + self.cell.time_to_next_initiation(self.config)

        t_bd = self.event_time + self.cell.time_from_birth_to_constriction(self.config)

        events = [
            CclBirthToConstrictionTriggerEvent(event_time=t_bd, cell=self.cell, config=self.config),
            CclInitiationEvent(event_time=ti, cell=self.cell, config=self.config),
        ]

        return Actions(add_events=events)
