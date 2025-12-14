from dataclasses import dataclass
from typing import Tuple

import numpy as np

from cell import register_cell_type
from cell_manager import ICellManager
from configuration import SimulationConfig
from names import *
from event import Event, register_event_type, Actions
from models.adder_per_origin_components import ApoCell


@register_cell_type(CellType.CP)
class CPCell(ApoCell):

    def __init__(self, size, birth_time: float, growth_rate, num_origins,
                 index: Tuple[int, int], cell_manager: ICellManager,
                 spare_initiations: int = 0,
                 **kwargs):
        super().__init__(size, birth_time, growth_rate, num_origins, index, cell_manager, **kwargs)

        self.spare_initiations = spare_initiations
        self.birth_to_division_ready = False

    def time_from_birth_to_division(self, params: SimulationConfig) -> float:
        s = self.size
        d = params.delta_bd
        gr = self.growth_rate
        sig = params.sig_tbd

        while True:
            time = 1 / gr * np.log(1 + d / s) + np.random.normal(scale=sig)
            if time > 0:
                return time

    def generate_daughter(self, daughter_index) -> "CPCell":
        return CPCell(size=self.size / 2, birth_time=self.time, growth_rate=self.growth_rate,
                      num_origins=self.num_origins / 2, spare_initiations=self.spare_initiations - 1,
                      index=daughter_index, cell_manager=self.indexer)

    def trigger_birth_to_division(self):
        self.birth_to_division_ready = True

    def trigger_initiation_to_division(self):
        self.spare_initiations += 1

    def ready_to_divide(self) -> bool:
        return (self.spare_initiations > 0) and self.birth_to_division_ready


@register_event_type(EventType.CP_INITIATE)
class CpInitiationEvent(Event):
    cell: CPCell

    def execute(self) -> "Actions":
        self.cell.initiate_replication()
        ti = self.event_time + self.cell.time_to_next_initiation(self.config)
        t_id = self.event_time + self.cell.time_from_initiation_to_division(self.config)

        initiation_event = CpInitiationEvent(event_time=ti, cell=self.cell, config=self.config)
        i_to_d_event = CpInitiationToDivisionTriggerEvent(event_time=t_id, cell=self.cell, config=self.config)

        return Actions(
            add_events=[initiation_event, i_to_d_event]
        )

    def __repr__(self):
        return f"I:\t {self.event_time:.2f} {self.cell.index}"


@register_event_type(EventType.CP_ID_TRIGGER)
class CpInitiationToDivisionTriggerEvent(Event):
    cell: CPCell

    def execute(self) -> "Actions":
        self.cell.trigger_initiation_to_division()
        events = []

        if self.cell.ready_to_divide():
            # print(f"I {self.event_time:.2f} {self.cell.index}")
            self.cell.sizes[REPLICATION_LIMITING] = 1
            events.append(CpDivisionEvent(event_time=self.event_time, cell=self.cell, config=self.config))

        return Actions(add_events=events)
    def __repr__(self):
        return f"ID:\t {self.event_time:.2f} {self.cell.index}"

@register_event_type(EventType.CP_BD_TRIGGER)
class CpBirthToDivisionTriggerEvent(Event):
    cell: CPCell

    def execute(self) -> "Actions":
        self.cell.trigger_birth_to_division()
        events = []

        if self.cell.ready_to_divide():
            # print(f"B {self.event_time:.2f} {self.cell.index}")
            self.cell.sizes[REPLICATION_LIMITING] = 0
            events.append(CpDivisionEvent(event_time=self.event_time, cell=self.cell, config=self.config))

        return Actions(add_events=events)

    def __repr__(self):
        return f"BD:\t {self.event_time:.2f} {self.cell.index}"


@register_event_type(EventType.CP_DIVISION_EVENT)
class CpDivisionEvent(Event):
    cell: CPCell

    def execute(self) -> "Actions":
        new_cells = self.cell.divide()
        bd_events = []
        for new_cell in new_cells:
            t_bd = self.event_time + new_cell.time_from_birth_to_division(self.config)
            bd_events.append(CpBirthToDivisionTriggerEvent(event_time=t_bd, cell=new_cell, config=self.config))

        return Actions(
            add_cells=new_cells,
            remove_cells= [self.cell],
            add_events=bd_events,
            copy_events={self.cell: new_cells}
        )
    def __repr__(self):
        return f"D:\t {self.event_time:2f} {self.cell.index}"

@register_event_type(EventType.CP_BOOTSTRAP)
class CpBootstrapEvent(Event):
    cell: CPCell

    def execute(self) -> "Actions":
        t_bd = self.event_time + self.cell.time_from_birth_to_division(self.config)
        ti = self.event_time + self.cell.time_to_next_initiation(self.config)

        events = [
            CpBirthToDivisionTriggerEvent(event_time=t_bd, cell=self.cell, config=self.config),
            CpInitiationEvent(event_time=ti, cell=self.cell, config=self.config),
        ]

        return Actions(add_events=events)

