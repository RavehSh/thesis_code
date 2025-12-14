from enum import Enum
""" A module for string constants used throughout the simulation"""

# SIZES
VB = "Vb"
VI = "Vi"
VC = "Vc"
VD = "Vd"

REPLICATION_LIMITING = "Replication Limiting"

class CellType(Enum):
    SC = "simple_constriction"
    CP = "concurrent_process"
    APO = "adder_per_origin"
    APO_SIZE_ADDITIVE_NOISE = "adder_per_origin_size_additive_noise"

class EventType(Enum):
    SC_DIV = "SC_DIV"
    SC_CONS = "SC_CONSTRICTION"
    CP_BOOTSTRAP = "CP_BOOTSTRAP"
    CP_DIVISION_EVENT = "CP_DIV"
    CP_BD_TRIGGER = "CP_BIRTH_TO_DIV_TRIGGER"
    CP_ID_TRIGGER = "CP_INIT_TO_DIV_TRIGGER"
    CP_INITIATE = "CP_INIT"
    APO_INIT= "APO_INIT"
    APO_DIV = "APO_DIV"

class ManagerType(Enum):
    LINEAGE = "LINEAGE"