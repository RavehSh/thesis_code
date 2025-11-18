from enum import Enum
""" A module for string constants used throughout the simulation"""

# SIZES
VB = "Vb"
VI = "Vi"
VC = "Vc"
VD = "Vd"

class CellType(Enum):
    APO = "adder_per_origin"

class EventType(Enum):
    APO_INIT= "APO_INIT"
    APO_DIV = "APO_DIV"

class ManagerType(Enum):
    LINEAGE = "LINEAGE"
