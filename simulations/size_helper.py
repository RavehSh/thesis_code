import numpy as np


def additive_size_linear(v: float, a: float, b: float, s: float) -> float:
    """
    calculates the next size based on the following formula:
    v_new = a*v + b + normal(std=s)
    """
    return a * v + b + np.random.normal(scale=s)
