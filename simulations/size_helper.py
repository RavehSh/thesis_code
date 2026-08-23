import numpy as np


def additive_size_linear(v: float, a: float, b: float, s: float) -> float:
    """
    calculates the next size based on the following formula:
    v_new = a*v + b + normal(std=s)
    """
    while True:
        new_size = a * v + b + np.random.normal(scale=s)
        if new_size > v:  # cropping negative times
            return new_size

def calc_time_to_next_event(gr: float, size: float, a: float, b: float, s: float):
    """
    calculate next event time based on linear size addition model:
    new_size = a*size + b + noise(s)
    parameters:
    gr: float - growth rate
    size: float - size of event
    """

    new_size = additive_size_linear(size, a, b, s)
    return np.log(new_size / size) / gr