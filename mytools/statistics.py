import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def linear_regression_coefficients(X, Y) -> tuple:
    """
    Get the linear regression coefficients for Y = a*X + b
    :return:
    (a,b)
    """
    return np.polyfit(X, Y, 1)


def get_conditioned_variable(X,Y):
    """
    calculate Y|X: assuming Y = a*X + b + res - return res
    :return: res
    """
    a,b = linear_regression_coefficients(X,Y)
    return Y - (a*X + b)

def get_correlation_matrix(variables: list):
    # todo: can be done with a dataframe
    return np.corrcoef(*variables)