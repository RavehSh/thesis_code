import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Tuple


def linear_regression_coefficients(X, Y) -> tuple:
    """
    Get the linear regression coefficients for Y = a*X + b
    :return:
    (a,b)
    """
    return np.polyfit(X, Y, 1)


def get_conditioned_variable(X, Y):
    """
    calculate Y|X: assuming Y = a*X + b + res - return res
    :return: res
    """
    a, b = linear_regression_coefficients(X, Y)
    return Y - (a * X + b)


def get_correlation_matrix(df: pd.DataFrame, cols=None) -> pd.DataFrame:
    """
    get correlation matrix
    :param df: dataframe
    :param cols: columns to calculate correlation matrix on; by default take all columns
    :return:
    """
    if cols is None:
        cols = df.columns
    return df[cols].corr()


def get_linreg_matrices(df: pd.DataFrame, x_cols=None, y_cols=None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if x_cols is None:
        x_cols = df.columns
    if y_cols is None:
        y_cols = df.columns

    slopes = pd.DataFrame(columns=y_cols, index=x_cols)
    intercepts = pd.DataFrame(columns=y_cols, index=x_cols)

    for x in x_cols:
        for y in y_cols:
            a, b = linear_regression_coefficients(df[x], df[y])
            slopes.loc[x, y] = a
            intercepts.loc[x, y] = b

    return slopes, intercepts
