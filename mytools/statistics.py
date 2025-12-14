import numpy as np
import pandas as pd
from typing import Tuple


def linear_regression_coefficients(X, Y) -> tuple:
    """
    Fit Y = a*X + b while ignoring Nans.
    :return:
    (a,b)
    """
    valid = pd.concat([X, Y], axis=1).dropna()

    if len(valid) < 2:
        return np.nan, np.nan  # Not enough points for regression

    x = valid.iloc[:, 0]
    y = valid.iloc[:, 1]
    return np.polyfit(x, y, 1)


def get_conditioned_variable(X, Y):
    """
    calculate Y|X: assuming Y = a*X + b + res - return res
    :return: res
    """
    a, b = linear_regression_coefficients(X, Y)
    return Y - (a * X + b)


def get_conditioned_df(df: pd.DataFrame, conditioned_on: str, columns=None) -> pd.DataFrame:
    if columns is None:
        columns = df.columns

    suffix = f"|{conditioned_on}"
    conditioned_df = pd.DataFrame(index=df.index)
    for col in columns:
        if col != conditioned_on:
            conditioned_df[col+suffix] = get_conditioned_variable(df[conditioned_on],df[col])

    return conditioned_df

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

    slopes = pd.DataFrame(columns=y_cols, index=x_cols, dtype=float)
    intercepts = pd.DataFrame(columns=y_cols, index=x_cols, dtype=float)

    for x in x_cols:
        for y in y_cols:
            a, b = linear_regression_coefficients(df[x], df[y])
            # Each row has the same "y" - e.g. to see the slopes for Ld = (), look at the row of Ld.
            slopes.loc[y, x] = a
            intercepts.loc[y, x] = b

    return slopes, intercepts
