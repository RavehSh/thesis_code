import numpy as np
import pandas as pd

from .names import *
from .configuration import SimulationConfig
from .size_helper import additive_size_linear as calc_size


def run_simulation(params: SimulationConfig) -> pd.DataFrame:
    p = params
    # Declaring which value is used to prevent confusions.
    if not (p.s_bc is None or p.s_ic is None):
        print("Using s_bc and b_bc for constriction noise and additive term")
    N = p.max_generations
    df = pd.DataFrame(columns=[VB, VI, VC, VD],
                      index=np.arange(N))

    # initial values
    df.loc[0, [VB, VI]] = [p.vb_0, p.vi_0]

    for i in range(N + 1):
        vc = p.a_bc * df.loc[i, VB] + p.a_ic * df.loc[i, VI] + p.b_bc + np.random.normal(scale=p.s_bc)
        df.loc[i, VC] = vc
        df.loc[i, VD] = calc_size(v=df.loc[i, VC], a=p.a_cd, b=p.b_cd, s=p.s_cd)
        df.loc[i + 1, VB] = df.loc[i, VD] / 2
        # important! Vi+1 must be divided by 2 to account for cell division.
        df.loc[i + 1, VI] = calc_size(v=df.loc[i, VI], a=p.a_ii, b=p.b_ii, s=p.s_ii) / 2

    return df[:-1]


def linearize_max_residue(x: pd.Series, y: pd.Series) -> tuple:
    """
    Under the approximation Max(X,Y) = QX+(1-Q)Y+R
    return mean(R),std(R)
    """
    q = (x > y).mean()
    res = np.maximum(x, y) - q * x - (1 - q) * y
    mq, sq = np.mean(res), np.std(res)

    return q, mq, sq


def linearized_max_constriction_simulation(params: SimulationConfig) -> pd.DataFrame:
    p = params
    # Declaring which value is used to prevent confusions.
    if not (p.s_bc is None or p.s_ic is None):
        print("Using s_bc and b_bc for constriction noise and additive term")
    N = p.max_generations
    df = pd.DataFrame(columns=[VB, VI, VC, VD],
                      index=np.arange(N))
    q = 0
    mq, sq = 0, 0
    # initial values
    df.loc[0, [VB, VI]] = [p.vb_0, p.vi_0]

    for i in range(N + 1):
        vbc = calc_size(v=df.loc[i, VB], a=p.a_bc, b=p.b_bc, s=p.s_bc)
        vic = calc_size(v=df.loc[i, VI], a=p.a_ic, b=p.b_ic, s=p.s_ic)
        vc = q * vic + q * vbc + np.random.normal(loc=mq, scale=sq)
        df.loc[i, VC] = vc
        df.loc[i, VD] = calc_size(v=df.loc[i, VC], a=p.a_cd, b=p.b_cd, s=p.s_cd)
        df.loc[i + 1, VB] = df.loc[i, VD] / 2

        # important! Vi+1 must be divided by 2 to account for cell division.
        df.loc[i + 1, VI] = calc_size(v=df.loc[i, VI], a=p.a_ii, b=p.b_ii, s=p.s_ii) / 2

    return df[:-1]
