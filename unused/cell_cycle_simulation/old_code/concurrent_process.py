import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime

# Growth rate
tau = 20
GR = np.log(2) / tau
NSIG_id = 4
NSIG_bd = 4
C_D = 30
DEL_id = 3.3 * (np.exp(GR * C_D) - 1)
DEL_ii_per_origin = 0.5 ** (C_D / tau)
DEL_bd = 1


def get_timestamp():
    return datetime.now().strftime("%Y-%m-%d %H-%M-%S")


def i_i_adder_per_origin_time(v_i, o):
    return np.log(1 + o * DEL_ii_per_origin / v_i) / GR + np.random.normal(NSIG_id)


def i_d_adder_time(v_i):
    return np.log(1 + DEL_id / v_i) / GR + np.random.normal(NSIG_id)


def i_d_timer_time(t_i):
    return t_i + C_D


def b_d_adder_time(v_b):
    return np.log(1 + DEL_bd / v_b) / GR + np.random.normal(NSIG_bd)


def simple_process(initial_size, t_i, init_o, N) -> pd.DataFrame:
    volume = initial_size
    num_origins = init_o
    next_init = t_i

    # todo create a data class for this
    next_divisions = np.array([tau])
    initiation_origins = np.zeros([N, 1])
    initiation_volumes = np.zeros([N, 1])
    initiation_times = np.zeros([N, 1])
    division_volumes = np.zeros([N, 1])
    birth_volumes = np.zeros([N, 1])
    winning_regulator = np.zeros([N, 1])

    cycle_num = 0
    birth_volumes[0] = initial_size

    while cycle_num < N:
        next_division = next_divisions[0]

        # initiation:
        # todo this is bad - I record only one initiation per cell cycle - just make a different counter for initiation
        if next_init < next_division:
            volume *= np.exp(GR * next_init)
            num_origins *= 2

            next_divisions = next_divisions - next_init
            next_divisions = np.append(next_divisions, i_d_adder_time(volume))
            # O in Ariel's notes refers to number of origins *after* initiation
            # todo fix origins number
            next_init = i_i_adder_per_origin_time(volume, num_origins)

            initiation_volumes[cycle_num] = volume
            initiation_origins[cycle_num] = num_origins
            initiation_times[cycle_num] = next_init

        # division
        else:
            volume *= np.exp(GR * next_division) / 2
            num_origins /= 2
            # progressing time
            next_init -= next_division
            next_divisions = next_divisions - next_division
            next_divisions = next_divisions[1:]
            division_volumes[cycle_num] = volume * 2
            # parallel adder change: time is defined by max of init and birth
            i_d, b_d = next_divisions[0], b_d_adder_time(volume)
            next_divisions[0] = max(i_d, b_d)
            if i_d == next_divisions[0]:
                winning_regulator[cycle_num] = 1

            cycle_num += 1

            if cycle_num < N:
                birth_volumes[cycle_num] = volume

    df = pd.DataFrame()
    df["t_i"] = initiation_times[:, 0]
    df["v_i"] = initiation_volumes
    df["origins"] = initiation_origins
    df["v_b"] = birth_volumes
    df["v_d"] = division_volumes
    df["is_i->d?"] = winning_regulator

    return df


def main():
    df = simple_process(initial_size=1, t_i=10, init_o=2, N=500)
    print(df.head())
    # plt.plot(df["v_b"][10:], df["v_d"][10:], ".")
    # plt.show()
    df.to_excel("out\\" + get_timestamp() + ".xlsx")


if __name__ == "__main__":
    main()
