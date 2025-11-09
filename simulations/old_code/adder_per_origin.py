import numpy as np
import matplotlib.pyplot as plt

# Growth rate
tau = 20
GR = np.log(2) / tau
NSIG = 4
C_D = 70
DEL = 0.5 ** (C_D / tau)


def next_initiation_time_diff(v_i, o):
    return np.log(1 + o * DEL / v_i) / GR + np.random.normal(NSIG)
    pass


def get_division_time_from_initiation(t_i):
    return t_i + C_D


def simple_process(initial_size, t_i, init_o, N):
    volume = initial_size
    num_origins = init_o
    next_init = t_i
    next_divisions = np.array([tau])
    initiation_origins = np.zeros([N, 1])
    initiation_volumes = np.zeros([N, 1])
    initiation_times = np.zeros([N, 1])
    cycle_num = 0
    while cycle_num < N:
        next_division = next_divisions[0]

        # initiation:
        if next_init < next_division:
            volume *= np.exp(GR * next_init)
            num_origins *= 2

            next_divisions = next_divisions - next_init
            next_divisions = np.append(next_divisions, get_division_time_from_initiation(0))
            # O in Ariel's notes refers to number of origins *after* initiation
            next_init = next_initiation_time_diff(volume, num_origins)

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
            cycle_num += 1

    plt.plot(initiation_times)
    plt.show()
    plt.plot(initiation_volumes)
    plt.show()
    plt.plot(initiation_origins)
    plt.show()


def main():
    simple_process(initial_size=1, t_i=10, init_o=2, N=100)


if __name__ == "__main__":
    main()
