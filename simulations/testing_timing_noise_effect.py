import numpy as np
import matplotlib.pyplot as plt

from size_helper import calc_time_to_next_event, additive_size_linear


def generate_noiseless_bd_lineage(a: float = 1, b: float = 1, s_bd=0.2, tau=60.0,
                                  N=1000):
    """
    generate a lineage according to:
    1. d_size[i] = a * b_size[i] + b + noise
    2. b_size[i+1] = d_size[i]/2

    :param a: mult. param
    :param b: additive param
    :param s_bd: std of noise from birth to division
    :param tau: doubling time (size ~ 2^(t/tau))
    :param N: number of cells in the lineage
    :return: birth_sizes, birth_times
    """
    gr = np.log(2)/tau
    v0 = b/(2 - a) + np.random.rand()*s_bd/np.sqrt(4 - a**2)

    b_times = np.zeros(N)
    b_sizes = np.zeros(N)

    b_times[0] = 0
    b_sizes[0] = v0

    for i in range(N - 1):
        d_size = additive_size_linear(b_sizes[i], a, b, s_bd)
        b_times[i + 1] = b_times[i] + np.log(d_size/b_sizes[i])/gr
        b_sizes[i + 1] = d_size/2

    return b_sizes, b_times


def discrete_time_measurements(real_sizes, real_times, tau, t_res):
    """
    Get discrete time measurements
    :param real_sizes: real sizes
    :param real_times: real event times
    :param tau: doubling time (size ~ 2^(t/tau))
    :param t_res: temporal resolution.
    :return: discrete time measurements
    """
    meas_times = np.ceil(real_times/t_res)*t_res
    meas_sizes = real_sizes*np.power(2, (meas_times - real_times)/tau)

    return meas_sizes


def self_correlation(x: np.ndarray):
    return np.corrcoef(x[:-1], x[1:])[0, 1]


def time_res_sweep():
    tau = 60
    real_sizes, real_times = generate_noiseless_bd_lineage(tau=tau, N=100000)

    max_res = int(min([real_times[i + 1] - real_times[i] for i in range(len(real_times) - 1)]))
    print(max_res)

    correlations = np.zeros(max_res)
    correlations[0] = self_correlation(real_sizes)

    for t_res in range(1, max_res):
        meas_sizes = discrete_time_measurements(real_sizes, real_times, tau, t_res)
        correlations[t_res] = self_correlation(meas_sizes)

    plt.plot(correlations)
    plt.show()


def main():
    tau=60
    real_sizes, real_times = generate_noiseless_bd_lineage(tau=tau, N=100000)


if __name__ == '__main__':
    main()
