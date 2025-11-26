from typing import Tuple

import numpy as np
import matplotlib.pyplot as plt

N = 10000
v0 = 1
tau = 1
alpha = 0.5


def next_birth_size_sa(vb: float, sigma: float) -> Tuple[float, float]:
    new_size = -1
    time = -1
    while new_size * 2 < vb:
        noise = np.random.normal(0, sigma)
        new_size = (v0 + vb + noise) / 2
        # time = tau * np.log2(new_size/vb * 2)
        # time = tau*np.log2(v0 + vb + np.random.normal(0, sigma))
    # new_size = vb * np.power(2, time / tau) / 2
    return new_size, noise


def next_birth_size_ta(vb: float, sigma: float) -> float:
    time = -1
    while time < 0:
        time = tau - tau * alpha * np.log2(vb / v0) + np.random.normal(0, sigma)
    new_size = np.power(2, time / tau) / 2
    return new_size


def main():
    sigmas = np.linspace(0, 2, 50)
    average_sizes = []
    average_noises = []
    for sigma in sigmas:
        vbs = np.zeros(N)
        noise = np.zeros(N)
        vbs[0] = v0
        for i in range(1, N):
            vbs[i], noise[i] = next_birth_size_sa(vbs[i - 1], sigma)
        average_sizes.append(np.average(vbs))
        average_noises.append(np.average(noise))
    plt.plot(sigmas, average_sizes)
    plt.plot(sigmas, average_noises)
    # plt.plot(np.square(sigmas), 0.32 * np.square(sigmas))  # 0.32 ~ ln^2(2)*2/3 - slope from theory.
    plt.show()
    print(np.polyfit(np.square(sigmas), np.log(average_sizes), 1))


if __name__ == "__main__":
    main()
