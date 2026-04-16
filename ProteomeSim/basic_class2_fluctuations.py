"""
Basic fluctuation model.
Taken from: 'Filtering input fluctuations in intensity and in time
underlies stochastic transcriptional pulses
without feedback' by Sassi et.al.
"""

from dataclasses import dataclass

import numpy as np
from matplotlib import pyplot as plt

tau1 = 1            # C1 degradation rate, set to unity
delta1 = 0.1/tau1   # C1 noise

# regulatory function constants
D0, D1 = 0.09, 46
K12 = [25, 22]
HS = [12, 3]


@dataclass
class Strain:
    name: str
    colour: str
    # Average C1 value
    mu: float
    # Delta2 value, depending on whether it's +Ydiv(0) or -Ydiv(1)
    del2_plus: float
    del2_minus: float

# Strains, data taken from paper supplementary material
P1 = Strain("P1", "red", mu=2.6, del2_plus=1e-3, del2_minus=1.5e-3)
P4 = Strain("P1", "green", mu=13.7, del2_plus=1e-2, del2_minus=3)
P7 = Strain("P7", "blue", mu=44.7, del2_plus=1e2, del2_minus=1e2)


def f(c1, sign=0):
    """
    calculate regulatory function for class_2
    :param c1: c1 promoter level
    :param sign: 0 for + or 1 for - (accounting for different strains
    :return: value of f
    """
    h = HS[sign]
    k = K12[sign]

    return D0 + (D1 - D0)*c1**h/(c1**h + k**h)


def simulate_stratonovich(strain: Strain, sign=0, tau2=3.5, dt=0.004, stop_time=60):
    mu = strain.mu
    delta2 = strain.del2_plus if sign == 0 else strain.del2_minus

    t = np.linspace(0, stop_time, int(60/dt) + 1)
    # signals
    c1 = np.zeros_like(t)
    c1_ito = np.zeros_like(t)
    c2 = np.zeros_like(t)
    # noise
    n1 = np.random.randn(len(t))
    n2 = np.random.randn(len(t))

    c1[0] = mu
    # c1_ito[0]=mu
    c2[0] = f(mu)

    for i in range(len(t) - 1):
        c1[i + 1] = c1[i] + dt*(-(c1[i] - mu) + delta1*c1[i]) + np.sqrt(2*delta1*dt)*c1[i]*n1[i]
        #   c1_ito[i + 1] = c1_ito[i] + dt*(-(c1_ito[i] - mu)) + np.sqrt(2*delta1*dt)*c1_ito[i]*n1[i]
        c2[i + 1] = c2[i] + dt*(-(c2[i] - f(c1[i], sign=sign))/tau2) + np.sqrt(2*delta2*dt)*n2[i]

    return t, c1, c2


def main():
    strains = [P4]

    fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, figsize=(8, 6))

    for strain in strains:
        colour = strain.colour
        t, c1, c2 = simulate_stratonovich(strain=strain, sign=0, tau2=1)
        tr, c1r, c2r = simulate_stratonovich(strain=strain, sign=1, tau2=1)

        ax1.plot(t, c1, color=colour)
        ax1.plot(t, c2, color=colour, linestyle="--")

        ax2.plot(t, c1r, color=colour)
        ax2.plot(t, c2r, color=colour, linestyle="--")

    ax1.set_title("$+Ydiv$")
    ax2.set_title("$-Ydiv$")
    # ax1.legend(["P1 C","P1 A","P4 C","P4 A","P7 C","P7 A"])
    # ax2.legend(["P1 C","P1 A","P4 C","P4 A","P7 C","P7 A"])
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
