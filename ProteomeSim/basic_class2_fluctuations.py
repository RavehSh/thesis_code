"""
Basic fluctuation model.
Taken from: 'Filtering input fluctuations in intensity and in time
underlies stochastic transcriptional pulses
without feedback' by Sassi et.al.
"""

from dataclasses import dataclass

import numpy as np
from matplotlib import pyplot as plt

tau1 = 1  # C1 degradation rate, set to unity
delta1 = 0.1/tau1  # C1 noise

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
P4 = Strain("P4", "green", mu=13.7, del2_plus=1e-2, del2_minus=3)
P7 = Strain("P7", "blue" , mu=44.7, del2_plus=1e2, del2_minus=1e2)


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

    t = np.linspace(0, stop_time, int(stop_time/dt) + 1)
    # signals
    c1 = np.zeros_like(t)
    c1_ito = np.zeros_like(t)
    c2 = np.zeros_like(t)
    # noise
    np.random.seed(42)
    n1 = np.random.randn(len(t))
    n2 = np.random.randn(len(t))

    c1[0] = mu
    # c1_ito[0]=mu
    c2[0] = f(mu)

    for i in range(len(t) - 1):
        c1[i + 1] = c1[i] + dt*(-(c1[i] - mu) + delta1*c1[i]) + np.sqrt(2*delta1*dt)*c1[i]*n1[i]
        #   c1_ito[i + 1] = c1_ito[i] + dt*(-(c1_ito[i] - mu)) + np.sqrt(2*delta1*dt)*c1_ito[i]*n1[i]
        c2[i + 1] = c2[i] + dt*(-(c2[i] - f(c1[i], sign=sign))/tau2) + np.sqrt(2*delta2*dt)*n2[i]
        # c2[i + 1] = c2[i] + dt*(-(c2[i] - f(c1[i], sign=sign))/tau2)

    return t, c1, c2


def simulate_and_plot_strains(strains):
    """ Show the +Ydiv and -Ydiv graphs for different strains"""
    fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, figsize=(8, 6))

    for strain in strains:
        colour = strain.colour
        t, c1, c2 = simulate_stratonovich(strain=strain, sign=0, tau2=1)
        tr, c1r, c2r = simulate_stratonovich(strain=strain, sign=1, tau2=1)

        ax1.plot(t, c1, color=colour)
        ax1.plot(t, c2, color=colour, linestyle="--")
        ax1.legend(["class1","class2"])

        ax2.plot(t, c1r, color=colour)
        ax2.plot(t, c2r, color=colour, linestyle="--")
        ax2.legend(["class1", "class2"])

    ax1.set_title("$+Ydiv$")
    ax2.set_title("$-Ydiv$")
    # ax1.legend(["P1 C","P1 A","P4 C","P4 A","P7 C","P7 A"])
    # ax2.legend(["P1 C","P1 A","P4 C","P4 A","P7 C","P7 A"])
    plt.tight_layout()
    plt.show()


def find_lag_and_align(t, cause_sig: np.ndarray, effect_sig: np.ndarray):
    """
    Finds the optimal biological delay between two signals and slices them
    so they are perfectly time-aligned for threshold analysis.
    return: aligned time, cause and effect signal
    """
    dt = t[1] - t[0]

    # 1. Center the signals (critical for accurate cross-correlation)
    s1 = cause_sig - np.mean(cause_sig)
    s2 = effect_sig - np.mean(effect_sig)

    # 2. Calculate cross-correlation
    corr = np.correlate(s1, s2, mode='full')

    # 3. Create the lag indices array
    # np.correlate lags span from -(len(s2) - 1) to (len(s1) - 1)
    lag_indices = np.arange(-(len(s2) - 1), len(s1))

    # 4. Find the shift that yields the highest correlation
    best_idx = np.argmax(corr)
    optimal_shift_steps = lag_indices[best_idx]
    optimal_lag_time = optimal_shift_steps*dt

    # 5. Slice the arrays to align them
    if optimal_shift_steps < 0:
        # Effect is delayed (Normal biology yields a negative lag index here).
        # Convert negative shift to positive for slicing
        shift = abs(optimal_shift_steps)

        # Drop the END of the cause, and the BEGINNING of the effect.
        aligned_cause = cause_sig[:-shift]
        aligned_effect = effect_sig[shift:]
        aligned_t = t[:-shift]  # Truncate time array to match

    elif optimal_shift_steps > 0:
        # Cause is delayed (Unusual, but mathematically handled).
        aligned_cause = cause_sig[optimal_shift_steps:]
        aligned_effect = effect_sig[:-optimal_shift_steps]
        aligned_t = t[optimal_shift_steps:]

    else:
        # Signals are already perfectly aligned
        aligned_cause = cause_sig
        aligned_effect = effect_sig
        aligned_t = t

    print(f"Optimal Biological Lag: {abs(optimal_lag_time):.2f} time units ({abs(optimal_shift_steps)} steps)")

    return aligned_t, aligned_cause, aligned_effect

def calculate_threshold_correlation(x: np.ndarray, y: np.ndarray):
    """
    calculate the correlation of ([x>T], y) for different T values.
    :param x: the independent variable
    :param y: the dependent variable
    :return: two arrays:
        T: the threshold array - effectively a sorted, unique list of x values
        T_correlations: correlations of ([x>T], y).
    """
    # 2. Define the T values
    # Sorting unique values is exact. We slice [:-1] to drop the absolute maximum
    # value to prevent a zero-variance array of all 0s.
    t_vals = np.sort(np.unique(x))[:-1]

    correlations = []
    for t in t_vals:
        x_bool = (x > t).astype(int)
        corr = np.corrcoef(x_bool, y)[0, 1]
        correlations.append(corr)

    return t_vals, correlations


def main():
    strains = [P4]
    simulate_and_plot_strains(strains)
    t, c1, c2 = simulate_stratonovich(P4)

    fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, figsize=(8, 6))

    threshold, correlations = calculate_threshold_correlation(c1, c2)
    print("threshold: ", threshold[np.argmax(correlations)])
    ax1.plot(threshold, correlations)
    ax1.set_title("Threshold correlations - Without alignment")
    ax1.set_xlabel("Threshold")
    ax1.set_ylabel("Correlation")

    al_t, al_c1, al_c2 = find_lag_and_align(t,c1,c2)
    al_threshold, al_correlations = calculate_threshold_correlation(al_c1, al_c2)
    print("threshold: ", al_threshold[np.argmax(al_correlations)])
    ax2.plot(al_threshold, al_correlations)
    ax2.set_title("Threshold correlations - With alignment")
    ax2.set_xlabel("Threshold")
    ax2.set_ylabel("Correlation")

    fig.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
