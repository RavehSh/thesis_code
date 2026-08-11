"""
Simple Monte-Carlo to test my correlation hypothesis.
namely, based on K ~ kt(a)*(pR-pRmin):
cor(K,pR0)~ 1/sqrt(1+CV_kt^2/CV_pR^2
"""
import numpy as np
from matplotlib import pyplot as plt

from prot_single_cell_sim import _kt, _kappa, get_initial_values, pR_min, dAdt


def sample_noisy_a_pR(a0, pR0, sa, spR, N_samples=400):
    """
    :param a0:          mean a val
    :param pR0:         mean pR val
    :param sa:          a standard deviation
    :param spR:         pR standard deviation
    :param N_samples:   Number of samples
    :return: two np.arrays: a, pR
    """
    a = a0 + sa*np.random.randn(N_samples)
    pR = pR0 + spR*np.random.randn(N_samples)

    return a, pR


def sample_noisy_a_pR_dynamics(a0, pR0, sa, spR, N_samples=400, tR=0.3, ta=0.02, dt=1):
    n1 = np.random.randn(N_samples)
    n2 = np.random.randn(N_samples)
    a = np.zeros(N_samples)
    pR = np.zeros(N_samples)
    a[0], pR[0] = a0, pR0

    for t in range(N_samples - 1):
        a[t + 1] = a0 + (a[t] - a0)*np.exp(-dt/ta) + np.sqrt(1 - np.exp(-2*dt/ta))*sa*n1[t]
        pR[t + 1] = pR0 + (pR[t] - pR0)*np.exp(-dt/tR) + np.sqrt(1 - np.exp(-2*dt/tR))*spR*n2[t]

    return a, pR


def sample_noisy_a_pR_dynamics_2(a0, pR0, sa, spR, N_samples=400, tR=0.1, ta=0.01, dt=0.001):
    n1 = np.random.randn(N_samples)
    n2 = np.random.randn(N_samples)
    a = np.zeros(N_samples)
    pR = np.zeros(N_samples)
    fR = np.zeros(N_samples)
    a[0], pR[0], fR[0] = a0, pR0, pR0

    for t in range(N_samples - 1):
        # a[t + 1] = np.clip(a[t] + dAdt(pR[t],0,a[t],False)*dt + np.sqrt(dt)*sa*n1[t],
        #                    1e-12,None)
        a[t + 1] = a0 + (a[t] - a0)*np.exp(-dt/ta) + np.sqrt(1 - np.exp(-2*dt/ta))*sa*n1[t]
        pR[t + 1] = pR[t] + _kappa(a[t], pR[t])*(fR[t] - pR[t])*dt
        # pR[t + 1] = pR[t] + _kappa(a[t],pR[t])*(fR[t] - pR[t])*dt + np.sqrt(dt)*spR*n2[t]
        fR[t + 1] = pR0 + (fR[t] - pR0)*np.exp(-dt/tR) + np.sqrt(1 - np.exp(-2*dt/tR))*spR*n2[t]

    return a, pR


def measured_k_pR_cor(a, pR):
    kappa = _kappa(a, pR)
    cor = np.corrcoef(kappa, pR)[0, 1]
    return cor


def predicted_k_pR_cor(a, pR):
    kt = _kt(a)
    cv_kt = kt.std()/kt.mean()
    cv_pR = pR.std()/(pR.mean() - pR_min)

    return np.power(1 + cv_kt**2/cv_pR**2, -0.5)


def main():
    a0, pR0 = get_initial_values()
    # a_vals = a0*np.linspace(0.7, 1.3, 30)
    a_vals = a0*np.linspace(0.999, 1.001, 30)
    # pR_vals = pR0*np.linspace(0.7, 1.3, 30)
    pR_vals = pR0*np.linspace(0.999, 1.001, 30)

    cv_ratios = []
    cv_ratios_fixed = []
    measured_correlations = []
    for a_mean in a_vals:
        for pR_mean in pR_vals:
            # prepping arrays
            s_a = a0*0.3*np.random.rand()
            s_pR = pR0*0.1*np.random.rand()
            a, pR = sample_noisy_a_pR_dynamics_2(a_mean, pR_mean, s_a, s_pR, N_samples=1000)
            # plt.plot(a)
            # plt.show()

            # getting K-pR correlation
            measured = measured_k_pR_cor(a, pR)

            # cv_ratios
            kt = _kt(a)
            cv_kt = kt.std()/kt.mean()
            cv_pR_fixed = pR.std()/(pR.mean() - pR_min)
            cv_pR = pR.std()/(pR.mean())

            cv_ratio = cv_kt/cv_pR
            cv_ratio_fixed = cv_kt/cv_pR_fixed

            measured_correlations.append(measured)
            cv_ratios.append(cv_ratio)
            cv_ratios_fixed.append(cv_ratio_fixed)

    # ------ Prepping predictions -----
    cv_ratios_cont = np.linspace(min(cv_ratios), 60, 1000)  # continuous param
    cv_ratios_fixed_cont = np.linspace(min(cv_ratios_fixed), 60, 1000)  # continuous param
    predicted_cors = np.power(1 + cv_ratios_cont**2, -1/2)
    predicted_cors_fixed = np.power(1 + cv_ratios_fixed_cont**2, -1/2)

    # ------ Plotting --------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # 1. First graph - without fixing
    ax1.plot(cv_ratios, measured_correlations, '.', color='black')
    ax1.plot(cv_ratios_cont, predicted_cors, color='blue')

    ax1.legend(["simulated", "model"])
    ax1.set_title("K-pR correlation vs. CV ratio (unfixed)")
    ax1.set_xlabel("CV ratio ($CV_{KT}$/$CV_{PR}$)")
    ax1.set_ylabel("corr(GR,pR)")
    # model

    # 2. Second graph - with fixing (cv(pR)->CV(pR-pR_min))
    ax2.plot(cv_ratios_fixed, measured_correlations, '.', color='black')
    ax2.plot(cv_ratios_fixed_cont, predicted_cors_fixed, color='red')

    ax2.legend(["simulated", "model"])
    ax2.set_title("K-pR correlation vs. CV ratio (fixed)")
    ax2.set_xlabel(r'CV ratio ($CV_{KT}$/$CV_{\phi_R-\phi_{R,\min}}$)')
    ax2.set_ylabel("corr(GR,pR)")

    plt.xlim([0, 50])
    plt.tight_layout()
    plt.show()

    # print(f"measured: {measured:.2f}, predicted: {predicted:.2f}")


if __name__ == '__main__':
    main()
