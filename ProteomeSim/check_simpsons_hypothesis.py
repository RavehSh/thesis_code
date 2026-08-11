"""
Simple Monte-Carlo to test my correlation hypothesis.
namely, based on K ~ kt(a)*(pR-pRmin):
cor(K,pR0)~ 1/sqrt(1+CV_kt^2/CV_pR^2
"""
import numpy as np
from matplotlib import pyplot as plt

from prot_single_cell_sim import _kt, _kappa, get_initial_values, pR_min


def _ou_step(x_prev, x_mean, tau, sigma, dt, noise):
    """One exact step of an Ornstein-Uhlenbeck process relaxing toward x_mean."""
    return x_mean + (x_prev - x_mean)*np.exp(-dt/tau) + np.sqrt(1 - np.exp(-2*dt/tau))*sigma*noise


def sample_iid_noisy_a_pR(a0, pR0, sigma_a, sigma_pR, N_samples=400):
    """
    :param a0:          mean a val
    :param pR0:         mean pR val
    :param sigma_a:     a standard deviation
    :param sigma_pR:    pR standard deviation
    :param N_samples:   Number of samples
    :return: two np.arrays: a, pR
    """
    a = a0 + sigma_a*np.random.randn(N_samples)
    pR = pR0 + sigma_pR*np.random.randn(N_samples)

    return a, pR


def sample_ou_a_pR(a_mean, pR_mean, sigma_a, sigma_pR, N_samples=400, tau_R=0.3, tau_a=0.02, dt=1):
    """a and pR each evolve as independent Ornstein-Uhlenbeck processes."""
    noise_a = np.random.randn(N_samples)
    noise_pR = np.random.randn(N_samples)
    a = np.zeros(N_samples)
    pR = np.zeros(N_samples)
    a[0], pR[0] = a_mean, pR_mean

    for t in range(N_samples - 1):
        a[t + 1] = _ou_step(a[t], a_mean, tau_a, sigma_a, dt, noise_a[t])
        pR[t + 1] = _ou_step(pR[t], pR_mean, tau_R, sigma_pR, dt, noise_pR[t])

    return a, pR


def sample_a_ou_pR_relaxing_to_noisy_fR(a_mean, pR_mean, sigma_a, sigma_pR, N_samples=400, tau_R=0.1, tau_a=0.01, dt=0.001):
    """a is an Ornstein-Uhlenbeck process; pR deterministically relaxes (at rate kappa)
    toward a noisy target fR, itself an Ornstein-Uhlenbeck process around pR_mean."""
    noise_a = np.random.randn(N_samples)
    noise_fR = np.random.randn(N_samples)
    a = np.zeros(N_samples)
    pR = np.zeros(N_samples)
    fR = np.zeros(N_samples)
    a[0], pR[0], fR[0] = a_mean, pR_mean, pR_mean

    for t in range(N_samples - 1):
        a[t + 1] = _ou_step(a[t], a_mean, tau_a, sigma_a, dt, noise_a[t])
        pR[t + 1] = pR[t] + _kappa(a[t], pR[t])*(fR[t] - pR[t])*dt
        fR[t + 1] = _ou_step(fR[t], pR_mean, tau_R, sigma_pR, dt, noise_fR[t])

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


def get_cv_cor_prediction_xy(cv_ratios):
    cv_ratios_cont = np.linspace(min(cv_ratios), 60, 1000)  # continuous param
    predicted_cors = np.power(1 + cv_ratios_cont**2, -1/2)
    return cv_ratios_cont, predicted_cors


def plot_measured_cv_cor_vs_prediction(cv_ratios, cv_ratios_fixed, measured_correlations):
    # ------ Prepping predictions -----
    cv_ratios_cont, predicted_cors = get_cv_cor_prediction_xy(cv_ratios)
    cv_ratios_fixed_cont, predicted_cors_fixed = get_cv_cor_prediction_xy(cv_ratios_fixed)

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


def measure_cv_cor_across_a_pR_grid():
    a0, pR0 = get_initial_values()
    a_vals = a0*np.linspace(0.999, 1.001, 30)
    pR_vals = pR0*np.linspace(0.999, 1.001, 30)

    cv_ratios = []
    cv_ratios_fixed = []
    measured_correlations = []
    for a_mean in a_vals:
        for pR_mean in pR_vals:
            # prepping arrays
            s_a = a0*0.3*np.random.rand()
            s_pR = pR0*0.1*np.random.rand()
            a, pR = sample_iid_noisy_a_pR(a_mean, pR_mean, s_a, s_pR, N_samples=1000)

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

    return cv_ratios, cv_ratios_fixed, measured_correlations


def main():
    cv_ratios, cv_ratios_fixed, measured_correlations = measure_cv_cor_across_a_pR_grid()
    plot_measured_cv_cor_vs_prediction(cv_ratios, cv_ratios_fixed, measured_correlations)


if __name__ == '__main__':
    main()
