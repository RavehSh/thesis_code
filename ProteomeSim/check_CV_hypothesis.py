"""
Simple Monte-Carlo to test my correlation hypothesis.
namely, based on K ~ kt(a)*(pR-pRmin):
cor(K,pR0)~ 1/sqrt(1+CV_kt^2/CV_pR^2
"""
import pickle
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from prot_single_cell_sim import _kt, _kn, _kappa, get_initial_values, pR_min,pR_max, a_step_implicit


# Limit for X axis
XLIM = 20

# All plot text at 2x matplotlib's defaults (font.size 10->20, 'large' 12->24).
plt.rcParams.update({
    'font.size': 20,
    'axes.titlesize': 24,
    'axes.labelsize': 20,
    'xtick.labelsize': 20,
    'ytick.labelsize': 20,
    'legend.fontsize': 20,
    'figure.titlesize': 24,
})


def _ou_step(x_prev, x_mean, tau, sigma, dt, noise):
    """One exact step of an Ornstein-Uhlenbeck process relaxing toward x_mean."""
    return x_mean + (x_prev - x_mean)*np.exp(-dt/tau) + np.sqrt(1 - np.exp(-2*dt/tau))*sigma*noise


def _kappa_kt(kt, pR):
    """An alternative kappa calculation using kt directly rather than a"""
    return kt*(pR - pR_min)


def _dAdt_kt(a, kt, pR, c=False):
    """An alternative dAdt calculation using kt directly rather than a"""
    return _kn(c, a)*(pR_max-pR) - _kappa_kt(kt, pR)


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


def sample_ou_a_pR(a_mean, pR_mean, sigma_a, sigma_pR, N_samples=400, tau_R=0.3, tau_a=0.01, dt=0.001):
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


def sample_a_noisy_dynamic_pR_ou(a_mean, pR_mean, sigma_a, sigma_pR,
                                  N_samples=400, tau_R=0.3, dt=0.001):
    """a evolves via da = dAdt(pR,a)+noise; pR is an independent Ornstein-Uhlenbeck
    process around pR_mean (not relaxing toward a noisy fR target, unlike Rows D-G)."""
    noise_a = np.random.randn(N_samples)
    noise_pR = np.random.randn(N_samples)
    a = np.zeros(N_samples)
    pR = np.zeros(N_samples)
    a[0], pR[0] = a_mean, pR_mean

    for t in range(N_samples - 1):
        a_noisy = max(a[t] + np.sqrt(dt)*sigma_a*noise_a[t], 0.0)  # explicit noise kick, clipped before the implicit relaxation
        a[t + 1] = a_step_implicit(pR[t], a_noisy, False, dt)
        pR[t + 1] = _ou_step(pR[t], pR_mean, tau_R, sigma_pR, dt, noise_pR[t])

    return a, pR


def sample_a_ou_pR_relaxing_to_noisy_fR(a_mean, fR_mean, sigma_a, sigma_fR,
                                        N_samples=400, tau_R=0.3, tau_a=0.01, dt=0.001):
    """a is an Ornstein-Uhlenbeck process; pR deterministically relaxes (at rate kappa)
    toward a noisy target fR, itself an Ornstein-Uhlenbeck process around pR_mean."""
    noise_a = np.random.randn(N_samples)
    noise_fR = np.random.randn(N_samples)
    a = np.zeros(N_samples)
    pR = np.zeros(N_samples)
    fR = np.zeros(N_samples)
    a[0], pR[0], fR[0] = a_mean, fR_mean, fR_mean

    for t in range(N_samples - 1):
        a[t + 1] = _ou_step(a[t], a_mean, tau_a, sigma_a, dt, noise_a[t])
        pR[t + 1] = pR[t] + _kappa(a[t], pR[t])*(fR[t] - pR[t])*dt
        fR[t + 1] = _ou_step(fR[t], fR_mean, tau_R, sigma_fR, dt, noise_fR[t])

    return a, pR


def sample_a_noisy_dynamic_pR_relaxing_to_noisy_fR(a_mean, fR_mean, sigma_a, sigma_fR,
                                                   N_samples=400, tau_R=0.3, tau_a=0.01, dt=0.001):
    """a evolves via da = f(a,pR)+noise; pR deterministically relaxes (at rate kappa)
    toward a noisy target fR, itself an Ornstein-Uhlenbeck process around pR_mean."""
    noise_a = np.random.randn(N_samples)
    noise_fR = np.random.randn(N_samples)
    a = np.zeros(N_samples)
    pR = np.zeros(N_samples)
    fR = np.zeros(N_samples)
    a[0], pR[0], fR[0] = a_mean, fR_mean, fR_mean

    for t in range(N_samples - 1):
        a_noisy = max(a[t] + np.sqrt(dt)*sigma_a*noise_a[t], 0.0)  # explicit noise kick, clipped before the implicit relaxation
        a[t + 1] = a_step_implicit(pR[t], a_noisy, False, dt)
        pR[t + 1] = pR[t] + _kappa(a[t], pR[t])*(fR[t] - pR[t])*dt
        fR[t + 1] = _ou_step(fR[t], fR_mean, tau_R, sigma_fR, dt, noise_fR[t])

    return a, pR


def sample_kt_multiplicative_ou_noise_pR_relaxing_to_noisy_fR(a_mean, fR_mean, sigma_kt_ou, sigma_fR,
                                                              N_samples=400, tau_R=0.3, tau_kt=0.01, dt=0.001):
    """a evolves deterministically (via kt, which carries multiplicative Ornstein-Uhlenbeck
    noise); pR deterministically relaxes (at rate kappa) toward a noisy target fR, itself an
    Ornstein-Uhlenbeck process around fR_mean.
    Note: returns (kt, pR), not (a, pR) like the other sample_* functions, since kt already
    carries noise that can't be recovered from a alone.

    Re-verified 2026-08-13 after the _dAdt_kt (pR_max-pR) fix: this row now fails the
    corr(kappa,pR)=1/sqrt(1+CV_kt^2/CV_pR^2) relation the same way Row D
    (sample_a_noisy_dynamic_pR_relaxing_to_noisy_fR) does. With the true coupling gain
    restored, a relaxes to quasi-equilibrium fast relative to pR, so kt collapses to a
    near-deterministic, hump-shaped function of pR alone (kappa_eq(pR), peaking almost
    exactly at pR0) -- breaking the independence assumption the CV-ratio formula relies on.
    The old (buggy) weaker gain had been accidentally shielding this row from the effect."""
    noise_kt = np.random.randn(N_samples)
    noise_fR = np.random.randn(N_samples)
    a = np.zeros(N_samples)
    pR = np.zeros(N_samples)
    fR = np.zeros(N_samples)
    kt = np.zeros(N_samples)
    kt_ou_noise = np.zeros(N_samples)
    a[0], pR[0], fR[0], kt[0] = a_mean, fR_mean, fR_mean, _kt(a_mean)

    for t in range(N_samples - 1):
        a[t + 1] = a[t] + _dAdt_kt(a[t], kt[t], pR[t])*dt
        pR[t + 1] = pR[t] + _kappa_kt(kt[t], pR[t])*(fR[t] - pR[t])*dt
        fR[t + 1] = _ou_step(fR[t], fR_mean, tau_R, sigma_fR, dt, noise_fR[t])

        kt_ou_noise[t + 1] = _ou_step(kt_ou_noise[t], 0, tau_kt, sigma_kt_ou, dt, noise_kt[t])
        kt[t + 1] = _kt(a[t + 1])*(1 + kt_ou_noise[t + 1])

    return kt, pR



def sample_kt_multiplicative_ou_noise_pR_ou(a_mean, pR_mean, sigma_kt_ou, sigma_pR,
                                                              N_samples=400, tau_R=0.3, tau_kt=0.01, dt=0.001):
    """a evolves deterministically (via kt, which carries multiplicative Ornstein-Uhlenbeck
    noise); pR is an OU process."""

    noise_kt = np.random.randn(N_samples)
    noise_pR = np.random.randn(N_samples)
    a = np.zeros(N_samples)
    pR = np.zeros(N_samples)
    kt = np.zeros(N_samples)
    kt_ou_noise = np.zeros(N_samples)
    a[0], pR[0], kt[0] = a_mean, pR_mean, _kt(a_mean)

    for t in range(N_samples - 1):
        a[t + 1] = a[t] + _dAdt_kt(a[t], kt[t], pR[t])*dt
        pR[t + 1] = _ou_step(pR[t], pR_mean, tau_R, sigma_pR, dt, noise_pR[t])

        kt_ou_noise[t + 1] = _ou_step(kt_ou_noise[t], 0, tau_kt, sigma_kt_ou, dt, noise_kt[t])
        kt[t + 1] = _kt(a[t + 1])*(1 + kt_ou_noise[t + 1])

    return kt, pR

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


def plot_measured_cv_cor_vs_prediction(cv_ratios, cv_ratios_fixed, measured_correlations,
                                        title=None, subtitle = False, save_path=None, fixed_only=False):
    # ------ Prepping predictions -----
    cv_ratios_fixed_cont, predicted_cors_fixed = get_cv_cor_prediction_xy(cv_ratios_fixed)

    if fixed_only:
        # ------ Plotting (fixed CV definition only) --------
        fig, ax = plt.subplots(figsize=(10, 5))
        if title:
            fig.suptitle(title)

        ax.plot(cv_ratios_fixed, measured_correlations, '.', color='black')
        ax.plot(cv_ratios_fixed_cont, predicted_cors_fixed, color='red')

        ax.legend(["simulated", "model"])
        if subtitle:
            ax.set_title(r"$\kappa$–$\phi_R$ correlation vs. CV ratio (fixed)")
        ax.set_xlabel(r'CV ratio ($CV_{k_t}$/$CV_{\phi_R-\phi_{R,\min}}$)')
        ax.set_ylabel(r"corr($\kappa$,$\phi_R$)")

        plt.xlim([0, XLIM])
        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150)
            plt.close(fig)
        else:
            plt.show()
        return

    cv_ratios_cont, predicted_cors = get_cv_cor_prediction_xy(cv_ratios)

    # ------ Plotting --------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    if title:
        fig.suptitle(title)

    # 1. First graph - without fixing
    ax1.plot(cv_ratios, measured_correlations, '.', color='black')
    ax1.plot(cv_ratios_cont, predicted_cors, color='blue')

    ax1.legend(["simulated", "model"])
    ax1.set_title(r"$\kappa$–$\phi_R$ correlation vs. CV ratio (unfixed)")
    ax1.set_xlabel(r'CV ratio ($CV_{k_t}$/$CV_{\phi_R}$)')
    ax1.set_ylabel(r"corr($\kappa$,$\phi_R$)")
    # model

    # 2. Second graph - with fixing (cv(pR)->CV(pR-pR_min))
    ax2.plot(cv_ratios_fixed, measured_correlations, '.', color='black')
    ax2.plot(cv_ratios_fixed_cont, predicted_cors_fixed, color='red')

    ax2.legend(["simulated", "model"])
    ax2.set_title(r"$\kappa$–$\phi_R$ correlation vs. CV ratio (fixed)")
    ax2.set_xlabel(r'CV ratio ($CV_{k_t}$/$CV_{\phi_R-\phi_{R,\min}}$)')
    ax2.set_ylabel(r"corr($\kappa$,$\phi_R$)")

    plt.xlim([0, XLIM])
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    else:
        plt.show()


def plot_phase_change(row_letter="C", xlim=3, title=None, save_path=None):
    """Simulated corr(kappa, phi_R) vs. fixed CV ratio for one row, zoomed to [0, xlim]
    around the sign-flip ("phase change"); dots only, no model curve.
    Saves to the top-level 'pR-growth rate CV hypothesis' folder unless save_path is given."""
    row = next((r for r in ROWS if r["letter"] == row_letter), None)
    if row is None:
        raise ValueError(f"No row with letter {row_letter!r}; available: {[r['letter'] for r in ROWS]}")

    _, cv_ratios_fixed, measured_correlations = measure_cv_cor_for_row(row)

    fig, ax = plt.subplots(figsize=(10, 5))
    if title:
        fig.suptitle(title)
    ax.plot(cv_ratios_fixed, measured_correlations, '.', color='black')
    ax.set_xlabel(r'CV ratio ($CV_{k_t}$/$CV_{\phi_R-\phi_{R,\min}}$)')
    ax.set_ylabel(r"corr($\kappa$,$\phi_R$)")
    ax.set_xlim([0, xlim])
    plt.tight_layout()

    if save_path is None:
        out_dir = Path(__file__).resolve().parent.parent / "out" / "pR-growth rate CV hypothesis"
        out_dir.mkdir(parents=True, exist_ok=True)
        save_path = out_dir/f"phase_change_row_{row['letter']}_{row['label']}.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# Default noise-scale conventions, shared across rows for comparability.
_sigma_a = lambda a0, pR0: a0*0.3*np.random.rand()
_sigma_pR_or_fR = lambda a0, pR0: pR0*0.1*np.random.rand()
_sigma_kt_ou = lambda a0, pR0: abs(0.3*np.random.rand())

# Row registry: each row is one (pR/fR sampling, a/kt sampling) combination from the
# CV-ratio hypothesis table. "kind" selects how correlation/CV are computed from the
# sampler's output: "a_pR" for samplers returning (a, pR) (kt derived via _kt(a)), or
# "kt_pR" for samplers returning (kt, pR) directly (Row G, where kt carries its own noise).
ROWS = [
    dict(letter="A", label="iid", description=r"$\phi_R$/$f_R$: i.i.d., $a$/$k_t$: i.i.d.",
         sampler=sample_iid_noisy_a_pR, kind="a_pR", N_samples=1000,
         sigma_kwargs=lambda a0, pR0: dict(sigma_a=_sigma_a(a0, pR0), sigma_pR=_sigma_pR_or_fR(a0, pR0))),
    dict(letter="B", label="ou", description=r"$\phi_R$/$f_R$: OU, $a$/$k_t$: OU",
         sampler=sample_ou_a_pR, kind="a_pR", N_samples=1000,
         sigma_kwargs=lambda a0, pR0: dict(sigma_a=_sigma_a(a0, pR0), sigma_pR=_sigma_pR_or_fR(a0, pR0))),
    dict(letter="C0", label="pR_ou_a_ode_no_noise", description=r"$\phi_R$/$f_R$: OU, $a$/$k_t$: ODE",
         sampler=sample_a_noisy_dynamic_pR_ou, kind="a_pR", N_samples=1000,
         sigma_kwargs=lambda a0, pR0: dict(sigma_pR=_sigma_pR_or_fR(a0, pR0)),
         fixed_kwargs=dict(sigma_a=0.0)),
    dict(letter="C", label="pR_ou_a_ode_noise", description=r"$\phi_R$/$f_R$: OU, $a$/$k_t$: ODE+noise",
         sampler=sample_a_noisy_dynamic_pR_ou, kind="a_pR", N_samples=1000,
         sigma_kwargs=lambda a0, pR0: dict(sigma_a=_sigma_a(a0, pR0), sigma_pR=_sigma_pR_or_fR(a0, pR0))),
    dict(letter="D", label="fR_ou_pR_ode_a_ode_no_noise", description=r"$f_R/\phi_R$: $f_R$-OU/$\phi_R$-ODE, $a$/$k_t$: ODE (no noise)",
         sampler=sample_a_noisy_dynamic_pR_relaxing_to_noisy_fR, kind="a_pR", N_samples=1000,
         sigma_kwargs=lambda a0, pR0: dict(sigma_fR=_sigma_pR_or_fR(a0, pR0)),
         fixed_kwargs=dict(sigma_a=0.0)),
    dict(letter="E", label="fR_ou_pR_ode_a_ode_noise", description=r"$f_R/\phi_R$: $f_R$-OU/$\phi_R$-ODE, $a$/$k_t$: ODE+noise",
         sampler=sample_a_noisy_dynamic_pR_relaxing_to_noisy_fR, kind="a_pR", N_samples=1000,
         sigma_kwargs=lambda a0, pR0: dict(sigma_a=_sigma_a(a0, pR0), sigma_fR=_sigma_pR_or_fR(a0, pR0))),
    dict(letter="F", label="fR_ou_pR_ode_a_ou", description=r"$f_R/\phi_R$: $f_R$-OU/$\phi_R$-ODE, $a$/$k_t$: OU",
         sampler=sample_a_ou_pR_relaxing_to_noisy_fR, kind="a_pR", N_samples=1000,
         sigma_kwargs=lambda a0, pR0: dict(sigma_a=_sigma_a(a0, pR0), sigma_fR=_sigma_pR_or_fR(a0, pR0))),
    dict(letter="G", label="fR_ou_pR_ode_kt_mult_ou", description=r"$f_R/\phi_R$: $f_R$-OU/$\phi_R$-ODE, $a$/$k_t$: $k_t(t)=k_t(a(t))\cdot(1+OU)$, $a$-ODE",
         sampler=sample_kt_multiplicative_ou_noise_pR_relaxing_to_noisy_fR, kind="kt_pR", N_samples=1000,
         sigma_kwargs=lambda a0, pR0: dict(sigma_kt_ou=_sigma_kt_ou(a0, pR0), sigma_fR=_sigma_pR_or_fR(a0, pR0))),
    dict(letter="G2", label="pR_ou_kt_mult_ou", description=r"$\phi_R$/$f_R$: OU, $a$/$k_t$: $k_t(t)=k_t(a(t))\cdot(1+OU)$, $a$-ODE",
         sampler=sample_kt_multiplicative_ou_noise_pR_ou, kind="kt_pR", N_samples=1000,
         sigma_kwargs=lambda a0, pR0: dict(sigma_kt_ou=_sigma_kt_ou(a0, pR0), sigma_pR=_sigma_pR_or_fR(a0, pR0))),
]


def measure_cv_cor_for_row(row, N_grid=30):
    """Runs one row's sampler across a 30x30 grid of (a_mean, pR_mean) starting points
    and returns (cv_ratios, cv_ratios_fixed, measured_correlations), generalizing the
    old measure_cv_cor_across_a_pR_grid / measure_cv_cor_across_kt_pR_grid into one
    function driven by the row's "kind" (a_pR vs kt_pR)."""
    a0, pR0 = get_initial_values()
    # a_vals = a0*np.linspace(0.999, 1.001, N_grid)
    a_vals = a0*np.ones(N_grid)
    # pR_vals = pR0*np.linspace(0.999, 1.001, N_grid)
    pR_vals = pR0*np.ones(N_grid)

    cv_ratios = []
    cv_ratios_fixed = []
    measured_correlations = []
    for a_mean in a_vals:
        for pR_mean in pR_vals:
            kwargs = row["sigma_kwargs"](a0, pR0)
            kwargs.update(row.get("fixed_kwargs", {}))
            x, pR = row["sampler"](a_mean, pR_mean, N_samples=row["N_samples"], **kwargs)

            if row["kind"] == "a_pR":
                a = x
                measured = measured_k_pR_cor(a, pR)
                kt = _kt(a)
            else:  # "kt_pR"
                kt = x
                measured = np.corrcoef(_kappa_kt(kt, pR), pR)[0, 1]

            cv_kt = kt.std()/kt.mean()
            cv_pR_fixed = pR.std()/(pR.mean() - pR_min)
            cv_pR = pR.std()/pR.mean()

            measured_correlations.append(measured)
            cv_ratios.append(cv_kt/cv_pR)
            cv_ratios_fixed.append(cv_kt/cv_pR_fixed)

    return cv_ratios, cv_ratios_fixed, measured_correlations


def generate_all_row_plots(out_dir=None, fixed_only=False, subtitle = False, show_title=False):
    """Runs measure_cv_cor_for_row for every row in ROWS and saves each as a PNG,
    replacing the old workflow of manually toggling/commenting which row to run.
    With fixed_only=True, saves single-panel fixed-CV-definition plots to a
    'fixed_only' subfolder instead of the default two-panel fixed+unfixed comparison."""
    if out_dir is None:
        out_dir = Path(__file__).resolve().parent.parent / "out" / "pR-growth rate CV hypothesis"
    out_dir = Path(out_dir)
    if fixed_only:
        out_dir = out_dir / "fixed_only"
    out_dir.mkdir(parents=True, exist_ok=True)



    for row in ROWS:
        print(f"Row {row['letter']}: {row['description']}")
        cv_ratios, cv_ratios_fixed, measured_correlations = measure_cv_cor_for_row(row)
        title = row['description'] if show_title else None
        plot_measured_cv_cor_vs_prediction(
            cv_ratios, cv_ratios_fixed, measured_correlations,
            title=title,
            save_path=out_dir/f"row_{row['letter']}_{row['label']}.png",
            fixed_only=fixed_only,
            subtitle = subtitle)


# Thesis grid layout: panel letters A-H -> ROWS letters. Column 1 (A-D): phi_R as OU;
# column 2 (E-H): f_R as OU with phi_R relaxing to it. Rows: a-OU, a-ODE, a-ODE+noise, kt mult. OU.
GRID_ROW_LETTERS = [["B", "C0", "C", "G2"], ["F", "D", "E", "G"]]


def plot_cv_cor_grid(save_path=None, reuse_cache=True):
    """One 4x2 figure of all thesis panels (fixed-CV definition, no titles).
    Columns share the x axis, rows share the y axis.
    Simulation results are cached (temporary pickle next to the figure) so styling
    tweaks don't re-run the ~6 min simulation; pass reuse_cache=False to re-simulate."""
    out_dir = Path(__file__).resolve().parent.parent / "out" / "pR-growth rate CV hypothesis"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "cv_cor_grid_data.pkl"

    rows_by_letter = {r["letter"]: r for r in ROWS}
    if reuse_cache and cache_path.exists():
        with open(cache_path, "rb") as f:
            results = pickle.load(f)
    else:
        results = {letter: measure_cv_cor_for_row(rows_by_letter[letter])[1:]  # (cv_fixed, measured)
                   for letters in GRID_ROW_LETTERS for letter in letters}
        with open(cache_path, "wb") as f:
            pickle.dump(results, f)

    fig, axes = plt.subplots(4, 2, figsize=(10, 10), sharex="col", sharey="row")

    for col, letters in enumerate(GRID_ROW_LETTERS):
        for row_idx, row_letter in enumerate(letters):
            ax = axes[row_idx, col]
            cv_fixed, measured = results[row_letter]
            cv_cont, predicted = get_cv_cor_prediction_xy(cv_fixed)
            ax.plot(cv_fixed, measured, '.', color='black', label="simulated")
            ax.plot(cv_cont, predicted, color='red', label="model")
            ax.set_xlim([0, XLIM])
            if col == 0:
                ax.set_ylabel(r"corr($\kappa$,$\phi_R$)")
            if row_idx == 3:
                ax.set_xlabel(r'CV ratio ($CV_{k_t}$/$CV_{\phi_R-\phi_{R,\min}}$)')

    axes[0, 0].legend(loc="upper right")  # panel A: empty upper-right region
    plt.tight_layout(h_pad=0.4, w_pad=0.6)  # tight tiles
    if save_path is None:
        save_path = out_dir / "cv_cor_grid.png"
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    return save_path


def main():
    plot_cv_cor_grid()
    # generate_all_row_plots(fixed_only=True)
    # plot_phase_change(row_letter="C0",)


if __name__ == '__main__':
    main()
