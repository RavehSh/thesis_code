"""
Alternative model for the flagellar-gene Simpson's paradox (see
simulate_and_plot_simpsons_paradox in prot_single_cell_sim.py for the
fixed-fU version that started this).

There, fU (fraction of translation resources allocated to unnecessary/
flagellar genes) is held constant within a strain, so single-cell noise in
kappa comes from elsewhere (an ad hoc sweep) and A_U=fU*kappa correlates
*positively* with kappa within a strain -- while across strains (varying fU),
the relation is negative. That's the paradox matching the real experiment.

This script asks the reverse question: what if fU itself fluctuates from
cell to cell within a population? Each cell's fU(t) is a dynamic
Ornstein-Uhlenbeck process around the strain mean fU0, making
pR_max(t) = pR_max0 - fU(t) a per-cell, time-varying quantity. If a cell's
growth-rate noise is driven by its own fU fluctuations (rather than an
independent noise source), A_U and kappa should trace the same underlying
kappa_eq(fU) trade-off curve that produces the negative population-level
line -- i.e. negative correlation even at the single-cell level.
"""
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

import prot_single_cell_sim as pscs
from prot_single_cell_sim import _f_R, _kt, _Jt, _kappa, pR_min, get_initial_values

FUS = [0.005, 0.01, 0.037, 0.073, 0.108, 0.144]
COLOURS = ["blue", "green", "cyan", "orange", "red", "purple"]


def _ou_step(x_prev, x_mean, tau, sigma, dt, noise):
    """One exact step of an Ornstein-Uhlenbeck process relaxing toward x_mean."""
    return x_mean + (x_prev - x_mean)*np.exp(-dt/tau) + np.sqrt(1 - np.exp(-2*dt/tau))*sigma*noise


def strain_steady_state(fU0, nutrition=False):
    """a*, pR* at the deterministic steady state for a strain with pR_max = pR_max0-fU0.
    Mirrors simulate_and_plot_simpsons_paradox's approach, but restores the module
    global afterward instead of leaving it mutated."""
    pR_max0 = pscs.pR_max
    pscs.pR_max = pR_max0 - fU0
    try:
        a0, pR0 = get_initial_values(nutrition=nutrition)
    finally:
        pscs.pR_max = pR_max0
    return a0, pR0


def simulate_population_dynamic_fU(fU0, n_cells=300, tau_fU=2.0, fU_cv=0.3,
                                    dt=1e-3, T=30.0, burn_in_frac=0.3, nutrition=False):
    """
    Vectorised Euler-Maruyama simulation of n_cells independent cells within one
    strain (mean allocation fU0). fU fluctuates per cell as an exact OU process
    around fU0; pR_max(t) = pR_max0 - fU(t) is therefore a per-cell, time-varying
    quantity fed straight into _f_R/dAdt (the module global pR_max is untouched).

    Returns per-cell, time-averaged (post-burn-in) arrays: fU, kappa, A_U.
    """
    pR_max0 = pscs.pR_max
    sigma_fU = fU_cv*fU0

    a0, pR0 = strain_steady_state(fU0, nutrition=nutrition)

    n_steps = int(T/dt)
    burn_in_steps = int(n_steps*burn_in_frac)

    fU = np.full(n_cells, fU0)
    a = np.full(n_cells, a0)
    pR = np.full(n_cells, pR0)

    sum_kappa = np.zeros(n_cells)
    sum_AU = np.zeros(n_cells)
    sum_fU = np.zeros(n_cells)
    n_avg = 0

    for i in range(n_steps):
        fU = _ou_step(fU, fU0, tau_fU, sigma_fU, dt, np.random.randn(n_cells))
        fU = np.clip(fU, 0.0, pR_max0 - pR_min - 0.05)  # keep pR_max(t) safely above pR_min
        pR_max_t = pR_max0 - fU

        a = pscs.a_step_implicit(pR, a, nutrition, dt, pR_max=pR_max_t)
        pR = pR + dt*_Jt(a, pR)*(_f_R(a, pR_max=pR_max_t) - pR)

        if i >= burn_in_steps:
            kappa = _kappa(a, pR)
            sum_kappa += kappa
            sum_AU += fU*kappa
            sum_fU += fU
            n_avg += 1

    return dict(fU=sum_fU/n_avg, kappa=sum_kappa/n_avg, A_U=sum_AU/n_avg)


def measure_and_plot(n_cells=300, tau_fU=2.0, fU_cv=0.3, dt=1e-3, T=30.0,
                      burn_in_frac=0.3, out_dir=None, save=True):
    """For each strain (mean allocation fU0), simulates a population of cells with
    dynamic per-cell fU(t) noise. Plots A_U vs kappa within-strain (coloured
    clouds), with each strain's simulated mean marked by a large dot in the same
    colour, and reports each strain's within-population correlation coefficient."""
    fig, ax = plt.subplots(figsize=(8, 6))

    for fU0, colour in zip(FUS, COLOURS):
        result = simulate_population_dynamic_fU(fU0, n_cells=n_cells, tau_fU=tau_fU,
                                                  fU_cv=fU_cv, dt=dt, T=T,
                                                  burn_in_frac=burn_in_frac)
        cor = np.corrcoef(result["A_U"], result["kappa"])[0, 1]
        print(f"fU0={fU0}: within-strain corr(A_U, kappa) = {cor:.3f}")

        ax.plot(result["A_U"], result["kappa"], '.', markersize=4, color=colour,
                label=f"$f_U$={fU0} (r={cor:.2f})")
        ax.plot(result["A_U"].mean(), result["kappa"].mean(), 'o', markersize=9,
                color=colour, markeredgecolor='black', markeredgewidth=1, zorder=5)

    ax.set_xlabel("Gene activity $A_U$")
    ax.set_ylabel(r"growth rate $\kappa$")
    ax.set_title(f"Dynamic $f_U$: within-strain vs. population-level $A_U$-$\\kappa$ relation\n"
                 rf"($\tau_{{fU}}$={tau_fU}, CV($f_U$)={fU_cv}); large dots = simulated population means")
    ax.legend(fontsize=8)
    plt.tight_layout()

    if save:
        if out_dir is None:
            out_dir = Path(__file__).resolve().parent.parent / "out" / "Simpsons paradox dynamic fU"
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = out_dir/f"implicit_dynamic_fU_tau{tau_fU}_cv{fU_cv}.png"
        fig.savefig(fname, dpi=150)
        plt.close(fig)
        print(f"Saved to {fname}")
    else:
        plt.show()


def sweep_tau_fU(tau_fU_values=None, fU0_list=None, n_cells=200, fU_cv=0.3,
                  dt=1e-3, T=20.0, burn_in_frac=0.3, out_dir=None, save=True):
    """
    Sweeps tau_fU (fast to slow fU fluctuations) and, for each strain in
    fU0_list, measures the within-strain corr(A_U, kappa). Plots correlation
    vs. tau_fU per strain to find where/whether the negative within-strain
    correlation breaks down as fU fluctuates faster.

    Returns dict(tau_fU=tau_fU_values, correlations={fU0: [corr per tau_fU]}).
    """
    if tau_fU_values is None:
        tau_fU_values = np.geomspace(0.02, 3.0, 10)
    if fU0_list is None:
        fU0_list = FUS

    correlations = {fU0: [] for fU0 in fU0_list}

    for tau_fU in tau_fU_values:
        for fU0 in fU0_list:
            result = simulate_population_dynamic_fU(fU0, n_cells=n_cells, tau_fU=tau_fU,
                                                      fU_cv=fU_cv, dt=dt, T=T,
                                                      burn_in_frac=burn_in_frac)
            cor = np.corrcoef(result["A_U"], result["kappa"])[0, 1]
            correlations[fU0].append(cor)
            print(f"tau_fU={tau_fU:.4f}, fU0={fU0}: within-strain corr(A_U, kappa) = {cor:.3f}")

    fig, ax = plt.subplots(figsize=(8, 6))
    for fU0, colour in zip(fU0_list, COLOURS):
        ax.plot(tau_fU_values, correlations[fU0], 'o-', color=colour, label=f"$f_U$={fU0}")

    ax.set_xscale('log')
    ax.set_xlabel(r"$\tau_{fU}$")
    ax.set_ylabel("within-strain corr($A_U$, $\\kappa$)")
    ax.set_title(f"Within-strain $A_U$-$\\kappa$ correlation vs. $\\tau_{{fU}}$\n(CV($f_U$)={fU_cv})")
    ax.axhline(0, color='grey', linewidth=0.8, zorder=0)
    ax.legend(fontsize=8)
    plt.tight_layout()

    if save:
        if out_dir is None:
            out_dir = Path(__file__).resolve().parent.parent / "out" / "Simpsons paradox dynamic fU"
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = out_dir/"tau_fU_sweep.png"
        fig.savefig(fname, dpi=150)
        plt.close(fig)
        print(f"Saved to {fname}")
    else:
        plt.show()

    return dict(tau_fU=tau_fU_values, correlations=correlations)


def main():
    measure_and_plot(tau_fU=0.3)


if __name__ == "__main__":
    main()
