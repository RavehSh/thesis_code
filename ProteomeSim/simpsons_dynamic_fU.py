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


def simulate_population_dynamic_fU(fU0, n_cells=300, tau_fU=2.0, fU_cv=0.3, sigma_a=0.0,
                                    sigma_fR=0.0, dt=1e-3, T=30.0, burn_in_frac=0.3,
                                    nutrition=False):
    """
    Vectorised Euler-Maruyama simulation of n_cells independent cells within one
    strain (mean allocation fU0). fU fluctuates per cell as an exact OU process
    around fU0; pR_max(t) = pR_max0 - fU(t) is therefore a per-cell, time-varying
    quantity fed straight into _f_R/dAdt (the module global pR_max is untouched).

    sigma_a=0.0 (default) reproduces idea 1 exactly. sigma_a>0 adds idea 3's second,
    fU-independent noise channel directly on a: an explicit noise kick (clipped >=0)
    is applied before the implicit relax, same noisy-then-implicit-relax pattern as
    interactive_app.py's sigma_a and check_CV_hypothesis.py's Row C -- no new numerical
    risk since a_step_implicit's bracket proof doesn't care how the starting point was
    produced, only that it's >=0. Found to have no discernible effect even up to
    sigma_a=3x the steady-state a* (see CLAUDE.md) -- fU already forces a directly via
    pR_max_t, so an independent noise source on a gets reabsorbed.

    sigma_fR=0.0 (default) leaves fR at its analytic value _f_R(a, pR_max_t). sigma_fR>0
    adds idea 3's third variant: an independent, zero-mean OU process (its own state,
    same tau_fU as its correlation time) added on top of the analytic fR each step --
    fU keeps driving its own pR_max_t-mediated forcing on both a and fR unchanged, this
    is a *second*, decoupled noise channel landing on the pR relaxation target itself
    rather than on a. sigma_fR is an absolute diffusion coefficient in pR units (same
    convention as sigma_a) -- callers wanting a shared scale across strains should pick
    one reference (e.g. pR0 of a single strain) rather than pass a per-strain fraction,
    since strains' steady-state pR0 varies enough (~0.28-0.36 across FUS) that a
    per-strain-relative fraction confounds the fU0-dependence of the resulting effect
    with a difference in absolute noise magnitude. The resulting fR is clipped into
    [pR_min, pR_max_t] (with a small margin) before use, since a_step_implicit's bracket
    proof requires pR in [pR_min, pR_max] as an invariant -- unclipped fR noise could
    push pR out of that range and break the invariant the same way unbounded kt_mult
    noise did (see CLAUDE.md's kt-noise dead end).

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
    fR_noise = np.zeros(n_cells)

    sum_kappa = np.zeros(n_cells)
    sum_AU = np.zeros(n_cells)
    sum_fU = np.zeros(n_cells)
    n_avg = 0

    for i in range(n_steps):
        fU = _ou_step(fU, fU0, tau_fU, sigma_fU, dt, np.random.randn(n_cells))
        fU = np.clip(fU, 0.0, pR_max0 - pR_min - 0.05)  # keep pR_max(t) safely above pR_min
        pR_max_t = pR_max0 - fU

        a_noisy = np.clip(a + np.sqrt(dt)*sigma_a*np.random.randn(n_cells), 0.0, None)
        a = pscs.a_step_implicit(pR, a_noisy, nutrition, dt, pR_max=pR_max_t)

        fR_noise = _ou_step(fR_noise, 0.0, tau_fU, sigma_fR, dt, np.random.randn(n_cells))
        margin = 0.01*(pR_max_t - pR_min)
        fR_eff = np.clip(_f_R(a, pR_max=pR_max_t) + fR_noise, pR_min + margin, pR_max_t - margin)
        pR = pR + dt*_Jt(a, pR)*(fR_eff - pR)

        if i >= burn_in_steps:
            kappa = _kappa(a, pR)
            sum_kappa += kappa
            sum_AU += fU*kappa
            sum_fU += fU
            n_avg += 1

    return dict(fU=sum_fU/n_avg, kappa=sum_kappa/n_avg, A_U=sum_AU/n_avg)


def _plot_AU_kappa_clouds(results_by_fU0, fU0_list, colours, title, fname, save=True, out_dir=None):
    """Shared scatter-cloud plot: A_U vs kappa within-strain (coloured clouds), each
    strain's simulated mean marked by a large dot, legend shows each strain's
    within-population correlation coefficient. Used by measure_and_plot and
    measure_and_plot_shared_budget."""
    fig, ax = plt.subplots(figsize=(8, 6))

    for fU0, colour in zip(fU0_list, colours):
        result = results_by_fU0[fU0]
        cor = np.corrcoef(result["A_U"], result["kappa"])[0, 1]
        print(f"fU0={fU0}: within-strain corr(A_U, kappa) = {cor:.3f}")

        ax.plot(result["A_U"], result["kappa"], '.', markersize=4, color=colour,
                label=f"$f_U$={fU0} (r={cor:.2f})")
        ax.plot(result["A_U"].mean(), result["kappa"].mean(), 'o', markersize=9,
                color=colour, markeredgecolor='black', markeredgewidth=1, zorder=5)

    ax.set_xlabel("Gene activity $A_U$")
    ax.set_ylabel(r"growth rate $\kappa$")
    ax.set_title(title)
    ax.legend(fontsize=8)
    plt.tight_layout()

    if save:
        if out_dir is None:
            out_dir = Path(__file__).resolve().parent.parent / "out" / "Simpsons paradox dynamic fU"
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir/fname
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"Saved to {path}")
    else:
        plt.show()


def measure_and_plot(n_cells=300, tau_fU=2.0, fU_cv=0.3, dt=1e-3, T=30.0,
                      burn_in_frac=0.3, out_dir=None, save=True):
    """For each strain (mean allocation fU0), simulates a population of cells with
    dynamic per-cell fU(t) noise. Plots A_U vs kappa within-strain (coloured
    clouds), with each strain's simulated mean marked by a large dot in the same
    colour, and reports each strain's within-population correlation coefficient."""
    results = {
        fU0: simulate_population_dynamic_fU(fU0, n_cells=n_cells, tau_fU=tau_fU,
                                              fU_cv=fU_cv, dt=dt, T=T,
                                              burn_in_frac=burn_in_frac)
        for fU0 in FUS
    }
    title = (f"Dynamic $f_U$: within-strain vs. population-level $A_U$-$\\kappa$ relation\n"
             rf"($\tau_{{fU}}$={tau_fU}, CV($f_U$)={fU_cv}); large dots = simulated population means")
    _plot_AU_kappa_clouds(results, FUS, COLOURS, title,
                           f"implicit_dynamic_fU_tau{tau_fU}_cv{fU_cv}.png", save, out_dir)


def simulate_population_shared_budget(fU0, n_cells=300, tau_fR=2.0, fR_cv=0.3,
                                       dt=1e-3, T=30.0, burn_in_frac=0.3, nutrition=False):
    """
    Idea 2 (shared fU+fR budget): keeps pR_max_strain = pR_max0 - fU0 fixed per
    strain (unlike simulate_population_dynamic_fU's fluctuating ceiling). Instead,
    fR(t) -- the target pR relaxes toward -- does an exact OU walk around the
    strain's analytic steady-state fR0, with fU(t) = fU0 + fR0 - fR(t) slaved
    every step to conserve fU(t)+fR(t) ~= fU0+fR0 (clipped so slaved fU(t) never
    goes negative).

    Returns per-cell, time-averaged (post-burn-in) arrays: fU, kappa, A_U.
    """
    pR_max0 = pscs.pR_max
    pR_max_strain = pR_max0 - fU0

    a0, fR0 = strain_steady_state(fU0, nutrition=nutrition)  # pR0 at the fixed point == fR0
    sigma_fR = fR_cv*fR0

    n_steps = int(T/dt)
    burn_in_steps = int(n_steps*burn_in_frac)

    fR = np.full(n_cells, fR0)
    a = np.full(n_cells, a0)
    pR = np.full(n_cells, fR0)

    sum_kappa = np.zeros(n_cells)
    sum_AU = np.zeros(n_cells)
    sum_fU = np.zeros(n_cells)
    n_avg = 0

    for i in range(n_steps):
        fR = _ou_step(fR, fR0, tau_fR, sigma_fR, dt, np.random.randn(n_cells))
        fR = np.clip(fR, pR_min + 0.01, pR_max_strain - 0.01)
        fU = np.clip(fU0 + fR0 - fR, 0.0, None)

        a = pscs.a_step_implicit(pR, a, nutrition, dt, pR_max=pR_max_strain)
        pR = pR + dt*_Jt(a, pR)*(fR - pR)

        if i >= burn_in_steps:
            kappa = _kappa(a, pR)
            sum_kappa += kappa
            sum_AU += fU*kappa
            sum_fU += fU
            n_avg += 1

    return dict(fU=sum_fU/n_avg, kappa=sum_kappa/n_avg, A_U=sum_AU/n_avg)


def measure_and_plot_shared_budget(n_cells=300, tau_fR=2.0, fR_cv=0.3, dt=1e-3, T=30.0,
                                    burn_in_frac=0.3, out_dir=None, save=True):
    """Shared-budget variant of measure_and_plot: for each strain, simulates a
    population with dynamic fR(t) noise (fU(t) slaved to conserve the fU+fR
    budget) and plots A_U vs kappa within-strain."""
    results = {
        fU0: simulate_population_shared_budget(fU0, n_cells=n_cells, tau_fR=tau_fR,
                                                fR_cv=fR_cv, dt=dt, T=T,
                                                burn_in_frac=burn_in_frac)
        for fU0 in FUS
    }
    title = (f"Shared budget: within-strain vs. population-level $A_U$-$\\kappa$ relation\n"
             rf"($\tau_{{fR}}$={tau_fR}, CV($f_R$)={fR_cv}); large dots = simulated population means")
    _plot_AU_kappa_clouds(results, FUS, COLOURS, title,
                           f"shared_budget_tau{tau_fR}_cv{fR_cv}.png", save, out_dir)


def simulate_population_shared_budget_fU_driven(fU0, n_cells=300, tau_fU=0.3, fU_cv=0.3,
                                                 dt=1e-3, T=30.0, burn_in_frac=0.3, nutrition=False):
    """
    Idea 2, f_U-driven variant (same noise convention as simulate_population_dynamic_fU):
    fU(t) is an exact OU process around fU0 with sigma_fU = fU_cv*fU0, and fR(t) is
    slaved to it through the shared budget, fR(t) = fR0 + fU0 - fU(t). pR_max stays
    fixed per strain, so fU reaches pR only through the fR target (unlike
    simulate_population_dynamic_fU, where fU acts through pR_max(t)).

    Replaces the fR-driven simulate_population_shared_budget for the thesis figure: there
    sigma_fR = 0.3*fR0 >> fU0 for small-fU0 strains, so the slaved fU hit its >=0 clip
    about half the time and its time average no longer matched the strain's fU0.

    Returns per-cell, time-averaged (post-burn-in) arrays: fU, kappa, A_U.
    """
    pR_max0 = pscs.pR_max
    pR_max_strain = pR_max0 - fU0

    a0, fR0 = strain_steady_state(fU0, nutrition=nutrition)  # pR0 at the fixed point == fR0
    sigma_fU = fU_cv*fU0

    n_steps = int(T/dt)
    burn_in_steps = int(n_steps*burn_in_frac)

    fU = np.full(n_cells, fU0)
    a = np.full(n_cells, a0)
    pR = np.full(n_cells, fR0)

    sum_kappa = np.zeros(n_cells)
    sum_AU = np.zeros(n_cells)
    sum_fU = np.zeros(n_cells)
    n_avg = 0

    for i in range(n_steps):
        fU = _ou_step(fU, fU0, tau_fU, sigma_fU, dt, np.random.randn(n_cells))
        fU = np.clip(fU, 0.0, None)
        fR = np.clip(fR0 + fU0 - fU, pR_min + 0.01, pR_max_strain - 0.01)

        a = pscs.a_step_implicit(pR, a, nutrition, dt, pR_max=pR_max_strain)
        pR = pR + dt*_Jt(a, pR)*(fR - pR)

        if i >= burn_in_steps:
            kappa = _kappa(a, pR)
            sum_kappa += kappa
            sum_AU += fU*kappa
            sum_fU += fU
            n_avg += 1

    return dict(fU=sum_fU/n_avg, kappa=sum_kappa/n_avg, A_U=sum_AU/n_avg)


def measure_and_plot_shared_budget_fU_driven(n_cells=300, tau_fU=0.3, fU_cv=0.3, dt=1e-3, T=30.0,
                                              burn_in_frac=0.3, out_dir=None, save=True):
    """f_U-driven shared-budget variant of measure_and_plot_shared_budget."""
    results = {
        fU0: simulate_population_shared_budget_fU_driven(fU0, n_cells=n_cells, tau_fU=tau_fU,
                                                          fU_cv=fU_cv, dt=dt, T=T,
                                                          burn_in_frac=burn_in_frac)
        for fU0 in FUS
    }
    title = (f"Shared budget ($f_U$-driven): within-strain vs. population-level $A_U$-$\\kappa$ relation\n"
             rf"($\tau_{{fU}}$={tau_fU}, CV($f_U$)={fU_cv}); large dots = simulated population means")
    _plot_AU_kappa_clouds(results, FUS, COLOURS, title,
                           f"shared_budget_fU_driven_tau{tau_fU}_cv{fU_cv}.png", save, out_dir)


def sweep_tau_fU(tau_fU_values=None, fU0_list=None, n_cells=200, fU_cv=0.3,
                  dt=1e-3, T=20.0, burn_in_frac=0.3, out_dir=None, save=True,
                  fname="tau_fU_sweep.png"):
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
        dt_eff = min(dt, tau_fU/20)  # keep >=20 steps per correlation time as tau_fU gets fast
        for fU0 in fU0_list:
            result = simulate_population_dynamic_fU(fU0, n_cells=n_cells, tau_fU=tau_fU,
                                                      fU_cv=fU_cv, dt=dt_eff, T=T,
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
        fpath = out_dir/fname
        fig.savefig(fpath, dpi=150)
        plt.close(fig)
        print(f"Saved to {fpath}")
    else:
        plt.show()

    return dict(tau_fU=tau_fU_values, correlations=correlations)


def sweep_mixed_noise(sigma_a_values=None, fU0_list=None, tau_fU=0.3, fU_cv=0.3,
                       n_cells=200, dt=1e-3, T=20.0, burn_in_frac=0.3, out_dir=None, save=True,
                       fname="mixed_noise_sweep.png"):
    """
    Idea 3: sweeps sigma_a (strength of the independent, fU-decoupled noise on a) at fixed
    tau_fU (default 0.3, where idea 1's within-strain corr(A_U, kappa) is strongly negative
    -- see sweep_tau_fU), for each strain in fU0_list. Plots correlation vs. sigma_a per
    strain to see how much independent a-noise it takes to weaken or break idea 1's
    negative correlation.

    Default sigma_a_values is scaled off the steady-state a* of fU0_list's first strain
    (a* is ~fU0-independent -- see CLAUDE.md) so the swept range sits in physically
    meaningful units rather than an arbitrary guess.

    Returns dict(sigma_a=sigma_a_values, correlations={fU0: [corr per sigma_a]}).
    """
    if fU0_list is None:
        fU0_list = FUS
    if sigma_a_values is None:
        a_ref, _ = strain_steady_state(fU0_list[0])
        sigma_a_values = a_ref*np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.5])

    correlations = {fU0: [] for fU0 in fU0_list}

    for sigma_a in sigma_a_values:
        for fU0 in fU0_list:
            result = simulate_population_dynamic_fU(fU0, n_cells=n_cells, tau_fU=tau_fU,
                                                      fU_cv=fU_cv, sigma_a=sigma_a,
                                                      dt=dt, T=T, burn_in_frac=burn_in_frac)
            cor = np.corrcoef(result["A_U"], result["kappa"])[0, 1]
            correlations[fU0].append(cor)
            print(f"sigma_a={sigma_a:.2e}, fU0={fU0}: within-strain corr(A_U, kappa) = {cor:.3f}")

    fig, ax = plt.subplots(figsize=(8, 6))
    for fU0, colour in zip(fU0_list, COLOURS):
        ax.plot(sigma_a_values, correlations[fU0], 'o-', color=colour, label=f"$f_U$={fU0}")

    ax.set_xlabel(r"$\sigma_a$")
    ax.set_ylabel("within-strain corr($A_U$, $\\kappa$)")
    ax.set_title(f"Within-strain $A_U$-$\\kappa$ correlation vs. a-noise strength\n"
                 rf"($\tau_{{fU}}$={tau_fU})")
    ax.axhline(0, color='grey', linewidth=0.8, zorder=0)
    ax.legend(fontsize=8)
    plt.tight_layout()

    if save:
        if out_dir is None:
            out_dir = Path(__file__).resolve().parent.parent / "out" / "Simpsons paradox dynamic fU"
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fpath = out_dir/fname
        fig.savefig(fpath, dpi=150)
        plt.close(fig)
        print(f"Saved to {fpath}")
    else:
        plt.show()

    return dict(sigma_a=sigma_a_values, correlations=correlations)


def sweep_fR_noise(sigma_fR_values=None, fU0_list=None, tau_fU=0.3, fU_cv=0.3,
                    n_cells=200, dt=1e-3, T=20.0, burn_in_frac=0.3, out_dir=None, save=True,
                    fname="fR_noise_sweep.png"):
    """
    Idea 3 variant: sweeps sigma_fR (strength of the independent, fU-decoupled OU noise
    on the pR relaxation target fR) at fixed tau_fU (default 0.3, idea 1's
    strongly-negative regime -- see sweep_tau_fU), for each strain in fU0_list. Unlike
    sweep_mixed_noise (noise on a, found to have no effect), this lands the independent
    noise channel on fR itself -- see simulate_population_dynamic_fU's docstring for why
    that's a mechanistically distinct place to inject it (a and fR both get fU's direct
    forcing; this adds a second, decoupled channel on fR only).

    sigma_fR_values is an absolute diffusion coefficient, shared across all strains --
    default is scaled off the steady-state pR0 of fU0_list[0] (same a_ref pattern as
    sweep_mixed_noise), so every strain gets the same absolute noise rather than a
    per-strain fraction (which would confound fU0-dependence of the effect with the
    ~0.28-0.36 spread in strains' own steady-state pR0).

    Returns dict(sigma_fR=sigma_fR_values, correlations={fU0: [corr per sigma_fR]}).
    """
    if fU0_list is None:
        fU0_list = FUS
    if sigma_fR_values is None:
        _, pR0_ref = strain_steady_state(fU0_list[0])
        sigma_fR_values = pR0_ref*np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.5])

    correlations = {fU0: [] for fU0 in fU0_list}

    for sigma_fR in sigma_fR_values:
        for fU0 in fU0_list:
            result = simulate_population_dynamic_fU(fU0, n_cells=n_cells, tau_fU=tau_fU,
                                                      fU_cv=fU_cv, sigma_fR=sigma_fR,
                                                      dt=dt, T=T, burn_in_frac=burn_in_frac)
            cor = np.corrcoef(result["A_U"], result["kappa"])[0, 1]
            correlations[fU0].append(cor)
            print(f"sigma_fR={sigma_fR:.2e}, fU0={fU0}: within-strain corr(A_U, kappa) = {cor:.3f}")

    fig, ax = plt.subplots(figsize=(8, 6))
    for fU0, colour in zip(fU0_list, COLOURS):
        ax.plot(sigma_fR_values, correlations[fU0], 'o-', color=colour, label=f"$f_U$={fU0}")

    ax.set_xlabel(r"$\sigma_{fR}$")
    ax.set_ylabel("within-strain corr($A_U$, $\\kappa$)")
    ax.set_title(f"Within-strain $A_U$-$\\kappa$ correlation vs. fR-noise strength\n"
                 rf"($\tau_{{fU}}$={tau_fU})")
    ax.axhline(0, color='grey', linewidth=0.8, zorder=0)
    ax.legend(fontsize=8)
    plt.tight_layout()

    if save:
        if out_dir is None:
            out_dir = Path(__file__).resolve().parent.parent / "out" / "Simpsons paradox dynamic fU"
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fpath = out_dir/fname
        fig.savefig(fpath, dpi=150)
        plt.close(fig)
        print(f"Saved to {fpath}")
    else:
        plt.show()

    return dict(sigma_fR=sigma_fR_values, correlations=correlations)


def _onset_tau_fU(tau_fU_values, corrs):
    """Interpolates (in log(tau_fU)) the tau_fU at which |corr| first drops to the
    midpoint between its slow-tau_fU value and its fastest-tau_fU (minimum) value,
    scanning from slow to fast. Returns None if no such crossing occurs (e.g. the
    curve stays flat, as for the low-fU0 strains)."""
    corrs = np.asarray(corrs)
    abs_corrs = np.abs(corrs)
    r_slow = abs_corrs[-1]  # tau_fU_values is ascending -> last entry is slowest
    r_fast = abs_corrs.min()
    threshold = 0.5*(r_slow + r_fast)
    if r_slow - r_fast < 1e-6:
        return None

    log_tau = np.log(tau_fU_values)
    # scan from slow to fast (descending tau_fU) for the first crossing below threshold
    for i in range(len(abs_corrs) - 1, 0, -1):
        hi_val, lo_val = abs_corrs[i], abs_corrs[i - 1]
        if hi_val >= threshold > lo_val:
            frac = (hi_val - threshold)/(hi_val - lo_val)
            return float(np.exp(log_tau[i] + frac*(log_tau[i - 1] - log_tau[i])))
    return None


def _compute_pR_lag_data(sweep_result=None, fU0_list=None, tau_fU_values=None,
                          n_cells=200, dt=1e-3, T=20.0, burn_in_frac=0.3):
    """Runs (or reuses) the tau_fU sweep and computes each strain's tau_pR = 1/Jt*
    (pR's intrinsic relaxation timescale at its deterministic steady state) and
    the half-saturation onset tau_fU from the sweep curve. Shared data step for
    verify_pR_lag_hypothesis and plot_onset_vs_tau_pR."""
    if fU0_list is None:
        fU0_list = FUS
    if tau_fU_values is None:
        tau_fU_values = np.geomspace(0.02, 3.0, 10)

    if sweep_result is None:
        sweep_result = sweep_tau_fU(tau_fU_values=tau_fU_values, fU0_list=fU0_list,
                                     n_cells=n_cells, dt=dt, T=T,
                                     burn_in_frac=burn_in_frac, save=False)
    tau_fU_values = sweep_result["tau_fU"]
    correlations = sweep_result["correlations"]

    tau_pR = {}
    onset_tau_fU = {}
    for fU0 in fU0_list:
        a_star, pR_star = strain_steady_state(fU0)
        tau_pR[fU0] = 1.0/_Jt(a_star, pR_star)
        onset_tau_fU[fU0] = _onset_tau_fU(tau_fU_values, correlations[fU0])

    return dict(fU0_list=fU0_list, tau_fU_values=tau_fU_values, correlations=correlations,
                tau_pR=tau_pR, onset_tau_fU=onset_tau_fU, sweep_result=sweep_result)


def verify_pR_lag_hypothesis(sweep_result=None, fU0_list=None, tau_fU_values=None,
                              n_cells=200, dt=1e-3, T=20.0, burn_in_frac=0.3,
                              out_dir=None, save=True):
    """Tests the hypothesis (see CLAUDE.md) that the within-strain corr(A_U, kappa)
    weakening seen in sweep_tau_fU sets in once tau_fU drops below pR's own
    intrinsic relaxation timescale tau_pR = 1/Jt* at the strain's deterministic
    steady state. Plots the sweep_tau_fU curves with a vertical dashed line per
    strain at tau_pR, and prints/returns a comparison table."""
    data = _compute_pR_lag_data(sweep_result=sweep_result, fU0_list=fU0_list,
                                 tau_fU_values=tau_fU_values, n_cells=n_cells, dt=dt, T=T,
                                 burn_in_frac=burn_in_frac)
    fU0_list, tau_fU_values, correlations = data["fU0_list"], data["tau_fU_values"], data["correlations"]
    tau_pR, onset_tau_fU = data["tau_pR"], data["onset_tau_fU"]

    print(f"{'fU0':>6}  {'tau_pR':>10}  {'onset_tau_fU':>13}  {'ratio':>8}")
    for fU0 in fU0_list:
        onset = onset_tau_fU[fU0]
        if onset is None:
            print(f"{fU0:>6}  {tau_pR[fU0]:>10.4f}  {'none':>13}  {'--':>8}")
        else:
            ratio = onset/tau_pR[fU0]
            print(f"{fU0:>6}  {tau_pR[fU0]:>10.4f}  {onset:>13.4f}  {ratio:>8.2f}")

    fig, ax = plt.subplots(figsize=(8, 6))
    for fU0, colour in zip(fU0_list, COLOURS):
        ax.plot(tau_fU_values, correlations[fU0], 'o-', color=colour, label=f"$f_U$={fU0}")
        ax.axvline(tau_pR[fU0], color=colour, linestyle='--', linewidth=1, alpha=0.7)

    ax.set_xscale('log')
    ax.set_xlabel(r"$\tau_{fU}$")
    ax.set_ylabel("within-strain corr($A_U$, $\\kappa$)")
    ax.set_title("pR-lag hypothesis check: correlation vs. $\\tau_{fU}$\n"
                 "(dashed vertical lines = strain's $\\tau_{pR}=1/J_t^*$)")
    ax.axhline(0, color='grey', linewidth=0.8, zorder=0)
    ax.legend(fontsize=8)
    plt.tight_layout()

    if save:
        if out_dir is None:
            out_dir = Path(__file__).resolve().parent.parent / "out" / "Simpsons paradox dynamic fU"
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = out_dir/"pR_lag_verification.png"
        fig.savefig(fname, dpi=150)
        plt.close(fig)
        print(f"Saved to {fname}")
    else:
        plt.show()

    return data


def plot_onset_vs_tau_pR(data=None, sweep_result=None, fU0_list=None, tau_fU_values=None,
                          n_cells=200, dt=1e-3, T=20.0, burn_in_frac=0.3,
                          out_dir=None, save=True):
    """Companion to verify_pR_lag_hypothesis: instead of marking only tau_pR, marks
    both tau_pR (dashed) and the half-saturation onset tau_fU (dotted) per strain
    on the correlation-vs-tau_fU curves, so the two timescales can be compared
    directly. Saved separately as pR_lag_onset_comparison.png (doesn't overwrite
    verify_pR_lag_hypothesis's pR_lag_verification.png)."""
    if data is None:
        data = _compute_pR_lag_data(sweep_result=sweep_result, fU0_list=fU0_list,
                                     tau_fU_values=tau_fU_values, n_cells=n_cells, dt=dt, T=T,
                                     burn_in_frac=burn_in_frac)
    fU0_list, tau_fU_values, correlations = data["fU0_list"], data["tau_fU_values"], data["correlations"]
    tau_pR, onset_tau_fU = data["tau_pR"], data["onset_tau_fU"]

    fig, ax = plt.subplots(figsize=(8, 6))
    for fU0, colour in zip(fU0_list, COLOURS):
        ax.plot(tau_fU_values, correlations[fU0], 'o-', color=colour, label=f"$f_U$={fU0}")
        ax.axvline(tau_pR[fU0], color=colour, linestyle='--', linewidth=1, alpha=0.7)
        if onset_tau_fU[fU0] is not None:
            ax.axvline(onset_tau_fU[fU0], color=colour, linestyle=':', linewidth=1.5, alpha=0.9)

    ax.set_xscale('log')
    ax.set_xlabel(r"$\tau_{fU}$")
    ax.set_ylabel("within-strain corr($A_U$, $\\kappa$)")
    ax.set_title("Half-saturation $\\tau_{fU}$ vs. $\\tau_{pR}$ per strain\n"
                 "(dashed = $\\tau_{pR}=1/J_t^*$, dotted = half-saturation onset $\\tau_{fU}$)")
    ax.axhline(0, color='grey', linewidth=0.8, zorder=0)
    ax.legend(fontsize=8)
    plt.tight_layout()

    if save:
        if out_dir is None:
            out_dir = Path(__file__).resolve().parent.parent / "out" / "Simpsons paradox dynamic fU"
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = out_dir/"pR_lag_onset_comparison.png"
        fig.savefig(fname, dpi=150)
        plt.close(fig)
        print(f"Saved to {fname}")
    else:
        plt.show()

    return data


def bin_by_activity(A_U, kappa, n_bins=10):
    """Equal-count binning along the activity axis (as in Garcia-Alcala et al.): sort cells
    by A_U, split into n_bins groups of (nearly) equal size, and return the per-bin mean
    A_U and mean kappa."""
    order = np.argsort(A_U)
    A_bins = np.array_split(np.asarray(A_U)[order], n_bins)
    k_bins = np.array_split(np.asarray(kappa)[order], n_bins)
    return np.array([b.mean() for b in A_bins]), np.array([b.mean() for b in k_bins])


def _plot_AU_kappa_binned(results_by_fU0, fU0_list, colours, fname, n_bins=10, out_dir=None):
    """Binned counterpart of _plot_AU_kappa_clouds (which is left untouched): per strain, only
    the n_bins equal-count bin means along A_U (joined by a thin line), plus the large
    black-outlined population-mean marker. Legend r is the correlation of the binned points."""
    fig, ax = plt.subplots(figsize=(8, 6))

    for fU0, colour in zip(fU0_list, colours):
        result = results_by_fU0[fU0]
        A_bin, k_bin = bin_by_activity(result["A_U"], result["kappa"], n_bins)
        cor = np.corrcoef(A_bin, k_bin)[0, 1]
        print(f"fU0={fU0}: binned ({n_bins} bins) corr(A_U, kappa) = {cor:.3f}")

        ax.plot(A_bin, k_bin, 'o-', markersize=4, linewidth=1, color=colour,
                label=f"$f_U$={fU0} (r={cor:.2f})")
        ax.plot(result["A_U"].mean(), result["kappa"].mean(), 'o', markersize=9,
                color=colour, markeredgecolor='black', markeredgewidth=1, zorder=5)

    ax.set_xlabel("Gene activity $A_U$")
    ax.set_ylabel(r"growth rate $\kappa$")
    ax.legend(fontsize=8)
    plt.tight_layout()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir/fname
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved to {path}")


def generate_thesis_binned_panels(n_bins=10, n_cells=1000, T=10.0, dt=1e-3, tau_fU=0.3, fU_cv=0.3,
                                   reuse_cache=True):
    """Regenerates thesis panels B, C, D with the same settings as thesis_regen_N1000_T10_dt1e-3,
    but binned along the activity axis; saved with a '_binned' suffix next to the existing
    figures (which are not overwritten). Simulation results are cached in a temporary pickle so
    plotting tweaks don't re-simulate; pass reuse_cache=False to re-simulate."""
    import pickle
    out_dir = (Path(__file__).resolve().parent.parent / "out" / "Simpsons paradox dynamic fU"
               / "thesis_regen_N1000_T10_dt1e-3")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir/"binned_panels_data.pkl"

    if reuse_cache and cache_path.exists():
        with open(cache_path, "rb") as f:
            panels = pickle.load(f)
    else:
        _, pR0_ref = strain_steady_state(FUS[0])
        sigma_fR_C = 0.5*pR0_ref  # panel C: ~0.182
        common = dict(n_cells=n_cells, tau_fU=tau_fU, fU_cv=fU_cv, dt=dt, T=T)
        panels = {
            "B": {fU0: simulate_population_dynamic_fU(fU0, **common) for fU0 in FUS},
            "C": {fU0: simulate_population_dynamic_fU(fU0, sigma_fR=sigma_fR_C, **common) for fU0 in FUS},
            "D": {fU0: simulate_population_shared_budget_fU_driven(fU0, **common) for fU0 in FUS},
        }
        with open(cache_path, "wb") as f:
            pickle.dump(panels, f)

    fnames = {"B": f"implicit_dynamic_fU_tau{tau_fU}_cv{fU_cv}_binned.png",
              "C": "fR_noise_cloud_sigma0.182_N1000_T10_binned.png",
              "D": f"shared_budget_fU_driven_tau{tau_fU}_cv{fU_cv}_binned.png"}
    for panel, results in panels.items():
        print(f"Panel {panel}")
        _plot_AU_kappa_binned(results, FUS, COLOURS, fnames[panel], n_bins=n_bins, out_dir=out_dir)


def main():
    generate_thesis_binned_panels()
    # measure_and_plot(tau_fU=0.3)


if __name__ == "__main__":
    main()
