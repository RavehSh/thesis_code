"""Linear-theory r(CV_kappa) (thesis appendix, eq. 'r in CV_kappa') vs the simulated model-2 sweep over sigma_fR.
Theory:  r = (eps*CV_U^2 + CV_k^2) / (CV_k * sqrt((1+2 eps) CV_U^2 + CV_k^2)),  zero crossing at CV_k = sqrt(|eps|) CV_U.
eps = (fU0/kappa0) dkappa*/dfU from the deterministic steady state (central difference, +-1%);
CV_U = CV of the cell-cycle-window average of the OU f_U (window_cv). Simulation: cached cell-cycle statistics in
fR_range_table.csv (tau_fR = 1 h).
Run from ProteomeSim/."""
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from ProteomeSim.unnecessary_genes.alcala_variance import OUT_DIR, load_data, median_cell_cycle_hours
from ProteomeSim.unnecessary_genes.cv_formula_check import window_cv, TAU_U
from ProteomeSim.core.prot_single_cell_sim import _kappa
from ProteomeSim.unnecessary_genes.simpsons_dynamic_fU import FUS, COLOURS, strain_steady_state

STRAINS = [0.005, 0.073, 0.144]
REL_STEP = 0.01

def elasticity(fU0):
    """Central-difference elasticity of the steady-state growth rate to f_U at fU0."""
    def kappa_star(fU):
        a, pR = strain_steady_state(fU)
        return float(_kappa(a, pR))
    k0 = kappa_star(fU0)
    dk = (kappa_star(fU0*(1 + REL_STEP)) - kappa_star(fU0*(1 - REL_STEP)))/(2*REL_STEP*fU0)
    return fU0*dk/k0

def r_theory(cv_k, cv_u, eps):
    return (eps*cv_u**2 + cv_k**2)/(cv_k*np.sqrt((1 + 2*eps)*cv_u**2 + cv_k**2))

def main():
    W = median_cell_cycle_hours(load_data())
    cv_u = window_cv(TAU_U, W)
    table = pd.read_csv(OUT_DIR/"fR_range_table.csv")
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.axhline(0, color="k", lw=0.5)
    print(f"CV_U (cell-cycle window {W:.3f} h) = {cv_u:.3f}")
    for fU0 in STRAINS:
        c = COLOURS[FUS.index(fU0)]
        eps = elasticity(fU0)
        t = table[(table.fU0 == fU0) & (table.sigma >= 0)].sort_values("sigma")
        eps_sim = -table[(table.fU0 == fU0) & (table.sigma == 0)].CVk_cell.iloc[0]/cv_u   # sigma_fR=0: CV_k = |eps| CV_U
        err = np.abs(r_theory(t.CVk_cell.values, cv_u, eps) - t.r_cell.values)
        print(f"fU0={fU0}: eps={eps:.3f} (sigma=0 sim: {eps_sim:.3f}), predicted zero crossing CV_k={np.sqrt(abs(eps))*cv_u:.3f}, "
              f"mean|err| = {err.mean():.3f}")
        cv_grid = np.linspace(abs(eps)*cv_u, 0.35, 400)   # CV_e^2 >= 0 requires CV_k >= |eps| CV_U (r = -1 there)
        ax.plot(cv_grid, r_theory(cv_grid, cv_u, eps), "-", color=c, lw=1.5,
                label=rf"$f_U$={fU0}, $\epsilon$={eps:.2f}, CV$_U$={cv_u:.2f}")
        ax.plot(t.CVk_cell, t.r_cell, "o", color=c, ms=5)
    ax.plot([], [], "o", color="gray", label="simulation")
    ax.set_xlabel(r"CV of growth rate $\kappa$ (per cell cycle)")
    ax.set_ylabel(r"correlation of $A_U$ and $\kappa$")
    ax.set_xlim(0, 0.35)
    ax.set_ylim(-1.05, 1.0)
    ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    fig.savefig(OUT_DIR/"formula_vs_sim_v1.png", dpi=200)

if __name__ == "__main__":
    main()
