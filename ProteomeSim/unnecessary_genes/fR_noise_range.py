"""Model 2 (independent f_R noise) across a range of sigma_fR at the data-measured tau_fR=1 h, all six
strains, at the cell-cycle averaging level (windows of the data's median cell cycle). Produces
(1) r vs CV(kappa) summary with the data's range shaded, (2) four binned A_U-kappa panels.
Run from the repo root (python -m ProteomeSim.unnecessary_genes.fR_noise_range).. Simulations cached (reuses calibrated_C_cache.pkl for sigma=0.18, 0.3)."""
import pickle
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from ProteomeSim.unnecessary_genes.alcala_variance import simulate_stats, model_row, load_data, median_cell_cycle_hours, OUT_DIR
from ProteomeSim.unnecessary_genes.simpsons_dynamic_fU import FUS, COLOURS, bin_by_activity

TAU_FR = 1.0
SIGMAS = [0.0, 0.05, 0.1, 0.14, 0.15, 0.18, 0.2, 0.24, 0.3, 0.4]
PANEL_SIGMAS = [0.1, 0.15, 0.2, 0.3]
DATA_CVK, DATA_R = (0.23, 0.27), (0.40, 0.51)   # data per-cell-cycle ranges (variance_table.csv)

def get_results(W):
    cache = OUT_DIR/"fR_range_cache.pkl"
    store = pickle.load(open(cache, "rb")) if cache.exists() else {}
    old = OUT_DIR/"calibrated_C_cache.pkl"
    if old.exists():
        for k, v in pickle.load(open(old, "rb")).items():
            store.setdefault(k, v)
    for sig in SIGMAS:
        for fU0 in FUS:
            if (sig, fU0) not in store:
                print("sim", sig, fU0, flush=True)
                store[(sig, fU0)] = simulate_stats("dyn", fU0, W, n_cells=1000, T=10.0, sigma_fR=sig, tau_fR=TAU_FR)
                pickle.dump(store, open(cache, "wb"))
    return store

def summary_figure(store, table):
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.axvspan(*DATA_CVK, color="0.85", zorder=0)
    ax.axhspan(*DATA_R, color="0.85", zorder=0)
    ax.axhline(0, color="k", lw=0.5)
    for fU0, c in zip(FUS, COLOURS):
        t = table[table.fU0 == fU0].sort_values("sigma")
        ax.plot(t.CVk_cell, t.r_cell, "o-", color=c, ms=4, lw=1.2, label=f"$f_U$={fU0}")
    sweep = pickle.load(open(OUT_DIR/"fR_sweep_cache.pkl", "rb"))   # N=300, other tau_fR
    for r in sweep:
        if r["sigma"] > 0 and r["tau_fR"] != TAU_FR and r["fU0"] in FUS:
            c = COLOURS[FUS.index(r["fU0"])]
            ax.plot(r["CVk_cell"], r["r_cell"], "^" if r["tau_fR"] < TAU_FR else "s", color=c, ms=5, alpha=1.0, mec="none")
    ax.plot([], [], "^", color="gray", alpha=1.0, label=r"$\tau_{fR}$=0.3 h (N=300)")
    ax.plot([], [], "s", color="gray", alpha=1.0, label=r"$\tau_{fR}$=3 h (N=300)")
    ax.set_xlabel(r"CV of growth rate $\kappa$ (per cell cycle)")
    ax.set_ylabel(r"within-strain correlation of $A_U$ and $\kappa$")
    ax.set_xlim(0, 0.35)
    ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(OUT_DIR/"fR_range_r_vs_CVk_v2.png", dpi=200)
    plt.close(fig)

def binned_panels(store, table):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharey=True)
    for ax, sig in zip(axes.ravel(), PANEL_SIGMAS):
        cvs = table[table.sigma == sig].CVk_cell
        for fU0, c in zip(FUS, COLOURS):
            res = store[(sig, fU0)]
            A_b, k_b = bin_by_activity(res["blocks_A"], res["blocks_k"], 10)
            r = np.corrcoef(A_b, k_b)[0, 1]
            print(f"sigma={sig} fU0={fU0}: binned r={r:.2f}")
            ax.plot(A_b, k_b, "o-", ms=4, lw=1, color=c, label=f"$f_U$={fU0} (r={r:.2f})")
            ax.plot(res["blocks_A"].mean(), res["blocks_k"].mean(), "o", ms=9, color=c, mec="k", zorder=5)
        ax.set_title(rf"$\sigma_{{fR}}$={sig}  (CV $\kappa$ = {cvs.min():.2f}–{cvs.max():.2f})", fontsize=10)
    for ax in axes[1]: ax.set_xlabel("Gene activity $A_U$")
    for ax in axes[:, 0]: ax.set_ylabel(r"growth rate $\kappa$")
    for ax in axes.ravel(): ax.legend(fontsize=7, loc="lower right")
    plt.tight_layout()
    fig.savefig(OUT_DIR/"fR_range_binned_panels_v2.png", dpi=200)
    plt.close(fig)

def main():
    W = median_cell_cycle_hours(load_data())
    store = get_results(W)
    rows = []
    for sig in SIGMAS:
        for fU0 in FUS:
            r = model_row("C", fU0, store[(sig, fU0)])
            r.update(sigma=sig, fU0=fU0, clip=store[(sig, fU0)]["clip_frac"])
            rows.append(r)
    table = pd.DataFrame(rows)
    table[["sigma", "fU0", "mean_k", "CVk_cell", "CVA_cell", "r_cell", "r_lin", "clip"]].to_csv(OUT_DIR/"fR_range_table.csv", index=False)
    summary_figure(store, table)
    binned_panels(store, table)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3g}".format):
        print(table[["sigma", "fU0", "mean_k", "CVk_cell", "CVA_cell", "r_cell", "r_lin", "clip"]].to_string(index=False))

if __name__ == "__main__":
    main()
