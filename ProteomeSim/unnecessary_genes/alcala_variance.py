"""
Within-strain variability of the Garcia-Alcala constitutive-expression data (MG_pPro* files)
versus our simulated populations (thesis Fig. 4.3.2 panels B-D), so the binned comparison is fair.

For every strain we measure the CV (std/mean) of growth rate (Elongation_Rate) and promoter
activity (YFP_PromoterActivity), and their correlation, at three averaging levels:
  inst  - every time point pooled (no averaging)
  cell  - one point per cell cycle (data: mean over a Cell_Index; model: mean over a window of
          one median data cell-cycle length, since model cells never divide)
  lin   - one point per lineage (data: mean over the whole lineage; model: the per-cell
          post-burn-in time average used in the thesis figure)
Model sims are reimplemented here (same equations as simpsons_dynamic_fU.py) only because the
cached results hold the full time averages, not the instantaneous/windowed statistics.

Run from ProteomeSim/:  python alcala_variance.py    (simulations cached; --resim to redo)
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

import ProteomeSim.core.prot_single_cell_sim as pscs
from ProteomeSim.core.prot_single_cell_sim import _f_R, _Jt, _kappa, pR_min
from ProteomeSim.unnecessary_genes.simpsons_dynamic_fU import FUS, _ou_step, strain_steady_state

from ProteomeSim.paths import DATA_ROOT, OUT_ROOT
DATA_DIR = DATA_ROOT/"alcala_data"
OUT_DIR = OUT_ROOT/"alcala variance"
MG_FILES = ["MG_pPro1", "MG_pPro4", "MG_pProB", "MG_pProC", "MG_pProD"]
KAPPA_COL, ACT_COL = "Elongation_Rate", "YFP_PromoterActivity"


def cv(x):
    x = np.asarray(x, float)
    return x.std(ddof=1)/x.mean()


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1])


# ---------------------------------------------------------------- data
def load_data():
    return {pd.read_csv(DATA_DIR/f"{f}_timeseries.csv", nrows=1)["Label"].iloc[0]:
            pd.read_csv(DATA_DIR/f"{f}_timeseries.csv") for f in MG_FILES}


def median_cell_cycle_hours(data):
    """Median cell-cycle duration over all cells of all strains (last-minus-first frame + one frame)."""
    durs = []
    for df in data.values():
        step = np.diff(np.sort(df["Time"].unique())).min()
        g = df.groupby("Cell_Index")["Time"]
        durs.append((g.max() - g.min() + step).to_numpy())
    return float(np.median(np.concatenate(durs)))


def data_row(label, df):
    k, a = df[KAPPA_COL].to_numpy(), df[ACT_COL].to_numpy()
    cell = df.groupby("Cell_Index")[[KAPPA_COL, ACT_COL]].mean()
    lin = df.groupby("Lineage_Index")[[KAPPA_COL, ACT_COL]].mean()
    return dict(Source="data", Strain=label, N_lin=len(lin), N_cell=len(cell), N_pts=len(df),
                mean_k=k.mean(), mean_A=a.mean(),
                CVk_inst=cv(k), CVA_inst=cv(a),
                CVk_cell=cv(cell[KAPPA_COL]), CVA_cell=cv(cell[ACT_COL]),
                CVk_lin=cv(lin[KAPPA_COL]), CVA_lin=cv(lin[ACT_COL]),
                r_cell=corr(cell[KAPPA_COL], cell[ACT_COL]), r_lin=corr(lin[KAPPA_COL], lin[ACT_COL]))


# ---------------------------------------------------------------- model
def simulate_stats(mode, fU0, window_h, n_cells=1000, T=10.0, dt=1e-3, tau=0.3, fU_cv=0.3,
                   burn_in_frac=0.3, sigma_fR=0.0, tau_fR=None, nutrition=False):
    """mode 'dyn' = panel B/C (fU acts via pR_max(t); sigma_fR>0 gives C),
    mode 'shared' = panel D (shared budget, fU-driven). Same update rules as
    simulate_population_dynamic_fU / simulate_population_shared_budget_fU_driven."""
    tau_fR = tau if tau_fR is None else tau_fR
    clipped = 0
    pR_max0 = pscs.pR_max
    a0, pR0 = strain_steady_state(fU0, nutrition=nutrition)
    sigma_fU = fU_cv*fU0
    n_steps = int(T/dt)
    burn = int(n_steps*burn_in_frac)
    block_steps = max(1, int(round(window_h/dt)))

    fU = np.full(n_cells, fU0)
    a = np.full(n_cells, a0)
    pR = np.full(n_cells, pR0)
    fR_noise = np.zeros(n_cells)

    full_k, full_A = np.zeros(n_cells), np.zeros(n_cells)
    blk_k, blk_A = np.zeros(n_cells), np.zeros(n_cells)
    blocks_k, blocks_A = [], []
    s = dict(nk=0, k1=0.0, k2=0.0, A1=0.0, A2=0.0)  # pooled running sums
    n_avg = n_in_block = 0

    for i in range(n_steps):
        fU = _ou_step(fU, fU0, tau, sigma_fU, dt, np.random.randn(n_cells))
        if mode == "dyn":
            fU = np.clip(fU, 0.0, pR_max0 - pR_min - 0.05)
            pR_max_t = pR_max0 - fU
            a = pscs.a_step_implicit(pR, a, nutrition, dt, pR_max=pR_max_t)
            fR_noise = _ou_step(fR_noise, 0.0, tau_fR, sigma_fR, dt, np.random.randn(n_cells))
            margin = 0.01*(pR_max_t - pR_min)
            fR_raw = _f_R(a, pR_max=pR_max_t) + fR_noise
            fR_eff = np.clip(fR_raw, pR_min + margin, pR_max_t - margin)
            if i >= burn:
                clipped += int((fR_eff != fR_raw).sum())
        else:
            pR_max_strain = pR_max0 - fU0
            fU = np.clip(fU, 0.0, None)
            fR_eff = np.clip(pR0 + fU0 - fU, pR_min + 0.01, pR_max_strain - 0.01)
            a = pscs.a_step_implicit(pR, a, nutrition, dt, pR_max=pR_max_strain)
        pR = pR + dt*_Jt(a, pR)*(fR_eff - pR)

        if i >= burn:
            kappa = _kappa(a, pR)
            A = fU*kappa
            full_k += kappa; full_A += A
            blk_k += kappa; blk_A += A
            s["nk"] += n_cells
            s["k1"] += kappa.sum(); s["k2"] += (kappa**2).sum()
            s["A1"] += A.sum(); s["A2"] += (A**2).sum()
            n_avg += 1; n_in_block += 1
            if n_in_block == block_steps:
                blocks_k.append(blk_k/n_in_block); blocks_A.append(blk_A/n_in_block)
                blk_k, blk_A, n_in_block = np.zeros(n_cells), np.zeros(n_cells), 0

    return dict(full_k=full_k/n_avg, full_A=full_A/n_avg,
                blocks_k=np.concatenate(blocks_k), blocks_A=np.concatenate(blocks_A), sums=s,
                clip_frac=clipped/max(1, n_avg*n_cells))


def model_row(panel, fU0, res):
    s = res["sums"]
    n = s["nk"]
    def pooled_cv(m1, m2):
        mean = m1/n
        return np.sqrt((m2/n - mean**2)*n/(n - 1))/mean
    bk, bA, fk, fA = res["blocks_k"], res["blocks_A"], res["full_k"], res["full_A"]
    return dict(Source=f"model {panel}", Strain=f"fU0={fU0}", N_lin=len(fk), N_cell=len(bk), N_pts=n,
                mean_k=s["k1"]/n, mean_A=s["A1"]/n,
                CVk_inst=pooled_cv(s["k1"], s["k2"]), CVA_inst=pooled_cv(s["A1"], s["A2"]),
                CVk_cell=cv(bk), CVA_cell=cv(bA), CVk_lin=cv(fk), CVA_lin=cv(fA),
                r_cell=corr(bk, bA), r_lin=corr(fk, fA))


def run_model(window_h, resim=False):
    cache = OUT_DIR/"model_stats_cache.pkl"
    if cache.exists() and not resim:
        with open(cache, "rb") as f:
            c = pickle.load(f)
        if abs(c["window_h"] - window_h) < 1e-9:
            return c["rows"]
    _, pR0_ref = strain_steady_state(FUS[0])
    configs = {"B": ("dyn", 0.0), "C": ("dyn", 0.5*pR0_ref), "D": ("shared", 0.0)}
    rows = []
    for panel, (mode, sig) in configs.items():
        for fU0 in FUS:
            print(f"  simulating panel {panel}, fU0={fU0}", flush=True)
            res = simulate_stats(mode, fU0, window_h, sigma_fR=sig)
            rows.append(model_row(panel, fU0, res))
    with open(cache, "wb") as f:
        pickle.dump(dict(window_h=window_h, rows=rows), f)
    return rows


# ---------------------------------------------------------------- output
def plot_cvs(table, fname):
    levels = [("inst", "instantaneous"), ("cell", "per cell cycle"), ("lin", "per lineage")]
    groups = [("data", "k", "data (P1-P5)"), ("model B", "tab:blue", "model B"),
              ("model C", "tab:orange", "model C"), ("model D", "tab:green", "model D")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (q, name) in zip(axes, [("k", "growth rate"), ("A", "activity")]):
        for li, (lv, _) in enumerate(levels):
            for gi, (src, colour, _) in enumerate(groups):
                v = table.loc[table.Source == src, f"CV{q}_{lv}"]
                ax.plot(li + (gi - 1.5)*0.15 + np.zeros(len(v)), v, "o", color=colour, alpha=0.8, ms=5)
        ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l in levels])
        ax.set_ylabel(f"within-strain CV of {name}"); ax.set_yscale("log")
    axes[0].legend([g[2] for g in groups], fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT_DIR/fname, dpi=200)
    plt.close()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()
    window_h = median_cell_cycle_hours(data)
    print(f"Median data cell-cycle duration (= model window): {window_h:.3f} h")
    rows = [data_row(lbl, df) for lbl, df in data.items()]
    rows += run_model(window_h, resim="--resim" in sys.argv)
    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR/"variance_table.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3g}".format):
        print(table.to_string(index=False))
    plot_cvs(table, "cv_data_vs_model.png")


if __name__ == "__main__":
    main()
