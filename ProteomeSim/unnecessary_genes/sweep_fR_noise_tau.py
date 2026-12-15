"""Sweep sigma_fR x tau_fR for model 2 (panel C) at two strains, to see whether f_R noise alone can
approach the data's growth-rate CV (per cell cycle ~0.23-0.27). Run from ProteomeSim/. Cached."""
import pickle
import pandas as pd
from ProteomeSim.unnecessary_genes.alcala_variance import simulate_stats, model_row, load_data, median_cell_cycle_hours, OUT_DIR

STRAINS = [0.005, 0.01, 0.037, 0.073, 0.108, 0.144]
SIGMAS = [0.0, 0.05, 0.1, 0.18, 0.3]
TAUS = [0.3, 1.0, 3.0]

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    W = median_cell_cycle_hours(load_data())
    cache = OUT_DIR/"fR_sweep_cache.pkl"
    rows = pickle.load(open(cache, "rb")) if cache.exists() else []
    done = {(r["fU0"], r["sigma"], r["tau_fR"]) for r in rows}
    for fU0 in STRAINS:
        for sig in SIGMAS:
            for tau in ([0.3] if sig == 0 else TAUS):
                if (fU0, sig, tau) in done:
                    continue
                print("sim", fU0, sig, tau, flush=True)
                res = simulate_stats("dyn", fU0, W, n_cells=300, sigma_fR=sig, tau_fR=tau)
                r = model_row("C", fU0, res)
                r.update(fU0=fU0, sigma=sig, tau_fR=tau, clip=res["clip_frac"])
                rows.append(r)
                pickle.dump(rows, open(cache, "wb"))
    t = pd.DataFrame(rows)[["fU0", "sigma", "tau_fR", "mean_k", "CVk_inst", "CVk_cell", "CVk_lin",
                            "CVA_inst", "CVA_cell", "r_cell", "r_lin", "clip"]]
    t.to_csv(OUT_DIR/"fR_sweep_table.csv", index=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:.3g}".format):
        print(t.to_string(index=False))

if __name__ == "__main__":
    main()
