"""Panel C (model 2) regenerated with a data-measured f_R correlation time (tau_fR=1 h, from
alcala_autocorr.py) and two candidate sigma_fR values; binned figures saved next to the existing
thesis_regen_N1000_T10_dt1e-3 ones with a '_tauR1_sigma<..>' suffix (nothing overwritten), plus a
CV/correlation table. Run from ProteomeSim/. Cached."""
import pickle
import pandas as pd
from ProteomeSim.unnecessary_genes.alcala_variance import simulate_stats, model_row, load_data, median_cell_cycle_hours, OUT_DIR
from ProteomeSim.unnecessary_genes.simpsons_dynamic_fU import FUS, COLOURS, _plot_AU_kappa_binned

TAU_FR = 1.0
SIGMAS = [0.18, 0.3]
FIG_DIR = OUT_DIR.parent/"Simpsons paradox dynamic fU"/"thesis_regen_N1000_T10_dt1e-3"

def main():
    W = median_cell_cycle_hours(load_data())
    cache = OUT_DIR/"calibrated_C_cache.pkl"
    store = pickle.load(open(cache, "rb")) if cache.exists() else {}
    rows = []
    for sig in SIGMAS:
        for fU0 in FUS:
            if (sig, fU0) not in store:
                print("sim", sig, fU0, flush=True)
                store[(sig, fU0)] = simulate_stats("dyn", fU0, W, n_cells=1000, T=10.0, sigma_fR=sig, tau_fR=TAU_FR)
                pickle.dump(store, open(cache, "wb"))
            r = model_row("C", fU0, store[(sig, fU0)])
            r.update(sigma=sig, tau_fR=TAU_FR, clip=store[(sig, fU0)]["clip_frac"])
            rows.append(r)
        res = {f: dict(kappa=store[(sig, f)]["full_k"], A_U=store[(sig, f)]["full_A"]) for f in FUS}
        print(f"--- sigma_fR={sig}, tau_fR={TAU_FR}")
        _plot_AU_kappa_binned(res, FUS, COLOURS, f"fR_noise_sigma{sig}_tauR{TAU_FR}_N1000_T10_binned.png",
                              n_bins=10, out_dir=FIG_DIR)
    t = pd.DataFrame(rows)[["sigma", "tau_fR", "Strain", "mean_k", "CVk_inst", "CVk_cell", "CVk_lin",
                            "CVA_inst", "CVA_cell", "CVA_lin", "r_cell", "r_lin", "clip"]]
    t.to_csv(OUT_DIR/"calibrated_C_table.csv", index=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:.3g}".format):
        print(t.to_string(index=False))

if __name__ == "__main__":
    main()
