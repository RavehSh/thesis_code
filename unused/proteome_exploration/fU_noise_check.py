"""Does changing the f_U noise magnitude (CV_U) move model 2 off the r-vs-CV(kappa) curve? Simulate CV_U in
{0.15, 0.6} (0.3 = existing) at three sigma_fR, three strains (N=500, tau_fR=1 h) and compare with the
linear-theory formula from cv_formula_check.py (eps taken from the CV_U=0.3, sigma_fR=0 runs). Run from ProteomeSim/."""
import pickle
import pandas as pd
from ProteomeSim.unnecessary_genes.alcala_variance import simulate_stats, model_row, load_data, median_cell_cycle_hours, OUT_DIR
from ProteomeSim.unnecessary_genes.cv_formula_check import window_cv, r_formula, TAU_U

STRAINS, CVUS, SIGMAS = [0.005, 0.073, 0.144], [0.15, 0.6], [0.1, 0.18, 0.3]

def main():
    W = median_cell_cycle_hours(load_data())
    base = pd.read_csv(OUT_DIR/"fR_range_table.csv")
    eps = base[base.sigma == 0].set_index("fU0").CVk_cell/window_cv(TAU_U, W, 0.3)
    cache = OUT_DIR/"fU_noise_check_cache.pkl"
    rows = pickle.load(open(cache, "rb")) if cache.exists() else []
    done = {(r["fU0"], r["cv_u"], r["sigma"]) for r in rows}
    for fU0 in STRAINS:
        for cvu in CVUS:
            for sig in SIGMAS:
                if (fU0, cvu, sig) in done: continue
                print("sim", fU0, cvu, sig, flush=True)
                res = simulate_stats("dyn", fU0, W, n_cells=500, fU_cv=cvu, sigma_fR=sig, tau_fR=1.0)
                r = model_row("C", fU0, res); r.update(fU0=fU0, cv_u=cvu, sigma=sig)
                rows.append(r); pickle.dump(rows, open(cache, "wb"))
    t = pd.DataFrame(rows)
    # add the CV_U=0.3 reference rows from the main sweep
    ref = base[base.fU0.isin(STRAINS) & base.sigma.isin(SIGMAS)].assign(cv_u=0.3)
    t = pd.concat([t, ref[t.columns.intersection(ref.columns)]], ignore_index=True).sort_values(["fU0", "sigma", "cv_u"])
    t["r_formula"] = [r_formula(r.CVk_cell, window_cv(TAU_U, W, r.cv_u), eps[r.fU0])[0] for r in t.itertuples()]
    t = t[["fU0", "sigma", "cv_u", "CVk_cell", "CVA_cell", "r_cell", "r_formula"]]
    t.to_csv(OUT_DIR/"fU_noise_check_table.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(t.to_string(index=False))

if __name__ == "__main__":
    main()
