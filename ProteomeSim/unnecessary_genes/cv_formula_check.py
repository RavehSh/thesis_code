"""Linear-theory formula for r(A_U, kappa) and its test against (a) the simulated sigma_fR sweep, (b) the data.
Relative fluctuations: a = dA/A = (1-eps)*u + eta,  k = dkappa/kappa = -eps*u + eta, with u = df_U/f_U0 (CV_U),
eta = independent growth-rate noise (CV_e), eps = elasticity of kappa to f_U (from the sigma_fR=0 runs).
  r = [CV_e^2 - eps(1-eps)CV_U^2] / sqrt([(1-eps)^2 CV_U^2 + CV_e^2][eps^2 CV_U^2 + CV_e^2]),  CV_e^2 = CV_k^2 - eps^2 CV_U^2
eps->0:  r = CV_e/sqrt(CV_U^2+CV_e^2) = CV_k/CV_A.  Run from ProteomeSim/."""
import numpy as np
import pandas as pd
from ProteomeSim.unnecessary_genes.alcala_variance import OUT_DIR

TAU_U, CV_U_INST = 0.3, 0.3

def window_cv(tau, window, cv_inst=CV_U_INST):
    x = tau/window
    return cv_inst*np.sqrt(2*x*(1 - x*(1 - np.exp(-1/x))))

def r_formula(cv_k, cv_u, eps):
    cv_e2 = np.maximum(cv_k**2 - (eps*cv_u)**2, 0.0)
    num = cv_e2 - eps*(1 - eps)*cv_u**2
    den = np.sqrt(((1 - eps)**2*cv_u**2 + cv_e2)*((eps*cv_u)**2 + cv_e2))
    return num/den, np.sqrt((1 - eps)**2*cv_u**2 + cv_e2)

def main():
    W = 1.333
    cvu_cell = window_cv(TAU_U, W)
    t = pd.read_csv(OUT_DIR/"fR_range_table.csv")
    eps = (t[t.sigma == 0].set_index("fU0").CVk_cell/cvu_cell)
    t["eps"] = t.fU0.map(eps)
    out = [r_formula(row.CVk_cell, cvu_cell, row.eps) for row in t.itertuples()]
    t["r_full"], t["CVA_full"] = [o[0] for o in out], [o[1] for o in out]
    t["r_simple"] = t.CVk_cell/t.CVA_cell            # eps -> 0: CV_k / CV_A
    m = t[t.sigma > 0]
    print(f"CV_U (cell window {W} h) = {cvu_cell:.3f};  eps per strain:\n{eps.round(3).to_string()}")
    for name in ["r_full", "r_simple"]:
        print(f"{name}: mean|err| = {np.abs(m[name]-m.r_cell).mean():.3f}, max|err| = {np.abs(m[name]-m.r_cell).max():.3f}")
    print(f"CV_A (full formula): mean|rel err| = {np.abs(m.CVA_full/m.CVA_cell-1).mean():.3f}")
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(m[m.sigma.isin([0.1, 0.18, 0.3])][["sigma", "fU0", "CVk_cell", "CVA_cell", "r_cell", "r_full", "r_simple"]].to_string(index=False))
    # data: r ~ beta*CV_k/CV_A
    d = pd.read_csv(OUT_DIR/"variance_table.csv"); d = d[d.Source == "data"]
    for lv in ["cell", "lin"]:
        pred = d[f"CVk_{lv}"]/d[f"CVA_{lv}"]
        print(f"data {lv}: CVk/CVA = {pred.round(2).tolist()}  observed r = {d[f'r_{lv}'].round(2).tolist()}  beta = r/(CVk/CVA) = {(d[f'r_{lv}']/pred).round(2).tolist()}")

if __name__ == "__main__":
    main()
