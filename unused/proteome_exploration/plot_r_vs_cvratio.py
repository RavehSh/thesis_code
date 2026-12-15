"""r vs CV_e/CV_U (independent growth-rate noise over f_U noise, per cell cycle) for model 2: main sweep
(CV_U=0.3, six strains) plus the CV_U=0.15 / 0.6 checks, with the eps->0 curve r = x/sqrt(1+x^2).
Run from ProteomeSim/."""
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from ProteomeSim.unnecessary_genes.alcala_variance import OUT_DIR
from ProteomeSim.unnecessary_genes.cv_formula_check import window_cv, TAU_U
from ProteomeSim.unnecessary_genes.simpsons_dynamic_fU import FUS, COLOURS

W = 1.333
base = pd.read_csv(OUT_DIR/"fR_range_table.csv")
eps = base[base.sigma == 0].set_index("fU0").CVk_cell/window_cv(TAU_U, W, 0.3)
chk = pd.read_csv(OUT_DIR/"fU_noise_check_table.csv")
chk = chk[chk.cv_u != 0.3]

def ratio(df, cv_u):
    cvu = window_cv(TAU_U, W, cv_u)
    cve = np.sqrt(np.maximum(df.CVk_cell**2 - (df.fU0.map(eps)*cvu)**2, 0))
    return cve/cvu

fig, ax = plt.subplots(figsize=(7.5, 5.5))
ax.axhspan(0.40, 0.51, color="0.85", zorder=0, label="data r (per cell cycle)")
x = np.logspace(-2, 0.5, 200)
ax.plot(x, x/np.sqrt(1 + x**2), "k--", lw=1, label=r"$\epsilon\to0$: $x/\sqrt{1+x^2}$")
for fU0, c in zip(FUS, COLOURS):
    t = base[(base.fU0 == fU0) & (base.sigma > 0)].sort_values("sigma")
    ax.plot(ratio(t, 0.3), t.r_cell, "o-", color=c, ms=4, lw=1.2, label=f"$f_U$={fU0}")
for cvu, mk in [(0.15, "s"), (0.6, "^")]:
    t = chk[chk.cv_u == cvu]
    ax.scatter(ratio(t, cvu), t.r_cell, marker=mk, c=[COLOURS[FUS.index(f)] for f in t.fU0], s=30, edgecolor="k", linewidth=0.5, zorder=4)
ax.plot([], [], "s", color="w", mec="k", label=r"$CV_U$=0.15 (3 strains)")
ax.plot([], [], "^", color="w", mec="k", label=r"$CV_U$=0.6 (3 strains)")
ax.axhline(0, color="k", lw=0.5)
ax.set_xscale("log")
ax.set_xlabel(r"$CV_e\,/\,CV_U$  (independent growth-rate noise / $f_U$ noise, per cell cycle)")
ax.set_ylabel(r"within-strain correlation of $A_U$ and $\kappa$")
ax.legend(fontsize=7, loc="upper left")
plt.tight_layout()
fig.savefig(OUT_DIR/"fR_range_r_vs_CVratio.png", dpi=200)
