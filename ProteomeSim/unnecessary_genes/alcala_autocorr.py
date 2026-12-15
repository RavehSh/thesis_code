"""Within-lineage autocorrelation of growth rate and promoter activity in the MG_pPro* data:
exponential fit c*exp(-lag/tau) over lags 1 frame..MAX_LAG_H (the c<1 offset absorbs white measurement
noise), plus the lag where the ACF first drops below 1/e. Run from ProteomeSim/."""
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from ProteomeSim.unnecessary_genes.alcala_variance import load_data, KAPPA_COL, ACT_COL, OUT_DIR

MAX_LAG_H = 6.0

def lineage_acf(series_list, max_lag):
    num = np.zeros(max_lag + 1); den = np.zeros(max_lag + 1)
    for x in series_list:
        x = x - x.mean()
        for l in range(max_lag + 1):
            num[l] += np.dot(x[:len(x) - l], x[l:]); den[l] += len(x) - l
    acf = num/den
    return acf/acf[0]

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, df in load_data().items():
        df = df.sort_values(["Lineage_Index", "Frame"])
        dt = float(df.groupby("Lineage_Index")["Time"].diff().median())
        gaps = (df.groupby("Lineage_Index")["Frame"].diff().dropna() != 1).sum()
        max_lag = int(MAX_LAG_H/dt)
        out = dict(Strain=label, dt_min=round(dt*60, 2), frame_gaps=int(gaps))
        for name, col in [("k", KAPPA_COL), ("A", ACT_COL)]:
            acf = lineage_acf([g[col].to_numpy() for _, g in df.groupby("Lineage_Index")], max_lag)
            lags = np.arange(max_lag + 1)*dt
            (c, tau), _ = curve_fit(lambda l, c, tau: c*np.exp(-l/tau), lags[1:], acf[1:], p0=[0.8, 1.0], bounds=([0, 0.01], [1.5, 50]))
            below = np.where(acf < 1/np.e)[0]
            out.update({f"c_{name}": c, f"tau_{name}": tau, f"acf1_{name}": acf[1], f"e_fold_{name}": lags[below[0]] if len(below) else np.nan})
        rows.append(out)
    t = pd.DataFrame(rows)
    t.to_csv(OUT_DIR/"data_autocorr.csv", index=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:.3g}".format):
        print(t.to_string(index=False))

if __name__ == "__main__":
    main()
