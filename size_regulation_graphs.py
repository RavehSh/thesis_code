"""
Main figures of the size-regulation results chapter (bootstrapped correlations / regression slopes).

Run everything:    python size_regulation_graphs.py
Run one figure:    python size_regulation_graphs.py --only fig_3
"""
import argparse
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mytools.data_reader import (LB, LC as LC_PHASE, LN, LD, LI1, GR, rename_df_cols, from_file, add_mother_data)
from mytools.statistics import bootstrap, plot_interval_groups

# plt.style.use('seaborn-v0_8-pastel')
# region configuration
INCLUDE_MUTANTS = False  # set to True to add the mut_before / mut_after datasets to every figure
CONSTRICTION = LN  # constriction length used as L_C: LN (fluorescence-based) or LC_PHASE (phase-contrast-based)
LC = CONSTRICTION
N_ITER = 1000
SEED = 0

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "Jaan_8Exp_new.xlsx"
MUTANT_FILES = {
    "mut_before": ROOT / "data" / "2. JM276Before.txt",
    "mut_after": ROOT / "data" / "2. JM276After.txt",
}
DIR_NAME=CONSTRICTION + ("_with_mutants" if INCLUDE_MUTANTS else "")
OUT_DIR = ROOT / "out" / "size_regulation" / DIR_NAME

MOTHER = "_mother"
LD_MOTHER = LD + MOTHER
LC_MOTHER = LC + MOTHER
LI1_MOTHER = LI1 + MOTHER
LB_MOTHER = LB + MOTHER
BCDI_COLUMNS = [LB, LI1, LC, LD, LD_MOTHER, LI1_MOTHER]  # argument order of the BCDI estimators
BCDI_CM_COLUMNS = BCDI_COLUMNS + [LC_MOTHER]  # ... with the mother's L_C, for comparing with r(L_C, L_C^mother)
GROWTH_RATE_LABEL = "Growth rate [1/h]"
# endregion


# region statistics
def corr(x, y):
    return np.corrcoef(x, y)[0, 1]


def partial_corr(x, y, z):
    """Correlation of x and y after regressing z out of both (r_xy|z)."""
    r_xy, r_xz, r_yz = corr(x, y), corr(x, z),  corr(y, z)
    return (r_xy - r_xz*r_yz)/np.sqrt((1 - r_xz**2)*(1 - r_yz**2))


def partial_corr2(x, y, z1, z2):
    """Correlation of x and y after regressing both z1 and z2 out of both (r_xy|z1,z2): the partial correlation
    given z1, further conditioned on z2."""
    r_xy, r_xz2, r_yz2 = partial_corr(x, y, z1), partial_corr(x, z2, z1), partial_corr(y, z2, z1)
    return (r_xy - r_xz2*r_yz2)/np.sqrt((1 - r_xz2**2)*(1 - r_yz2**2))


def slope(x, y):
    """Least-squares coefficient of y = a*x + b."""
    return np.cov(x, y, bias=True)[0, 1]/np.var(x)


def bcd_a_cycle(b, c, d, d_mother):
    """BCD model prediction for the same-event correlation between consecutive cycles: product of the
    path coefficients a_BC * a_CD * a_DB, each estimated by a simple regression."""
    return slope(b, c)*slope(c, d)*slope(d_mother, b)


def bcdi_parameters(b, i, c, d, d_mother, i_mother):
    """Wright-method quantities of the BCDI model, with path coefficients estimated from regressions on parents:
    C ~ B + I (a_BC, a_IC), D ~ C (a_CD), B ~ mother's D (a_DB), I ~ mother's I (a_II).
    Returns a_cycle, alpha (the extra term of r(C,C)) and a_CD in the normalized graph."""
    (a_bc, a_ic, _), *_ = np.linalg.lstsq(np.column_stack([b, i, np.ones_like(b)]), c, rcond=None)
    a_cd, a_db, a_ii = slope(c, d), slope(d_mother, b), slope(i_mother, i)
    a_cycle = a_bc*a_cd*a_db
    alpha = a_ic**2*a_ii/(1 - a_ii*a_cycle)*np.var(i)/np.var(c)
    return a_cycle, alpha, a_cd*np.std(c)/np.std(d)


def bcdi_r_cc(b, i, c, d, d_mother, i_mother):
    a_cycle, alpha, _ = bcdi_parameters(b, i, c, d, d_mother, i_mother)
    return a_cycle + alpha


def bcdi_r_dd(b, i, c, d, d_mother, i_mother):
    a_cycle, alpha, a_cd_norm = bcdi_parameters(b, i, c, d, d_mother, i_mother)
    return a_cycle + a_cd_norm**2*alpha


def bcdi_r_cc_minus_r_dd(b, i, c, d, d_mother, i_mother):
    _, alpha, a_cd_norm = bcdi_parameters(b, i, c, d, d_mother, i_mother)
    return alpha*(1 - a_cd_norm**2)


def observed_r_cc_minus_r_dd(c, c_mother, d, d_mother):
    return corr(c, c_mother) - corr(d, d_mother)


# Prediction minus observation, computed on the same resample (so the sampling noise shared by the two cancels)
def diff_r_cc_bcd(b, c, d, d_mother, c_mother):
    return bcd_a_cycle(b, c, d, d_mother) - corr(c, c_mother)


def diff_r_dd_bcd(b, c, d, d_mother):
    return bcd_a_cycle(b, c, d, d_mother) - corr(d, d_mother)


def diff_r_cc_bcdi(b, i, c, d, d_mother, i_mother, c_mother):
    return bcdi_r_cc(b, i, c, d, d_mother, i_mother) - corr(c, c_mother)


def diff_r_dd_bcdi(b, i, c, d, d_mother, i_mother):
    return bcdi_r_dd(b, i, c, d, d_mother, i_mother) - corr(d, d_mother)


def diff_gap_bcdi(b, i, c, d, d_mother, i_mother, c_mother):
    return bcdi_r_cc_minus_r_dd(b, i, c, d, d_mother, i_mother) - observed_r_cc_minus_r_dd(c, c_mother, d, d_mother)


class Stat(NamedTuple):
    label: str  # legend label
    source: str  # "cells" (all cells) or "mothers" (cells with known mother)
    columns: List[str]  # columns passed to f, in order
    f: Callable


STATS: Dict[str, Stat] = {
    "r_LB_LD": Stat(r"$r(L_B,L_D)$", "cells", [LB, LD], corr),
    "r_LB_LD|LC": Stat(r"$r(L_B,L_D|L_C)$", "cells", [LB, LD, LC], partial_corr),
    "r_LI1_LD": Stat(r"$r(L_{I},L_D)$", "cells", [LI1, LD], corr),
    "r_LI1_LD|LC": Stat(r"$r(L_{I},L_D|L_C)$", "cells", [LI1, LD, LC], partial_corr),
    "r_LB_LB_mother": Stat(r"$r(L_B,L_B^{mother})$", "mothers", [LB, LB_MOTHER], corr),
    "r_LC_LC_mother": Stat(r"$r(L_C,L_C^{mother})$", "mothers", [LC, LC_MOTHER], corr),
    "r_LD_LD_mother": Stat(r"$r(L_D,L_D^{mother})$", "mothers", [LD, LD_MOTHER], corr),
    "r_LC_LC_mother|LB": Stat(r"$r(L_C,L_C^{mother}|L_B)$", "mothers", [LC, LC_MOTHER, LB], partial_corr),
    "r_LC_LC_mother|LB,LI1": Stat(r"$r(L_C,L_C^{mother}|L_B,L_{I})$", "mothers", [LC, LC_MOTHER, LB, LI1],
                                  partial_corr2),
    "slope_LC_LD": Stat(r"slope of $L_D$ on $L_C$", "cells", [LC, LD], slope),
    "pred_r_CC_BCD": Stat("BCD prediction", "mothers", [LB, LC, LD, LD_MOTHER], bcd_a_cycle),
    "pred_r_DD_BCD": Stat("BCD prediction", "mothers", [LB, LC, LD, LD_MOTHER], bcd_a_cycle),
    "pred_r_CC_BCDI": Stat("BCDI prediction", "mothers", BCDI_COLUMNS, bcdi_r_cc),
    "pred_r_DD_BCDI": Stat("BCDI prediction", "mothers", BCDI_COLUMNS, bcdi_r_dd),
    "r_CC_minus_r_DD": Stat(r"observed $r(L_C,L_C^{mother})-r(L_D,L_D^{mother})$", "mothers",
                            [LC, LC_MOTHER, LD, LD_MOTHER], observed_r_cc_minus_r_dd),
    "pred_r_CC_minus_r_DD_BCDI": Stat("BCDI prediction", "mothers", BCDI_COLUMNS, bcdi_r_cc_minus_r_dd),
    "diff_r_CC_BCD": Stat("BCD", "mothers", [LB, LC, LD, LD_MOTHER, LC_MOTHER], diff_r_cc_bcd),
    "diff_r_DD_BCD": Stat("BCD", "mothers", [LB, LC, LD, LD_MOTHER], diff_r_dd_bcd),
    "diff_r_CC_BCDI": Stat("BCDI", "mothers", BCDI_CM_COLUMNS, diff_r_cc_bcdi),
    "diff_r_DD_BCDI": Stat("BCDI", "mothers", BCDI_COLUMNS, diff_r_dd_bcdi),
    "diff_gap_BCDI": Stat("BCDI", "mothers", BCDI_CM_COLUMNS, diff_gap_bcdi),
}
# endregion


# region data
class Data(NamedTuple):
    cells: Dict[str, pd.DataFrame]
    mothers: Dict[str, pd.DataFrame]
    growth_rates: Dict[str, float]


_data_cache = None


def load_data() -> Data:
    """Load all datasets once (the mutants only if INCLUDE_MUTANTS)."""
    global _data_cache
    if _data_cache is None:
        raw = pd.read_excel(DATA_PATH, None)
        cells = {name: rename_df_cols(df) for name, df in raw.items()}
        if INCLUDE_MUTANTS:
            for name, path in MUTANT_FILES.items():
                mutant = from_file(str(path), sep="\t")
                if LC in mutant.columns:  # the mutant files have no fluorescence-based constriction (Ln)
                    cells[name] = mutant

        mothers = {name: add_mother_data(df, filter_missing_mother=True,
                                         mother_columns=[LB, LC, LD] + ([LI1] if LI1 in df.columns else []))
                   for name, df in cells.items()}  # the mutant files have no LI1
        growth_rates = {name: cells[name][GR].mean()*60 for name in mothers}  # over all cells, not only those with a mother
        _data_cache = Data(cells, mothers, growth_rates)
    return _data_cache


# endregion


# region bootstrap
def bootstrap_stat(stat: Stat, n_iter: int = N_ITER, seed: int = SEED) -> Dict[str, np.ndarray]:
    """Bootstrap distribution of one statistic for every dataset that has the required columns."""
    dfs = getattr(load_data(), stat.source)
    distributions = {}
    for name, df in dfs.items():
        if not set(stat.columns) <= set(df.columns):
            continue  # e.g. no LI1 in the mutant files
        arrays = [df[col] for col in stat.columns]
        _, distributions[name] = bootstrap(
            [pd.concat(arrays, axis=1).dropna()[col].to_numpy() for col in stat.columns],
            f=stat.f, n_iter=n_iter, random_state=seed)
    return distributions


def load_results(*stat_names: str, n_iter: int = N_ITER, seed: int = SEED):
    """Nested dict {dataset: {legend label: distribution}} - the input format of plot_interval_groups."""
    per_stat = {s: bootstrap_stat(STATS[s], n_iter, seed) for s in stat_names}
    datasets = [d for d in per_stat[stat_names[0]]
                if all(d in per_stat[s] for s in stat_names)]  # only datasets present in every statistic
    return {d: {STATS[s].label: per_stat[s][d] for s in stat_names} for d in datasets}


# endregion


# region figures
def _interval_figure(stat_names, title, ylabel, filename, reference_line=None, reference_label=None,
                     colors=None):
    results = load_results(*stat_names)
    growth_rates = {d: load_data().growth_rates[d] for d in results}

    fig, ax = plt.subplots(figsize=(8, 5))
    color_cycle = {} if colors is None else {"axes.prop_cycle": plt.cycler(color=colors)}
    with plt.rc_context(color_cycle):  # plot_interval_groups colors the statistics by the rcParams cycle
        plot_interval_groups(results, x_values=growth_rates, point_spacing=0.0, ax=ax)
    if reference_line is not None:
        line = ax.axhline(reference_line, linestyle="--", color="black", linewidth=1, label=reference_label)
        if reference_label is not None:  # add the line to the legend that plot_interval_groups already drew
            entries = [(h, l) for h, l in zip(*ax.get_legend_handles_labels()) if h is not line]
            handles, labels = zip(*entries, (line, reference_label))  # the reference line goes last
            ax.legend(handles, labels)
    ax.set_xlabel(GROWTH_RATE_LABEL)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{filename}.png", dpi=200)
    plt.close(fig)


def fig_1():
    _interval_figure(["r_LB_LD", "r_LB_LD|LC"], "Birth-to-division correlation", "Correlation",
                     "fig_1_LB_LD", reference_line=0.0)


def fig_2():
    _interval_figure(["r_LI1_LD", "r_LI1_LD|LC"], "Initiation-to-division correlation", "Correlation",
                     "fig_2_LI1_LD", reference_line=0.0)


def fig_3():
    _interval_figure(["r_LC_LC_mother","r_LD_LD_mother"], "Mother-daughter correlation", "Correlation",
                     "fig_3_LC_mother", reference_line=0.5)


def fig_4():
    _interval_figure(["r_LC_LC_mother|LB"], "Mother-daughter correlation of $L_C$, conditioned on $L_B$",
                     "Correlation", "fig_4_LC_mother_given_LB", reference_line=0.0)


def fig_5():
    _interval_figure(["slope_LC_LD"], r"Regression coefficient of $L_D$ on $L_C$", "Slope",
                     "fig_5_slope_LC_LD", reference_line=1.0)


def fig_6():
    _interval_figure(["r_LC_LC_mother", "pred_r_CC_BCD", "pred_r_CC_BCDI"],
                     "Constriction-to-constriction correlation: data vs. models", "Correlation",
                     "fig_6_CC_model_vs_data")


def fig_7():
    _interval_figure(["r_LD_LD_mother", "pred_r_DD_BCD", "pred_r_DD_BCDI"],
                     "Division-to-division correlation: data vs. models", "Correlation",
                     "fig_7_DD_model_vs_data")


def fig_8():
    _interval_figure(["r_CC_minus_r_DD", "pred_r_CC_minus_r_DD_BCDI"],
                     r"$r(L_C,L_C^{mother})-r(L_D,L_D^{mother})$: data vs. BCDI", "Correlation difference",
                     "fig_8_CC_minus_DD_model_vs_data", reference_line=0.0, reference_label="BCD prediction")


def fig_9():
    _interval_figure(["diff_r_CC_BCD", "diff_r_CC_BCDI"],
                     "Constriction-to-constriction correlation: predicted - observed", "Predicted - observed",
                     "fig_9_CC_prediction_error", reference_line=0.0)


def fig_10():
    _interval_figure(["diff_r_DD_BCD", "diff_r_DD_BCDI"],
                     "Division-to-division correlation: predicted - observed", "Predicted - observed",
                     "fig_10_DD_prediction_error", reference_line=0.0)


def fig_11():
    _interval_figure(["diff_gap_BCDI"],
                     r"Gap $r(L_C,L_C^{mother})-r(L_D,L_D^{mother})$: predicted - observed", "Predicted - observed",
                     "fig_11_gap_prediction_error", reference_line=0.0)


def fig_12():
    _interval_figure(["r_LB_LB_mother", "r_LC_LC_mother", "r_LD_LD_mother"], "Mother-daughter correlation",
                     "Correlation", "fig_12_LB_LC_LD_mother", reference_line=0.5,
                     colors=["tab:green", "tab:blue", "tab:orange"])


def fig_13():
    _interval_figure(["r_LC_LC_mother|LB,LI1"],
                     "Mother-daughter correlation of $L_C$, conditioned on $L_B$ and $L_I$",
                     "Correlation", "fig_13_LC_mother_given_LB_LI", reference_line=0.0)


FIGURES = {f.__name__: f for f in (fig_1, fig_2, fig_3, fig_4, fig_5, fig_6, fig_7, fig_8, fig_9, fig_10, fig_11,
                                   fig_12, fig_13)}
# endregion


def generate_all(only=None):
    for name, fig in FIGURES.items():
        if only is None or name in only:
            print(f"{name}...")
            fig()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=list(FIGURES), help="figures to generate (default: all)")
    args = parser.parse_args()
    generate_all(args.only)
