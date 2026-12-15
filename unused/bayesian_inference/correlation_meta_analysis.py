"""
Test the linear-cycle-degeneracy prediction Corr(B,B) == Corr(D,D) (and similar X-X vs Y-Y
comparisons) across growth conditions, and check whether any departure from that prediction is
ordered by growth rate/size (the signature of a size-dependent mechanism, e.g. superlinear
measurement noise) rather than a uniform offset.

Pipeline mirrors Notebooks/bootstrapping.ipynb: load a multi-sheet cell-df Excel file (one sheet
per growth condition), attach mother data, bootstrap each stage's mother-daughter correlation per
condition, then pool the stage_a-minus-stage_b difference across conditions.
"""
from itertools import product
from typing import Dict, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm, spearmanr

from mytools.data_reader import GR, LB, LC, LD, add_mother_data, rename_df_cols
from unused.bayesian_inference.extract_linear_lineages import keep_long_linear_lineages
from mytools.statistics import bootstrap

STAGES = (LB, LC, LD)


def load_condition_mother_dfs(path: str, filter_lineages=True) -> Dict[str, pd.DataFrame]:
    """
    Load a multi-sheet cell-df Excel file (one sheet per growth condition) and attach each cell's
    mother's data.
    :param path: path to the multi-sheet xlsx file
    :param filter_lineages: keep only one linear branch per lineage (keep_long_linear_lineages)
    before attaching mother data. Without this, a mother with two tracked daughters contributes
    the same Ld value to two rows, injecting shared-mother structure asymmetrically into any
    X-X vs Y-Y comparison - correct only for descriptive per-cell stats, not for these tests.
    :return: {condition_name: mother_df}
    """
    raw_dfs = pd.read_excel(path, sheet_name=None)
    formatted_dfs = {name: rename_df_cols(df) for name, df in raw_dfs.items()}
    if filter_lineages:
        formatted_dfs = {name: keep_long_linear_lineages(df) for name, df in formatted_dfs.items()}
    return {name: add_mother_data(df, filter_missing_mother=True) for name, df in formatted_dfs.items()}


def bootstrap_stage_statistic(mother_dfs: Dict[str, pd.DataFrame], stat_fn, stages: Sequence[str] = STAGES,
                               n_iter=1000, random_state=None) -> pd.DataFrame:
    """
    Bootstrap an arbitrary two-sample statistic of stage vs stage_mother, per condition & stage.
    :param mother_dfs: {condition_name: mother_df}, as returned by load_condition_mother_dfs
    :param stat_fn: callable(x, y) -> scalar, applied to each bootstrap resample
    :param stages: stage columns to bootstrap (each compared against f"{stage}_mother")
    :param n_iter: bootstrap iterations
    :param random_state: seed or np.random.Generator, forwarded to bootstrap
    :return: a df indexed by condition, with f"{stage}_mean"/f"{stage}_std" columns per stage
    (mean/std of the bootstrap distribution)
    """
    data = {}
    for name, df_mother in mother_dfs.items():
        data[name] = {}
        for stage in stages:
            x, y = df_mother[stage], df_mother[f"{stage}_mother"]
            summary, _ = bootstrap([x, y], f=stat_fn, n_iter=n_iter, random_state=random_state)
            data[name][f"{stage}_mean"] = summary["mean"]
            data[name][f"{stage}_std"] = summary["std"]
    return pd.DataFrame(data).transpose()


def bootstrap_stage_correlations(mother_dfs: Dict[str, pd.DataFrame], stages: Sequence[str] = STAGES,
                                  n_iter=1000, random_state=None) -> pd.DataFrame:
    """Bootstrap Corr(stage, stage_mother) per condition & stage."""
    return bootstrap_stage_statistic(mother_dfs, lambda x, y: np.corrcoef(x, y)[0, 1],
                                      stages, n_iter, random_state)


def bootstrap_stage_regression_slopes(mother_dfs: Dict[str, pd.DataFrame], stages: Sequence[str] = STAGES,
                                       n_iter=1000, random_state=None) -> pd.DataFrame:
    """
    Bootstrap the slope of regressing stage_mother on stage (np.polyfit(stage, stage_mother, deg=1)[0])
    per condition & stage - matches the "Linear-Regression coefficients" cell in
    Notebooks/bootstrapping.ipynb. Not a correlation: unbounded, so pooled_difference_test must be
    called with use_fisher_z=False for this statistic.
    """
    return bootstrap_stage_statistic(mother_dfs, lambda x, y: np.polyfit(x, y, deg=1)[0],
                                      stages, n_iter, random_state)


def fisher_z(r, se_r):
    """Delta-method Fisher-z transform of a correlation estimate and its SE."""
    return np.arctanh(r), se_r / (1 - r**2)


def pooled_difference_test(stats_df: pd.DataFrame, stage_a: str, stage_b: str, use_fisher_z=True) -> dict:
    """
    Inverse-variance-weighted pooled test of "stage_a-correlation equals stage_b-correlation in
    every condition" (e.g. the B-B == D-D linear-cycle-degeneracy prediction).
    :param stats_df: output of bootstrap_stage_correlations
    :param stage_a: first stage (e.g. LB)
    :param stage_b: second stage to subtract (e.g. LD)
    :param use_fisher_z: fit on the Fisher-z scale (recommended - better-behaved near correlation
    boundaries) instead of raw r
    :return: dict with per-condition delta/se/weights (pd.Series, index=condition), the pooled
    estimate/SE/Z, Cochran's Q (heterogeneity), and the joint chi-square test of "delta=0 in every
    condition" (joint_stat = Q + Z**2, df=n_conditions) - the test that matches the theoretical
    claim, since Q and Z alone only test a shared average, not exact equality everywhere.
    Caveat: se treats the two bootstrap estimates as independent per condition, which likely
    understates precision (both come from the same lineages; no paired/joint resample available
    from stats_df alone) - so p-values here are, if anything, conservative.
    """
    r_a, se_a = stats_df[f"{stage_a}_mean"], stats_df[f"{stage_a}_std"]
    r_b, se_b = stats_df[f"{stage_b}_mean"], stats_df[f"{stage_b}_std"]

    if use_fisher_z:
        if (r_a.abs() >= 1).any() or (r_b.abs() >= 1).any():
            raise ValueError("use_fisher_z requires a correlation-scale statistic (|r|<1) - got a "
                              "value outside that range; pass use_fisher_z=False for e.g. regression "
                              "slopes or other unbounded statistics.")
        r_a, se_a = fisher_z(r_a, se_a)
        r_b, se_b = fisher_z(r_b, se_b)

    delta = r_a - r_b
    se = np.sqrt(se_a**2 + se_b**2)
    weights = 1 / se**2

    delta_pooled = (delta * weights).sum() / weights.sum()
    se_pooled = np.sqrt(1 / weights.sum())
    z_pooled = delta_pooled / se_pooled

    q = (weights * (delta - delta_pooled)**2).sum()
    joint_stat = (weights * delta**2).sum()  # = q + z_pooled**2
    n = len(delta)

    return {
        "delta": delta, "se": se, "weights": weights,
        "delta_pooled": delta_pooled, "se_pooled": se_pooled, "z_pooled": z_pooled,
        "p_pooled": 2*(1 - norm.cdf(abs(z_pooled))),
        "q": q, "p_heterogeneity": chi2.sf(q, n - 1),
        "joint_stat": joint_stat, "p_joint": chi2.sf(joint_stat, n),
    }


def exact_sign_flip_p(delta: pd.Series, weights: pd.Series) -> float:
    """
    Exact (assumption-free) two-sided p-value for the pooled estimate, by enumerating all 2**n
    sign-flip patterns of delta. Only tractable for small n (e.g. n=9 conditions -> 512 patterns).
    """
    delta_vals, weight_vals = delta.values, weights.values
    obs = abs((delta_vals*weight_vals).sum() / weight_vals.sum())
    null = [abs((delta_vals*np.array(signs)*weight_vals).sum() / weight_vals.sum())
            for signs in product([-1, 1], repeat=len(delta_vals))]
    return float(np.mean(np.array(null) >= obs))


def rank_order_test(delta: pd.Series, ordering: pd.Series) -> Tuple[float, float, pd.DataFrame]:
    """
    Spearman rank correlation between delta and an ordering variable (e.g. mean growth rate) - the
    discriminating test for a size/growth-rate-dependent mechanism (e.g. superlinear measurement
    noise whose effect flips sign at some size threshold).
    Note: with few conditions this test has low power (e.g. n=9 needs |rho|~0.68 for p<0.05) -
    inspect the returned sorted table directly rather than relying on the p-value alone.
    :return: (rho, p_value, table of ordering & delta side by side, sorted by ordering)
    """
    rho, p = spearmanr(ordering, delta)
    table = pd.DataFrame({"ordering": ordering, "delta": delta}).sort_values("ordering")
    return rho, p, table


def leave_one_out_rank_order(delta: pd.Series, ordering: pd.Series) -> pd.DataFrame:
    """
    Leave-one-out sensitivity check for rank_order_test: with as few as 9 conditions, a single point
    can drive an apparently strong rank correlation. Recompute rho/p dropping each condition once, so
    a result isn't reported before checking it survives every single omission.
    """
    rows = []
    for name in delta.index:
        rho, p = spearmanr(ordering.drop(name), delta.drop(name))
        rows.append({"dropped": name, "rho": rho, "p": p})
    return pd.DataFrame(rows).set_index("dropped")


def plot_forest(delta: pd.Series, se: pd.Series, delta_pooled: float, se_pooled: float, xlabel: str):
    """Forest plot: per-condition delta +- se, with the pooled estimate shown separately below."""
    fig, ax = plt.subplots(figsize=(6, 5))
    y = np.arange(len(delta))
    ax.errorbar(delta, y, xerr=se, fmt="o", capsize=3, label="per-condition")
    ax.axvline(0, color="gray", linestyle="--")
    ax.errorbar([delta_pooled], [-1], xerr=[se_pooled], fmt="D", color="red", capsize=3, label="pooled")
    ax.set_yticks(list(y) + [-1])
    ax.set_yticklabels(list(delta.index) + ["pooled"])
    ax.set_xlabel(xlabel)
    ax.legend()
    fig.tight_layout()
    return fig


def run_bb_dd_report(path="data/Jaan_9Exp.xlsx", n_iter=1000, random_state=None,
                      statistic="correlation") -> dict:
    """
    End-to-end run of the B-B vs D-D analysis: load data, bootstrap the chosen per-stage statistic,
    pool the stage_a-minus-stage_b difference, run the exact sign-flip test, and rank-order delta
    against mean growth rate per condition.
    :param statistic: "correlation" (Pearson r - also reports a Fisher-z pooling, the recommended
    scale) or "slope" (regression slope of stage_mother on stage, matching the notebook's
    "Linear-Regression coefficients" cell - raw scale only, Fisher-z is invalid for a slope)
    :return: dict with stats_df, "raw" (and "fisher_z" if statistic=="correlation")
    pooled_difference_test results, sign_flip_p, and the (rho, p, table) rank-order result -
    the fisher_z result is used as primary when available, else raw
    """
    if statistic not in ("correlation", "slope"):
        raise ValueError(f"statistic must be 'correlation' or 'slope', got {statistic!r}")

    mother_dfs = load_condition_mother_dfs(path)
    bootstrap_fn = bootstrap_stage_correlations if statistic == "correlation" else bootstrap_stage_regression_slopes
    stats_df = bootstrap_fn(mother_dfs, n_iter=n_iter, random_state=random_state)

    result = {"stats_df": stats_df, "raw": pooled_difference_test(stats_df, LB, LD, use_fisher_z=False)}
    if statistic == "correlation":
        result["fisher_z"] = pooled_difference_test(stats_df, LB, LD, use_fisher_z=True)
    primary = result.get("fisher_z", result["raw"])

    result["sign_flip_p"] = exact_sign_flip_p(primary["delta"], primary["weights"])

    mean_growth_rate = pd.Series({name: df[GR].mean() for name, df in mother_dfs.items()})
    rho, p_rank, rank_table = rank_order_test(primary["delta"], mean_growth_rate)
    result["rank_rho"], result["rank_p"], result["rank_table"] = rho, p_rank, rank_table
    result["rank_leave_one_out"] = leave_one_out_rank_order(primary["delta"], mean_growth_rate)

    return result


if __name__ == "__main__":
    import sys

    statistic = sys.argv[1] if len(sys.argv) > 1 else "correlation"
    report = run_bb_dd_report(statistic=statistic)

    print(f"Statistic: {statistic}")
    print("Bootstrap stats per condition:")
    print(report["stats_df"])
    print()

    scales = [("raw", report["raw"])]
    if "fisher_z" in report:
        scales.append(("Fisher-z", report["fisher_z"]))
    for scale, result in scales:
        print(f"--- {scale} scale ---")
        print(f"Pooled B-B minus D-D: {result['delta_pooled']:.4f} +/- {result['se_pooled']:.4f}, "
              f"Z={result['z_pooled']:.2f}, p={result['p_pooled']:.4f}")
        print(f"Heterogeneity: Q={result['q']:.2f} (df={len(result['delta'])-1}), "
              f"p={result['p_heterogeneity']:.4f}")
        print(f"Joint test (delta=0 in every condition): stat={result['joint_stat']:.2f} "
              f"(df={len(result['delta'])}), p={result['p_joint']:.4f}")
        print()

    print(f"Exact sign-flip p (primary scale): {report['sign_flip_p']:.4f}")
    print()

    print(f"Rank-order test: Spearman rho(mean growth rate, delta) = {report['rank_rho']:.2f}, "
          f"p = {report['rank_p']:.4f}")
    print(report["rank_table"])
    print()
    print("Leave-one-out sensitivity:")
    print(report["rank_leave_one_out"])

    primary = report.get("fisher_z", report["raw"])
    fig = plot_forest(primary["delta"], primary["se"], primary["delta_pooled"], primary["se_pooled"],
                       xlabel=f"B-B minus D-D {statistic}" + (" (Fisher-z scale)" if "fisher_z" in report else ""))
    fig.savefig("out/bb_dd_forest_plot.png", dpi=150)
    print("Saved forest plot to out/bb_dd_forest_plot.png")
