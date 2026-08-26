from typing import Tuple

import matplotlib.pyplot as plt
import pandas as pd

from mytools.data_reader import INDEX, MOTHER_INDEX, LB, LD
from mytools.statistics import linear_regression_coefficients

# Note: the residual computed here is an UPPER BOUND on measurement noise, not a pure estimate --
# division timing is quantized to the frame grid, so the growth interval between a mother's Ld frame
# and a daughter's Lb frame varies pair-to-pair by up to one frame (~mu*dt/sqrt(12) relative scatter).

LD_MOTHER = f"{LD}_mother"
LB_A, LB_B = f"{LB}_a", f"{LB}_b"
LB_SUM = f"{LB}_sum"
ASYMMETRY = "asymmetry"
RESIDUAL = "residual"
REL_DIFF = "rel_diff"


def find_daughter_pairs(df: pd.DataFrame, index_column=INDEX, mother_column=MOTHER_INDEX) -> pd.DataFrame:
    """
    Find mothers with exactly two tracked daughters, and pair each with the mother's own division size.
    :param df: a cell-df (as produced by data_reader.from_file), must contain index_column, mother_column,
    LB and LD columns
    :param index_column: column holding cell index
    :param mother_column: column holding mother cell index
    :return: one row per mother with two tracked daughters, columns: mother_column, LD_MOTHER (mother's own
    Ld), LB_A/LB_B (each daughter's Lb), LB_SUM (LB_A+LB_B), ASYMMETRY (|LB_A-LB_B|/LB_SUM)
    """
    if not df[index_column].is_unique:
        raise ValueError(f"{index_column} must be unique - a non-unique index makes the mother self-merge "
                          f"below silently many-to-many.")

    mother_ld = df[[index_column, LD]].rename(columns={index_column: mother_column, LD: LD_MOTHER})
    merged = df.merge(mother_ld, how="left", on=mother_column)
    merged = merged.dropna(subset=[LB, LD_MOTHER])

    daughter_groups = merged.groupby(mother_column).filter(lambda g: len(g) == 2).groupby(mother_column)

    pairs = daughter_groups.agg(**{
        LD_MOTHER: (LD_MOTHER, "first"),
        LB_A: (LB, "first"),
        LB_B: (LB, "last"),
    })
    pairs[LB_SUM] = pairs[LB_A] + pairs[LB_B]
    pairs[ASYMMETRY] = (pairs[LB_A] - pairs[LB_B]).abs() / pairs[LB_SUM]

    return pairs.reset_index()


def summarize_conservation(pairs_df: pd.DataFrame, mother_ld_col=LD_MOTHER, lb_sum_col=LB_SUM) -> \
        Tuple[dict, pd.DataFrame]:
    """
    Fit Lb_sum ~ Ld_mother and summarize how well division size is conserved.
    :param pairs_df: output of find_daughter_pairs
    :param mother_ld_col: column holding the mother's own Ld
    :param lb_sum_col: column holding the summed daughter Lb
    :return: (summary, annotated_pairs_df) - summary is a dict with n_pairs, the fitted slope/intercept,
    residual_std (the fit-residual SD - the clean measurement-noise estimate to carry forward, see module
    note on why it's an upper bound), and rel_diff mean/median/std (naive (Lb_sum-Ld_mother)/Ld_mother,
    for reference); annotated_pairs_df is pairs_df with RESIDUAL and REL_DIFF columns added, e.g. for
    sorting out the worst-conserved pairs
    """
    slope, intercept = linear_regression_coefficients(pairs_df[mother_ld_col], pairs_df[lb_sum_col])

    annotated = pairs_df.copy()
    annotated[RESIDUAL] = annotated[lb_sum_col] - (slope * annotated[mother_ld_col] + intercept)
    annotated[REL_DIFF] = (annotated[lb_sum_col] - annotated[mother_ld_col]) / annotated[mother_ld_col]

    summary = {
        "n_pairs": len(annotated),
        "slope": slope,
        "intercept": intercept,
        "residual_std": annotated[RESIDUAL].std(),
        "rel_diff_mean": annotated[REL_DIFF].mean(),
        "rel_diff_median": annotated[REL_DIFF].median(),
        "rel_diff_std": annotated[REL_DIFF].std(),
    }
    return summary, annotated


def plot_conservation(summary: dict, annotated_pairs_df: pd.DataFrame, mother_ld_col=LD_MOTHER,
                       lb_sum_col=LB_SUM):
    """
    Plot Ld_mother vs. Lb_sum (with fit and y=x reference) alongside a histogram of the relative
    conservation error, for a visual conservation-of-size check.
    :param summary: summary dict from summarize_conservation
    :param annotated_pairs_df: annotated_pairs_df from summarize_conservation
    :param mother_ld_col: column holding the mother's own Ld
    :param lb_sum_col: column holding the summed daughter Lb
    :return: the created Figure
    """
    fig, (ax_scatter, ax_hist) = plt.subplots(1, 2, figsize=(10, 4))

    x, y = annotated_pairs_df[mother_ld_col], annotated_pairs_df[lb_sum_col]
    ax_scatter.scatter(x, y, s=10, alpha=0.5)
    lims = [min(x.min(), y.min()), max(x.max(), y.max())]
    ax_scatter.plot(lims, lims, "k--", label="y = x")
    ax_scatter.plot(lims, [summary["slope"]*v + summary["intercept"] for v in lims], "r-", label="fit")
    ax_scatter.set_xlabel(mother_ld_col)
    ax_scatter.set_ylabel(lb_sum_col)
    ax_scatter.legend()
    ax_scatter.set_title("Division size conservation")

    ax_hist.hist(annotated_pairs_df[REL_DIFF], bins=30)
    ax_hist.set_xlabel(f"({lb_sum_col} - {mother_ld_col}) / {mother_ld_col}")
    ax_hist.set_title("Relative conservation error")

    fig.tight_layout()
    return fig
