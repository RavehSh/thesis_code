"""
Diagnostic tooling for mytools/bayesian_mcmc.py, built on top of its public
API. Kept separate from that module so it stays a lean, faithful port (see
its README) -- these are exploratory checks, not part of the core inference.

Motivation: the Kalman variance recursion inside neg_log_posterior depends on
alpha only through phi^2 = (1-alpha)^2 and alpha*(2-alpha), both symmetric
under alpha <-> 2-alpha. Only the mean recursion breaks that symmetry, via
phi's actual sign -- a signal that's weak whenever SNR is low, lineages are
short, or alpha is itself close to 1 (where phi -> 0). So allowing the full
(0, 2) range can let a random-walk Metropolis chain wander into and get stuck
in a spurious mirror mode near 2 - alpha_true. The two tools below check for
that directly: a sampler-free log-posterior profile over alpha, and a
multi-chain comparison across starting values straddling alpha = 1.
"""

from typing import Dict, Mapping, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from unused.bayesian_inference.bayesian_mcmc import (
    MCMCResult,
    neg_log_posterior,
    parameter_names,
    plot_posterior_box,
    prepare_lineage_arrays,
    run_bayesian_mcmc,
)


def alpha_profile(
    data: pd.DataFrame,
    base_params: Mapping[str, float],
    lineage_col: str = "Lineage",
    generation_col: str = "Generation",
    value_col: str = "size_measurement",
    alpha_grid: Optional[np.ndarray] = None,
    alpha_max: float = 2 - 1e-9,
) -> pd.Series:
    """
    Profile the log posterior over a grid of alpha values, holding every other
    parameter (mu_1..mu_N, sigma_xi, mu_epsilon, sigma_epsilon, sigma_meas)
    fixed at base_params. No MCMC involved -- a direct, sampler-free
    evaluation, so it can't itself get stuck in a mode; a cheap way to check
    for a second bump near 2 - alpha before trusting a full run.

    :param data: tidy long-format DataFrame, as accepted by run_bayesian_mcmc
    :param base_params: values for every parameter except alpha (dict/Series
        keyed by parameter_names -- e.g. the true parameters from a synthetic
        simulation, or a finished run's result.summary["mean"]); alpha itself
        may be present but is overwritten by alpha_grid
    :param alpha_grid: alpha values to evaluate; defaults to 200 points
        spanning (0, alpha_max)
    :param alpha_max: only used for the default alpha_grid's upper end
    :return: pd.Series indexed by the alpha grid values, holding the log
        posterior (higher is better) at each point
    """
    lineage_data = prepare_lineage_arrays(data, lineage_col, generation_col, value_col)
    names = parameter_names(lineage_data.lineage_ids)

    params = pd.Series(base_params).reindex(names)
    missing = params.index[params.isna()].tolist()
    if missing:
        raise ValueError(f"base_params is missing required parameter(s): {missing}")

    if alpha_grid is None:
        alpha_grid = np.linspace(1e-3, alpha_max, 200)

    alpha_pos = names.index("alpha")
    values = params.to_numpy().copy()
    log_posts = np.empty(len(alpha_grid))
    for i, a in enumerate(alpha_grid):
        values[alpha_pos] = a
        log_posts[i] = -neg_log_posterior(values, lineage_data)

    return pd.Series(log_posts, index=alpha_grid, name="log_posterior")


def plot_alpha_profile(profile: pd.Series, true_value: Optional[float] = None, ax=None):
    """
    Line plot of an alpha_profile result. Marks true_value (if given) and its
    mirror 2 - true_value with dashed vertical lines, so a spurious
    mirror-mode bump is easy to spot by eye.

    :param profile: as returned by alpha_profile
    :param true_value: optional reference alpha (e.g. the value used to
        simulate synthetic data)
    :param ax: existing Axes to draw on (a new figure is created if None)
    :return: the Axes drawn on
    """
    if ax is None:
        _, ax = plt.subplots()

    ax.plot(profile.index, profile.to_numpy())
    if true_value is not None:
        ax.axvline(true_value, color="green", linestyle="--", label=f"true alpha = {true_value:.3g}")
        mirror = 2.0 - true_value
        if profile.index.min() <= mirror <= profile.index.max():
            ax.axvline(mirror, color="red", linestyle=":", label=f"mirror (2 - true) = {mirror:.3g}")
        ax.legend()
    ax.set_xlabel("alpha")
    ax.set_ylabel("log posterior")
    return ax


def multi_chain_alpha_check(
    data: pd.DataFrame,
    alpha_inits: Sequence[float] = (0.2, 0.5, 0.8, 1.2, 1.5, 1.8),
    lineage_col: str = "Lineage",
    generation_col: str = "Generation",
    value_col: str = "size_measurement",
    alpha_max: float = 2 - 1e-9,
    seed: int = 1,
    **mcmc_kwargs,
) -> Dict[float, MCMCResult]:
    """
    Run one independent MCMC chain per starting alpha value in alpha_inits
    (same data, distinct seed and initial_params per chain), to check whether
    chains starting on opposite sides of alpha = 1 converge to different
    regions -- a live multimodality check for the alpha <-> 2-alpha mirror
    symmetry described in alpha_profile.

    :param alpha_inits: starting alpha for each chain; include values on both
        sides of 1 to actually test for mirror-mode trapping
    :param mcmc_kwargs: forwarded to run_bayesian_mcmc (e.g. n_iter, burn_in)
    :return: {alpha_init: MCMCResult}, one chain per starting value
    """
    return {
        a0: run_bayesian_mcmc(
            data,
            lineage_col=lineage_col,
            generation_col=generation_col,
            value_col=value_col,
            alpha_max=alpha_max,
            seed=seed + i,
            initial_params={"alpha": a0},
            **mcmc_kwargs,
        )
        for i, a0 in enumerate(alpha_inits)
    }


def plot_multi_chain_alpha(
    results_by_init: Mapping[float, MCMCResult],
    true_value: Optional[float] = None,
    ax=None,
):
    """
    Box plot of the alpha posterior from each chain in multi_chain_alpha_check,
    one box per starting value -- chains landing in visibly different places
    confirm mode-trapping rather than just slow mixing.

    :param results_by_init: as returned by multi_chain_alpha_check
    :param true_value: optional reference alpha, marked on every box
    :param ax: existing Axes to draw on (a new figure is created if None)
    :return: the Axes drawn on
    """
    if ax is None:
        _, ax = plt.subplots()

    inits = sorted(results_by_init)
    for i, a0 in enumerate(inits):
        plot_posterior_box(results_by_init[a0], parameter="alpha", position=i, ax=ax, true_value=true_value)

    ax.set_xticks(range(len(inits)))
    ax.set_xticklabels([f"{a0:.2g}" for a0 in inits])
    ax.set_xlabel("alpha_init")
    ax.set_ylabel("alpha posterior")
    return ax
