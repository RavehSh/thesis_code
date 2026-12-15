"""
Bayesian inference of the AR(1) cell-size regulation model described in
Biswas, Sheinman & Amir, "Bayesian Inference of Cell Size Regulation Strategy"
(see Appendix D for the derivations referenced throughout this file).

Python/numpy/pandas port of the original Rcpp implementation
(bayesian_mcmc.cpp / bayesian_mcmc_cpp).

Model recap (paper Eqs. 1-3, D.1-D.4):
    size_{l,t} = (1 - alpha) * size_{l,t-1} + alpha * mu_l + xi_{l,t}
    xi_{l,t}   ~ N(0, sigma_xi^2)                  -- intrinsic (within-lineage) noise
    mu_l       ~ N(mu_epsilon, sigma_epsilon^2)    -- extrinsic (lineage-to-lineage) noise
    observed_{l,t} = size_{l,t} + eta_{l,t}, eta ~ N(0, sigma_meas^2)  -- measurement noise

The measurement axis is intentionally generic ("size_measurement"), not
birth-size-specific: the same AR(1) logic applies to any consistently defined
per-cell-cycle-event measurement (birth size, constriction size, division
size, ...) -- point `value_col` at whichever transition you want to test.

Inference is a random-walk Metropolis MCMC over
    theta = (mu_1, ..., mu_N, sigma_xi, alpha, mu_epsilon, sigma_epsilon, sigma_meas)
following Appendix D.4-D.5.
"""

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numba import njit

ArrayLike = Union[Sequence[float], Mapping[str, float], pd.Series]

_INVALID_PARAMS_PENALTY = 1e300  # returned by neg_log_posterior for out-of-domain parameters
_TINY = 1e-9                     # keeps strictly-positive/bounded parameters off their limits
_VARIANCE_FLOOR = 1e-15          # numerical floor for Kalman-filter variances (avoids div-by-zero)


@dataclass
class LineageData:
    """Ragged per-lineage size measurements, packed into a rectangular array for vectorized use."""

    padded_values: np.ndarray    # shape (n_lineages, max_length); NaN past each lineage's own length
    valid_mask: np.ndarray       # same shape; True where padded_values holds a real observation
    lineage_lengths: np.ndarray  # shape (n_lineages,); number of real observations per lineage
    lineage_ids: list            # original lineage identifiers, in row order


@dataclass
class MCMCResult:
    """Posterior samples and summaries returned by run_bayesian_mcmc."""

    samples: pd.DataFrame     # one row per kept MCMC draw, one column per model parameter
    log_posterior: pd.Series  # log posterior density of each kept draw
    summary: pd.DataFrame     # per-parameter mean/std/min/2.5%/50%/97.5%/max
    diagnostics: dict         # acceptance_rate, final_step_sizes, lower_bounds, upper_bounds, initial_params


def parameter_names(lineage_ids: Sequence) -> list:
    """Names of the D = N + 5 model parameters, in the fixed order used throughout this module."""
    return [f"mu_{lineage_id}" for lineage_id in lineage_ids] + [
        "sigma_xi", "alpha", "mu_epsilon", "sigma_epsilon", "sigma_meas",
    ]


def prepare_lineage_arrays(
    data: pd.DataFrame,
    lineage_col: str = "lineage_id",
    generation_col: str = "generation",
    value_col: str = "size_measurement",
) -> LineageData:
    """
    Convert a tidy long-format DataFrame (one row per cell-cycle event) into the
    padded array representation used by the MCMC sampler.

    `generation_col` only needs to define the within-lineage ORDER of events --
    it does not need to be an actual generation number -- so this same function
    works unchanged for birth-to-birth, constriction-to-constriction,
    division-to-division, etc. sequences, whichever `value_col` holds.

    Missing measurements should simply be absent rows; no zero/NaN padding
    sentinel is needed in the input (unlike the original C++'s `zeroIsPadding`).
    """
    usable = data.dropna(subset=[value_col]).sort_values([lineage_col, generation_col])
    grouped = usable.groupby(lineage_col, sort=True)[value_col]

    lineage_ids = list(grouped.groups.keys())
    sequences = [values.to_numpy(dtype=float) for _, values in grouped]
    lineage_lengths = np.array([len(seq) for seq in sequences])

    empty_lineages = [lid for lid, n in zip(lineage_ids, lineage_lengths) if n == 0]
    if empty_lineages:
        raise ValueError(f"Lineage(s) {empty_lineages} have no usable '{value_col}' observations.")

    n_lineages = len(sequences)
    max_length = int(lineage_lengths.max())

    padded_values = np.full((n_lineages, max_length), np.nan)
    for row, seq in enumerate(sequences):
        padded_values[row, : len(seq)] = seq
    valid_mask = ~np.isnan(padded_values)

    return LineageData(padded_values, valid_mask, lineage_lengths, lineage_ids)


@njit(cache=True)
def _neg_log_likelihood_loop(
    padded_values: np.ndarray,
    valid_mask: np.ndarray,
    lineage_means: np.ndarray,
    phi: float,
    process_var: float,
    measurement_var: float,
    predictive_var: float,
) -> float:
    """
    The time-step Kalman recursion at the heart of neg_log_posterior (Eq.
    D.14-D.23), JIT-compiled with numba. Algebraically identical to that
    function's inner loop -- kept in raw numpy arrays/scalars (no pandas or
    LineageData) since numba's nopython mode can't compile those directly.

    Numba win here specifically: with many lineages, the per-step numpy calls
    (np.log, np.where, ...) are already amortized across a large array, so
    plain numpy is fine. With few lineages and many time steps (the
    problematic case -- see mytools/bayesian_mcmc_py_README.md), those same
    calls' fixed Python/numpy dispatch overhead dominates, since there's
    almost no real array work to amortize it against. Compiling the loop
    removes that overhead entirely, so cost scales with actual arithmetic,
    not with how many separate numpy calls the loop makes.
    """
    predictive_mean = lineage_means.copy()  # a_{l,1|0} = mu_l (Eq. D.17), one value per lineage
    neg_log_likelihood = 0.0

    for step in range(padded_values.shape[1]):
        still_active = valid_mask[:, step]
        if not np.any(still_active):
            continue
        observed = padded_values[:, step]

        innovation_var = predictive_var + measurement_var  # S, Eq. D.15 (shared across lineages)
        if innovation_var <= 0 or not np.isfinite(innovation_var):
            return _INVALID_PARAMS_PENALTY

        innovation = observed - predictive_mean  # nu, per lineage
        # np.where (not a bool-mask multiply) -- padded_values is NaN for lineages already
        # finished this step, and 0 * NaN is NaN, not 0, which would silently poison the sum
        # whenever lineages have unequal lengths.
        step_term = 0.5 * np.log(2.0 * np.pi * innovation_var) + 0.5 * innovation ** 2 / innovation_var
        neg_log_likelihood += np.sum(
            np.where(still_active, step_term, 0.0)
        )  # Eq. D.14/D.23 negative log density, counted only where a real observation exists this step

        kalman_gain = predictive_var / innovation_var  # K, Eq. D.18 (shared across lineages)
        filtered_mean = predictive_mean + kalman_gain * innovation  # m, Eq. D.19, per lineage
        filtered_var = max((1.0 - kalman_gain) * predictive_var, _VARIANCE_FLOOR)  # C, Eq. D.20

        # Only advance lineages that had a real observation this step; finished
        # lineages keep their last state (irrelevant, since still_active stays
        # False for them from here on).
        predictive_mean = np.where(
            still_active, lineage_means + phi * (filtered_mean - lineage_means), predictive_mean
        )  # Eq. D.21
        predictive_var = max(phi ** 2 * filtered_var + process_var, _VARIANCE_FLOOR)  # Eq. D.22

    return neg_log_likelihood


def neg_log_posterior(params: np.ndarray, lineage_data: LineageData) -> float:
    """
    Negative log posterior density (up to an additive constant) of `params`
    given `lineage_data`: the pooled Kalman-filter likelihood (Eq. D.14/D.23-D.24)
    plus the Gaussian prior on lineage means (Eq. D.26). Exposed as a
    standalone function so it can be reused directly by other tools later
    (e.g. a MAP optimizer via scipy.optimize.minimize).

    Vectorization note: the Kalman gain/variance recursion (predictive_var,
    kalman_gain, innovation_var, filtered_var) depends only on the shared
    hyperparameters (alpha, sigma_xi, sigma_meas) and how many steps have
    elapsed -- never on a lineage's own mean or data -- so it is identical
    across all lineages at a given step. This lets every lineage's predictive
    mean update at once with numpy, instead of looping over lineages the way
    the original C++ does. That per-step recursion is delegated to
    _neg_log_likelihood_loop, numba-compiled since the time-step loop itself
    can't be vectorized away (each step depends on the previous one).
    """
    n_lineages = lineage_data.padded_values.shape[0]
    lineage_means = params[:n_lineages]
    sigma_xi, alpha, mu_epsilon, sigma_epsilon, sigma_meas = params[n_lineages : n_lineages + 5]

    if not np.all(np.isfinite(params)):
        return _INVALID_PARAMS_PENALTY
    if sigma_xi <= 0 or sigma_epsilon <= 0 or sigma_meas <= 0:
        return _INVALID_PARAMS_PENALTY
    if alpha <= 0 or alpha >= 2:
        return _INVALID_PARAMS_PENALTY

    phi = 1.0 - alpha                  # AR(1) coefficient
    process_var = sigma_xi ** 2        # Q
    measurement_var = sigma_meas ** 2  # R

    stationarity_denom = alpha * (2.0 - alpha)
    if stationarity_denom <= 0 or not np.isfinite(stationarity_denom):
        return _INVALID_PARAMS_PENALTY
    predictive_var = process_var / stationarity_denom  # P: stationary init (Eq. D.16), same for every lineage
    if not np.isfinite(predictive_var) or predictive_var <= 0:
        return _INVALID_PARAMS_PENALTY

    neg_log_likelihood = _neg_log_likelihood_loop(
        lineage_data.padded_values, lineage_data.valid_mask, lineage_means,
        phi, process_var, measurement_var, predictive_var,
    )
    if neg_log_likelihood == _INVALID_PARAMS_PENALTY:
        return _INVALID_PARAMS_PENALTY

    # Gaussian prior on lineage means, Eq. D.26 (additive normalization constant dropped, as in the original)
    neg_log_prior = n_lineages * np.log(sigma_epsilon) + 0.5 * np.sum(
        (lineage_means - mu_epsilon) ** 2
    ) / sigma_epsilon ** 2

    result = neg_log_likelihood + neg_log_prior
    return result if np.isfinite(result) else _INVALID_PARAMS_PENALTY


def _default_parameter_setup(lineage_data: LineageData, alpha_max: float):
    """
    Data-driven starting values and box constraints for theta.

    NOTE: none of the numeric choices in this function are derived in the
    paper -- they are practical heuristics carried over from the original
    C++ implementation (data-range-based bounds, 0.5x/10x pooled-SD scaling,
    alpha initialized at the adder value). Override any of them via
    run_bayesian_mcmc(lower_bounds=..., upper_bounds=..., initial_params=...)
    if different choices are needed.
    """
    all_values = lineage_data.padded_values[lineage_data.valid_mask]
    pooled_mean = all_values.mean()
    pooled_std = all_values.std(ddof=1) if all_values.size > 1 else 0.0
    if not np.isfinite(pooled_std) or pooled_std <= 0:
        pooled_std = max(1e-6, 0.1 * max(1.0, abs(pooled_mean)))  # heuristic fallback

    n_lineages = lineage_data.padded_values.shape[0]
    lineage_means = np.array(
        [
            lineage_data.padded_values[row, lineage_data.valid_mask[row]].mean()
            for row in range(n_lineages)
        ]
    )

    if n_lineages > 1:
        mu_epsilon_init = lineage_means.mean()
        sigma_epsilon_init = lineage_means.std(ddof=1)
    else:
        mu_epsilon_init = lineage_means[0]
        sigma_epsilon_init = np.nan
    if not np.isfinite(sigma_epsilon_init) or sigma_epsilon_init <= 0:
        sigma_epsilon_init = max(1e-6, 0.5 * pooled_std)  # heuristic fallback

    sigma_xi_init = max(1e-6, 0.5 * pooled_std)    # heuristic
    sigma_meas_init = max(1e-6, 0.5 * pooled_std)  # heuristic
    alpha_init = 0.5                               # heuristic: start at the adder value

    data_min, data_max = all_values.min(), all_values.max()
    span = max(pooled_std, (data_max - data_min) / 4.0)  # heuristic
    if not np.isfinite(span) or span <= 0:
        span = max(1e-3, abs(pooled_mean))

    lower_mu = max(_TINY, data_min - 3.0 * span)  # heuristic
    upper_mu = data_max + 3.0 * span              # heuristic
    if upper_mu <= lower_mu:
        upper_mu = lower_mu + max(1.0, abs(lower_mu))

    lower_sigma = _TINY
    upper_sigma = max(10.0 * pooled_std, 10.0 * _TINY)  # heuristic

    alpha_max_effective = min(alpha_max, 2.0 - _TINY)
    if alpha_max_effective <= _TINY:
        raise ValueError("alpha_max must be strictly between 0 and 2.")

    names = parameter_names(lineage_data.lineage_ids)
    mu_names = names[:n_lineages]

    lower = pd.Series(0.0, index=names)
    upper = pd.Series(0.0, index=names)
    initial = pd.Series(0.0, index=names)

    lower[mu_names] = lower_mu
    upper[mu_names] = upper_mu
    initial[mu_names] = lineage_means

    hyperparam_names = ["sigma_xi", "alpha", "mu_epsilon", "sigma_epsilon", "sigma_meas"]
    lower[hyperparam_names] = [lower_sigma, _TINY, lower_mu, lower_sigma, lower_sigma]
    upper[hyperparam_names] = [upper_sigma, alpha_max_effective, upper_mu, upper_sigma, upper_sigma]
    initial[hyperparam_names] = [sigma_xi_init, alpha_init, mu_epsilon_init, sigma_epsilon_init, sigma_meas_init]

    return lower, upper, initial


def _apply_overrides(default: pd.Series, overrides: Optional[ArrayLike]) -> pd.Series:
    """Merge user-supplied per-parameter overrides (dict/Series; partial is fine) into `default`."""
    if overrides is None:
        return default.copy()
    merged = default.copy()
    merged.update(pd.Series(overrides))
    return merged


def _propose(current: np.ndarray, step_sizes: np.ndarray, lower: np.ndarray, upper: np.ndarray, rng) -> np.ndarray:
    """
    Random-walk proposal: each coordinate is perturbed by an independent
    Gaussian step, resampled until inside [lower, upper] (Eq. D.28). Only the
    still-out-of-bounds coordinates are redrawn on each pass.
    """
    proposal = current + step_sizes * rng.normal(size=current.shape)
    out_of_bounds = (proposal < lower) | (proposal > upper)
    while np.any(out_of_bounds):
        redraw = current + step_sizes * rng.normal(size=current.shape)
        proposal = np.where(out_of_bounds, redraw, proposal)
        out_of_bounds = (proposal < lower) | (proposal > upper)
    return proposal


def run_bayesian_mcmc(
    data: pd.DataFrame,
    lineage_col: str = "Lineage",
    generation_col: str = "Generation",
    value_col: str = "size_measurement",
    n_iter: int = 60_000,
    burn_in: int = 20_000,
    thin: int = 10,
    seed: int = 1,
    adapt_every: int = 50,
    target_accept: float = 0.30,
    verbose: bool = True,
    print_every: int = 5_000,
    alpha_max: float = 1.0 - 1e-9,
    lower_bounds: Optional[ArrayLike] = None,
    upper_bounds: Optional[ArrayLike] = None,
    initial_params: Optional[ArrayLike] = None,
    step_sizes: Optional[ArrayLike] = None,
) -> MCMCResult:
    """
    Random-walk Metropolis MCMC sampler for the cell-size AR(1) regulation
    model (paper Sec. 3-4.2, Appendix D). Python/numpy/pandas port of
    bayesian_mcmc_cpp.

    Parameters
    ----------
    data : tidy long-format DataFrame, one row per cell-cycle event, with
        columns `lineage_col`, `generation_col` (defines within-lineage order
        only -- need not be an actual generation index) and `value_col` (the
        per-event size measurement: birth size, constriction size, division
        size, ... whichever transition is being tested).
    alpha_max : upper bound on alpha. Defaults to just under 1, i.e. the
        sizer/adder/timer range -- NOT the full (0, 2) mixed-strategy range
        the model formally allows. Pass e.g. 2 - 1e-9 to also allow overshoot
        (alpha > 1) strategies.
    lower_bounds, upper_bounds, initial_params, step_sizes : optional partial
        overrides (dict or pandas Series keyed by parameter name -- see
        `parameter_names`) on top of the data-driven defaults from
        `_default_parameter_setup`.

    Returns
    -------
    MCMCResult with `.samples` (posterior draws), `.log_posterior`,
    `.summary` (mean/std/min/2.5%/50%/97.5%/max per parameter -- the
    credible intervals reported in the paper, e.g.
    `result.summary.loc["alpha"]`), and `.diagnostics`.
    """
    if n_iter <= 0:
        raise ValueError("n_iter must be positive.")
    if thin <= 0:
        raise ValueError("thin must be positive.")
    if adapt_every <= 0:
        raise ValueError("adapt_every must be positive.")

    n_keep = (n_iter - burn_in) // thin
    if n_keep <= 0:
        raise ValueError("Need (n_iter - burn_in) // thin >= 1.")

    lineage_data = prepare_lineage_arrays(data, lineage_col, generation_col, value_col)
    names = parameter_names(lineage_data.lineage_ids)
    n_params = len(names)

    default_lower, default_upper, default_initial = _default_parameter_setup(lineage_data, alpha_max)
    lower = _apply_overrides(default_lower, lower_bounds).to_numpy()
    upper = _apply_overrides(default_upper, upper_bounds).to_numpy()
    initial = _apply_overrides(default_initial, initial_params)

    # keep the initial point strictly inside its bounds (matches the original's float-safety clamp)
    tiny_gap = 1e-12 * (upper - lower)
    initial = initial.clip(
        lower=pd.Series(lower + tiny_gap, index=names),
        upper=pd.Series(upper - tiny_gap, index=names),
    ).to_numpy()

    default_step_sizes = pd.Series(
        np.where((upper - lower) > 0, 0.05 * (upper - lower), 0.01), index=names
    )  # heuristic: 5% of parameter range
    steps = _apply_overrides(default_step_sizes, step_sizes).to_numpy()

    rng = np.random.default_rng(seed)
    current = initial.copy()
    current_log_post = -neg_log_posterior(current, lineage_data)

    samples = np.empty((n_keep, n_params))
    log_post_samples = np.empty(n_keep)
    keep_index = 0
    n_accepted_total = 0
    n_accepted_since_adapt = 0

    for iteration in range(1, n_iter + 1):
        proposal = _propose(current, steps, lower, upper, rng)
        proposal_log_post = -neg_log_posterior(proposal, lineage_data)

        if np.log(rng.uniform()) < (proposal_log_post - current_log_post):
            current, current_log_post = proposal, proposal_log_post
            n_accepted_total += 1
            n_accepted_since_adapt += 1

        # Step-size adaptation during burn-in only. This whole scheme (Robbins-
        # Monro-style tuning of the random-walk scale toward `target_accept`) is
        # a code/engineering addition, not part of the paper's stated method
        # (Appendix D.5 describes a plain fixed-step random-walk Metropolis).
        # Stopping adaptation before sampling begins keeps the retained draws a
        # valid fixed-proposal MH chain.
        if iteration <= burn_in and iteration % adapt_every == 0:
            acceptance_rate = n_accepted_since_adapt / adapt_every
            steps = steps * np.exp(acceptance_rate - target_accept)
            steps = np.clip(steps, 1e-12, 0.5 * (upper - lower))
            n_accepted_since_adapt = 0

        if iteration > burn_in and (iteration - burn_in) % thin == 0:
            samples[keep_index] = current
            log_post_samples[keep_index] = current_log_post
            keep_index += 1

        if verbose and iteration % print_every == 0:
            print(
                f"iter {iteration}/{n_iter}, kept {keep_index}/{n_keep}, "
                f"acceptance rate so far = {n_accepted_total / iteration:.3f}"
            )

    samples_df = pd.DataFrame(samples, columns=names)
    log_post_series = pd.Series(log_post_samples, name="log_posterior")
    summary = samples_df.describe(percentiles=[0.025, 0.5, 0.975]).T.drop(columns="count")

    diagnostics = {
        "acceptance_rate": n_accepted_total / n_iter,
        "final_step_sizes": pd.Series(steps, index=names),
        "lower_bounds": pd.Series(lower, index=names),
        "upper_bounds": pd.Series(upper, index=names),
        "initial_params": pd.Series(initial, index=names),
    }

    return MCMCResult(samples=samples_df, log_posterior=log_post_series, summary=summary, diagnostics=diagnostics)


def plot_posterior_box(
    result: MCMCResult,
    parameter: str = "alpha",
    position: float = 0,
    width: float = 0.6,
    ax=None,
    true_value: Optional[float] = None,
    color: Optional[str] = None,
    label: Optional[str] = None,
    show_outliers: bool = False,
):
    """
    Box plot of one parameter's posterior samples from a single MCMC run.

    :param result: an MCMCResult, as returned by run_bayesian_mcmc
    :param parameter: which column of result.samples to plot (see parameter_names)
    :param position: x position to draw the box at
    :param width: box width
    :param ax: existing Axes to draw on (a new figure is created if None)
    :param true_value: optional reference value (e.g. the value used to simulate
        synthetic data). Drawn as a short dashed marker spanning just this box's
        width, not a full-width horizontal line -- so it composes cleanly both
        standalone and when this function is called repeatedly on a shared `ax`
        (as plot_posterior_groups does).
    :param color: optional box (and true-value marker) color
    :param label: optional legend label for this box
    :param show_outliers: whether to plot outlier points beyond the whiskers
    :return: the Axes drawn on
    """
    if ax is None:
        _, ax = plt.subplots()

    samples = result.samples[parameter].to_numpy()
    bp = ax.boxplot(
        samples, positions=[position], widths=width, patch_artist=True,
        manage_ticks=False, showfliers=show_outliers,
    )
    if color is not None:
        for patch in bp["boxes"]:
            patch.set_facecolor(color)
    if label is not None:
        bp["boxes"][0].set_label(label)
    if true_value is not None:
        ax.hlines(
            true_value, position - width / 2, position + width / 2,
            colors=color if color is not None else "black", linestyles="--",
        )
    return ax


def plot_posterior_groups(
    results_by_group: Mapping[str, Mapping[str, MCMCResult]],
    parameter: str = "alpha",
    true_values: Optional[Mapping[str, Mapping[str, float]]] = None,
    x_values: Optional[Mapping[str, float]] = None,
    box_width: float = 0.6,
    box_spacing: Optional[float] = None,
    ax=None,
    show_outliers: bool = False,
):
    """
    Grouped box plot built out of plot_posterior_box: one group of boxes per
    dataset, one box per category within each group (e.g. birth/constriction/
    division alpha), colored consistently per category across groups with one
    legend entry per category.

    :param results_by_group: nested dict {group_label: {category_label: MCMCResult}}
    :param parameter: which parameter to plot from every result (see parameter_names)
    :param true_values: optional, same nested shape as results_by_group -- a
        missing group, a missing category, or the whole argument may be None;
        boxes with no known true value simply get no reference marker
    :param x_values: optional {group_label: x position} (e.g. a growth rate) --
        defaults to evenly spaced integer positions in insertion order if
        omitted. Since x_values can be arbitrary/uneven, choose box_width/
        box_spacing small enough relative to how close your groups actually
        are -- overlap between groups is not auto-detected.
    :param box_width: width of each individual box
    :param box_spacing: spacing between adjacent boxes within a group
        (defaults to box_width * 1.1)
    :param ax: existing Axes to draw on (a new figure is created if None)
    :param show_outliers: whether to plot outlier points beyond the whiskers
    :return: the Axes drawn on
    """
    if ax is None:
        _, ax = plt.subplots()

    group_names = list(results_by_group.keys())
    category_names = list(next(iter(results_by_group.values())).keys())
    n_categories = len(category_names)
    box_spacing = box_width * 1.1 if box_spacing is None else box_spacing

    group_positions = (
        {group: float(i) for i, group in enumerate(group_names)}
        if x_values is None
        else dict(x_values)
    )

    offsets = (np.arange(n_categories) - (n_categories - 1) / 2) * box_spacing
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for cat_idx, category in enumerate(category_names):
        color = colors[cat_idx % len(colors)]
        for group_idx, group in enumerate(group_names):
            result = results_by_group[group].get(category)
            if result is None:
                continue
            true_value = None
            if true_values is not None:
                true_value = true_values.get(group, {}).get(category)
            plot_posterior_box(
                result,
                parameter=parameter,
                position=group_positions[group] + offsets[cat_idx],
                width=box_width,
                ax=ax,
                true_value=true_value,
                color=color,
                label=category if group_idx == 0 else None,
                show_outliers=show_outliers,
            )

    ax.set_xticks([group_positions[group] for group in group_names])
    ax.set_xticklabels(group_names)
    ax.set_ylabel(parameter)
    ax.legend()
    return ax


def with_phi(result: MCMCResult) -> MCMCResult:
    """
    Derive phi = 1 - alpha (the AR(1) coefficient, model recap line at the top
    of this file) as an extra "phi" column/row, returned as a new MCMCResult
    so it plugs directly into plot_posterior_box/plot_posterior_groups
    (parameter="phi") and result.summary.loc["phi"]. Does not mutate `result`.
    """
    samples = result.samples.copy()
    samples["phi"] = 1.0 - samples["alpha"]

    phi_summary_row = samples[["phi"]].describe(percentiles=[0.025, 0.5, 0.975]).T.drop(columns="count")
    summary = pd.concat([result.summary, phi_summary_row])

    return MCMCResult(
        samples=samples,
        log_posterior=result.log_posterior,
        summary=summary,
        diagnostics=result.diagnostics,
    )