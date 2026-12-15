from typing import Optional, Tuple

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from unused.bayesian_inference.bayesian_mcmc import parameter_names, plot_posterior_box, run_bayesian_mcmc
from unused.bayesian_inference.bayesian_mcmc_diagnostics import (
    alpha_profile,
    multi_chain_alpha_check,
    plot_alpha_profile,
    plot_multi_chain_alpha,
)

_HYPERPARAM_NAMES = ["sigma_xi", "alpha", "mu_epsilon", "sigma_epsilon", "sigma_meas"]


def simulate_lineages(
    num_lineages: int,
    lineage_length: int,
    alpha: float,
    mu_epsilon: float,
    sigma_epsilon: float,
    sigma_xi: float,
    sigma_meas: float,
    seed: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Simulate synthetic cell-lineage size measurements from the AR(1) cell-size
    regulation model used by mytools/bayesian_mcmc.py (see
    mytools/bayesian_mcmc_py_README.md), for posterior-recovery testing.

        size_{l,t} = (1 - alpha) * size_{l,t-1} + alpha * mu_l + xi_{l,t}
        xi_{l,t}   ~ N(0, sigma_xi^2)
        mu_l       ~ N(mu_epsilon, sigma_epsilon^2), rejection-sampled to mu_l > 0
        observed   = size + eta,  eta ~ N(0, sigma_meas^2)

    The first latent size per lineage is drawn from the AR(1)'s stationary
    distribution N(mu_l, sigma_xi^2 / (alpha * (2 - alpha))), matching the
    stationary initialization neg_log_posterior assumes (Eq. D.16-D.17) --
    required for the true generative process to match what the sampler fits.

    :param num_lineages: number of independent lineages to simulate
    :param lineage_length: number of generations (cell-cycle events) per lineage
    :param alpha: regulation coefficient, in (0, 2) (0=timer, 1=adder, 2=sizer-like)
    :param mu_epsilon: mean of the lineage-mean distribution
    :param sigma_epsilon: std of the lineage-mean distribution (extrinsic noise).
        Keep this small relative to mu_epsilon -- rejecting negative mu_l draws
        truncates the distribution, so a large sigma_epsilon/mu_epsilon ratio
        makes the realized mu_l population drift from (mu_epsilon, sigma_epsilon).
    :param sigma_xi: intrinsic (within-lineage) noise std
    :param sigma_meas: measurement noise std
    :param seed: optional RNG seed for reproducibility
    :return: (tidy long-format DataFrame with columns "Lineage", "Generation",
        "size_measurement" -- matching run_bayesian_mcmc's defaults directly;
        pd.Series of true parameter values indexed exactly like
        bayesian_mcmc.parameter_names, for comparison against MCMCResult.summary)
    """
    if not (0 < alpha < 2):
        raise ValueError("alpha must be in (0, 2) for the AR(1) process to be stationary.")

    rng = np.random.default_rng(seed)

    # --- Step 1: draw each lineage's own mean size mu_l (extrinsic/lineage-to-lineage noise). ---
    # Rejection-sample: redraw only the negative entries, since a cell size can't be negative.
    # (Redrawing the whole vector whenever any single entry is negative -- the original approach --
    # gets exponentially unlikely to terminate as num_lineages grows.)
    mu_lineages = mu_epsilon + rng.normal(size=num_lineages) * sigma_epsilon
    while np.any(mu_lineages <= 0):
        bad = mu_lineages <= 0
        mu_lineages[bad] = mu_epsilon + rng.normal(size=bad.sum()) * sigma_epsilon

    # --- Step 2: variance of the AR(1) process's stationary (long-run) distribution. ---
    # Same formula bayesian_mcmc.py uses for its first Kalman prediction (Eq. D.16): the sampler
    # assumes generation 1 is already "at equilibrium", centered at mu_l with this fixed spread --
    # not some arbitrary starting condition. We match that here so the simulated data doesn't
    # misspecify the very model we're about to fit against it.
    stationary_var = sigma_xi ** 2 / (alpha * (2.0 - alpha))  # Eq. D.16

    lineage_ids = np.arange(num_lineages)
    sizes = np.empty((num_lineages, lineage_length))

    # --- Step 3: generation-1 latent size per lineage, drawn from that stationary distribution. ---
    sizes[:, 0] = mu_lineages + rng.normal(size=num_lineages) * np.sqrt(stationary_var)

    # --- Step 4: roll the AR(1) recursion forward for the remaining generations. ---
    # Each step regresses partway back toward mu_l (regulation, strength set by alpha) and adds
    # fresh intrinsic noise xi_t -- this is the model's core equation, applied lineage-by-lineage
    # but vectorized across all lineages at once.
    for t in range(1, lineage_length):
        xi = rng.normal(size=num_lineages) * sigma_xi
        sizes[:, t] = (1.0 - alpha) * sizes[:, t - 1] + alpha * mu_lineages + xi

    # --- Step 5: measurement noise on top of the true (latent) sizes -- what would actually be observed. ---
    observed = sizes + rng.normal(size=sizes.shape) * sigma_meas

    data = pd.DataFrame({
        "Lineage": np.repeat(lineage_ids, lineage_length),
        "Generation": np.tile(np.arange(1, lineage_length + 1), num_lineages),
        "size_measurement": observed.ravel(),
    })

    # Ground truth, laid out in the exact same order/names run_bayesian_mcmc uses internally
    # (parameter_names), so it lines up directly against MCMCResult.summary for comparison.
    true_params = pd.Series(
        list(mu_lineages) + [sigma_xi, alpha, mu_epsilon, sigma_epsilon, sigma_meas],
        index=parameter_names(lineage_ids),
    )

    return data, true_params


if __name__ == "__main__":
    # Smoke test (see mytools/bayesian_mcmc_py_README.md "Testing status"): simulate from known
    # parameters, run the sampler, and check the true values fall inside the recovered 95% CIs.
    true_alpha = 0.2

    sim_data, sim_true_params = simulate_lineages(
        num_lineages=20,
        lineage_length=20,
        alpha=true_alpha,
        mu_epsilon=10.0,
        sigma_epsilon=0.1,
        # sigma_epsilon=0.3,
        # sigma_xi=0.7,
        sigma_xi=0.1,
        sigma_meas=0.1,
        seed=None,
    )

    # result = run_bayesian_mcmc(
    #     sim_data,
    #     alpha_max=1 - 1e-9,  # allow the full mixed-strategy range since true_alpha == 1 here
    #     seed=0,
    #     n_iter=80_000,
    #     burn_in=20_000,
    # )
    #
    # comparison = result.summary.copy()
    # comparison["true"] = sim_true_params
    # comparison["in_95pct_ci"] = comparison["true"].between(comparison["2.5%"], comparison["97.5%"])
    #
    # # Hyperparameters only by default -- the per-lineage mu_i rows are rarely of interest.
    # print(comparison.loc[_HYPERPARAM_NAMES])
    # print(f"\nacceptance rate: {result.diagnostics['acceptance_rate']:.3f}")
    #
    # plot_posterior_box(result, parameter="alpha", true_value=true_alpha)
    # plt.show()

    # Mirror-mode diagnostics (see mytools/bayesian_mcmc_diagnostics.py): the Kalman variance
    # recursion is symmetric under alpha <-> 2-alpha, so allowing the full (0, 2) range risks the
    # sampler getting trapped near 2 - true_alpha. Both checks below use alpha_max=2-eps on purpose,
    # to see whether that spurious region shows up, even though the run above stays capped at 1-eps.
    profile = alpha_profile(sim_data, sim_true_params, alpha_max=2 - 1e-9)
    plot_alpha_profile(profile, true_value=true_alpha)
    plt.show()

    chains = multi_chain_alpha_check(
        sim_data,
        alpha_max=2 - 1e-9,
        n_iter=80_000,
        burn_in=20_000,
    )
    plot_multi_chain_alpha(chains, true_value=true_alpha)
    plt.show()