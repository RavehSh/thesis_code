# `bayesian_mcmc.py` — reference for future sessions

Python/numpy/pandas port of `bayesian_mcmc.cpp` (Rcpp), implementing the
Bayesian AR(1) cell-size regulation model from Biswas, Sheinman & Amir,
"Bayesian Inference of Cell Size Regulation Strategy" (Appendix D).

**Status:** written but not executed/tested (ported by reasoning through the
C++ line-by-line and mapping to the paper's equations, not by running it —
see Testing below). Sanity-check on synthetic data before trusting results.

## Model

```
size_{l,t} = (1 - alpha) * size_{l,t-1} + alpha * mu_l + xi_{l,t}
xi_{l,t}   ~ N(0, sigma_xi^2)                  -- intrinsic (within-lineage) noise
mu_l       ~ N(mu_epsilon, sigma_epsilon^2)    -- extrinsic (lineage-to-lineage) noise
observed   = latent size + eta,  eta ~ N(0, sigma_meas^2)  -- measurement noise
```

`alpha` is the regulation coefficient (0 = no regulation/timer, 1 = adder,
2 = sizer-like in this model's parametrization). Inference target:

```
theta = (mu_1, ..., mu_N, sigma_xi, alpha, mu_epsilon, sigma_epsilon, sigma_meas)
```

Fit via random-walk Metropolis MCMC on the log posterior = pooled per-lineage
Kalman-filter log-likelihood (exact, via the AR(1) state-space form) + Gaussian
prior on lineage means. Paper equations D.14–D.28 map directly onto
`neg_log_posterior` (see inline comments citing each equation).

**Not implemented here:** the Bayes factor / Savage–Dickey density ratio
(Appendix D.6) for model comparison — would need e.g. a KDE on the `alpha`
posterior samples, done downstream of this module if needed.

## Public API

```python
prepare_lineage_arrays(data, lineage_col="lineage_id", generation_col="generation",
                        value_col="size_measurement") -> LineageData
```
Converts a tidy long-format DataFrame (one row per cell-cycle event) into the
padded numpy arrays the sampler uses. `generation_col` only needs to encode
within-lineage **order**, not a real generation number. Missing measurements
are just absent rows — no zero/NaN padding sentinel needed in the input.

```python
neg_log_posterior(params: np.ndarray, lineage_data: LineageData) -> float
```
Standalone negative-log-posterior evaluator (vectorized across lineages per
time step). Reusable outside the MCMC loop, e.g. for a MAP optimizer via
`scipy.optimize.minimize`.

```python
run_bayesian_mcmc(data, lineage_col=..., generation_col=..., value_col=...,
                   n_iter=60_000, burn_in=20_000, thin=10, seed=1,
                   adapt_every=50, target_accept=0.30, alpha_max=1-1e-9,
                   lower_bounds=None, upper_bounds=None,
                   initial_params=None, step_sizes=None) -> MCMCResult
```
Runs the joint random-walk Metropolis sampler (single accept/reject per
iteration across all D = N+5 parameters at once, per Eq. D.28 — not per-
parameter Gibbs). Step sizes adapt (Robbins–Monro-style, toward
`target_accept`) only during burn-in; sampling after burn-in is a valid
fixed-proposal chain. `lower_bounds`/`upper_bounds`/`initial_params`/
`step_sizes` accept partial dict/Series overrides keyed by parameter name
(see `parameter_names`) on top of data-driven defaults.

```python
@dataclass
class MCMCResult:
    samples: pd.DataFrame     # one row per kept draw, one column per parameter
    log_posterior: pd.Series
    summary: pd.DataFrame     # mean/std/min/2.5%/50%/97.5%/max per parameter
    diagnostics: dict         # acceptance_rate, final_step_sizes, lower/upper_bounds, initial_params
```
`result.summary.loc["alpha"]` gives mean + the paper's 95% credible interval
(2.5/97.5 percentiles) directly — this was a specific ease-of-use requirement.

## Key design decisions (agreed with user)

- **Input shape:** tidy long DataFrame (`lineage_id`, `generation`,
  `size_measurement`), not the C++'s fixed N×T matrix with zero-as-padding.
- **`value_col` name is generic (`size_measurement`), not birth-specific** —
  deliberate, so the same code tests regulation across other cell-cycle event
  pairs (constriction-to-constriction, division-to-division, ...) just by
  pointing `value_col`/the input data at a different measurement, no code
  changes needed.
- **Vectorized likelihood:** in `neg_log_posterior`, the Kalman gain/variance
  recursion (P, K, S, C) depends only on shared hyperparameters (alpha,
  sigma_xi, sigma_meas) and step index — never on a lineage's own mean or
  data — because all lineages share the same stationary initialization. So
  it's computed once per time step and broadcast across lineages with numpy,
  rather than looping per-lineage like the C++ does. The remaining time-step
  loop is delegated to `_neg_log_likelihood_loop`, which is `numba`-JIT-
  compiled rather than run in plain Python (see "Performance" below).
- **Single scalar acceptance rate**, not per-parameter: the original C++
  tracks per-dimension `accCount`/`accTotal`, but since the MCMC proposal is
  joint (one accept/reject decision for the whole vector), these are
  numerically identical across all D dimensions every iteration anyway — the
  per-parameter tracking was redundant.
- **Dropped `doMAP`/`useMAPinit`** from the original C++ (unused/dead params
  in the reviewed source).
- **Output:** `MCMCResult` dataclass instead of R's list-of-named-vectors.

## Heuristics NOT derived in the paper (flagged in code, overridable)

All in `_default_parameter_setup` (carried over from the C++'s own
heuristics, not from the paper):
- mu bounds: data range ± 3× a spread estimate
- sigma bounds: `[TINY, 10 × pooled_std]`
- `alpha_init = 0.5`; default `alpha_max` caps alpha just under 1 (sizer/
  adder/timer range only) — pass `alpha_max=2-1e-9` to allow the full (0,2)
  overshoot range the model formally permits
- initial step sizes: 5% of each parameter's `(upper - lower)` range
- step-size adaptation scheme (Robbins-Monro toward `target_accept=0.30`,
  every `adapt_every` iterations during burn-in) — an engineering addition,
  not in the paper (Appendix D.5 describes plain fixed-step RWM)

Override via `run_bayesian_mcmc(lower_bounds=..., upper_bounds=...,
initial_params=..., step_sizes=...)` if different choices are needed.

## Performance: numba-compiled likelihood loop

`neg_log_posterior`'s time-step loop can't be vectorized away across time
(each step depends on the previous one's filtered state), only across
lineages within a step. That's fine when there are many lineages — the
per-step numpy calls are amortized across a sizeable array — but with few
lineages and many generations per lineage, those same calls' fixed
Python/numpy dispatch overhead dominates, since there's little real
arithmetic to amortize it against. Concretely: 1 lineage × 400 generations
was measured at ~15-20x slower per MCMC iteration than 20 lineages × 20
generations, despite identical total data volume — the cost tracks the
number of generations per lineage, not total observation count.

Fix: the time-step recursion is factored out into `_neg_log_likelihood_loop`
(raw numpy arrays/scalars in, no pandas or `LineageData` — numba's nopython
mode can't compile those), decorated `@njit(cache=True)`. Verified numerically
identical to the pre-refactor version across a fixed set of test parameter
vectors (valid, overshoot `alpha`, and both invalid-domain penalty cases) on
both lineage shapes above. Measured speedup (500-iteration timing): ~29x for
1 lineage × 400 generations, ~4x for 20 lineages × 20 generations.

**New dependency:** `numba` (tested with 0.58.1). First call to a
numba-compiled function per process pays a one-time JIT compilation cost
(sub-second); `cache=True` persists the compiled machine code to disk so this
isn't repeated on every run.

## Deferred future work (explicitly NOT built yet — build only if asked)

1. **Pedigree reformatting tool:** raw datasets often come as
   `lineage_index; cell_index; mother_cell_index; birth_size` (no explicit
   generation column). Need a converter into the tidy long format this module
   expects (`lineage_id, generation, size_measurement`). No changes to
   `prepare_lineage_arrays`/`run_bayesian_mcmc` should be needed — just a new
   function producing the same shape (generation ~ traversal order within a
   lineage from the mother/cell index chain).
2. **Other cell-cycle transitions** (constriction-to-constriction,
   division-to-division, etc.) — already supported by design since
   `value_col`/`generation_col` are generic; just point them at different
   columns per dataset. No core logic changes expected.

## Testing status / caveat

This file has not been executed or run against real/synthetic data in the
authoring session (by the user's explicit choice — they test in their own
project with a proper venv). Before relying on results, recommend a smoke
test: simulate data from the model with known `alpha`/noise parameters, run
`run_bayesian_mcmc`, and confirm the posterior recovers the true values
(especially watch: the vectorized Kalman recursion in `neg_log_posterior`,
`.clip()`/`.update()` override mechanics in `_apply_overrides` /
`run_bayesian_mcmc`, and pandas Series/ndarray index alignment throughout
`_default_parameter_setup`).

## Source correspondence

Ported from `bayesian_mcmc.cpp`'s `objfun_cpp` (likelihood + prior) and
`bayesian_mcmc_cpp` (data prep, init/bounds, joint RWM loop with burn-in
adaptation and thinning). The original C++ has a few unrelated syntax issues
noted during review (missing brace in `vec_mean_std`; invalid `"""..."""`
pseudo-comments; a misleading doc-comment claiming `objfun_cpp` returns the
log posterior when it returns the negative log posterior) — not fixed, since
only translation/explanation of the C++ was requested, not repair.
