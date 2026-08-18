# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Computational systems biology research project (Weizmann Institute thesis) modeling stochastic protein and gene expression dynamics in single cells. All simulations use direct numerical integration (Euler-Maruyama for SDEs) with NumPy/SciPy — no simulation framework.

## Primary File: `interactive_app.py`

Interactive Dash web app visualising Simpson's paradox in the pᴿ–κ plane. Run with:

```powershell
python interactive_app.py
# Open http://127.0.0.1:8050
# Requires: pip install dash
```

### Architecture

Two-callback design using `dcc.Store` to separate simulation from rendering:
- `run_simulation()` — fires on any slider change; runs SDE, stores raw results as JSON
- `draw_figure()` — fires on store update, view-mode toggle, or normalize checkbox; never re-runs SDE

### Simulation: `simulate_population(params, noise_sigmas, nutrition, n_cells, n_steps, burn_in_frac)`

Vectorised Euler-Maruyama over `n_cells` independent cells. Returns **four arrays**: `(pR_avg, kappa_avg, pR_last, kappa_last)`.  
- `*_avg` — time-mean over post-burn-in steps (running sum, O(n_cells) memory)  
- `*_last` — final-step values; `kappa_last` uses mean parameters (kt0, AT, pR_min) for interpretability  
- First `burn_in_frac` of steps are discarded as transient before averaging begins

State variables:
- `a` — nutrient/amino acid concentration (steady state ≈ `AN` ≈ 1e-3)
- `pR` — ribosome fraction (range: `pR_min` to `pR_max`)

Update equations per step:
```
a(t+dt)  = a(t)  + [kn·f(a)·(pR_max - pR) - kt·g(a)·(pR - pR_min)]·dt + σ_a·√dt·η
pR(t+dt) = pR(t) + Jt·(fR - pR)·dt + σ_pR·pR·√dt·η   ← multiplicative noise
```

`a`'s update is **implicit** (`_a_step_implicit`, bracketed bisection), not forward Euler: `a`'s deterministic drift is stiff near `a≈AT` (see `check_CV_hypothesis.py` gotcha below), and here every parameter (`AN`, `AT`, `kn`, `kt`, `pR_min`, `pR_max`) is redrawn i.i.d. every step, which forces the stiff region around constantly — forward Euler let `a` overshoot past 0 into the mirror-unstable `a<0` branch, collapsing `kappa` (∝ `g(a)`) to ~0 for affected cells whenever nutrient/`fR` noise was on. The additive noise `σ_a·√dt·η` is applied first (explicit, clipped to ≥0), then the deterministic relaxation is solved implicitly from that noisy starting point — same fix as `a_step_implicit` in `prot_single_cell_sim.py`, adapted for per-step-noisy parameters. Costs ~20-40x more per step than forward Euler (bisection needs ~10 drift evaluations to converge) — a few hundred ms to ~5s per `simulate_population` call depending on slider settings, still fine for `updatemode="mouseup"`.

Hill functions: `f(a) = 1/(1+(a/AN)²)` (decreasing), `g(a) = (a/AT)²/(1+(a/AT)²)` (increasing).  
`fR` — target ribosome fraction, computed analytically each step from Hill derivatives; receives a **quenched per-cell offset** (drawn once before the loop, no √dt scaling).

### Noise conventions

All `σ` values in `noise_sigmas` are **diffusion coefficients**; per-step noise = `σ·√dt·η` (Itô-correct, dt-independent).  
Exception: `fR` noise is **quenched** (fixed per cell, plain `σ·randn`, no √dt) — static disorder, not a diffusion process.

### Parameters (`PARAM_CFG`)

| id | default | log-scale |
|----|---------|-----------|
| AN | 1e-3 | yes |
| AT | 1e-4 | yes |
| kt0 | 2.6 | no |
| kn_low | 4.8 | no |
| kn_high | 10.0 | no |
| pR_min | 0.049 | no |
| pR_max | 0.55 | no |
| alpha | 4.5 | no |
| beta | 1.1 | no |

Noise-only sliders (no value slider): `a`, `fR`, `pR`.  
`_NOISE_MAX` sets the slider ceiling for each noise term.

### Store keys

`dcc.Store` holds 8 arrays per simulation run:  
`pR_lo_avg`, `k_lo_avg`, `pR_lo_last`, `k_lo_last` (low nutrition) and the `_hi_` equivalents.

### Output

Scatter plot κ (x) vs pᴿ (y), red = low nutrition, blue = high nutrition.  
Three linear trendlines with slope labels.  
Visualisation controls (no re-simulation on change):
- **View mode** radio: "Time average" (default) or "Last step"
- **Normalize** checkbox: pᴿ / ⟨pᴿ⟩ — slopes rescale automatically
- **Burn-in fraction** slider (0–0.5, default 0.2): only affects what gets averaged, not what gets stored for "Last step"

---

## Active exploration: `check_CV_hypothesis.py`

Standalone Monte-Carlo script testing the hypothesis `corr(κ,pR) ≈ 1/√(1+CV_kt²/CV_pR²)` under various noise schemes for `a`/`kt` and `pR`/`fR` (i.i.d., OU, real-ODE, kt-multiplicative-OU — see the `sample_*` functions). Reuses `_kt`, `_kappa`, `a_step_implicit`, `get_initial_values` from `prot_single_cell_sim.py`.

Gotcha (fixed): `a`'s dynamics are stiff near `a≈AT` (local relaxation rate can exceed 1000, in a regime the model sits in by default) — a forward-Euler step with `dt` too large relative to that rate used to produce numerical blow-up/oscillation that's easy to mistake for a real physics result (confirmed: the old forward-Euler code sent `a` to -7.9 at `dt=0.005`, vs. the true steady state `a*≈3.7e-4`). Rows C (`sample_a_noisy_dynamic_pR_ou`) and D/E (`sample_a_noisy_dynamic_pR_relaxing_to_noisy_fR`) — the two samplers that integrate the real `dAdt` — now use `a_step_implicit` from `prot_single_cell_sim.py` (bracketed-bisection backward Euler; additive `a` noise applied explicitly and clipped ≥0 before the implicit relaxation), same fix as `simpsons_dynamic_fU.py`/`interactive_app.py`. Verified stable even at `dt=0.005` (5x the old "safe" ceiling). Row G (`sample_kt_multiplicative_ou_noise_pR_relaxing_to_noisy_fR`) still uses forward Euler on its own `_dAdt_kt` — a structurally different equation (kt decoupled from `a` via independent OU noise) where the `a=0` entrance-boundary proof doesn't hold, so it wasn't fixed here; its own docstring already treats its current CV-formula mismatch as an understood modeling result, not a numerical artifact. Rows A/B/F don't integrate `dAdt` at all (pure i.i.d./OU sampling of `a`), so they're unaffected either way.

Rows are organized as a lettered registry `ROWS` (A-G, each a distinct pR/fR × a/kt sampling combination — see the module docstring/comments for the mapping). Run `python check_CV_hypothesis.py` (or call `generate_all_row_plots()`) to regenerate all 7 rows' plots at once, saved to `../out/pR-growth rate CV hypothesis/row_<letter>_<label>.png`. No more manual toggling of which row to run.

---

## Active exploration: `simpsons_dynamic_fU.py`

Alternative flagellar-paradox model, following up on `simulate_and_plot_simpsons_paradox` in `prot_single_cell_sim.py` (fixed-`fU` model: negative population-level correlation, positive single-cell correlation between flagellar gene activity and growth rate — matches the real experiment). This script asks the reverse question: is there a variant giving negative correlation even at the single-cell level? Answer so far: yes, if `fU` itself fluctuates per cell (OU process around each strain's mean `fU0`) rather than being held fixed, since `pR_max(t) = pR_max0 - fU(t)` then drives both the flagellar signal and growth rate through the same underlying trade-off. Confirmed at slow `tau_fU` (within-strain corr ≈ -1 for every strain).

Gotcha (fixed): sweeping `tau_fU` faster (fast `fU` fluctuations) used to trigger the `a≈AT` stiffness issue documented above much more readily, since fast `pR_max(t)` swings force rapid changes in `a`'s dynamics. This produced a spurious subpopulation of anomalously high-`kappa` cells and a fake sign flip in the correlation — confirmed via an exact fixed-point scan (the deterministic system has only one equilibrium per `pR_max`, up to the `a -> -a` mirror symmetry built into the Hill functions, so there's a hard ceiling on achievable `kappa`) that this was an explicit-Euler artifact, not real bistability. A first attempt at a fix (exponential/ETD1 Euler step for `a`, freezing `dAdt` and its derivative at the start of each step) turned out to be insufficient: it let `a` overshoot slightly past 0 under fast forcing, and since the mirror symmetry flips the local dynamics unstable for `a<0`, the step would then drift `a` to large unphysical negative values. Fixed properly with `a_step_implicit` in `prot_single_cell_sim.py` — a backward (implicit) Euler step solved by bracketed bisection, using the derivative *at the endpoint* of the step rather than the start. `a=0` is a provable entrance boundary for the true dynamics (`dAdt(0) = kn0*(pR_max-pR) > 0` always), so the bisection bracket `(0, U)` structurally forbids `a` from ever crossing zero — no clipping needed. Verified: `kappa` now stays under each strain's physical ceiling and results are dt-stable at `tau_fU=0.3` for all strains (previously diverged). Tradeoff: ~20-40x slower per step than forward Euler (bisection needs ~8-10 `dAdt` evaluations per step to converge, vs. 1) — a full `tau_fU` sweep across strains will take minutes, not seconds.

Added `sweep_tau_fU(tau_fU_values, fU0_list, ...)` — sweeps `tau_fU` (log-spaced, default 0.02–3.0) and plots within-strain `corr(A_U, kappa)` vs. `tau_fU` per strain, to check whether/where the negative correlation breaks down as `fU` fluctuates faster (saved to `tau_fU_sweep.png`). First sweep result: correlation stays strongly negative for all strains across the full tested range — but the two highest-`fU0` strains (0.108, 0.144) weaken noticeably at fast `tau_fU` (down to `r≈-0.4` to `-0.5` at `tau_fU=0.02`, vs. `r≈-1` for low-`fU0` strains throughout). No sign flip yet; likely explanation is that `pR`'s own relaxation rate (`Jt = kt(a)*(pR-pR_min)`, smaller for high-`fU0` strains since their `pR_max` ceiling is lower) can't track `fU(t)` once `tau_fU` drops below `pR`'s intrinsic relaxation timescale — not yet confirmed quantitatively.

Quantitatively verified the pR-lag hypothesis with `verify_pR_lag_hypothesis`/`plot_onset_vs_tau_pR`: computed each strain's `tau_pR = 1/Jt*` at its deterministic steady state and compared it to the `tau_fU` where the sweep's correlation curve reaches half-saturation. Direction confirmed (both `tau_pR` and the half-saturation onset `tau_fU` increase monotonically with `fU0`), but the magnitude doesn't match a naive `tau_fU ≈ tau_pR` breakdown criterion — actual decoupling only sets in once `tau_fU` is ~7-20x faster than `tau_pR`. `1/Jt*` (pR alone) is a good ordering proxy but not a precise timescale; the real breakdown is likely set by the slowest eigenvalue of the coupled `(a,pR)` linearization, not `pR` in isolation. Plots: `pR_lag_verification.png`, `pR_lag_onset_comparison.png` (gitignored).

Extended the `tau_fU` sweep another decade past the original floor (`sweep_tau_fU` now takes a `fname` param to avoid overwriting `tau_fU_sweep.png`, and internally scales `dt_eff = min(dt, tau_fU/20)` per point so fast `tau_fU` values keep >=20 steps per correlation time rather than reusing the fixed `dt=1e-3` — needed once `tau_fU` drops near/below the original `dt`). Reran the two highest-`fU0` strains (0.108, 0.144, the only ones showing movement) down to `tau_fU=0.002` (10x past the original floor of 0.02): **no sign flip** — correlation asymptotes to a nonzero negative plateau instead of crossing zero (`fU0=0.108`: plateau ≈ -0.7 to -0.8; `fU0=0.144`: plateau ≈ -0.28 to -0.4). The `fU0=0.144` plateau was noisy at `n_cells=200` (jumping non-monotonically between -0.22 and -0.48); rerunning at `n_cells=1000` confirmed it's a real (if weak) plateau, not a sampling artifact — the 5x-cells run smoothed to a much cleaner near-monotonic trend across the same `tau_fU` values. Plots: `tau_fU_sweep_extended_highfU0.png`, `tau_fU_sweep_extended_highfU0_ncells1000.png` (gitignored).

Also tried idea 2, a shared-budget alternative (`simulate_population_shared_budget`/`measure_and_plot_shared_budget`): keep `pR_max_strain` fixed per strain and instead let `fR(t)` (the target `pR` relaxes toward) do an OU walk around the strain's steady state, with `fU(t) = fU0+fR0-fR(t)` slaved to conserve the budget. Result: doesn't reproduce the negative within-strain correlation (near-zero to weakly positive, increasingly positive with `fU0`) — concluded this is structural, not a tunable-parameter issue: unlike idea 1, `fU(t)` here is a passive bookkeeping complement of `fR(t)` with no causal path into the ODEs, so it can't drive the same trade-off curve. Idea 2 set aside; not planned to be revisited unless `fU(t)` is redesigned to actually couple into the dynamics.

---

## Other modules (reference only)

**`prot_single_cell_sim.py`** — original deterministic/noisy ODE model; source of default parameter values used in `interactive_app.py`.  
**`basic_class2_fluctuations.py`**, **`simple_integrated_fluctuations_model.py`**, **`golay_filter_testing.py`** — independent modules, not actively developed.