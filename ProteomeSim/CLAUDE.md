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

## Active exploration: `check_simpsons_hypothesis.py`

Standalone Monte-Carlo script testing the hypothesis `corr(κ,pR) ≈ 1/√(1+CV_kt²/CV_pR²)` under various noise schemes for `a`/`kt` and `pR`/`fR` (i.i.d., OU, real-ODE, kt-multiplicative-OU — see the `sample_*` functions). Reuses `_kt`, `_kappa`, `dAdt`, `get_initial_values` from `prot_single_cell_sim.py`.

Gotcha: `a`'s dynamics are stiff near `a≈AT` (local relaxation rate can exceed 1000, in a regime the model sits in by default) — an explicit Euler step with `dt` too large relative to that rate produces numerical blow-up/oscillation that's easy to mistake for a real physics result. Prefer small `dt` (~1e-3 or smaller) for any sampler that integrates the real `dAdt`.

Rows are organized as a lettered registry `ROWS` (A-G, each a distinct pR/fR × a/kt sampling combination — see the module docstring/comments for the mapping). Run `python check_simpsons_hypothesis.py` (or call `generate_all_row_plots()`) to regenerate all 7 rows' plots at once, saved to `../out/pR-growth rate CV hypothesis/row_<letter>_<label>.png`. No more manual toggling of which row to run.

---

## Other modules (reference only)

**`prot_single_cell_sim.py`** — original deterministic/noisy ODE model; source of default parameter values used in `interactive_app.py`.  
**`basic_class2_fluctuations.py`**, **`simple_integrated_fluctuations_model.py`**, **`golay_filter_testing.py`** — independent modules, not actively developed.