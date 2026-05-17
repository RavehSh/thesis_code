# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Computational systems biology research project (Weizmann Institute thesis) modeling stochastic protein and gene expression dynamics in single cells. All simulations use direct numerical integration (Euler-Maruyama for SDEs) with NumPy/SciPy — no simulation framework.

## Running Scripts

Each module is a standalone script. Run from the repo root:

```powershell
python prot_single_cell_sim.py
python basic_class2_fluctuations.py
python simple_integrated_fluctuations_model.py
python golay_filter_testing.py
```

No build step, no test suite, no package install beyond: `numpy`, `scipy`, `matplotlib`, `pandas`.

## Architecture

Four independent simulation modules — minimal code sharing between them:

**`prot_single_cell_sim.py`** — Single-cell proteome dynamics / Simpson's paradox  
Models how protein concentrations (`pR`, `pX`) and cell volume (`V`) evolve under high/low nutrition. Key flow: `get_initial_values()` solves for steady state → `simulate()` runs deterministic ODEs → `simulate_with_noise()` adds Gaussian perturbations → `simulate_and_plot_simpsons_paradox()` visualizes population-vs-individual divergence.

**`basic_class2_fluctuations.py`** — Class 1/Class 2 gene expression model  
Based on Sassi et al. (stochastic transcriptional pulses without feedback). Uses a `Strain` dataclass encoding experimental parameters for yeast strains P1, P4, P7. Simulates Stratonovich SDEs with `simulate_stratonovich()`, then uses cross-correlation (`find_lag_and_align()`) and threshold analysis (`calculate_threshold_correlation()`) to compare +Ydiv/-Ydiv conditions.

**`simple_integrated_fluctuations_model.py`** — Simplified 2-variable Class 1/2 model  
Stripped-down version: Class 1 (`c1`) drives Class 2 (`c2`) via a regulatory Hill function `f2()`. Adds multiplicative Stratonovich noise. Parameters (`mu1`, `mu2`, `D1`, `D2`) are derived from experimental data.

**`golay_filter_testing.py`** — Signal processing utilities  
Compares moving average vs. Savitzky-Golay smoothing for biological time-series (peak detection, derivative accuracy). `numerical_derivative()` uses central differences.

## Key Modeling Conventions

- **Stochastic integration**: Euler-Maruyama with small `dt`. Multiplicative noise uses Stratonovich convention (correction term added).
- **Steady-state solving**: `scipy.optimize.fsolve` on the ODE right-hand side.
- **Regulatory functions**: Hill-type functions (e.g., `f(x) = x^n / (D^n + x^n)`) for promoter response.
- **Noise**: `sigma * np.sqrt(dt) * np.random.randn()` for additive; Stratonovich correction `+ 0.5 * sigma^2 * df/dx * dt` for multiplicative.
- Plotting is embedded in each script; figures are shown with `plt.show()` rather than saved.