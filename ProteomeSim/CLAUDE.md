# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Computational systems biology research project (Weizmann Institute thesis) modeling stochastic protein and gene expression dynamics in single cells. All simulations use direct numerical integration (Euler-Maruyama for SDEs) with NumPy/SciPy — no simulation framework.

## Layout and running

Package layout (run everything from the **repo root** with `python -m`, e.g. `python -m ProteomeSim.unnecessary_genes.alcala_variance`):

- `core/prot_single_cell_sim.py` - base model (Hill functions, `_kt`, `_kappa`, `a_step_implicit`, ...); imported by everything else.
- `unnecessary_genes/` (thesis ch. 4): `simpsons_dynamic_fU.py`, `alcala_variance.py`, `alcala_autocorr.py`, `sweep_fR_noise_tau.py`, `calibrated_panel_C.py`, `fR_noise_range.py`, `cv_formula_check.py`, `fR_formula_vs_sim.py`.
- `cv_hypothesis/check_CV_hypothesis.py` (thesis ch. 5).
- `paths.py` - `REPO_ROOT`, `OUT_ROOT`, `DATA_ROOT`; use these instead of `Path(__file__).parent...`.
- Not used in the thesis: `../unused/proteome_exploration/` (`interactive_app.py`, `basic_class2_fluctuations.py`, `simple_integrated_fluctuations_model.py`, `golay_filter_testing.py`, `fU_noise_check.py`, `plot_r_vs_cvratio.py`). Sections below that describe these files (e.g. the Dash app) refer to them there.

Module names in the sections below are given without their folder.

---

## Interactive app: `interactive_app.py` (now in `unused/proteome_exploration/`)

Interactive Dash web app visualising Simpson's paradox in the pᴿ–κ plane. Run with:

```powershell
python -m unused.proteome_exploration.interactive_app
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

Rows are organized as a lettered registry `ROWS` (A-G, each a distinct pR/fR × a/kt sampling combination — see the module docstring/comments for the mapping). Run `python -m ProteomeSim.cv_hypothesis.check_CV_hypothesis` (or call `generate_all_row_plots()`) to regenerate all 7 rows' plots at once, saved to `out/pR-growth rate CV hypothesis/row_<letter>_<label>.png`. No more manual toggling of which row to run.

**Update (2026-09-28):** `ROWS` now covers the full 2×4 $\phi_R/f_R$ × $a/k_t$ grid (9 entries, including previously-missing `C0`/`G2`). `measure_cv_cor_for_row`'s mean sweep changed from `pR0*np.linspace(0.999,1.001,N_grid)` to `pR0*np.ones(N_grid)` (exact pin at the optimum) — the correlation sign flip still occurs, so it's driven by stochasticity alone, not a mean-offset sweep. `plot_measured_cv_cor_vs_prediction`/`generate_all_row_plots` gained a `fixed_only` option (single-panel, shifted-CV-only plots, saved to a `fixed_only` subfolder).

---

## Active exploration: `simpsons_dynamic_fU.py`

Alternative flagellar-paradox model, following up on `simulate_and_plot_simpsons_paradox` in `prot_single_cell_sim.py` (fixed-`fU` model: negative population-level correlation, positive single-cell correlation between flagellar gene activity and growth rate — matches the real experiment). This script asks the reverse question: is there a variant giving negative correlation even at the single-cell level? Answer so far: yes, if `fU` itself fluctuates per cell (OU process around each strain's mean `fU0`) rather than being held fixed, since `pR_max(t) = pR_max0 - fU(t)` then drives both the flagellar signal and growth rate through the same underlying trade-off. Confirmed at slow `tau_fU` (within-strain corr ≈ -1 for every strain).

Gotcha (fixed): sweeping `tau_fU` faster (fast `fU` fluctuations) used to trigger the `a≈AT` stiffness issue documented above much more readily, since fast `pR_max(t)` swings force rapid changes in `a`'s dynamics. This produced a spurious subpopulation of anomalously high-`kappa` cells and a fake sign flip in the correlation — confirmed via an exact fixed-point scan (the deterministic system has only one equilibrium per `pR_max`, up to the `a -> -a` mirror symmetry built into the Hill functions, so there's a hard ceiling on achievable `kappa`) that this was an explicit-Euler artifact, not real bistability. A first attempt at a fix (exponential/ETD1 Euler step for `a`, freezing `dAdt` and its derivative at the start of each step) turned out to be insufficient: it let `a` overshoot slightly past 0 under fast forcing, and since the mirror symmetry flips the local dynamics unstable for `a<0`, the step would then drift `a` to large unphysical negative values. Fixed properly with `a_step_implicit` in `prot_single_cell_sim.py` — a backward (implicit) Euler step solved by bracketed bisection, using the derivative *at the endpoint* of the step rather than the start. `a=0` is a provable entrance boundary for the true dynamics (`dAdt(0) = kn0*(pR_max-pR) > 0` always), so the bisection bracket `(0, U)` structurally forbids `a` from ever crossing zero — no clipping needed. Verified: `kappa` now stays under each strain's physical ceiling and results are dt-stable at `tau_fU=0.3` for all strains (previously diverged). Tradeoff: ~20-40x slower per step than forward Euler (bisection needs ~8-10 `dAdt` evaluations per step to converge, vs. 1) — a full `tau_fU` sweep across strains will take minutes, not seconds.

Added `sweep_tau_fU(tau_fU_values, fU0_list, ...)` — sweeps `tau_fU` (log-spaced, default 0.02–3.0) and plots within-strain `corr(A_U, kappa)` vs. `tau_fU` per strain, to check whether/where the negative correlation breaks down as `fU` fluctuates faster (saved to `tau_fU_sweep.png`). First sweep result: correlation stays strongly negative for all strains across the full tested range — but the two highest-`fU0` strains (0.108, 0.144) weaken noticeably at fast `tau_fU` (down to `r≈-0.4` to `-0.5` at `tau_fU=0.02`, vs. `r≈-1` for low-`fU0` strains throughout). No sign flip yet; likely explanation is that `pR`'s own relaxation rate (`Jt = kt(a)*(pR-pR_min)`, smaller for high-`fU0` strains since their `pR_max` ceiling is lower) can't track `fU(t)` once `tau_fU` drops below `pR`'s intrinsic relaxation timescale — not yet confirmed quantitatively.

Quantitatively verified the pR-lag hypothesis with `verify_pR_lag_hypothesis`/`plot_onset_vs_tau_pR`: computed each strain's `tau_pR = 1/Jt*` at its deterministic steady state and compared it to the `tau_fU` where the sweep's correlation curve reaches half-saturation. Direction confirmed (both `tau_pR` and the half-saturation onset `tau_fU` increase monotonically with `fU0`), but the magnitude doesn't match a naive `tau_fU ≈ tau_pR` breakdown criterion — actual decoupling only sets in once `tau_fU` is ~7-20x faster than `tau_pR`. `1/Jt*` (pR alone) is a good ordering proxy but not a precise timescale; the real breakdown is likely set by the slowest eigenvalue of the coupled `(a,pR)` linearization, not `pR` in isolation. Plots: `pR_lag_verification.png`, `pR_lag_onset_comparison.png` (gitignored).

Extended the `tau_fU` sweep another decade past the original floor (`sweep_tau_fU` now takes a `fname` param to avoid overwriting `tau_fU_sweep.png`, and internally scales `dt_eff = min(dt, tau_fU/20)` per point so fast `tau_fU` values keep >=20 steps per correlation time rather than reusing the fixed `dt=1e-3` — needed once `tau_fU` drops near/below the original `dt`). Reran the two highest-`fU0` strains (0.108, 0.144, the only ones showing movement) down to `tau_fU=0.002` (10x past the original floor of 0.02): **no sign flip** — correlation asymptotes to a nonzero negative plateau instead of crossing zero (`fU0=0.108`: plateau ≈ -0.7 to -0.8; `fU0=0.144`: plateau ≈ -0.28 to -0.4). The `fU0=0.144` plateau was noisy at `n_cells=200` (jumping non-monotonically between -0.22 and -0.48); rerunning at `n_cells=1000` confirmed it's a real (if weak) plateau, not a sampling artifact — the 5x-cells run smoothed to a much cleaner near-monotonic trend across the same `tau_fU` values. Plots: `tau_fU_sweep_extended_highfU0.png`, `tau_fU_sweep_extended_highfU0_ncells1000.png` (gitignored).

Also tried idea 2, a shared-budget alternative (`simulate_population_shared_budget`/`measure_and_plot_shared_budget`): keep `pR_max_strain` fixed per strain and instead let `fR(t)` (the target `pR` relaxes toward) do an OU walk around the strain's steady state, with `fU(t) = fU0+fR0-fR(t)` slaved to conserve the budget. Result: doesn't reproduce the negative within-strain correlation (near-zero to weakly positive, increasingly positive with `fU0`) — concluded this is structural, not a tunable-parameter issue: unlike idea 1, `fU(t)` here is a passive bookkeeping complement of `fR(t)` with no causal path into the ODEs, so it can't drive the same trade-off curve. Idea 2 set aside; not planned to be revisited unless `fU(t)` is redesigned to actually couple into the dynamics.

**Update (2026-10-07): idea 2 redone `fU`-driven for the thesis figure (panel D).** The `fR`-driven version above had a flaw beyond the caption direction: `sigma_fR = 0.3*fR0 ≈ 0.11 >> fU0` for small-`fU0` strains, so the slaved `fU = fU0+fR0-fR` hit its `>=0` clip about half the time and its time average no longer matched `fU0` (strain `fU0=0.005` had mean `A_U ≈ 0.033` instead of `≈ 0.004`, and the low-`fU0` clouds overlapped). Added `simulate_population_shared_budget_fU_driven`/`measure_and_plot_shared_budget_fU_driven` in `simpsons_dynamic_fU.py`: `fU` is an OU process with `sigma_fU = fU_cv*fU0` (same convention as idea 1), `fR(t) = fR0+fU0-fU(t)` is slaved to it, `pR_max` stays fixed per strain. The old `fR`-driven functions are kept for reproducibility. Result (`N=1000`, `T=10`, `dt=1e-3`, `tau=0.3`, `CV=0.3`): population means now match panels A/B, and within-strain clouds are inverted-U arches (`kappa` is maximal at the strain's mean allocation; deviations of `fU` in either direction lower it), so Pearson `r` is a weak summary — `r` ≈ -0.17, -0.05, +0.12, +0.33, +0.36, +0.51 across `FUS` (and was the one quantity sensitive to `dt`; means are not). Thesis panels B-D were regenerated together with identical settings (`N=1000`, `T=10`, `dt=1e-3`; panel C: `sigma_fR = 0.5*pR0(fU0=0.005) ≈ 0.182`) into `out/Simpsons paradox dynamic fU/thesis_regen_N1000_T10_dt1e-3/`. `T` only sets cloud width (within-strain SD of `kappa` ∝ `T_avg^-1/2`), not the means or the correlation structure. The thesis text says only that the strong positive within-strain correlation disappears in (b)-(d).

Idea 3 (mixed/decoupled noise) asks whether an *independent*, fU-decoupled noise source can weaken or break idea 1's within-strain negative correlation, since idea 1's own mechanism is a single coupled channel (`pR_max(t) = pR_max0 - fU(t)` drives everything). Three variants were tried, landing on `pR`'s relaxation target as the mechanistically distinct place to inject noise:

First, mapped out exactly where fU(t) already has a *direct* effect in `simulate_population_dynamic_fU`, since that determines where an independent channel would actually be decoupled: `pR_max_t = pR_max0 - fU(t)` is passed directly into both `_f_R(a, pR_max=pR_max_t)` (so `fR` gets a direct fU term) and `a_step_implicit(..., pR_max=pR_max_t)` (so `a`'s own drift, via `dAdt`'s `kn·f(a)·(pR_max-pR)` term, also gets a direct fU term). `pR` itself has *no* direct fU term — it only feels fU through the `fR` target it relaxes toward (`pR = pR + dt*Jt*(fR - pR)`). So `a` and `fR` are both already fU-forced channels; `pR`'s relaxation target is the one place fU doesn't already dominate.

**Variant A (kt-multiplicative noise, abandoned)**: combined idea 1's fU-driven noise with independent multiplicative noise on `kt` (`kt(t)=kt(a(t))*(1+OU)`, Row G's recipe from `check_CV_hypothesis.py`). The `a=0` implicit-Euler entrance-boundary proof extends safely in principle (`_kt(a=0)=0` regardless of the multiplier), but hit a different, real stiffness problem: `kt_mult` can amplify `Jt` several-fold, destabilizing `pR`'s still-forward-Euler update enough to overshoot `pR_max_t`, invalidating the `a`-step's bracket and producing `NaN` via `_f_R`'s `a=0` singularity — root cause is that `kt_mult`'s amplification is unbounded, unlike `kt(a)` which saturates at `kt0`. Set aside rather than build a second implicit solver for `pR`; not committed to git.

**Variant B (`sigma_a`, additive noise directly on `a`)**: added `sigma_a` to `simulate_population_dynamic_fU` (default 0.0 reproduces idea 1 exactly) — an explicit noise kick clipped ≥0, then implicit relax, same pattern as `interactive_app.py`/`check_CV_hypothesis.py` Row C. Swept via `sweep_mixed_noise` up to 3×`a*` (`a*≈3.7e-4`, ~fU0-independent) across all 6 strains: **no discernible effect anywhere in the tested range** — correlations stay within noise-level scatter of the `sigma_a=0` baseline even at 3×`a*`. Explanation: since fU already forces `a` directly via `pR_max_t`, an independent noise source on `a` gets reabsorbed by/competes with a channel that's already driving it — adding noise to a variable already dominated by a fast, strong forcing doesn't decouple anything. Plots (gitignored): `mixed_noise_sweep.png` (first pass, 0–0.5×`a*`), `mixed_noise_sweep_extended.png` (extended to 3×`a*`, confirms the null holds).

**Variant C (`sigma_fR`, independent OU noise on the `pR` relaxation target — confirmed working)**: added `sigma_fR` (an absolute diffusion coefficient, same convention as `sigma_a`) and a second, independent per-cell OU state (mean 0, sharing `tau_fU` as its correlation time for now) added on top of the analytic `_f_R(a, pR_max_t)` value each step; the result is clipped into `[pR_min, pR_max_t]` (with a small margin) before use, since `a_step_implicit`'s bracket proof requires `pR ∈ [pR_min, pR_max]` as an invariant — unclipped `fR` noise could break that the same way unbounded `kt_mult` noise did in variant A. Swept via new `sweep_fR_noise`, using a **shared absolute** `sigma_fR` reference (scaled off `fU0=0.005`'s steady-state `pR0≈0.364`, mirroring `sweep_mixed_noise`'s `a_ref` pattern) rather than a per-strain fraction — necessary since strains' own steady-state `pR0` varies ~0.28–0.36 across `FUS`, so a per-strain-relative fraction would confound fU0-dependence of the effect with a difference in absolute noise magnitude (confirmed by first trying the per-strain-fractional version, `fR_noise_sweep.png`, then rerunning with the shared reference, `fR_noise_sweep_absolute.png`, and finding the same qualitative pattern either way).

Unlike `sigma_a`, this is a **real effect**: correlation weakens monotonically with `sigma_fR` for every strain, and at the highest tested value (`sigma_fR≈0.182`, ~0.5× the reference `pR0`) the two lowest-`fU0` strains flip sign entirely. Confirmed at `n_cells=1000` (`fR_noise_sweep_absolute_ncells1000.png`) that this isn't `n_cells=200` sampling noise — each strain's own curve smooths into a clean monotonic decay (e.g. `fU0=0.144`'s curve, individually reverified in `fR_noise_sweep_fU0144_ncells1000.png`, stopped jumping non-monotonically once `n_cells` went from 200 to 1000). At `n_cells=1000`, `sigma_fR≈0.182`: `fU0=0.005: -1.000→+0.137`, `0.01: -1.000→+0.071`, `0.037:→-0.194`, `0.073:→-0.365`, `0.108:→-0.418`, `0.144:→-0.123` (baseline `sigma_fR=0` values: -1.000, -1.000, -0.998, -0.987, -0.928, -0.689).

Susceptibility to `sigma_fR` is **non-monotonic in fU0**, not simply "higher fU0 = more resistant": `fU0=0.073` and `0.108` form the most resistant band across the swept range (closely tied, trading first/second place between `sigma_fR≈0.109` and `≈0.182`), while `fU0=0.144` — the single highest-fU0 strain — is noticeably *more* fragile than both despite starting from the weakest `sigma_fR=0` baseline (`-0.689` vs. `-0.928`/`-0.987`), and the two lowest-fU0 strains (`0.005`, `0.01`) are the most fragile overall, the only ones to flip sign. Confirmed real (not an `n_cells=200` artifact) by the `n_cells=1000` full-strain rerun above. Scatter-cloud plots (`fR_noise_cloud_sigma0.109.png`, `n_cells=200`; a `sigma_fR≈0.182`, `n_cells=1000` cloud was inspected interactively via `plt.show()` rather than auto-saved) show this visually: low-fU0 clouds collapse to small, near-circular blobs with no diagonal structure; mid-fU0 (`0.037`, `0.073`) stay tightly elongated along the negative diagonal; high-fU0 (`0.108`, `0.144`) become wider, more diffuse fan shapes with a weaker but still-visible negative trend — while the population-level (between-strain) line stays intact throughout; only the within-strain structure degrades, and unevenly across strains. Why `fU0≈0.073–0.108` specifically forms the resistant band is not yet investigated.

Investigated whether the "resistant band" shape is a clipping artifact of `fR_eff`'s `[pR_min, pR_max_t]` clamp rather than real physics. **Partially confirmed, but not cleanly separable.** Clip fraction itself is monotonic in fU0 (not hump-shaped), so differential clip *frequency* doesn't directly explain the hump by itself. But a naive variance-dilution model (`r_predicted = r_baseline/√(1+Var_fR-noise-driven(κ)/Var_fU-driven(κ))`, treating `sigma_fR` as adding independent variance to κ) predicts resistance should rise close to *monotonically* with fU0 — `Var_fU-driven(κ)` grows ~1000× from `fU0=0.005` to `0.144` while `Var_fR-noise-driven(κ)` (measured in isolation via `fU_cv=0`) only grows ~2×. Under that clean prediction, `fU0=0.144` should be the *most* resistant strain, not one of the weaker ones. The gap between this prediction and the actual result grows with fU0 and tracks clip fraction closely (e.g. at `sigma_fR≈0.182`: `fU0=0.108` predicted `-0.692` vs. actual `-0.401` at 26% clipping; `fU0=0.144` predicted `-0.560` vs. actual `-0.123` at 34% clipping) — strong evidence the high-fU0 half of the hump is clipping-driven distortion of what would otherwise be a monotonic trend.

However, no clean "clip-free but still informative" regime exists to fully isolate this: even at `sigma_fR=0` (zero added noise), the analytic `fR` alone — driven purely by fU's own OU excursions (`sigma_fU=0.3×fU0`) — already touches the clip margin ~1% of the time for `fU0=0.144` (and negligibly for every other strain), so that strain's narrow `[pR0, pR_max_t]` headroom is an intrinsic, pre-existing feature of idea 1's own dynamics, not an artifact introduced by `sigma_fR`. Any `sigma_fR` large enough to move the low/mid-fU0 strains' correlations is already well past the point where `fU0=0.144`'s clipping ramps up, so clipping and "genuine physics" can't be fully disentangled at this parameter regime without redesigning the noise injection (e.g. a soft/smooth saturating penalty instead of a hard clip) — not attempted. Best current read: the hump is more likely a **near-monotonic resistance trend bent down at the high-fU0 end by boundary-proximity effects**, not a genuine two-sided nonlinear sensitivity peak. Diagnostic script (clip-fraction tracking + `fU_cv=0` variance isolation) was a standalone throwaway, not committed.

---

## Active exploration: data-vs-model variability (`alcala_variance.py` and friends)

- `alcala_variance.py`: within-strain CV of growth rate and activity, and their correlation, in the MG_pPro* data vs simulated panels B-D, at instantaneous / cell-cycle / lineage averaging. The model simulation is reimplemented there (supports `tau_fR` and clip tracking). Outputs: `out/alcala variance/`.
- `alcala_autocorr.py`: data correlation times (kappa ~ 1 h, A ~ 0.5 h), the basis for tau_fR = 1 h.
- `sweep_fR_noise_tau.py`, `calibrated_panel_C.py`, `fR_noise_range.py`: model 2 (independent f_R noise) over sigma_fR and tau_fR. Finding: at fixed CV_U = 0.3, r is set by CV(kappa) and crosses zero at CV(kappa) ~ 0.015-0.13 depending on fU0; at the data's CV(kappa) the model's r is above the data's.
- `fR_formula_vs_sim.py`: linear-theory r(CV_kappa) (thesis appendix) vs the cached model 2 sweep (`fR_range_table.csv`); elasticity eps from the steady-state derivative of kappa wrt f_U, CV_U from the cell-cycle window. Imports `window_cv`/`TAU_U` from `cv_formula_check.py` (the older, self-calibrated-eps variant). Output: `formula_vs_sim_v1.png`.
- Gotcha: a PNG open in a viewer is locked on Windows and `savefig` raises `OSError: Invalid argument`. Save under a new filename.

---

## Other modules (reference only)

**`prot_single_cell_sim.py`** — original deterministic/noisy ODE model; source of default parameter values used in `interactive_app.py`.  
**`basic_class2_fluctuations.py`**, **`simple_integrated_fluctuations_model.py`**, **`golay_filter_testing.py`** — independent modules, not actively developed.