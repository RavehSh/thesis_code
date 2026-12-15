# ThesisCode

Code for an MSc thesis on *E. coli* (Weizmann Institute) in two parts, linked by one idea: using correlations as a probe of mechanism.

- **Part 1 - cell-size regulation:** bootstrapped correlations, partial correlations and regression slopes of cell-cycle sizes (birth, initiation, constriction, division) against growth rate, from single-cell mother-machine data.
- **Part 2 - proteome allocation:** a stochastic model of ribosome and amino-acid dynamics, used for (a) the expression of unnecessary genes and the Simpson's paradox between gene activity and growth rate, and (b) the ribosomal fraction vs. growth-rate correlation and the CV hypothesis.

## Setup

```
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.8. For the code under `unused/` also run `pip install -r requirements-unused.txt`.
Run all scripts **from the repo root**.

## Data

`data/` is git-ignored except `data/README.md` and `data/Jaan_8Exp_new.xlsx` (the Part 1 dataset). `data/README.md` describes the datasets and where to get the rest (the Garcia-Alcala mother-machine data for Part 2, and the Pavlou data).
Generated figures and caches go to `out/` (git-ignored).

## Layout

| Path | What it is |
|---|---|
| `size_regulation_graphs.py` | Part 1 figures. `python size_regulation_graphs.py [--only fig_N]`; output in `out/size_regulation/`. Options at the top of the file (e.g. `INCLUDE_MUTANTS`). |
| `mytools/` | `data_reader.py` (loading/standardizing the Jaan data), `statistics.py` (bootstrap, correlations, 95%-interval plots), `division_conservation.py`. |
| `ProteomeSim/core/` | `prot_single_cell_sim.py`: the base proteome model (Hill functions, growth rate, implicit amino-acid step). |
| `ProteomeSim/unnecessary_genes/` | Part 2, unnecessary genes: `simpsons_dynamic_fU.py` (fluctuating allocation models), `alcala_variance.py` / `alcala_autocorr.py` (data vs. model variability), `sweep_fR_noise_tau.py`, `calibrated_panel_C.py`, `fR_noise_range.py`, `cv_formula_check.py`, `fR_formula_vs_sim.py`. |
| `ProteomeSim/cv_hypothesis/` | Part 2, ribosome-growth rate CV hypothesis: `check_CV_hypothesis.py`. |
| `unused/` | Code not used in the thesis - see below. |

Run `ProteomeSim` scripts as modules, e.g. `python -m ProteomeSim.cv_hypothesis.check_CV_hypothesis`.
`CLAUDE.md` and `ProteomeSim/CLAUDE.md` hold detailed working notes on the code, including numerical gotchas (e.g. the stiff amino-acid dynamics and why `a` is stepped implicitly).

## `unused/` - worth knowing about

### `unused/cell_cycle_simulation/` - an event-driven cell-cycle simulator

An independent, working framework for simulating lineages of cells whose cell cycle follows a chosen size-control model, and recording cell sizes at birth, initiation, constriction and division. It was built early on and never used in the thesis, but it is a good starting point for anyone who wants to test a size-regulation model *in silico* against the Part 1 statistics (e.g. the correlations in `size_regulation_graphs.py`).

- **Design:** a priority queue of events (initiation, constriction, division, ...) advances simulated time; cells, events and cell managers are pluggable and registered by type (`factory.py`), so a new model is a new file in `models/` with its cell class and event classes.
- **Models included:** concurrent constriction (linear), simple constriction, concurrent process, and adder-per-origin variants.
- **Configuration:** one `SimulationConfig` dataclass (`configuration.py`), including the doubling time, C+D period and the linear size-addition coefficients and noise for each cell-cycle stage.
- **Quick start:** `python -m unused.cell_cycle_simulation.run_example` builds a config, runs a 1000-generation lineage and plots the sizes; read it as the usage example. `simple_simulation.py` holds a much simpler discrete-generation (AR-type) version of the same model.

See `unused/cell_cycle_simulation/UNUSED.md` for details.

### Other

- `unused/bayesian_inference/` - Python port of the Bayesian AR(1) size-regulation inference (Biswas, Sheinman & Amir), diagnostics, synthetic-lineage tests, and the original C++/MATLAB code. Documented in its own README.
- `unused/proteome_exploration/` - early proteome-model explorations, including an interactive Dash app.
