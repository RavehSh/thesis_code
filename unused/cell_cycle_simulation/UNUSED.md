# Cell-cycle simulation framework (unused in the thesis, kept for future work)

Formerly `simulations/`. An event-driven simulator of cell lineages with pluggable size-control models. Not used in the thesis results, but it runs and is meant as a starting point for testing size-regulation models in silico (e.g. to generate data with a known mechanism and compare its correlations to the real data).

Run from the repo root: `python -m unused.cell_cycle_simulation.run_example`.

## How it works

- `simulation.py` - `Simulation`: a heap of future events `(time, counter, event)`. `run()` pops the next event, advances time, and executes it. Each event's `execute()` returns an `Actions` object (`add_cells`, `remove_cells`, `add_events`, and `copy_events` for passing pending events from a mother to its daughters).
- `cell.py` - base `Cell` (size, growth rate, birth time, index, recorded `sizes`), with a registry `CELL_TYPE_REGISTRY` filled by `@register_cell_type(CellType.X)`.
- `event.py` - base `Event` (+ `Actions`) with a registry `EVENT_TYPE_REGISTRY` filled by `@register_event_type(EventType.X)`.
- `cell_manager.py` - `ICellManager`: generates cell indices `(generation, index_in_generation)` and decides when to stop creating cells (the stopping mechanism). The `LINEAGE` manager indexes cells as a binary tree (mother/sister/cousin relations follow from the index), and `max_generations` / `max_generation_size` cap the run: `max_generation_size=1` follows a single lineage, larger values follow several branches.
- `factory.py` - `create_sim(config, initial_cell_kwargs, initial_event_kwargs)` builds a ready-to-run `Simulation`; `sim.run()` returns the array of all simulated cells.
- `configuration.py` - `SimulationConfig`: doubling time, C+D, noise for initiation / birth-to-division, and for each cell-cycle stage the linear size-addition law `v_new = a*v + b + N(0, s)` (`a_bc, b_bc, s_bc` for birth->constriction, similarly `cd`, `ic`, `ii`).
- `size_helper.py` - `additive_size_linear` and `calc_time_to_next_event` (time from a size step at exponential growth).
- `names.py` - string constants and enums (`VB, VI, VC, VD` size labels; `CellType`, `EventType`, `ManagerType`).
- `models/` - the actual models: `concurrent_constriction_linear_model.py` (CCL), `simple_constriction_model.py` (SC), `concurrent_process.py` (CP), `adder_per_origin_components.py` (APO: shared cell/initiation/division building blocks that the others extend).
- `simple_simulation.py` - a plain discrete-generation version of the constriction model (no event queue): `run_simulation(config)` gives a DataFrame of `Vb, Vi, Vc, Vd` per generation; also a linearized-max variant (`linearized_max_constriction_simulation`).
- `old_code/` - earlier versions, kept for reference.

## Adding a model

1. Add `CellType` / `EventType` members in `names.py`.
2. In a new file under `models/`, subclass `Cell` (or `ApoCell`) with `@register_cell_type`, and write the events with `@register_event_type`; each event's `execute()` returns its `Actions`.
3. Add any new parameters to `SimulationConfig`, then use `create_sim` as in `run_example.py`.

## Known rough edges

- `testing_timing_noise_effect.py` uses a non-package import (`from size_helper import ...`) and will not run as is.
- `run_example.py` is a usage example, not a test suite (it was renamed from `run_tests.py`, which the repo's `.gitignore` excludes).
- Its own TODOs: a simpler run interface (`sim.run()` -> `extract_data(cells)`), and a data-extraction helper.
