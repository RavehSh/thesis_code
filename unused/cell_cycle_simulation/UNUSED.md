# UNUSED

Original event-driven cell-cycle simulation framework (formerly `simulations/`). Not used in the thesis results,
kept as a possible starting point for future work.

- Core: `cell.py`, `cell_manager.py`, `event.py`, `simulation.py`, `factory.py`, `configuration.py`, `names.py` (string constants/enums), `size_helper.py`.
- `models/`: concrete cell types and events (concurrent constriction linear, concurrent process, simple constriction, adder per origin).
- `simple_simulation.py`: standalone simpler simulation. `old_code/`: earlier versions.
- Known fragile: `testing_timing_noise_effect.py` uses a non-package import (`from size_helper import ...`).
