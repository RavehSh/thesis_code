# ThesisCode

## Chapter 1 figures
`size_regulation_graphs.py` (repo root) generates the Part 1 (size regulation) results figures: bootstrapped correlations / partial correlations / regression slopes vs. growth rate, as 95% intervals. Run `python size_regulation_graphs.py [--only fig_N]`; output goes to `out/size_regulation/`. Set `INCLUDE_MUTANTS = True` at the top to add the mut_before/mut_after datasets. New statistics: add a `Stat` to `STATS`, then a `fig_N` function.

## Layout
`ProteomeSim/` (Part 2 simulations; see `ProteomeSim/CLAUDE.md`) is a package: run scripts from the repo root with `python -m ProteomeSim.<folder>.<script>`. Code not used in the thesis lives in `unused/` (each subfolder has an `UNUSED.md`).

