# Annealing solvers

GPU/CPU (PyTorch) implementations of Simulated Annealing (SA), Population
Annealing (PA), and Global Annealing (GA). The algorithms and the settings of
the reported runs are described in
[`experiments/sapienza/README.md`](../../README.md#annealing-methods).

## Running a solver

Use the command-line wrapper
[`Modern/optimization/solver.py`](Modern/optimization/solver.py), from the
repository root, in one of the solver [environments](../../../../environments/):

```bash
python experiments/sapienza/code/annealing_solvers/Modern/optimization/solver.py \
  instances/sk/N50/sk_couplings_N50_J0_seed1051732.txt pa \
  --population-size 1024 --num-steps-mc 10 --num-temps 10 --quench --seed 1
```

`--help` lists all options. The published runs use `--quench`, the `logT`
schedule, and the settings listed in the `notes.md` of each family. The
[tutorial notebook](../../../../example_notebook/tutorial.ipynb) reproduces
some of the published results step by step.

## Layout

| Path | Contents |
|------|----------|
| `Modern/optimization/solver.py` | Command-line entry point for `sa`, `pa`, and `ga` |
| `Modern/optimization/simulated_annealing.py`, `population_annealing.py`, `global_annealing.py` | The three annealing algorithms |
| `Modern/optimization/monte_carlo.py` | Instance reading, temperature schedules, Metropolis sweeps (checkerboard or sequential), energies, and the final T = 0 quench |
| `Legacy/packages/` | Support modules imported by the solvers (MADE network, global moves, device helpers); see its [README](Legacy/packages/README.md) |
| `Modern/analyzer.py` | Summarizes raw PA result files into per-instance statistics (energy, success probability, TTS) |
| `Modern/to_website_summary.py`, `Modern/update_website_summary.py` | Turn the raw outputs of the cluster runs into the rows of `results/<family>/summary.csv`. `update_website_summary.py` is the current one; `to_website_summary.py` produced an earlier version of the SK summary |

The analysis scripts read the raw outputs of the cluster batch jobs used for
the reported runs, which are not part of the repository. They document how
`summary.csv` was built and need adapting to be reused.
