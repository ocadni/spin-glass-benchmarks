# Legacy support modules

These modules come from earlier machine-learning-assisted Monte Carlo code
(originally written for the 2D Edwards-Anderson model). The annealing solvers
in [`../../Modern/optimization/`](../../Modern/optimization/) import them;
they are not meant to be run on their own. `solver.py` and the Modern modules
add this folder to `sys.path` automatically.

| File | Contents | Used by the Modern solvers |
|------|----------|----------------------------|
| `made.py` | MADE autoregressive network (single masked linear layer), training and retraining routines | Yes (global annealing) |
| `global_steps.py` | Sampling configurations from a trained MADE and global Metropolis–Hastings moves | Yes (global annealing) |
| `device_utils.py` | Device selection (CUDA, MPS, CPU), cache clearing, synchronization | Yes |
| `utilities.py` | Energy computation, temperature/β schedules, specific heat, correlation helpers | Yes (`compute_energy`) |
| `geometry.py` | Spin orderings on 2D lattices (spiral, stripe, patches) | Imported, not used by the benchmark runs |
| `data_loads.py` | Loaders for the training data of the original 2D EA project (`dati_PT/` folders, not included) | Imported, not used by the benchmark runs |

The algorithms and the settings of the reported runs are described in
[`experiments/sapienza/README.md`](../../../../README.md#annealing-methods).
