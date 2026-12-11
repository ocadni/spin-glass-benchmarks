# Conda Environments

This folder holds the conda environments of the repository. Solvers and
generators use separate environments, so that the generator environment can
pin the exact versions needed for bit-for-bit reproducible instances.

| File | Environment name | Use for | Hardware |
|------|------------------|---------|----------|
| `solvers-core-gpu.yml` | `sgbench-solvers-gpu` | Running the reference solvers | NVIDIA GPU (Linux/Windows) |
| `solvers-core-cpu.yml` | `sgbench-solvers-core` | Running the reference solvers | CPU only, any OS |
| `solvers-core-mac-gpu.yml` | `sgbench-solvers-mac-gpu` | Running the reference solvers | Apple Silicon GPU (Metal/MPS) |
| `generators.yml` | `sgbench-generators` | Generating instances, running the tests | Any |

Most users only need one solver environment. The generator environment is
needed only to generate new instances or to check that generated instances
match the committed ones.

## Choosing a solver environment

- **NVIDIA GPU** (`nvidia-smi` works): `solvers-core-gpu.yml`. The CUDA
  toolkit is installed by conda through `pytorch-cuda`; no system CUDA is
  needed.
- **Apple Silicon Mac**: `solvers-core-mac-gpu.yml`, and run the solvers with
  `--device mps` (or the default `--device auto`).
- **Anything else** (Intel Mac, no GPU, quick tests): `solvers-core-cpu.yml`.

```bash
conda env create -f environments/solvers-core-gpu.yml      # or -cpu / -mac-gpu
conda activate sgbench-solvers-gpu                         # or sgbench-solvers-core / sgbench-solvers-mac-gpu
```

Then check that PyTorch sees the device:

```bash
python -c "import torch; print(torch.__version__, 'CUDA:', torch.cuda.is_available(), 'MPS:', torch.backends.mps.is_available())"
```

## What each environment contains

| | generators | solvers-core-cpu | solvers-core-mac-gpu | solvers-core-gpu |
|---|---|---|---|---|
| Python | 3.12.2 (pinned) | 3.12.2 | 3.12.2 | 3.12 |
| NumPy | 2.2.3 (pinned) | 2.2.3 | 2.2.3 | 2.2 |
| PyTorch | — | 2.7.0 (CPU build) | 2.7.0 (MPS build) | latest compatible, CUDA build |
| Other | pytest | pandas, networkx, tqdm, pytest, psutil, py-cpuinfo | same as CPU | same as CPU, unpinned |

The CPU and Mac environments pin exact versions; the GPU environment lets
conda pick the latest PyTorch and CUDA versions compatible with your driver.
`psutil` and `py-cpuinfo` are optional helpers for recording hardware
information; the solvers do not require them.

## Generator environment

```bash
conda env create -f environments/generators.yml
conda activate sgbench-generators
python -c "import sys, numpy as np; print(sys.version.split()[0], np.__version__)"   # must print: 3.12.2 2.2.3
```

Python and NumPy are pinned because the generated coupling values depend on
NumPy's random number generator. With other versions, regenerated SK instances
may not be byte-identical to the published ones, and
`tests/generators/test_reference_instances.py` will fail. If that happens,
recreate the environment:

```bash
conda env remove -n sgbench-generators
conda env create -f environments/generators.yml
```

## Typical workflow

```bash
# Run a reference solver
conda activate sgbench-solvers-gpu
python experiments/sapienza/code/annealing_solvers/Modern/optimization/solver.py \
  instances/ea3d/N1000/ea3d_couplings_N1000_J0_seed418527.txt sa \
  --population-size 256 --num-steps-mc 10 --num-temps 100

# Generate a new instance (optional)
conda activate sgbench-generators
python generators/generator.py sk 100 --seed 42 --outdir instances/sk
```

See the [repository README](../README.md#benchmark-annealing-solvers) for the
other solvers and options, and the
[tutorial notebook](../example_notebook/tutorial.ipynb) for a complete
workflow including result analysis.

## Updating an environment

When an environment file changes in the repository:

```bash
conda env update -f environments/solvers-core-gpu.yml --prune
```

## Troubleshooting

- **"CUDA out of memory"**: lower `--population-size` (and, for `ga`,
  `--batch-size`) on the `solver.py` command line, or use a CPU environment.
- **`torch.cuda.is_available()` prints `False` on a machine with an NVIDIA
  GPU**: check that the driver works (`nvidia-smi`), then recreate the GPU
  environment. A system-wide CUDA installation does not interfere with the
  conda-managed one.
- **The GPU is not used**: pass `--device cuda` (or `--device mps` on a Mac)
  explicitly and watch `nvidia-smi` while the solver runs.
