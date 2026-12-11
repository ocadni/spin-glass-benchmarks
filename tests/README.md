# Tests

This folder contains the development-time tests for the instance generators,
the instance I/O code, and the benchmark instances committed to the repository.

## Running the tests

```bash
conda activate sgbench-generators   # or any environment with numpy, networkx, pytest
python -m pytest tests
```

## Current tests

| File | What it checks |
|---|---|
| `test_generators.py` | SK, EA, RRG, and XORSAT generators: number of couplings, fields, seed reproducibility, and coupling statistics (see [`tests_lists.md`](tests_lists.md)) |
| `generators/test_pairwise_instance.py` | In-memory representation of pairwise instances |
| `generators/test_pairwise_io.py` | Reading and writing the [instance file format](https://ocadni.github.io/spin-glass-benchmarks/file_format.html) |
| `generators/test_reference_instances.py` | The instances committed under `instances/` (see below) |

`plots/` contains helper scripts to visualize coupling distributions of
generated instances; they are not tests.

## Checks on the committed instances

`generators/test_reference_instances.py` checks every file under `instances/`:

- **SK**: each file is regenerated from the parameters in its header
  (`N`, `meanJ`, `distribution`, `field`, `seed`) with `generators/generate_sk.py`
  and must be byte-identical to the committed file. This guarantees that the
  full SK set on Hugging Face can be reproduced from the generator.
- **EA3D**: these instances are taken from Del Bono et al. (PNAS 2026) and
  cannot be regenerated. Each file must be a well-formed instance on a periodic
  cubic lattice: `dim=3` header, $N = L^3$, zero fields, and exactly the $3N$
  nearest-neighbour couplings.

New instance families should add an equivalent check when their instances are
committed.

## Solver tests

There are currently no automated tests of the solvers in
`experiments/sapienza/code/`. A useful addition would be a regression test that
runs each solver on a small committed instance with a fixed seed on CPU and
compares the resulting energy with a stored reference value.

The former snapshot of test instances (`tests/data/instances/`) and the parity
tests of the old `solvers_v2` package (`test_baseline_parity.py`,
`tests/data/solver_baselines/`) have been removed; they remain available in the
git history.
