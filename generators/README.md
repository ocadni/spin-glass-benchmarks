# Instance generators

Python generators for the benchmark problem families, writing files in the
[instance file format](https://ocadni.github.io/spin-glass-benchmarks/file_format.html).
Use the pinned generator environment, otherwise regenerated instances may not
be byte-identical to the published ones:

```bash
conda env create -f environments/generators.yml
conda activate sgbench-generators
```

The SK instances in [`instances/sk/`](../instances/sk/) and the RRG
instances in [`instances/rrg/`](../instances/rrg/) were produced with these
generators (see [`scripts/`](../scripts/) for the full SK set and the
[main README](../README.md#generating-instances) for the full RRG set). The
EA3D benchmark instances come from Del Bono et al. (PNAS 2026). The EA2D and
XORSAT generators work, but no benchmark instances have been published with
them yet.

## Command line

The main entry point is `generator.py`, which handles every family:

```bash
python generators/generator.py sk 100 --seed 12345 --outdir instances/sk                  # SK, N = 100
python generators/generator.py ea --L 10 --dim 3 --seed 1 --outdir instances/ea3d         # EA3D, N = 1000
python generators/generator.py rrg 1000 --degree 3 --seed 1 --outdir instances/rrg        # random regular graph
python generators/generator.py xorsat 13 --seed 1 --outdir instances/xorsat               # 3-XORSAT, K = 13
```

Common options: `--seed` (required), `--meanJ` (mean coupling, default 0),
`--distribution` (`gaussian` or `rademacher`), `--field` (constant external
field). `generator.py` writes to `<outdir>/N<N>/`, so pass the family folder
as `--outdir`. Run with `--help` for all options.

The per-family scripts (`generate_sk.py`, `generate_ea.py`, `generate_rrg.py`,
`generate_xorsat.py`) take the same options but add the family folder
themselves: with the default `--outdir instances`, they write to
`instances/<family>/N<N>/`. [`scripts/generate_random_seed_systematic.sh`](../scripts/generate_random_seed_systematic.sh)
uses them.

## Conventions

- **SK**: complete graph, couplings with standard deviation $1/\sqrt{N}$
  (the normalization is stored in the file).
- **EA**: periodic square (`--dim 2`) or cubic (`--dim 3`) lattice with
  $N = L^{d}$, unit-variance couplings.
- **RRG**: random regular graph of the given degree, unit-variance couplings.
  For degree 3 (the benchmark set) the graph is uniform over simple regular
  graphs: configuration-model pairings with self-loops or repeated edges are
  rejected.
- **XORSAT**: `N` is the number $K$ of physical variables; each 3-spin clause
  is quadratized with an auxiliary spin, so the file has $2K$ Ising spins.
  $K$ must satisfy $K \equiv 1$ or $3 \pmod 6$.

The mathematical definitions are on the
[Problems page](https://ocadni.github.io/spin-glass-benchmarks/problem_definition.html).

## Modules

| File | Contents |
|------|----------|
| `generator.py` | Command-line entry point for all families |
| `generate_sk.py`, `generate_ea.py`, `generate_rrg.py`, `generate_xorsat.py` | One generator per family (importable functions and command line) |
| `generate_pairwise_instance.py` | Builds an SK, EA, or RRG instance as an in-memory `PairwiseInstance` and writes it under `instances/` |
| `pairwise_instance.py` | `PairwiseInstance`: in-memory representation of a pairwise Ising instance |
| `pairwise_io.py` | Reading and writing instance files (`load_pairwise_instance`, header parsing) |
| `_file_writer.py` | Fast writer and file-naming rules shared by the generators |

The tests are in [`tests/`](../tests/).
