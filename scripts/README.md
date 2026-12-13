# Scripts

Maintenance scripts, run from the repository root.

| Script | Purpose |
|--------|---------|
| [`generate_results_tables.py`](generate_results_tables.py) | Reads every `experiments/<uploader>/results/<family>/summary.csv` (and `notes.md`) and regenerates the auto-generated tables in [`docs/results.qmd`](../docs/results.qmd). Energies matching a reference ground-state energy (best known, not proven) in [`instances/reference_gs/`](../instances/reference_gs/) are marked. Run it after adding or changing results, then render the site with `quarto render docs --to html`. |
| [`generate_random_seed_systematic.sh`](generate_random_seed_systematic.sh) | Regenerates the full systematic SK set (12 sizes × 100 seeds) with deterministic seeds, into `instances/sk/N<N>/` (override with `INSTANCES_DIR=...`). Use the `sgbench-generators` environment so that the files are byte-identical to the published ones. The EA2D, EA3D, and RRG loops are commented out (the published RRG set uses its own seeds; see the [main README](../README.md#generating-instances)). |

The seed of repetition `r` (1 to 100) for family offset `f` (1 for SK) at
size `N` is `BASE_SEED + f·10^6 + 1000·N + 3·r`, with `BASE_SEED = 1729`.
