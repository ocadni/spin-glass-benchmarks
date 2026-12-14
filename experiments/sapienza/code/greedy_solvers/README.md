# Zero-temperature descent solvers

C implementation of the Greedy, Reluctant, and Random zero-temperature
descents, plus the scripts used to produce the `sapienza` results. The
algorithms are described in
[`experiments/sapienza/README.md`](../../README.md#zero-temperature-descents),
and the protocol of the reported runs is in the `notes.md` of each family in
[`../../results/`](../../results/).

## Build and run

```bash
cc -O3 -std=c11 greedy.c -lm -o greedy
./greedy INSTANCE --num-spins N --instance-seed SEED --mode greedy|reluctant|random \
    [--pop-size R] [--sweeps S] [--seed RUN_SEED] [--zero_fields true|false]
```

`./greedy --help` lists all options. Each run prints one line to stdout:

```text
mean_flips N instance_seed run_seed min_energy_per_spin elapsed_seconds
```

The compiled binary is not committed; build it on your machine as above
(`run_greedy_sk.sh` also builds it automatically).

## Files

| File | Purpose |
|------|---------|
| `greedy.c` | The solver |
| `run_greedy_sk.sh` | Runs the solver on every SK instance of the given sizes on a local machine and appends to `results.txt`. Settings via environment variables: `MODE`, `POP_SIZE`, `SWEEPS`, `INSTANCES_ROOT`, `RESULTS_FILE`, `MAX_INSTANCES_PER_N`. Example: `MODE=reluctant bash run_greedy_sk.sh 50 100 200` |
| `run_all.sh` | Repeats `run_greedy_sk.sh` 1000 times over all SK sizes |
| `run_greedy_sk_dariah.pbs`, `run_greedy_ea3d_dariah.pbs`, `run_greedy_rrg_dariah.pbs` | PBS batch jobs used on the cluster for the reported SK, EA3D and RRG runs (all three modes); each job writes its own part files under `results_parts/` (`results_parts_rrg/` for RRG) |
| `run_all_dariah.sh`, `run_all_ea3d_dariah.sh`, `run_all_rrg_dariah.sh` | Submit those PBS jobs with `qsub` (1000 jobs for SK and EA3D, 100 jobs of 100 repeats for RRG) |
| `merge_results.sh` | Merges the part files written by the SK and EA3D PBS jobs into the final `results_*.txt` files (for RRG, concatenate `results_parts_rrg/results_<mode>_*.txt`) |
| `analyzer.py` | Converts a results file into rows of `results/<family>/summary.csv` (energy, success probability, TTS). Pass `--input`, `--output`, `--program-name` (`Greedy`, `Reluctant` or `Random`) and `--hardware` |

The PBS scripts are specific to the cluster used for the reported runs
(queue names and conda setup); adapt them before using them elsewhere.
