# Previous EA3D parameter scans

Earlier Population Annealing and Global Annealing runs on the EA3D instances,
kept for reference. They were used for a previous version of the EA3D results
tables and have since been replaced by the runs in
[`../results/ea3d/summary.csv`](../results/ea3d/summary.csv) (see
[`../results/ea3d/notes.md`](../results/ea3d/notes.md)). Nothing in this folder
is read by the website.

| Folder | Instances |
|--------|-----------|
| `multiple_instances_L10/` | EA3D, $L = 10$ ($N = 1000$), 200 instances |
| `multiple_instances_L14/` | EA3D, $L = 14$ ($N = 2744$), 10 instances |

Files in each folder:

| File | Contents |
|------|----------|
| `best_energies.txt` | Reference energy per spin of each instance (`seed energy`) |
| `{GA,PA}_alternative_summary.csv` | One row per instance and number of temperatures: runs, best energy, success rate, average time, TTS at 99% |
| `{GA,PA}_alternative_best_summary.csv` | The row with the lowest TTS for each instance |

The scripts in `multiple_instances_L10/` built these files from the raw run
outputs (not included), in this order: `summarize_alternative_results.py`,
`select_best_parameters.py`, then `publish_to_website_summary.py`, which
appended the best rows to the website `summary.csv` at the time.
