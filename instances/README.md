# Instances

Benchmark instances in the
[instance file format](https://ocadni.github.io/spin-glass-benchmarks/file_format.html).
Only a sample of 5 instances per size is committed; the full sets are on
[Hugging Face](https://huggingface.co/datasets/Laplaxe/spin-glass-benchmarks).

```text
instances/
├── download_instances.py           # downloads the full sets from Hugging Face
├── sk/N<N>/sk_couplings_N<N>_J0_seed<seed>.txt
├── ea3d/N<N>/ea3d_couplings_N<N>_J0_seed<seed>.txt
└── verified_gs/ea3d/N1000/energies.csv
```

| Family | Sizes | Instances (full set) | Origin |
|--------|-------|----------------------|--------|
| `sk` | N = 50 … 2000 (12 sizes) | 100 per size | Generated with [`generators/`](../generators/); reproducible bit for bit |
| `ea3d` | N = 1000, 2744 | 200 and 10 | Del Bono, Ricci-Tersenghi & Zamponi, PNAS 2026 |

## Downloading the full sets

```bash
pip install huggingface_hub
python instances/download_instances.py --info                   # list what is available
python instances/download_instances.py --type sk                # one family
python instances/download_instances.py --type ea3d --N 2744     # one size
python instances/download_instances.py --type all               # everything
```

Files are saved under `instances/<family>/N<N>/`, next to the committed
sample, and are ignored by git.

## Verified ground states

[`verified_gs/ea3d/N1000/energies.csv`](verified_gs/ea3d/N1000/energies.csv)
gives the exact ground-state energy per spin (`seed`, `energy`) of all 200
EA3D instances with N = 1000. The results tables mark energies that match
these values. No exact ground states are available for SK or for EA3D at
N = 2744; there, success is measured against the best energy found (see the
`notes.md` of each submission).
