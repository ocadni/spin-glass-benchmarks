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
├── rrg/N<N>/rrg_couplings_N<N>_J0_seed<seed>.txt
└── reference_gs/ea3d/N1000/energies.csv   # best-known ground-state energies
```

| Family | Sizes | Instances (full set) | Origin |
|--------|-------|----------------------|--------|
| `sk` | N = 50 … 2000 (12 sizes) | 100 per size | Generated with [`generators/`](../generators/); reproducible bit for bit |
| `ea3d` | N = 1000, 2744 | 200 and 10 | Del Bono, Ricci-Tersenghi & Zamponi, PNAS 2026 |
| `rrg` | N = 32 … 1024 (6 sizes) | 100 per size | Random 3-regular graphs, generated with [`generators/`](../generators/); reproducible bit for bit |

## Downloading the full sets

```bash
pip install huggingface_hub
python instances/download_instances.py --info                   # list what is available
python instances/download_instances.py --type sk                # one family
python instances/download_instances.py --type ea3d --N 2744     # one size
python instances/download_instances.py --type rrg --N 1024      # one RRG size
python instances/download_instances.py --type all               # everything
```

Files are saved under `instances/<family>/N<N>/`, next to the committed
sample, and are ignored by git.

The RRG set can also be regenerated bit for bit with the generator (seed of
instance `i` = 0 … 99 at size `N`: `4030000000 + 100 N + i`):

```bash
for N in 32 64 128 256 512 1024; do
  for i in $(seq 0 99); do
    python generators/generator.py rrg $N --degree 3 \
      --seed $((4030000000 + 100 * N + i)) --outdir instances/rrg
  done
done
```

## Reference ground-state energies

[`reference_gs/ea3d/N1000/energies.csv`](reference_gs/ea3d/N1000/energies.csv)
gives a reference ground-state energy per spin (`seed`, `energy`) for each of
the 200 EA3D instances with N = 1000, taken from Del Bono et al. (PNAS 2026).
These are the lowest energies found in that work, checked against longer
simulations: they are best-known energies, not proven ground states. The
results tables mark energies that match these values. No such reference is
provided for SK, for RRG, or for EA3D at N = 2744; there, success is measured against
the best energy found (see the `notes.md` of each submission).
