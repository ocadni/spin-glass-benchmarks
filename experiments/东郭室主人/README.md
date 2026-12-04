# 东郭室主人 (Master of Dongguo Mansion)

This folder contains the solver implementation, run scripts, and benchmark results submitted to `spin-glass-benchmarks` under the uploader name `东郭室主人` (**Master of Dongguo Mansion**). Results from this folder appear on the [Results](https://ocadni.github.io/spin-glass-benchmarks/results.html) page under `东郭室主人`.

| Folder | Contents |
|---|---|
| [`code/`](code/) | Standalone FIM-VAN + C11 subspace cavity solver (`run_indaco_sk_leaderboard.py`, `sk_block_van.py`, `run_sk_parisi_fem_benchmark.py`, `run_sk_fullscale_v3_hybrid.py`, `sk_kernel.c`) |
| [`results/sk/`](results/sk/) | `summary.csv` with reported runs and `notes.md` with per-stage timing and verification protocol |

The notation ($H$, $h_i^{\mathrm{loc}}$, $\Delta E_i$, sweep) follows the [Notation and conventions](https://ocadni.github.io/spin-glass-benchmarks/algorithms.html#sec-notation) section of the Algorithms page.

---

## FIM-VAN

**Definition.** **FIM-VAN** (Fill-in-the-Middle Variational Autoregressive Network with $\mathbb{Z}_2$-Aligned Subspace Cavity Recombination) is a cold-start (no cross-instance pretraining) neural-assisted solver that combines a physics-biased autoregressive block sampler with detailed-balance Fill-in-the-Middle global cluster moves and consensus-pinned subspace cavity recombination:

1. **Stage A — Strong-bond 4-spin packing & closed-loop variational Markov distillation (`SKFIMVAN`):** Spins are packed into strongly coupled 4-spin blocks along a greedy heavy-bond ordering and modeled via a causal masked autoregressive network augmented with exact physical coupling biases over intra-chain prefixes. The network is trained from scratch on the target instance using closed-loop persistent Markov distillation at target $\beta = 2.5$.
2. **Stage B — Staggered bidirectional FIM-Block-MH + local MC:** Configurations sampled from the trained network are refined across interleaved cycles of staggered window Fill-in-the-Middle block Metropolis–Hastings sweeps (covering 100% of spin blocks with FP64 incremental field tracking) and exact FP64 local Monte Carlo sweeps across an inverse-temperature ramp $\beta \in [1.0, 10.0]$.
3. **Stage C — $\mathbb{Z}_2$-aligned consensus-pinned subspace cavity recombination:** Candidate basins are cooled with inhomogeneous-temperature simulated annealing, broken out with dynamic-tenure Tabu / $\tau$-extremal optimization, and canonicalized up to global $\mathbb{Z}_2$ symmetry ($\mathbf{s} \leftrightarrow -\mathbf{s}$). Distinct elite pairs $(\mathbf{A}, \mathbf{B})$ with $\mathbf{A} \cdot \mathbf{B} \ge 0$ have their consensus spins frozen while their disagreement subspace $\mathcal{D} = \{i : A_i \neq B_i\}$ undergoes targeted cavity simulated annealing in native C11 (`sk_kernel.c`), followed by deterministic FP64 $T=0$ greedy polish.

**Rationale.** Purely autoregressive variational networks trained from scratch suffer on large disordered systems ($N \sim 2000$) from slow barrier-crossing during MCMC cooling and loss of basin diversity. Combining physics-biased block autoregressive proposals with staggered FIM block moves supplies diverse low-energy candidate basins without cross-instance pretraining, while consensus-pinned cavity recombination restricts expensive fine search to the much smaller active disagreement subspace between top basins, sharply reducing the wall-clock Time-to-Solution (including on-the-fly training time).

**Configuration of the reported runs.** For the reported `N = 2000, seed = 3001741` run (`--profile standard`), each run uses from-scratch training (`50` steps, batch size `64`, `d_model = 128`, `n_layers = 2`, `n_heads = 4`, block window `16`), `4` hybrid FIM-Block-MH + local MC cycles (`32` chains), and `128` Stage-C C11 trajectories (`7200` inhomo-SA sweeps, up to `12` rounds of `2200`-sweep subspace cavity recombination on up to `32` distinct elite pairs per round, `32` CPU workers) on a single **NVIDIA RTX 6000D** GPU. All `5` independent blind runs (`seeds 2026..2030`) hit the reference energy (`success_probability = 1.0`) in `43.6608` s mean wall time (including ~20.3 s neural training).

**Dependencies & reproduction.** Requires Python ($\ge 3.10$), PyTorch (with CUDA for GPU runs), NumPy, and a C11 compiler (`gcc` on Linux/macOS or MinGW `gcc` on Windows; compiled automatically on first run). Run from the root of `spin-glass-benchmarks` after downloading instances (via `python instances/download_instances.py --type sk --N 2000`):

```bash
python experiments/东郭室主人/code/run_indaco_sk_leaderboard.py \
  --sizes 2000 --seeds 3001741 \
  --profile standard --num-runs 5 --seed 2026 \
  --workers 32 --device cuda --program-name FIM-VAN \
  --out experiments/东郭室主人/results/sk_run
```
