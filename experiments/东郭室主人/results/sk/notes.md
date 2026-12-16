**Success probability and TTS**

For `N = 2000, seed = 3001741`, we ran **FIM-VAN** (`--profile standard`) for 5 independent blind runs (`seeds = 2026..2030`) with no reference-energy early stopping and no FEM warm start. Success is measured against the benchmark reference energy (`-0.759931` per spin) within the official $10^{-6}$ tolerance (all 5 runs reached `-0.7599306700`, gap `+3.30e-07` per spin, i.e., `success_probability = 1.0`).

**Hardware and timing breakdown**

All runs executed on one **NVIDIA RTX 6000D** GPU (CUDA TF32 disabled, FP64 incremental energy tracking) paired with **32 CPU worker threads** for the C11 subspace cavity recombination stage. Every reported wall-clock time (`average_time = 43.6608` s, range `42.792–44.933` s) includes from-scratch per-instance neural network training:

- Stage A (from-scratch closed-loop FIM-VAN training, 50 steps): `~20.30` s mean (`19.575–21.291` s)
- Stage B (autoregressive sampling + hybrid staggered FIM-Block-MH + local MC): `~5.98` s mean (`5.916–6.098` s)
- Stage C (native C11 inhomogeneous-T SA, Tabu/EO breakout, and $\mathbb{Z}_2$-aligned consensus-pinned subspace cavity recombination + FP64 greedy polish): `~14.41` s mean (`14.257–14.566` s)
- Remaining overhead (instance file I/O, greedy 4-spin strong-bond ordering, and FP64 pool scoring): `~2.97` s mean

**Independent witness verification**

The final spin configuration $s \in \{-1,+1\}^{2000}$ was exported and re-evaluated independently in double precision (FP64) directly from `instances/sk/N2000/sk_couplings_N2000_J0_seed3001741.txt`, matching the reported `min_energy = -0.75993067` to machine precision (`2.22e-16` discrepancy).
