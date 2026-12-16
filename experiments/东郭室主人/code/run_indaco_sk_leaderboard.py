"""Sherrington-Kirkpatrick (SK) Benchmark Evaluation with FIM-VAN.

Runs the pure-cold-start (no cross-instance pretraining, no FEM warm start) FIM-VAN
pipeline on SK benchmark instances (`instances/sk/N*/*.txt`):

  Stage A: Closed-Loop Persistent Neural Variational Markov Distillation (`SKFIMVAN`)
           with Greedy Strong-Bond 4-spin packing & exact causal/FIM physics bias.
  Stage B: Hybrid Staggered Bidirectional FIM-Block-MH + Exact FP64 Incremental LocalMC.
  Stage C: Z2-Aligned Consensus-Pinned Subspace Cavity Recombination (`solve_sk_subspace_cavity`)
           + Pseudo-Gap Inhomogeneous-T SA (`solve_sk_inhomo_sa`) + O(N) Tabu Polish (`solve_sk_tabu`)
           in native C11 (`sk_kernel.c`), followed by strict FP64 verification directly against raw `.txt`.

Evaluates repeated blind runs (e.g., `--num-runs 5 --seed 2026` for seeds `2026..2030`)
and compares against reference energies & TTS in `experiments/sapienza/results/sk/summary.csv`
using the benchmark's `1e-6` per-spin energy tolerance.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import ctypes
import hashlib
import json
import math
import pathlib
import sys
import time
import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (str(HERE),):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_sk_parisi_fem_benchmark import SKNative, make_sk_sa_schedules
from run_sk_fullscale_v3_hybrid import run_sk_hybrid_inference
from sk_block_van import (
    SKFIMVAN,
    compute_strong_bond_4spin_order,
    spins_to_tokens,
    tokens_to_spins_torch,
    train_sk_van_closed_loop,
)

INDACO_TOL = 1e-6
PARISI_CONSTANT = -0.763166726566547


class IndacoSKNative(SKNative):
    """Extends SKNative with Consensus-Pinned Subspace Cavity Recombination (`solve_sk_subspace_cavity`)."""

    def __init__(self, build_dir: pathlib.Path):
        super().__init__(build_dir)
        self.lib.solve_sk_subspace_cavity.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self.lib.solve_sk_subspace_cavity.restype = ctypes.c_int

    def run_subspace_cavity(
        self,
        J32: np.ndarray,
        base_state: np.ndarray,
        sub_idx: np.ndarray,
        t_hot: np.ndarray,
        t_cold: np.ndarray,
        seed: int,
    ) -> tuple[np.ndarray, float]:
        n = J32.shape[0]
        base = np.ascontiguousarray(base_state, dtype=np.int8)
        idx = np.ascontiguousarray(sub_idx, dtype=np.int32)
        th = np.ascontiguousarray(t_hot, dtype=np.float32)
        tc = np.ascontiguousarray(t_cold, dtype=np.float32)
        best = np.empty(n, dtype=np.int8)
        be = np.zeros(1, dtype=np.float64)
        ptr = lambda a: ctypes.c_void_p(a.ctypes.data)
        code = self.lib.solve_sk_subspace_cavity(
            n, ptr(J32), ptr(base), ptr(idx), int(len(idx)),
            ptr(th), ptr(tc), int(len(th)), int(seed), ptr(best), ptr(be),
        )
        if code:
            raise RuntimeError(f"solve_sk_subspace_cavity failed ({code})")
        return best, float(be[0])


def fast_load_indaco_sk(path: pathlib.Path) -> tuple[dict[str, str], np.ndarray, str]:
    """Load Indaco V0 SK file directly into symmetric FP64 matrix J64."""
    with path.open("r", encoding="utf-8") as f:
        hdr = f.readline().strip()
        meta = dict(tok.split("=", 1) for tok in hdr[1:].split() if "=" in tok)
    n = int(meta["N"])
    nf = int(meta["num_fields"])
    nc = int(meta["num_couplings"])

    if nf > 0:
        arr_f = np.loadtxt(path, skiprows=1, max_rows=nf, dtype=np.float64)
        if arr_f.ndim == 1:
            arr_f = arr_f[None, :]
        if np.any(np.abs(arr_f[:, 1]) > 0.0):
            raise ValueError(f"Non-zero longitudinal fields found in {path}, unsupported by H=-0.5*s^T*J*s")

    arr_c = np.loadtxt(path, skiprows=1 + nf, max_rows=nc, dtype=np.float64)
    if arr_c.ndim == 1:
        arr_c = arr_c[None, :]
    ii = arr_c[:, 0].astype(np.int64)
    jj = arr_c[:, 1].astype(np.int64)
    vv = arr_c[:, 2]
    assert np.all((ii >= 0) & (ii < jj) & (jj < n)), f"Invalid edge indices in {path}"

    J64 = np.zeros((n, n), dtype=np.float64)
    J64[ii, jj] = vv
    J64[jj, ii] = vv
    sha = hashlib.sha256(J64.tobytes()).hexdigest()
    return meta, np.ascontiguousarray(J64, dtype=np.float64), sha


def load_sapienza_references(csv_path: pathlib.Path) -> dict[tuple[int, str], dict]:
    """Parse official Indaco leaderboard references & fastest TTS per (N, seed)."""
    by_key: dict[tuple[int, str], list[dict]] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (int(row["N"]), row["seed"])
            by_key.setdefault(key, []).append(row)

    out: dict[tuple[int, str], dict] = {}
    for key, rows in by_key.items():
        ref_e = min(float(r["min_energy"]) for r in rows)
        solved_rows = [r for r in rows if float(r["min_energy"]) <= ref_e + INDACO_TOL]
        best_tts_row = min(
            solved_rows,
            key=lambda r: float(r["TTS"]) if math.isfinite(float(r["TTS"])) else float("inf"),
        )
        out[key] = {
            "ref_e": ref_e,
            "best_tts_algo": best_tts_row["program_name"],
            "best_tts_sec": float(best_tts_row["TTS"]),
            "best_tts_p": float(best_tts_row["success_probability"]),
            "sa_row": next((r for r in rows if r["program_name"] == "Simulated Annealing"), None),
            "pa_row": next((r for r in rows if r["program_name"] == "Population Annealing"), None),
        }
    return out


def fp64_energy_per_spin(J64: np.ndarray, spins: np.ndarray) -> float:
    sf = np.asarray(spins, dtype=np.float64)
    assert np.all((sf == 1.0) | (sf == -1.0))
    return float(-0.5 * (sf @ (J64 @ sf))) / float(J64.shape[0])


def fp64_greedy_polish(J64: np.ndarray, state: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact deterministic FP64 0-T greedy polish guaranteeing a strict local minimum."""
    s = np.array(state, dtype=np.int8, copy=True)
    n = J64.shape[0]
    h = J64 @ s.astype(np.float64)
    for _ in range(32):
        moved = False
        for i in range(n):
            de = 2.0 * float(s[i]) * float(h[i])
            if de < -1e-11:
                s_new = -s[i]
                s[i] = s_new
                h += (2.0 * float(s_new)) * J64[i]
                moved = True
        if not moved:
            break
    return s, fp64_energy_per_spin(J64, s)


def z2_canonicalize_and_dedup(
    J64: np.ndarray, states: np.ndarray, *, max_keep: int, min_hamming_frac: float = 0.015
) -> list[tuple[np.ndarray, float]]:
    """Deduplicate candidate basins up to global Z2 flip s <-> -s, sorted by exact FP64 energy."""
    n = J64.shape[0]
    Sf = states.astype(np.float64)
    es = -0.5 * np.sum(Sf * (Sf @ J64), axis=1, dtype=np.float64) / float(n)
    order = np.argsort(es)
    kept: list[tuple[np.ndarray, float]] = []
    min_abs_dot = (1.0 - 2.0 * min_hamming_frac) * n
    for idx in order:
        cand = states[int(idx)]
        if cand[0] < 0:
            cand = (-cand).astype(np.int8)
        cf = cand.astype(np.float64)
        if all(abs(float(np.dot(cf, ks.astype(np.float64)))) < min_abs_dot for ks, _ in kept):
            kept.append((cand.copy(), float(es[int(idx)])))
            if len(kept) >= max_keep:
                break
    return kept


def get_size_config(n: int, device: torch.device, profile: str = "standard") -> dict:
    """Return compute-matched FIM-VAN + C11 Subspace Cavity schedule per system size."""
    if profile not in ("standard", "sniper"):
        raise ValueError(f"Unknown profile={profile!r}; expected 'standard' or 'sniper'")

    if device.type != "cuda":
        if profile == "sniper":
            if n <= 100:
                return dict(steps=45, bs=48, d_model=64, w_blk=4 if n >= 100 else 2, n_chains=24, n_c11_chains=24, n_cycles=5, lmc_per_cyc=8, sa_sweeps=900, sub_sweeps=600, sub_rounds=4, tabu_mult=24, eo_mult=0, elite_cap=32, n_waves=2, wave_chains=16)
            if n <= 200:
                return dict(steps=45, bs=32, d_model=64, w_blk=4, n_chains=20, n_c11_chains=24, n_cycles=5, lmc_per_cyc=8, sa_sweeps=1100, sub_sweeps=700, sub_rounds=5, tabu_mult=22, eo_mult=0, elite_cap=32, n_waves=2, wave_chains=16)
            if n <= 400:
                return dict(steps=36, bs=24, d_model=64, w_blk=8, n_chains=16, n_c11_chains=24, n_cycles=5, lmc_per_cyc=8, sa_sweeps=1400, sub_sweeps=800, sub_rounds=5, tabu_mult=20, eo_mult=0, elite_cap=36, n_waves=2, wave_chains=16)
            if n <= 1000:
                return dict(steps=24, bs=16, d_model=64, w_blk=8, n_chains=32, n_c11_chains=40, n_cycles=5, lmc_per_cyc=8, sa_sweeps=1800, sub_sweeps=900, sub_rounds=6, tabu_mult=18, eo_mult=20, elite_cap=36, n_waves=2, wave_chains=24)
            return dict(steps=16, bs=12, d_model=64, w_blk=16, n_chains=32, n_c11_chains=40, n_cycles=5, lmc_per_cyc=10, sa_sweeps=2500, sub_sweeps=1000, sub_rounds=6, tabu_mult=16, eo_mult=25, elite_cap=40, n_waves=2, wave_chains=24)

        if n <= 100:
            return dict(steps=55, bs=48, d_model=64, w_blk=4 if n >= 100 else 2, n_chains=24, n_c11_chains=24, n_cycles=6, lmc_per_cyc=10, sa_sweeps=900, sub_sweeps=600, sub_rounds=3, tabu_mult=24, eo_mult=0, elite_cap=32, n_waves=1, wave_chains=0)
        if n <= 200:
            return dict(steps=45, bs=32, d_model=64, w_blk=4, n_chains=20, n_c11_chains=20, n_cycles=6, lmc_per_cyc=10, sa_sweeps=1000, sub_sweeps=650, sub_rounds=3, tabu_mult=20, eo_mult=0, elite_cap=32, n_waves=1, wave_chains=0)
        if n <= 400:
            return dict(steps=36, bs=24, d_model=64, w_blk=8, n_chains=16, n_c11_chains=16, n_cycles=6, lmc_per_cyc=10, sa_sweeps=1200, sub_sweeps=700, sub_rounds=3, tabu_mult=18, eo_mult=0, elite_cap=32, n_waves=1, wave_chains=0)
        if n <= 1000:
            return dict(steps=24, bs=16, d_model=64, w_blk=8, n_chains=32, n_c11_chains=32, n_cycles=6, lmc_per_cyc=10, sa_sweeps=1600, sub_sweeps=800, sub_rounds=4, tabu_mult=16, eo_mult=20, elite_cap=32, n_waves=1, wave_chains=0)
        return dict(steps=16, bs=12, d_model=64, w_blk=16, n_chains=32, n_c11_chains=32, n_cycles=6, lmc_per_cyc=12, sa_sweeps=2200, sub_sweeps=900, sub_rounds=4, tabu_mult=14, eo_mult=25, elite_cap=32, n_waves=1, wave_chains=0)

    # CUDA (RTX 6000D + multi-core C11) tuned config avoiding kernel-launch overhead at large N
    if profile == "sniper":
        if n <= 100:
            return dict(steps=60, bs=64, d_model=96, w_blk=4 if n >= 100 else 2, n_chains=32, n_c11_chains=64, n_cycles=5, lmc_per_cyc=6, sa_sweeps=1500, sub_sweeps=900, sub_rounds=6, tabu_mult=24, eo_mult=0, elite_cap=40, n_waves=2, wave_chains=48)
        if n <= 400:
            return dict(steps=60, bs=64, d_model=128, w_blk=4 if n <= 200 else 8, n_chains=32, n_c11_chains=64, n_cycles=5, lmc_per_cyc=6, sa_sweeps=2400, sub_sweeps=1200, sub_rounds=8, tabu_mult=24, eo_mult=15, elite_cap=40, n_waves=2, wave_chains=48)
        if n <= 1000:
            return dict(steps=60, bs=64, d_model=128, w_blk=8, n_chains=32, n_c11_chains=96, n_cycles=4, lmc_per_cyc=4, sa_sweeps=4800, sub_sweeps=1800, sub_rounds=10, tabu_mult=24, eo_mult=30, elite_cap=40, n_waves=2, wave_chains=64)
        if n <= 1600:
            return dict(steps=55, bs=64, d_model=128, w_blk=16, n_chains=32, n_c11_chains=160, n_cycles=4, lmc_per_cyc=4, sa_sweeps=7200, sub_sweeps=2400, sub_rounds=14, tabu_mult=26, eo_mult=40, elite_cap=48, n_waves=3, wave_chains=96)
        return dict(steps=55, bs=64, d_model=128, w_blk=16, n_chains=32, n_c11_chains=192, n_cycles=4, lmc_per_cyc=4, sa_sweeps=9000, sub_sweeps=2800, sub_rounds=16, tabu_mult=28, eo_mult=50, elite_cap=48, n_waves=3, wave_chains=128)

    if n <= 100:
        return dict(steps=60, bs=64, d_model=96, w_blk=4 if n >= 100 else 2, n_chains=32, n_c11_chains=32, n_cycles=5, lmc_per_cyc=6, sa_sweeps=900, sub_sweeps=600, sub_rounds=4, tabu_mult=24, eo_mult=0, elite_cap=32, n_waves=1, wave_chains=0)
    if n <= 400:
        return dict(steps=60, bs=64, d_model=128, w_blk=4 if n <= 200 else 8, n_chains=32, n_c11_chains=32, n_cycles=5, lmc_per_cyc=6, sa_sweeps=1400, sub_sweeps=800, sub_rounds=4, tabu_mult=20, eo_mult=0, elite_cap=32, n_waves=1, wave_chains=0)
    if n <= 1000:
        return dict(steps=60, bs=64, d_model=128, w_blk=8, n_chains=32, n_c11_chains=64, n_cycles=4, lmc_per_cyc=4, sa_sweeps=3600, sub_sweeps=1400, sub_rounds=8, tabu_mult=22, eo_mult=25, elite_cap=32, n_waves=1, wave_chains=0)
    if n <= 1600:
        return dict(steps=55, bs=64, d_model=128, w_blk=16, n_chains=32, n_c11_chains=96, n_cycles=4, lmc_per_cyc=4, sa_sweeps=5600, sub_sweeps=1800, sub_rounds=10, tabu_mult=22, eo_mult=35, elite_cap=32, n_waves=1, wave_chains=0)
    return dict(steps=50, bs=64, d_model=128, w_blk=16, n_chains=32, n_c11_chains=128, n_cycles=4, lmc_per_cyc=4, sa_sweeps=7200, sub_sweeps=2200, sub_rounds=12, tabu_mult=24, eo_mult=40, elite_cap=32, n_waves=1, wave_chains=0)


def solve_indaco_instance(
    native: IndacoSKNative,
    inst_path: pathlib.Path,
    ref_info: dict,
    *,
    device: torch.device,
    seed: int,
    workers: int,
    profile: str = "standard",
) -> tuple[dict, np.ndarray]:
    """Run closed-loop FIM-VAN + Hybrid FIM-MH + C11 Subspace Cavity Recombination on one SK instance."""
    t_total0 = time.perf_counter()
    meta, J64, sha = fast_load_indaco_sk(inst_path)
    n = J64.shape[0]
    pad = (4 - (n % 4)) % 4
    n_pad = n + pad
    J32 = np.ascontiguousarray(J64, dtype=np.float32)

    if pad > 0:
        J_pad32 = np.zeros((n_pad, n_pad), dtype=np.float32)
        J_pad32[:n, :n] = J32
    else:
        J_pad32 = J32

    cfg = get_size_config(n, device, profile=profile)
    perm = compute_strong_bond_4spin_order(J_pad32)
    inv_perm = np.argsort(perm)
    J_ord32 = J_pad32[np.ix_(perm, perm)].astype(np.float32)

    # --- Stage A: Closed-Loop FIM-VAN Training (pure cold start, NO FEM) ---
    torch.manual_seed(seed)
    model = SKFIMVAN(J_ord32, d_model=cfg["d_model"], n_layers=2, n_heads=4, use_physics_bias=True).to(device)
    tr = train_sk_van_closed_loop(
        model,
        beta_target=2.5,
        beta_start=0.5,
        steps=cfg["steps"],
        batch_size=cfg["bs"],
        lr=3e-3,
        loop_accept_mode="metropolis",
        window_blocks=cfg["w_blk"],
        sweep_every=max(8, cfg["steps"] // 6),
        sweep_batch=min(24, cfg["bs"]),
        n_loop_sweeps=2,
        distill_weight=0.08,
        persistent_chains=True,
        seed=seed,
        log_every=0,
    )

    # --- Stage B: AR Pool + Hybrid Staggered FIM-Block-MH + LocalMC ---
    def _toks_to_orig(toks: torch.Tensor) -> np.ndarray:
        sp_p = tokens_to_spins_torch(toks, model.phys.class_spins).cpu().numpy()
        return np.where(sp_p[:, inv_perm][:, :n] >= 0, 1, -1).astype(np.int8)

    def _orig_to_toks(sp_arr: np.ndarray) -> torch.Tensor:
        if pad > 0:
            sp_pad = np.ones((len(sp_arr), n_pad), dtype=np.int8)
            sp_pad[:, :n] = sp_arr
        else:
            sp_pad = sp_arr
        return torch.from_numpy(spins_to_tokens(sp_pad[:, perm])).to(device)

    def _select_diverse_pool(sp_orig: np.ndarray, e_arr: np.ndarray, target_k: int, ham_frac: float) -> np.ndarray:
        dedup = z2_canonicalize_and_dedup(J64, sp_orig, max_keep=target_k // 2, min_hamming_frac=ham_frac)
        sel = [s for s, _ in dedup]
        for idx in np.argsort(e_arr):
            if len(sel) >= target_k:
                break
            sel.append(sp_orig[int(idx)])
        return np.asarray(sel[:target_k], dtype=np.int8)

    model.eval()
    with torch.no_grad():
        t_inf0 = time.perf_counter()
        toks_pool, _ = model.sample(max(128, cfg["bs"] * 2, cfg["n_c11_chains"] * 2), 2.5)
        sp_orig_pool = _toks_to_orig(toks_pool)
        e_pool = np.array([fp64_energy_per_spin(J64, s) for s in sp_orig_pool], dtype=np.float64)
        ar_best_idx = int(np.argmin(e_pool))
        ar_best_e = float(e_pool[ar_best_idx])
        ar_mean_e = float(e_pool.mean())
        samp_sec = time.perf_counter() - t_inf0

    # Seed Hybrid FIM-Block-MH with half deduplicated diverse basins + half lowest energies
    seed_orig_arr = _select_diverse_pool(sp_orig_pool, e_pool, cfg["n_chains"], ham_frac=0.03)
    init_toks = _orig_to_toks(seed_orig_arr)

    hyb_toks, res_hyb = run_sk_hybrid_inference(
        model,
        init_toks,
        beta_start=1.0,
        beta_end=10.0,
        n_cycles=cfg["n_cycles"],
        localmc_per_cycle=cfg["lmc_per_cyc"],
        window_blocks=cfg["w_blk"],
        seed=seed + 20,
    )
    sp_hyb_orig = _toks_to_orig(hyb_toks)
    e_hyb = np.array([fp64_energy_per_spin(J64, s) for s in sp_hyb_orig], dtype=np.float64)
    hyb_best_e = float(min(ar_best_e, float(e_hyb.min())))

    # Expand Stage C candidate pool to n_c11_chains via 1 FIM-Block-MH sweep on diverse remaining AR samples
    c11_init_orig = sp_hyb_orig
    extra_needed = max(0, cfg["n_c11_chains"] - len(sp_hyb_orig))
    if extra_needed > 0:
        dedup_extra = z2_canonicalize_and_dedup(
            J64, np.vstack([sp_hyb_orig, sp_orig_pool]), max_keep=cfg["n_c11_chains"], min_hamming_frac=0.02
        )
        extra_arr = np.asarray([s for s, _ in dedup_extra], dtype=np.int8)
        if len(extra_arr) > len(sp_hyb_orig):
            cand_extra = extra_arr[len(sp_hyb_orig) : len(sp_hyb_orig) + extra_needed]
            if len(cand_extra) < extra_needed:
                fill = sp_orig_pool[np.argsort(e_pool)[: extra_needed - len(cand_extra)]]
                cand_extra = np.vstack([cand_extra, fill])
        else:
            cand_extra = sp_orig_pool[np.argsort(e_pool)[:extra_needed]]
        extra_toks = _orig_to_toks(cand_extra)
        with torch.no_grad():
            extra_toks, _ = model.fim_global_sweep(
                extra_toks, 2.5, n_sweeps=1, window_blocks=cfg["w_blk"],
                accept_mode="metropolis", decode_temp=0.90, rng=np.random.default_rng(seed + 40), stagger_tiles=True,
            )
            sp_ex_orig = _toks_to_orig(extra_toks)
        c11_init_orig = np.vstack([sp_hyb_orig, sp_ex_orig])[: cfg["n_c11_chains"]]

    # --- Stage C: Native C11 Multi-Basin Inhomo-SA + Z2-Aligned Subspace Cavity Recombination + Tabu/EO ---
    t_c0 = time.perf_counter()
    rng_c = np.random.default_rng(seed + 101)
    # 1. Cool FIM-VAN emitted states cleanly through Tc=1.0 with pseudo-gap Inhomo-SA
    _, t_hot_sa, t_cold_sa = make_sk_sa_schedules(cfg["sa_sweeps"])
    t_hot_sa = (0.95 * t_hot_sa).astype(np.float32)
    t_cold_sa = (0.95 * t_cold_sa).astype(np.float32)
    heat_half = np.full(n, 0.5, dtype=np.float32)
    c_seeds = [int(rng_c.integers(1, 2**62)) for _ in range(len(c11_init_orig))]

    with ThreadPoolExecutor(max_workers=workers) as ex:
        sa_res = list(ex.map(
            lambda i: native.run_inhomo_sa(
                J32, c11_init_orig[i], heat_half, t_hot_sa, t_cold_sa,
                frust_mix=1.0, refresh_period=20, seed=c_seeds[i],
            ),
            range(len(c11_init_orig)),
        ))

    elite_cap = int(cfg.get("elite_cap", 32))
    elite_min_ham = 0.015 if n >= 800 else 0.008

    pool_states = [c11_init_orig[i] for i in range(len(c11_init_orig))] + [r[0] for r in sa_res]
    pool_arr = np.asarray(pool_states, dtype=np.int8)
    elites = z2_canonicalize_and_dedup(J64, pool_arr, max_keep=elite_cap, min_hamming_frac=elite_min_ham)

    # 2. Tabu breakout on top-12 distinct FIM-VAN basins (+ tau-EO on large N)
    tabu_moves = max(1600, min(52000, cfg["tabu_mult"] * n))
    t_min, t_max, max_stag = max(5, n // 35), max(16, n // 12), max(500, 3 * n)
    n_tabu = min(12, len(elites))
    tabu_seeds = [int(rng_c.integers(1, 2**62)) for _ in range(n_tabu)]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        tabu_res = list(ex.map(
            lambda k: native.run_tabu(J32, elites[k][0], tabu_moves, t_min, t_max, max_stag, tabu_seeds[k]),
            range(n_tabu),
        ))
    extra_states = [r[0] for r in tabu_res]

    if cfg["eo_mult"] > 0:
        n_eo = min(8, len(elites))
        eo_steps = cfg["eo_mult"] * n
        eo_seeds = [int(rng_c.integers(1, 2**62)) for _ in range(n_eo)]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            eo_res = list(ex.map(
                lambda k: native.run_tau_eo(J32, elites[k][0], eo_steps, tau=1.15, seed=eo_seeds[k]),
                range(n_eo),
            ))
        extra_states.extend(r[0] for r in eo_res)

    elites = z2_canonicalize_and_dedup(
        J64, np.vstack([np.asarray([s for s, _ in elites], dtype=np.int8), np.asarray(extra_states, dtype=np.int8)]),
        max_keep=elite_cap, min_hamming_frac=elite_min_ham,
    )

    # 3. Consensus-Pinned Subspace Cavity Recombination (with blind multi-wave FIM-VAN basin injection)
    u_sub = np.linspace(0.0, 1.0, cfg["sub_sweeps"])
    t_sub_base = (0.65 * np.power(1.0 - u_sub, 1.3) + 0.006).astype(np.float32)
    env_sub = np.sin(np.pi * u_sub).astype(np.float32)
    t_sub_hot = (t_sub_base * (1.0 + 0.50 * env_sub)).astype(np.float32)
    t_sub_cold = np.maximum(0.003, t_sub_base * (1.0 - 0.35 * env_sub)).astype(np.float32)

    n_waves = int(cfg.get("n_waves", 1))
    max_pairs_per_round = 40 if profile == "sniper" else 32
    tried_pairs: set[tuple[bytes, bytes]] = set()
    for wave in range(n_waves):
        if wave > 0:
            wave_chains = max(1, int(cfg.get("wave_chains", 64)))
            with torch.no_grad():
                toks_w, _ = model.sample(max(wave_chains * 2, 128), 2.5)
                sp_w_orig = _toks_to_orig(toks_w)
                e_w = np.array([fp64_energy_per_spin(J64, s) for s in sp_w_orig], dtype=np.float64)
                wave_sel = _select_diverse_pool(sp_w_orig, e_w, wave_chains, ham_frac=0.02)
                wave_toks = _orig_to_toks(wave_sel)
                wave_toks, _ = model.fim_global_sweep(
                    wave_toks,
                    2.5,
                    n_sweeps=1,
                    window_blocks=cfg["w_blk"],
                    accept_mode="metropolis",
                    decode_temp=0.92,
                    rng=np.random.default_rng(seed + 1000 * wave + 40),
                    stagger_tiles=True,
                )
                sp_ws_orig = _toks_to_orig(wave_toks)
            w_seeds = [int(rng_c.integers(1, 2**62)) for _ in range(len(sp_ws_orig))]
            with ThreadPoolExecutor(max_workers=workers) as ex:
                w_sa_res = list(ex.map(
                    lambda i: native.run_inhomo_sa(
                        J32, sp_ws_orig[i], heat_half, t_hot_sa, t_cold_sa,
                        frust_mix=1.0, refresh_period=20, seed=w_seeds[i],
                    ),
                    range(len(sp_ws_orig)),
                ))
            w_sa_states = [r[0] for r in w_sa_res]
            w_sa_es = np.array([r[1] for r in w_sa_res], dtype=np.float64)
            top_w_idx = [int(wi) for wi in np.argsort(w_sa_es)[: min(8, len(w_sa_states))]]
            w_tab_seeds = [int(rng_c.integers(1, 2**62)) for _ in top_w_idx]
            with ThreadPoolExecutor(max_workers=min(workers, max(1, len(top_w_idx)))) as ex:
                w_tab_res = list(ex.map(
                    lambda idx_p: native.run_tabu(
                        J32, w_sa_states[top_w_idx[idx_p]], tabu_moves, t_min, t_max, max_stag, w_tab_seeds[idx_p]
                    ),
                    range(len(top_w_idx)),
                ))
            w_merged = [s for s, _ in elites] + list(sp_ws_orig) + w_sa_states + [r[0] for r in w_tab_res]
            elites = z2_canonicalize_and_dedup(
                J64, np.asarray(w_merged, dtype=np.int8), max_keep=elite_cap, min_hamming_frac=elite_min_ham
            )

        no_imp = 0
        for _rnd in range(cfg["sub_rounds"]):
            tier1, tier2 = [], []
            k_el = min(24, len(elites))
            lo_d = max(2, int(0.04 * n))
            hi_d = max(lo_d + 2, int(0.50 * n))
            hi_fb = max(6, int(0.65 * n))
            for i in range(k_el):
                A = elites[i][0]
                a_bytes = A.tobytes()
                for j in range(i + 1, k_el):
                    B_canon = elites[j][0]
                    b_bytes = B_canon.tobytes()
                    pkey = (a_bytes, b_bytes) if a_bytes <= b_bytes else (b_bytes, a_bytes)
                    if pkey in tried_pairs:
                        continue
                    B = B_canon
                    # Exact Z2 alignment so consensus overlap q >= 0
                    if int(np.dot(A.astype(np.int32), B.astype(np.int32))) < 0:
                        B = (-B).astype(np.int8)
                    diff_idx = np.flatnonzero(A != B).astype(np.int32)
                    kd = len(diff_idx)
                    if lo_d <= kd <= hi_d:
                        tier1.append((A, diff_idx, pkey))
                    elif 2 <= kd <= hi_fb:
                        tier2.append((A, diff_idx, pkey))
            pairs = (tier1 + tier2)[:max_pairs_per_round]
            if not pairs:
                break
            for _, _, pkey in pairs:
                tried_pairs.add(pkey)
            p_seeds = [int(rng_c.integers(1, 2**62)) for _ in range(len(pairs))]
            with ThreadPoolExecutor(max_workers=workers) as ex:
                sub_res = list(ex.map(
                    lambda k: native.run_subspace_cavity(
                        J32, pairs[k][0], pairs[k][1], t_sub_hot, t_sub_cold, p_seeds[k]
                    ),
                    range(len(pairs)),
                ))
            children = [r[0] for r in sub_res]
            # Parallel tabu polish on top 6 children
            child_es = [fp64_energy_per_spin(J64, c) for c in children]
            best_c_idx = [int(ci) for ci in np.argsort(child_es)[:6]]
            c_tab_seeds = [int(rng_c.integers(1, 2**62)) for _ in best_c_idx]
            with ThreadPoolExecutor(max_workers=min(workers, len(best_c_idx))) as ex:
                pol_res = list(ex.map(
                    lambda idx_p: native.run_tabu(
                        J32, children[best_c_idx[idx_p]], tabu_moves // 2, t_min, t_max, max_stag // 2, c_tab_seeds[idx_p]
                    ),
                    range(len(best_c_idx)),
                ))
            children.extend(r[0] for r in pol_res)
            merged = np.vstack([np.asarray([s for s, _ in elites], dtype=np.int8), np.asarray(children, dtype=np.int8)])
            new_elites = z2_canonicalize_and_dedup(J64, merged, max_keep=elite_cap, min_hamming_frac=elite_min_ham)
            improved = (new_elites[0][1] < elites[0][1] - 1e-9)
            elites = new_elites
            no_imp = 0 if improved else (no_imp + 1)
            if no_imp >= 3 and _rnd >= 4:
                break

    # Final strict FP64 deterministic greedy verification on best candidate
    best_s, best_e = fp64_greedy_polish(J64, elites[0][0])
    # Also check raw AR & hybrid bests in case
    c11_sec = time.perf_counter() - t_c0
    total_sec = time.perf_counter() - t_total0

    ref_e = float(ref_info["ref_e"])
    gap = float(best_e - ref_e)
    hit = bool(gap <= INDACO_TOL)

    row = {
        "n": n,
        "seed_inst": str(meta["seed"]),
        "file": inst_path.name,
        "sha256": sha,
        "profile": profile,
        "ref_e": round(ref_e, 8),
        "ref_best_tts_algo": ref_info["best_tts_algo"],
        "ref_best_tts_sec": round(ref_info["best_tts_sec"], 4),
        "fim_van_ar_e": round(ar_best_e, 8),
        "fim_van_ar_mean_e": round(ar_mean_e, 8),
        "fim_van_hybrid_e": round(hyb_best_e, 8),
        "fim_van_strongest_e": round(best_e, 10),
        "gap_vs_ref": gap,
        "hit_or_beat_ref": hit,
        "fim_accept_rate": res_hyb["fim_accept_rate"],
        "lmc_accept_rate": res_hyb["lmc_accept_rate"],
        "train_sec": round(tr["total_sec"], 3),
        "hybrid_sec": round(samp_sec + res_hyb["infer_sec"], 3),
        "c11_subspace_sec": round(c11_sec, 3),
        "total_sec": round(total_sec, 3),
    }
    return row, best_s


INDACO_CSV_FIELDS = [
    "N",
    "seed",
    "min_energy",
    "average_time",
    "success_probability",
    "TTS",
    "hardware",
    "program_name",
    "parameters",
]


def _write_indaco_csv(csv_path: pathlib.Path, rows: list[dict]) -> None:
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=INDACO_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 200, 400])
    ap.add_argument("--max-instances", type=int, default=5)
    ap.add_argument("--seeds", type=str, nargs="*", default=None)
    ap.add_argument("--profile", choices=["standard", "sniper"], default="standard")
    ap.add_argument("--num-runs", type=int, default=1)
    ap.add_argument("--program-name", type=str, default="FIM-VAN")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--indaco-root", default=str(ROOT))
    ap.add_argument("--out", default=str(HERE.parent / "results" / "sk_run"))
    args = ap.parse_args()
    if args.num_runs < 1:
        raise ValueError(f"--num-runs must be >= 1, got {args.num_runs}")

    indaco_root = pathlib.Path(args.indaco_root)
    refs = load_sapienza_references(indaco_root / "experiments" / "sapienza" / "results" / "sk" / "summary.csv")

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    native = IndacoSKNative(HERE / "_c_build")

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")

    if device.type == "cuda":
        hw_name = f"{torch.cuda.get_device_name(device)} + {args.workers} CPU threads"
    else:
        hw_name = f"CPU ({args.workers} threads)"
    seeds_label = (
        f"{args.seed}..{args.seed + args.num_runs - 1}"
        if args.num_runs > 1
        else str(args.seed)
    )
    params_str = f"profile={args.profile},num_runs={args.num_runs},seeds={seeds_label},workers={args.workers}"
    print(
        f"=== Indaco SK Leaderboard Evaluation (profile={args.profile}, num_runs={args.num_runs}, "
        f"device={hw_name}, seed={args.seed}) ===",
        flush=True,
    )

    all_rows: list[dict] = []
    indaco_rows: list[dict] = []
    size_summaries: list[dict] = []
    witnesses: dict[str, np.ndarray] = {}

    for n in args.sizes:
        if args.seeds:
            seed_map = {}
            for d in sorted((indaco_root / "instances" / "sk").glob(f"N{n}*")):
                if d.is_dir():
                    for f in d.glob("*.txt"):
                        seed_map[f.stem.split("seed")[-1]] = f
            files = [seed_map[sd] for sd in args.seeds if sd in seed_map]
            missing = [sd for sd in args.seeds if sd not in seed_map]
            if missing:
                raise FileNotFoundError(f"Missing seeds for N={n}: {missing}")
        else:
            n_dir = indaco_root / "instances" / "sk" / f"N{n}"
            files = sorted(n_dir.glob("*.txt"))[: args.max_instances]
        print(f"\n--- SK N={n} ({len(files)} instances x {args.num_runs} runs) ---", flush=True)
        n_rows = []
        for fpath in files:
            inst_seed = fpath.stem.split("seed")[-1]
            ref_info = refs[(n, inst_seed)]
            inst_runs: list[dict] = []
            best_inst_e = float("inf")
            best_inst_s: np.ndarray | None = None

            for k in range(args.num_runs):
                run_seed = args.seed + k
                row, cand_s = solve_indaco_instance(
                    native,
                    fpath,
                    ref_info,
                    device=device,
                    seed=run_seed,
                    workers=args.workers,
                    profile=args.profile,
                )
                row["run_idx"] = k
                row["run_seed"] = run_seed
                inst_runs.append(row)
                n_rows.append(row)
                all_rows.append(row)
                if best_inst_s is None or row["fim_van_strongest_e"] < best_inst_e:
                    best_inst_e = row["fim_van_strongest_e"]
                    best_inst_s = cand_s
                mark = "HIT" if row["hit_or_beat_ref"] else f"MISS({row['gap_vs_ref']:+.2e})"
                print(
                    f"  seed={inst_seed} [run {k + 1}/{args.num_runs}, s={run_seed}] | "
                    f"AR={row['fim_van_ar_e']:+.6f} -> Hyb={row['fim_van_hybrid_e']:+.6f} "
                    f"-> Strong={row['fim_van_strongest_e']:+.6f} vs Ref={row['ref_e']:+.6f} [{mark}] | "
                    f"t={row['total_sec']:.2f}s (ref {row['ref_best_tts_algo']} TTS={row['ref_best_tts_sec']:.2f}s)",
                    flush=True,
                )

            assert best_inst_s is not None
            witnesses[f"N{n}_seed{inst_seed}"] = best_inst_s

            min_energy = min(r["fim_van_strongest_e"] for r in inst_runs)
            average_time = float(np.mean([r["total_sec"] for r in inst_runs]))
            hits_inst = sum(1 for r in inst_runs if r["hit_or_beat_ref"])
            success_probability = hits_inst / float(len(inst_runs))
            if hits_inst == 0:
                tts = float("inf")
            elif success_probability >= 0.99:
                tts = average_time
            else:
                tts = average_time * math.log(0.01) / math.log(1.0 - success_probability)
            tts_out = "inf" if not math.isfinite(tts) else round(tts, 6)
            indaco_row = {
                "N": n,
                "seed": inst_seed,
                "min_energy": min_energy,
                "average_time": round(average_time, 6),
                "success_probability": round(success_probability, 6),
                "TTS": tts_out,
                "hardware": hw_name,
                "program_name": args.program_name,
                "parameters": params_str,
            }
            indaco_rows.append(indaco_row)
            print(
                f"  => Indaco seed={inst_seed}: min_E={min_energy:.8f} | avg_t={average_time:.2f}s | "
                f"p={success_probability:.3f} ({hits_inst}/{len(inst_runs)}) | TTS={tts_out}",
                flush=True,
            )

        hits = sum(1 for r in n_rows if r["hit_or_beat_ref"])
        gaps = [r["gap_vs_ref"] for r in n_rows]
        secs = [r["total_sec"] for r in n_rows]
        ss = {
            "n": n,
            "num_instances": len(files),
            "num_evals": len(n_rows),
            "hits": hits,
            "hit_rate": round(hits / max(1, len(n_rows)), 4),
            "mean_e": round(float(np.mean([r["fim_van_strongest_e"] for r in n_rows])), 8),
            "mean_ref_e": round(float(np.mean([r["ref_e"] for r in n_rows])), 8),
            "mean_gap": float(np.mean(gaps)),
            "max_gap": float(np.max(gaps)),
            "min_gap": float(np.min(gaps)),
            "mean_total_sec": round(float(np.mean(secs)), 3),
            "mean_train_sec": round(float(np.mean([r["train_sec"] for r in n_rows])), 3),
            "mean_c11_sec": round(float(np.mean([r["c11_subspace_sec"] for r in n_rows])), 3),
        }
        size_summaries.append(ss)
        print(
            f"  >> N={n} Summary: hits={hits}/{len(n_rows)} | mean_gap={ss['mean_gap']:+.2e} | "
            f"max_gap={ss['max_gap']:+.2e} | mean_sec={ss['mean_total_sec']:.2f}s",
            flush=True,
        )

        # Save incrementally after every N
        payload = {
            "seed": args.seed,
            "profile": args.profile,
            "num_runs": args.num_runs,
            "program_name": args.program_name,
            "device": str(device),
            "hardware": hw_name,
            "indaco_tolerance": INDACO_TOL,
            "size_summaries": size_summaries,
            "indaco_rows": indaco_rows,
            "instances": all_rows,
        }
        (out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        _write_indaco_csv(out_dir / "indaco_summary.csv", indaco_rows)
        np.savez_compressed(out_dir / "witnesses.npz", **witnesses)

    print(
        f"\nDONE! Saved results to {out_dir / 'summary.json'}, {out_dir / 'indaco_summary.csv'}, and witnesses.npz",
        flush=True,
    )


if __name__ == "__main__":
    main()
