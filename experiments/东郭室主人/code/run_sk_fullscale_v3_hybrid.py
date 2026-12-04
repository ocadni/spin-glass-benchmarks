"""Full-Scale SK Spin Glass (N = 128 .. 4096) Same-GPU Benchmark (Strict FP32, Single Seed = 2026):
  1. Matched FlashVAN (1-spin binary AR Transformer, exact same steps & batch_size, N = 128 .. 1400)
  2. Latest FIM-VAN (Ours):
       - Strong-bond 4-spin packing + One-GEMM / incremental exact physics bias
       - Persistent Closed-Loop Global Temperature-Gated FIM-VAN training (pure cold start, NO FEM!)
       - Hybrid Global Staggered FIM-Block-MH + Fast Incremental-Field LocalMC inference

Saves incrementally after every N so live progress is always preserved.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
import numpy as np
import torch

THIS_DIR = pathlib.Path(__file__).resolve().parent
ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from sk_block_van import (
    FlashVAN1Spin,
    SKFIMVAN,
    compute_strong_bond_4spin_order,
    spins_to_tokens,
    tokens_to_spins_torch,
    train_sk_van_closed_loop,
)

PARISI = -0.763166726566547
OUT_DIR = ROOT / "research_reports" / "20261125" / "sk_parisi_fem"


def generate_sk_instance(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    upper = rng.standard_normal((n, n), dtype=np.float64)
    upper = np.triu(upper, k=1)
    J64 = (upper + upper.T) / math.sqrt(float(n))
    return np.ascontiguousarray(J64, dtype=np.float32)


def run_matched_flashvan_1spin(
    J32: np.ndarray,
    device: torch.device,
    *,
    steps: int,
    batch_size: int,
    beta_target: float = 2.5,
    beta_start: float = 0.5,
    lr: float = 3e-3,
    seed: int = 2026,
) -> dict:
    """Faithful 1-spin FlashVAN baseline with IDENTICAL steps, batch_size, J32, device, and seed."""
    torch.cuda.synchronize(device) if device.type == "cuda" else None
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    model = FlashVAN1Spin(J32).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)
    anneal_steps = int(0.6 * steps)
    n = J32.shape[0]

    for st in range(1, steps + 1):
        beta_cur = (
            beta_start + (beta_target - beta_start) * (st / float(anneal_steps))
            if (st <= anneal_steps and anneal_steps > 0)
            else beta_target
        )
        model.eval()
        with torch.no_grad():
            bits, _ = model.sample(batch_size)
            energies = model.exact_energy(bits).to(torch.float32)
        model.train()
        log_q = model.log_prob(bits)
        with torch.no_grad():
            local_f = beta_cur * energies + log_q.detach()
            adv = (local_f - local_f.mean()) / (local_f.std() + 1e-6)
        loss = torch.mean(adv * (log_q / float(n)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        bits_eval, _ = model.sample(max(128, batch_size))
        e_eval = model.exact_energy(bits_eval).cpu().numpy() / n
    torch.cuda.synchronize(device) if device.type == "cuda" else None
    sec = time.perf_counter() - t0
    return dict(
        best_e=round(float(e_eval.min()), 6),
        mean_e=round(float(e_eval.mean()), 6),
        total_sec=round(sec, 3),
    )


@torch.no_grad()
def localmc_sk_incremental(
    J_full: torch.Tensor,
    spins: torch.Tensor,
    beta_schedule: list[float],
    *,
    final_quench_sweeps: int = 2,
    rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, dict]:
    """Ultra-fast exact vectorized incremental-field single-spin LocalMC for dense SK (p=2)."""
    if rng is None:
        rng = np.random.default_rng(2026)
    device = spins.device
    s = spins.clone().to(torch.float64)
    J64 = J_full.to(torch.float64)
    B, N = s.shape
    h = torch.matmul(s, J64)  # [B, N]

    total_props = 0
    total_acc = 0

    for beta_r in beta_schedule:
        perm = rng.permutation(N)
        for vi in perm:
            v = int(vi)
            dE = 2.0 * s[:, v] * h[:, v]
            log_alpha = -float(beta_r) * dE
            u = torch.rand(B, device=device, dtype=torch.float64)
            acc = (log_alpha >= 0.0) | (torch.log(u.clamp_min(1e-30)) < log_alpha)
            total_props += B
            total_acc += int(acc.sum().item())
            if acc.any():
                ds = torch.where(acc, -2.0 * s[:, v], torch.zeros_like(s[:, v]))
                s[:, v] = torch.where(acc, -s[:, v], s[:, v])
                h += ds.unsqueeze(1) * J64[v].unsqueeze(0)

    for _ in range(final_quench_sweeps):
        perm = rng.permutation(N)
        for vi in perm:
            v = int(vi)
            dE = 2.0 * s[:, v] * h[:, v]
            acc = dE < -1e-12
            if acc.any():
                ds = torch.where(acc, -2.0 * s[:, v], torch.zeros_like(s[:, v]))
                s[:, v] = torch.where(acc, -s[:, v], s[:, v])
                h += ds.unsqueeze(1) * J64[v].unsqueeze(0)

    return s.to(torch.float32), dict(
        sweeps=len(beta_schedule) + final_quench_sweeps,
        accept_rate=round(total_acc / max(1, total_props), 4),
    )


@torch.no_grad()
def run_sk_hybrid_inference(
    model: SKFIMVAN,
    init_toks: torch.Tensor,
    *,
    beta_start: float = 1.0,
    beta_end: float = 10.0,
    n_cycles: int = 6,
    localmc_per_cycle: int = 10,
    window_blocks: int = 4,
    seed: int = 2026,
) -> tuple[torch.Tensor, dict]:
    """Hybrid Global Staggered FIM-Block-MH + Fast Incremental-Field LocalMC for SK."""
    device = init_toks.device
    torch.cuda.synchronize(device) if device.type == "cuda" else None
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    cur_toks = init_toks.clone()
    C = model.phys.class_spins
    J_full = model.phys.J_full
    betas = np.linspace(beta_start, beta_end, n_cycles).tolist()

    best_e = model.phys.exact_energy(cur_toks)
    best_toks = cur_toks.clone()
    fim_accs, lmc_accs = [], []

    for b_r in betas:
        cur_toks, st_f = model.fim_global_sweep(
            cur_toks, b_r, n_sweeps=1, window_blocks=window_blocks,
            accept_mode="metropolis", decode_temp=0.90, rng=rng, stagger_tiles=True,
        )
        fim_accs.append(st_f["accept_rate"])

        spins = tokens_to_spins_torch(cur_toks, C)
        spins, st_l = localmc_sk_incremental(
            J_full, spins, [b_r] * localmc_per_cycle, final_quench_sweeps=0, rng=rng,
        )
        lmc_accs.append(st_l["accept_rate"])
        cur_toks = torch.from_numpy(spins_to_tokens(spins.cpu().numpy())).to(device)

        e_cur = model.phys.exact_energy(cur_toks)
        imp = e_cur < best_e
        if imp.any():
            best_e = torch.where(imp, e_cur, best_e)
            best_toks = torch.where(imp.unsqueeze(1), cur_toks, best_toks)

    spins_fin = tokens_to_spins_torch(best_toks, C)
    spins_fin, _ = localmc_sk_incremental(J_full, spins_fin, [], final_quench_sweeps=3, rng=rng)
    best_toks = torch.from_numpy(spins_to_tokens(spins_fin.cpu().numpy())).to(device)
    e_fin = model.phys.exact_energy(best_toks).cpu().numpy() / model.n
    torch.cuda.synchronize(device) if device.type == "cuda" else None
    sec = time.perf_counter() - t0
    return best_toks, dict(
        best_e=round(float(e_fin.min()), 6),
        mean_e=round(float(e_fin.mean()), 6),
        fim_accept_rate=round(float(np.mean(fim_accs)), 4),
        lmc_accept_rate=round(float(np.mean(lmc_accs)), 4),
        infer_sec=round(sec, 3),
    )


# Matched same-step, same-batch schedule across N = 128 .. 4096
SIZE_CONFIGS: dict[int, dict] = {
    64:   dict(steps=30,  bs=64,  d_model=64,  w_blk=2,  n_chains=16, n_cycles=3, lmc_per_cyc=4,  run_flash=True),
    128:  dict(steps=160, bs=128, d_model=128, w_blk=4,  n_chains=32, n_cycles=6, lmc_per_cyc=10, run_flash=True),
    256:  dict(steps=160, bs=128, d_model=128, w_blk=4,  n_chains=32, n_cycles=6, lmc_per_cyc=10, run_flash=True),
    512:  dict(steps=160, bs=128, d_model=128, w_blk=4,  n_chains=32, n_cycles=6, lmc_per_cyc=10, run_flash=True),
    1024: dict(steps=140, bs=96,  d_model=128, w_blk=8,  n_chains=32, n_cycles=6, lmc_per_cyc=10, run_flash=True),
    1400: dict(steps=120, bs=96,  d_model=128, w_blk=8,  n_chains=32, n_cycles=6, lmc_per_cyc=10, run_flash=True),
    2048: dict(steps=100, bs=64,  d_model=128, w_blk=16, n_chains=32, n_cycles=6, lmc_per_cyc=10, run_flash=False),
    4096: dict(steps=75,  bs=32,  d_model=128, w_blk=16, n_chains=24, n_cycles=6, lmc_per_cyc=10, run_flash=False),
}


def run_single_n(n: int, device: torch.device, seed: int = 2026, run_flash: bool = True) -> dict:
    cfg = SIZE_CONFIGS[n]
    J = generate_sk_instance(n, seed=seed)
    perm = compute_strong_bond_4spin_order(J)
    J_ord = J[np.ix_(perm, perm)].astype(np.float32)

    # 1. Matched 1-spin FlashVAN baseline on the EXACT SAME GPU, steps, and batch size
    flash_res = None
    if run_flash and cfg["run_flash"]:
        flash_res = run_matched_flashvan_1spin(
            J_ord, device, steps=cfg["steps"], batch_size=cfg["bs"], seed=seed,
        )
        print(
            f"  [SK N={n:4d}] FlashVAN (1-spin) | best={flash_res['best_e']:+.5f} mean={flash_res['mean_e']:+.5f} | {flash_res['total_sec']:.1f}s",
            flush=True,
        )

    # 2. Latest Closed-Loop FIM-VAN + Global FIM-MH & LocalMC (pure cold start, NO FEM!)
    torch.cuda.synchronize(device) if device.type == "cuda" else None
    t_ours0 = time.perf_counter()
    torch.manual_seed(seed)
    model = SKFIMVAN(J_ord, d_model=cfg["d_model"], n_layers=2, n_heads=4, use_physics_bias=True).to(device)
    tr = train_sk_van_closed_loop(
        model,
        beta_target=2.5,
        beta_start=0.5,
        steps=cfg["steps"],
        batch_size=cfg["bs"],
        lr=3e-3,
        loop_accept_mode="metropolis",
        window_blocks=cfg["w_blk"],
        sweep_every=15,
        sweep_batch=min(24, cfg["bs"]),
        n_loop_sweeps=2,
        distill_weight=0.08,
        persistent_chains=True,
        seed=seed,
        log_every=0,
    )

    model.eval()
    with torch.no_grad():
        t_samp0 = time.perf_counter()
        toks_pool, _ = model.sample(max(128, cfg["bs"]), 2.5)
        e_pool = model.phys.exact_energy(toks_pool).cpu().numpy() / n
        torch.cuda.synchronize(device) if device.type == "cuda" else None
        samp_sec = time.perf_counter() - t_samp0
    top_idx = np.argsort(e_pool)[: cfg["n_chains"]]
    init_toks = toks_pool[top_idx].to(device)

    _, res_hyb = run_sk_hybrid_inference(
        model, init_toks,
        beta_start=1.0, beta_end=10.0,
        n_cycles=cfg["n_cycles"],
        localmc_per_cycle=cfg["lmc_per_cyc"],
        window_blocks=cfg["w_blk"],
        seed=seed + 20,
    )
    torch.cuda.synchronize(device) if device.type == "cuda" else None
    ours_total_sec = round(time.perf_counter() - t_ours0, 3)

    speedup = round(flash_res["total_sec"] / ours_total_sec, 2) if flash_res is not None else None
    row = dict(
        n=n,
        steps=cfg["steps"],
        batch_size=cfg["bs"],
        seed=seed,
        flashvan_1spin=flash_res,
        fim_van_ours=dict(
            ar_best_e=round(float(e_pool.min()), 6),
            ar_mean_e=round(float(e_pool.mean()), 6),
            best_e=round(float(min(e_pool.min(), res_hyb["best_e"])), 6),
            mean_e=res_hyb["mean_e"],
            fim_accept_rate=res_hyb["fim_accept_rate"],
            lmc_accept_rate=res_hyb["lmc_accept_rate"],
            train_sec=tr["total_sec"],
            infer_sec=round(samp_sec + res_hyb["infer_sec"], 3),
            total_sec=ours_total_sec,
        ),
        speedup_vs_flashvan=speedup,
    )
    sp_str = f" | speedup={speedup:.2f}x" if speedup is not None else ""
    print(
        f"  [SK N={n:4d}] FIM-VAN (Ours)    | AR={row['fim_van_ours']['ar_best_e']:+.5f} -> "
        f"Hybrid={row['fim_van_ours']['best_e']:+.5f} (mean={row['fim_van_ours']['mean_e']:+.5f}) | "
        f"train={tr['total_sec']:.1f}s + inf={row['fim_van_ours']['infer_sec']:.1f}s = {ours_total_sec:.1f}s{sp_str}",
        flush=True,
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[128, 256, 512, 1024, 1400, 2048, 4096])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--skip-flash", action="store_true")
    parser.add_argument("--out", type=str, default=str(OUT_DIR / "cloud_sk_v3_hybrid_fullscale.json"))
    args = parser.parse_args()

    device = torch.device(args.device)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")

    print(f"=== SK Full-Scale V3 Same-GPU Benchmark ({gpu_name}, FP32, seed={args.seed}) ===", flush=True)
    t0 = time.perf_counter()
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for n in args.sizes:
        results.append(run_single_n(n, device, seed=args.seed, run_flash=(not args.skip_flash)))
        payload = dict(
            seed=args.seed,
            device=str(device),
            gpu_name=gpu_name,
            total_wall_sec=round(time.perf_counter() - t0, 2),
            parisi=PARISI,
            results=results,
        )
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\nDONE! Saved V3 full-scale SK results to {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
