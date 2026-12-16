"""Sherrington-Kirkpatrick (SK) Fully-Connected Spin Glass Benchmark:
1. Finite-size scaling against Parisi's exact asymptotic constant
       e_inf = -P* = -0.763166726566547...
   and Boettcher/Palassini scaling law <e_0>_N = e_inf + A * N^{-2/3} (A ~ 0.70),
   across N = 64, 128, 256, 512, 1024, 2048, 4096.
2. Fair head-to-head comparison of 6 solvers (energy density + exact wall-clock ms):
   - fem_official       : Faithful Fanerst/FEM (Nat. Comput. Sci. 2025), linear T: 2.0 -> 0.05
   - inhomo_fem         : Exact same linear schedule + SK pseudo-gap inhomogeneous T_i(t)
   - inhomo_fem_plus_sa : Hybrid Inhomo-FEM warm-starting low-T C11 Inhomo-SA + SK-Tabu
   - uniform_sa         : Dense C11 Uniform-T SA (critical-zone SK schedule)
   - inhomo_sa          : Dense C11 Inhomogeneous-T SA (strictly equal sweeps & matched T_base)
   - boettcher_eo       : Classic Boettcher (2005 PRL) tau-Extremal Optimization (tau = 1.15)
3. Equal-Wall-Clock Speed-Accuracy Pareto curve at N = 1024 and N = 2048.

Strict single fixed master seed = 2026 (per AGENTS.md).
All reported energies are independently verified in exact FP64.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import pathlib
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

# Keep CPU usage well-behaved on Windows
torch.set_num_threads(4)

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent

PARISI_CONSTANT = -0.763166726566547


def _find_gcc() -> str:
    if os.name == "nt":
        for cand in ["C:/mingw64/bin/gcc.exe", "C:/msys64/ucrt64/bin/gcc.exe", "C:/msys64/mingw64/bin/gcc.exe"]:
            if pathlib.Path(cand).exists():
                return cand
    found = shutil.which("gcc")
    if found:
        return found
    raise FileNotFoundError("Could not locate gcc")


class SKNative:
    def __init__(self, build_dir: pathlib.Path):
        build_dir.mkdir(parents=True, exist_ok=True)
        src = HERE / "sk_kernel.c"
        digest = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
        ext = "dll" if os.name == "nt" else "so"
        target = build_dir / f"sk_inhomo_{digest}.{ext}"
        if not target.exists():
            gcc = _find_gcc()
            with tempfile.TemporaryDirectory() as td:
                tdp = pathlib.Path(td)
                tmp_s = tdp / "sk_kernel.c"
                tmp_o = tdp / target.name
                shutil.copyfile(src, tmp_s)
                base_flags = [gcc, "-O3", "-std=c11", "-shared", "-Wall", "-Wextra"]
                if os.name != "nt":
                    base_flags.append("-fPIC")
                cmd = base_flags + ["-march=native", "-o", str(tmp_o), str(tmp_s), "-lm"]
                proc = subprocess.run(cmd, capture_output=True)
                if proc.returncode != 0:
                    cmd_fallback = base_flags + ["-o", str(tmp_o), str(tmp_s), "-lm"]
                    proc = subprocess.run(cmd_fallback, capture_output=True)
                if proc.returncode != 0:
                    raise RuntimeError(proc.stderr.decode("utf-8", errors="replace"))
                shutil.copyfile(tmp_o, target)
        self.lib = ctypes.CDLL(str(target.resolve()))

        self.lib.solve_sk_inhomo_sa.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_int,
            ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self.lib.solve_sk_inhomo_sa.restype = ctypes.c_int

        self.lib.solve_sk_tabu.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        self.lib.solve_sk_tabu.restype = ctypes.c_int

        self.lib.solve_sk_tau_eo.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_double, ctypes.c_uint64,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        self.lib.solve_sk_tau_eo.restype = ctypes.c_int

    def run_inhomo_sa(self, J32: np.ndarray, initial: np.ndarray, base_heat: np.ndarray,
                      t_hot: np.ndarray, t_cold: np.ndarray,
                      *, frust_mix: float, refresh_period: int, seed: int) -> tuple[np.ndarray, float]:
        n = J32.shape[0]
        init = np.ascontiguousarray(initial, dtype=np.int8)
        bh = np.ascontiguousarray(base_heat, dtype=np.float32)
        th = np.ascontiguousarray(t_hot, dtype=np.float32)
        tc = np.ascontiguousarray(t_cold, dtype=np.float32)
        best = np.empty(n, dtype=np.int8)
        be = np.zeros(1, dtype=np.float64)
        st = np.zeros(3, dtype=np.uint64)
        ptr = lambda a: ctypes.c_void_p(a.ctypes.data)
        code = self.lib.solve_sk_inhomo_sa(
            n, ptr(J32), ptr(init), ptr(bh), ptr(th), ptr(tc),
            int(len(th)), float(frust_mix), int(refresh_period), int(seed),
            ptr(best), ptr(be), ptr(st),
        )
        if code:
            raise RuntimeError(f"solve_sk_inhomo_sa failed ({code})")
        return best, float(be[0])

    def run_tabu(self, J32: np.ndarray, initial: np.ndarray, max_moves: int,
                 tmin: int, tmax: int, max_stag: int, seed: int) -> tuple[np.ndarray, float]:
        n = J32.shape[0]
        init = np.ascontiguousarray(initial, dtype=np.int8)
        best = np.empty(n, dtype=np.int8)
        be = np.zeros(1, dtype=np.float64)
        ptr = lambda a: ctypes.c_void_p(a.ctypes.data)
        code = self.lib.solve_sk_tabu(
            n, ptr(J32), ptr(init), int(max_moves), int(tmin), int(tmax), int(max_stag), int(seed),
            ptr(best), ptr(be),
        )
        if code:
            raise RuntimeError(f"solve_sk_tabu failed ({code})")
        return best, float(be[0])

    def run_tau_eo(self, J32: np.ndarray, initial: np.ndarray, max_steps: int,
                   tau: float = 1.15, seed: int = 2026) -> tuple[np.ndarray, float]:
        n = J32.shape[0]
        init = np.ascontiguousarray(initial, dtype=np.int8)
        best = np.empty(n, dtype=np.int8)
        be = np.zeros(1, dtype=np.float64)
        ptr = lambda a: ctypes.c_void_p(a.ctypes.data)
        code = self.lib.solve_sk_tau_eo(
            n, ptr(J32), ptr(init), int(max_steps), float(tau), int(seed),
            ptr(best), ptr(be),
        )
        if code:
            raise RuntimeError(f"solve_sk_tau_eo failed ({code})")
        return best, float(be[0])


def generate_sk_instance(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    upper = rng.standard_normal((n, n), dtype=np.float64)
    upper = np.triu(upper, k=1)
    J64 = (upper + upper.T) / math.sqrt(float(n))
    J32 = np.ascontiguousarray(J64, dtype=np.float32)
    return J32.astype(np.float64), J32


def exact_sk_energy_fp64(J64: np.ndarray, s: np.ndarray) -> float:
    sf = np.asarray(s, dtype=np.float64)
    assert np.all((sf == 1.0) | (sf == -1.0))
    return float(-0.5 * (sf @ (J64 @ sf)))


def exact_sk_batch_energy_fp64(J64: np.ndarray, S: np.ndarray) -> np.ndarray:
    Sf = np.asarray(S, dtype=np.float64)
    return -0.5 * np.sum(Sf * (Sf @ J64), axis=1, dtype=np.float64)


# =============================================================================
# Faithful Official FEM (Fanerst/FEM) + Fair Apples-to-Apples Inhomo-FEM
# =============================================================================

def run_fem_sk(
    J32: np.ndarray,
    *,
    num_trials: int = 32,
    num_steps: int = 300,
    t_max: float = 2.0,
    t_min: float = 0.05,
    lr: float = 0.15,
    inhomo_alpha: float = 0.0,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run Official FEM (inhomo_alpha=0) or Fair Inhomo-FEM (inhomo_alpha=0.5).
    BOTH use the EXACT same linear annealing schedule T = linspace(t_max, t_min, num_steps),
    identical RMSprop hyperparameters, identical random init!
    Returns (best_state, all_states_sorted, all_energies_sorted, elapsed_sec).
    """
    t0 = time.perf_counter()
    n = J32.shape[0]
    torch.manual_seed(seed)
    Jt = torch.from_numpy(J32)

    h = (0.01 * torch.randn((num_trials, n), dtype=torch.float32)).detach()
    opt = torch.optim.RMSprop([h], lr=lr, alpha=0.98, eps=1e-8, weight_decay=0.01, momentum=0.91)

    u = np.linspace(0.0, 1.0, num_steps)
    temps = np.linspace(t_max, t_min, num_steps).astype(np.float32)

    with torch.no_grad():
        for step in range(num_steps):
            p = torch.sigmoid(h)
            m = 2.0 * p - 1.0
            field = torch.matmul(m, Jt)  # [B, N]
            p1p = p * (1.0 - p)
            T_val = float(temps[step])
            if inhomo_alpha > 0.0:
                # SK pseudo-gap site-specific modulation around the EXACT same T_val
                stab = m * field
                scale = field.abs().mean(dim=1, keepdim=True) + 1e-6
                z = torch.tanh(1.5 * (0.55 - stab / scale))
                env = math.sin(math.pi * float(u[step]))
                T_site = T_val * torch.clamp(1.0 + inhomo_alpha * env * z, min=0.25, max=2.2)
                grad = p1p * (-2.0 * field + T_site * h)
            else:
                grad = p1p * (-2.0 * field + T_val * h)
            h.grad = grad
            opt.step()

    spins_all = torch.where(h >= 0.0, 1, -1).to(torch.int8).numpy()
    elapsed = time.perf_counter() - t0
    J64 = J32.astype(np.float64)
    es = exact_sk_batch_energy_fp64(J64, spins_all)
    order = np.argsort(es)
    return spins_all[order[0]].copy(), spins_all[order], es[order], elapsed


def select_diverse_states(states: np.ndarray, k: int) -> list[np.ndarray]:
    """Pick up to k distinct spin states (modulo global spin flip s <-> -s)."""
    chosen = []
    n = states.shape[1]
    for s in states:
        sf = s.astype(np.float64)
        if all(abs(float(np.dot(sf, c.astype(np.float64))) / n) < 0.995 for c in chosen):
            chosen.append(s.copy())
            if len(chosen) >= k:
                break
    while len(chosen) < min(k, len(states)):
        chosen.append(states[len(chosen) % len(states)].copy())
    return chosen


def run_hybrid_fem_inhomo_sa(
    nat: SKNative,
    J64: np.ndarray,
    J32: np.ndarray,
    fem_states_sorted: np.ndarray,
    fem_best_e: float,
    fem_time: float,
    *,
    n_polish_chains: int = 8,
    polish_sweeps: int = 400,
    seed: int = 2026,
    workers: int = 4,
) -> tuple[np.ndarray, float, float]:
    """Hybrid speed-accuracy champion:
    Warm-starts short low-T non-equilibrium Inhomo-SA + SK-Tabu directly from
    Inhomo-FEM's continuous-to-discrete mean-field backbone states!
    """
    t0 = time.perf_counter()
    n = J32.shape[0]
    starts = select_diverse_states(fem_states_sorted, n_polish_chains)
    u = np.linspace(0.0, 1.0, polish_sweeps)
    t_base = (0.48 * np.power(1.0 - u, 1.25) + 0.01).astype(np.float32)
    env = np.sin(np.pi * u).astype(np.float32)
    t_cold = np.maximum(0.005, t_base * (1.0 - 0.35 * env)).astype(np.float32)
    t_hot = (t_base * (1.0 + 0.55 * env)).astype(np.float32)
    heat_half = np.full(n, 0.5, dtype=np.float32)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(
            lambda k: nat.run_inhomo_sa(
                J32, starts[k], heat_half, t_hot, t_cold,
                frust_mix=1.0, refresh_period=20, seed=seed + 1009 * (k + 1),
            ),
            range(len(starts)),
        ))

    best_s, best_e = fem_states_sorted[0].copy(), fem_best_e
    for cs, ce in res:
        if ce < best_e - 1e-9:
            best_s, best_e = cs.copy(), ce

    # Quick SK-Tabu polish on the top-2 states
    tabu_mv = max(1200, min(8000, 8 * n))
    ts, te = nat.run_tabu(J32, best_s, tabu_mv, max(6, n // 30), max(16, n // 12), max(400, 2 * n), seed=seed + 777)
    if te < best_e - 1e-9:
        best_s, best_e = ts.copy(), te

    total_time = fem_time + (time.perf_counter() - t0)
    v_e = exact_sk_energy_fp64(J64, best_s)
    assert abs(v_e - best_e) < 1e-4
    return best_s, v_e, total_time


def pseudogap_diagnostics(J64: np.ndarray, state: np.ndarray) -> dict:
    s = state.astype(np.float64)
    h = J64 @ s
    stab = s * h
    return dict(
        min_stab=round(float(stab.min()), 5),
        mean_abs_h=round(float(np.abs(h).mean()), 5),
        frac_stab_lt_02=round(float(np.mean(stab < 0.2)), 4),
        pseudogap_slope_est=round(float(np.mean((stab >= 0.0) & (stab < 0.3)) / (0.5 * 0.3 * 0.3)), 4),
    )


def make_sk_sa_schedules(sweeps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Matched SK critical-zone schedule centered on T_c = 1.0."""
    u = np.linspace(0.0, 1.0, sweeps)
    t_base = (1.85 * np.power(1.0 - u, 1.35) + 0.015).astype(np.float32)
    env = np.sin(np.pi * u).astype(np.float32)
    t_cold = np.maximum(0.008, t_base * (1.0 - 0.30 * env)).astype(np.float32)
    t_hot = (t_base * (1.0 + 0.45 * env)).astype(np.float32)
    return t_base, t_hot, t_cold


def run_size_suite(
    nat: SKNative,
    n: int,
    n_instances: int,
    *,
    n_replicas: int = 20,
    sa_sweeps: int = 2000,
    fem_trials: int = 32,
    fem_steps: int = 300,
    polish_sweeps: int = 400,
    eo_steps_mult: int = 60,
    master_seed: int = 2026,
    workers: int = 4,
) -> dict:
    print(f"\n================ SK N={n:4d} ({n_instances} inst, rep={n_replicas}, sw={sa_sweeps}) ================", flush=True)
    inst_rng = np.random.default_rng(master_seed + n * 10007)
    inst_seeds = [int(inst_rng.integers(1, 2**31 - 1)) for _ in range(n_instances)]

    methods = ["fem_official", "inhomo_fem", "inhomo_fem_plus_sa", "uniform_sa", "inhomo_sa", "boettcher_eo"]
    e_dens = {k: [] for k in methods}
    times = {k: [] for k in methods}
    pg_first = None
    ov_first = None

    t_base, t_hot, t_cold = make_sk_sa_schedules(sa_sweeps)
    heat_ones = np.ones(n, dtype=np.float32)
    heat_half = np.full(n, 0.5, dtype=np.float32)
    eo_steps = max(4000, min(80000, eo_steps_mult * n))

    for idx_i, iseed in enumerate(inst_seeds):
        J64, J32 = generate_sk_instance(n, iseed)
        srng = np.random.default_rng(master_seed + idx_i * 31)
        rand_starts = srng.choice(np.array([-1, 1], dtype=np.int8), size=(n_replicas, n))
        chain_seeds = [int(srng.integers(1, 2**62)) for _ in range(n_replicas)]

        # 1. Official FEM (Fanerst/FEM, linear T: 2.0 -> 0.05)
        _, _, es_fem, t_fem = run_fem_sk(J32, num_trials=fem_trials, num_steps=fem_steps, inhomo_alpha=0.0, seed=master_seed)
        e_dens["fem_official"].append(float(es_fem[0]) / n)
        times["fem_official"].append(t_fem)

        # 2. Fair Inhomo-FEM (EXACT SAME linear schedule + SK pseudo-gap T_i(t))
        s_ifem, all_ifem, es_ifem, t_ifem = run_fem_sk(J32, num_trials=fem_trials, num_steps=fem_steps, inhomo_alpha=0.5, seed=master_seed)
        e_dens["inhomo_fem"].append(float(es_ifem[0]) / n)
        times["inhomo_fem"].append(t_ifem)

        # 3. Hybrid Inhomo-FEM + Low-T C11 Inhomo-SA + SK-Tabu
        s_hyb, e_hyb, t_hyb = run_hybrid_fem_inhomo_sa(
            nat, J64, J32, all_ifem, float(es_ifem[0]), t_ifem,
            n_polish_chains=8, polish_sweeps=polish_sweeps, seed=master_seed + idx_i, workers=workers,
        )
        e_dens["inhomo_fem_plus_sa"].append(e_hyb / n)
        times["inhomo_fem_plus_sa"].append(t_hyb)

        # 4. Uniform-T SA (C11, critical-zone SK schedule)
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            res_u = list(ex.map(
                lambda r: nat.run_inhomo_sa(J32, rand_starts[r], heat_ones, t_base, t_base, frust_mix=0.0, refresh_period=0, seed=chain_seeds[r]),
                range(n_replicas),
            ))
        t_u = time.perf_counter() - t0
        res_u.sort(key=lambda x: x[1])
        v_u = exact_sk_energy_fp64(J64, res_u[0][0])
        assert abs(v_u - res_u[0][1]) < 1e-4
        e_dens["uniform_sa"].append(v_u / n)
        times["uniform_sa"].append(t_u)

        # 5. Inhomogeneous-T SA (C11, strictly equal sweeps & matched T_base)
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            res_ih = list(ex.map(
                lambda r: nat.run_inhomo_sa(J32, rand_starts[r], heat_half, t_hot, t_cold, frust_mix=1.0, refresh_period=25, seed=chain_seeds[r]),
                range(n_replicas),
            ))
        t_ih = time.perf_counter() - t0
        res_ih.sort(key=lambda x: x[1])
        v_ih = exact_sk_energy_fp64(J64, res_ih[0][0])
        assert abs(v_ih - res_ih[0][1]) < 1e-4
        e_dens["inhomo_sa"].append(v_ih / n)
        times["inhomo_sa"].append(t_ih)

        # 6. Classic Boettcher (2005 PRL) tau-EO (tau = 1.15, 8 independent runs)
        eo_reps = min(8, n_replicas)
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            res_eo = list(ex.map(
                lambda r: nat.run_tau_eo(J32, rand_starts[r], eo_steps, tau=1.15, seed=chain_seeds[r]),
                range(eo_reps),
            ))
        t_eo = time.perf_counter() - t0
        res_eo.sort(key=lambda x: x[1])
        v_eo = exact_sk_energy_fp64(J64, res_eo[0][0])
        assert abs(v_eo - res_eo[0][1]) < 1e-4
        e_dens["boettcher_eo"].append(v_eo / n)
        times["boettcher_eo"].append(t_eo)

        if idx_i == 0:
            best_overall = s_hyb if e_hyb <= v_ih else res_ih[0][0]
            pg_first = pseudogap_diagnostics(J64, best_overall)
            S12 = np.asarray([r[0] for r in res_ih[:12]], dtype=np.float64)
            G = np.abs((S12 @ S12.T) / n)
            iu = np.triu_indices(len(S12), k=1)
            ov_first = dict(mean_q=round(float(G[iu].mean()), 4), median_q=round(float(np.median(G[iu])), 4))

    summary = dict(n=n, n_instances=n_instances, inv_n_23=round(float(n ** (-2.0 / 3.0)), 6), methods={}, pseudogap=pg_first, overlap=ov_first)
    for m in methods:
        mean_e = float(np.mean(e_dens[m]))
        std_e = float(np.std(e_dens[m]) / math.sqrt(max(1, n_instances)))
        mean_t = float(np.mean(times[m]))
        summary["methods"][m] = dict(
            mean_e=round(mean_e, 6),
            stderr_e=round(std_e, 6),
            gap_to_parisi=round(mean_e - PARISI_CONSTANT, 6),
            mean_sec=round(mean_t, 4),
        )
        print(
            f"  {m:22s} | e0={mean_e:+.6f} +/- {std_e:.5f} (gap_P={mean_e - PARISI_CONSTANT:+.5f}) | time={mean_t*1000:7.1f} ms",
            flush=True,
        )
    print(f"  [SK Physics N={n}] pseudo-gap slope~{pg_first['pseudogap_slope_est']}, min_stab={pg_first['min_stab']}, overlap median={ov_first['median_q']}", flush=True)
    return summary


def run_pareto_timing_benchmark(nat: SKNative, n: int, n_instances: int = 3, workers: int = 4) -> list[dict]:
    """Direct Speed-Accuracy Pareto curve comparing wall-clock time (ms) vs SK energy density."""
    print(f"\n================ EQUAL-TIME PARETO BENCHMARK: SK N={n} ({n_instances} inst) ================", flush=True)
    rng = np.random.default_rng(2026 + n * 31337)
    seeds = [int(rng.integers(1, 2**31 - 1)) for _ in range(n_instances)]
    instances = [generate_sk_instance(n, sd) for sd in seeds]

    configs = [
        ("fem_official_150st_32tr",  "fem",    dict(trials=32, steps=150, alpha=0.0)),
        ("fem_official_300st_32tr",  "fem",    dict(trials=32, steps=300, alpha=0.0)),
        ("fem_official_600st_64tr",  "fem",    dict(trials=64, steps=600, alpha=0.0)),
        ("inhomo_fem_150st_32tr",    "fem",    dict(trials=32, steps=150, alpha=0.5)),
        ("inhomo_fem_300st_32tr",    "fem",    dict(trials=32, steps=300, alpha=0.5)),
        ("inhomo_fem_600st_64tr",    "fem",    dict(trials=64, steps=600, alpha=0.5)),
        ("hybrid_fast_150st_200sw",  "hybrid", dict(trials=32, steps=150, chains=4, psw=200)),
        ("hybrid_med_300st_500sw",   "hybrid", dict(trials=32, steps=300, chains=8, psw=500)),
        ("hybrid_deep_300st_1200sw", "hybrid", dict(trials=32, steps=300, chains=12, psw=1200)),
        ("uniform_sa_600sw_16rep",   "sa",     dict(reps=16, sw=600, inhomo=False)),
        ("inhomo_sa_600sw_16rep",    "sa",     dict(reps=16, sw=600, inhomo=True)),
        ("uniform_sa_2400sw_24rep",  "sa",     dict(reps=24, sw=2400, inhomo=False)),
        ("inhomo_sa_2400sw_24rep",   "sa",     dict(reps=24, sw=2400, inhomo=True)),
    ]

    heat_ones = np.ones(n, dtype=np.float32)
    heat_half = np.full(n, 0.5, dtype=np.float32)
    out = []
    for label, kind, kw in configs:
        es_list, ts_list = [], []
        for idx_i, (J64, J32) in enumerate(instances):
            if kind == "fem":
                _, _, es, el = run_fem_sk(J32, num_trials=kw["trials"], num_steps=kw["steps"], inhomo_alpha=kw["alpha"], seed=2026)
                es_list.append(float(es[0]) / n)
                ts_list.append(el)
            elif kind == "hybrid":
                _, all_s, es, el = run_fem_sk(J32, num_trials=kw["trials"], num_steps=kw["steps"], inhomo_alpha=0.5, seed=2026)
                _, eh, th = run_hybrid_fem_inhomo_sa(
                    nat, J64, J32, all_s, float(es[0]), el,
                    n_polish_chains=kw["chains"], polish_sweeps=kw["psw"], seed=2026 + idx_i, workers=workers,
                )
                es_list.append(eh / n)
                ts_list.append(th)
            else:
                srng = np.random.default_rng(2026 + idx_i * 71)
                starts = srng.choice(np.array([-1, 1], dtype=np.int8), size=(kw["reps"], n))
                cseeds = [int(srng.integers(1, 2**62)) for _ in range(kw["reps"])]
                tb, th_s, tc_s = make_sk_sa_schedules(kw["sw"])
                t0 = time.perf_counter()
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    if kw["inhomo"]:
                        res = list(ex.map(lambda r: nat.run_inhomo_sa(J32, starts[r], heat_half, th_s, tc_s, frust_mix=1.0, refresh_period=25, seed=cseeds[r]), range(kw["reps"])))
                    else:
                        res = list(ex.map(lambda r: nat.run_inhomo_sa(J32, starts[r], heat_ones, tb, tb, frust_mix=0.0, refresh_period=0, seed=cseeds[r]), range(kw["reps"])))
                el = time.perf_counter() - t0
                res.sort(key=lambda x: x[1])
                es_list.append(exact_sk_energy_fp64(J64, res[0][0]) / n)
                ts_list.append(el)

        me = float(np.mean(es_list))
        mt = float(np.mean(ts_list))
        row = dict(label=label, mean_e=round(me, 6), gap_to_parisi=round(me - PARISI_CONSTANT, 6), mean_ms=round(mt * 1000.0, 1))
        out.append(row)
        print(f"  {label:26s} | e0={me:+.6f} (gap_P={me - PARISI_CONSTANT:+.5f}) | time={mt*1000:7.1f} ms", flush=True)
    return out


def fit_parisi_scaling(rows: list[dict], method: str) -> dict:
    xs = np.array([r["n"] ** (-2.0 / 3.0) for r in rows], dtype=np.float64)
    ys = np.array([r["methods"][method]["mean_e"] for r in rows], dtype=np.float64)
    slope, intercept = np.polyfit(xs, ys, 1)
    pred = slope * xs + intercept
    r2 = 1.0 - float(np.sum((ys - pred) ** 2)) / (float(np.sum((ys - ys.mean()) ** 2)) + 1e-12)
    return dict(
        fitted_e_inf=round(float(intercept), 6),
        exact_parisi=round(PARISI_CONSTANT, 6),
        err_vs_parisi=round(float(intercept - PARISI_CONSTANT), 6),
        rel_pct_of_parisi=round(100.0 * float(intercept / PARISI_CONSTANT), 3),
        fitted_A=round(float(slope), 4),
        r2_n23_fit=round(r2, 5),
    )


def main():
    out_dir = HERE / "_bench_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    nat = SKNative(HERE / "_c_build")

    # Warm-up PyTorch thread pool once so N=64 timing isn't skewed by one-time JIT init
    _, Jw = generate_sk_instance(64, 1)
    _ = run_fem_sk(Jw, num_trials=8, num_steps=20, inhomo_alpha=0.0, seed=2026)

    ladder = [
        # (N, n_inst, n_rep, sa_sw, fem_trials, fem_steps, polish_sw, eo_mult)
        (64,   16, 20, 2200, 32, 300, 350, 80),
        (128,  12, 20, 2200, 32, 300, 350, 80),
        (256,   8, 20, 2200, 32, 300, 400, 60),
        (512,   6, 20, 2200, 32, 300, 450, 50),
        (1024,  4, 20, 2000, 32, 300, 500, 40),
        (2048,  2, 16, 1600, 32, 300, 500, 25),
        (4096,  1, 12, 1000, 24, 300, 400, 12),
    ]

    rows = []
    for n, ni, rep, sw, ft, fs, psw, eom in ladder:
        rows.append(run_size_suite(
            nat, n, ni, n_replicas=rep, sa_sweeps=sw,
            fem_trials=ft, fem_steps=fs, polish_sweeps=psw, eo_steps_mult=eom,
            master_seed=2026, workers=4,
        ))

    methods = ["fem_official", "inhomo_fem", "inhomo_fem_plus_sa", "uniform_sa", "inhomo_sa", "boettcher_eo"]
    fits = {}
    print("\n================ PARISI ASYMPTOTIC SCALING FIT (<e0>_N = e_inf + A * N^{-2/3}) ================", flush=True)
    print(f"  Exact Parisi Constant (Talagrand theorem): e_inf = {PARISI_CONSTANT:.6f} (Boettcher A ~ 0.70)", flush=True)
    for m in methods:
        fits[m] = fit_parisi_scaling(rows, m)
        f = fits[m]
        print(
            f"  {m:22s} | e_inf={f['fitted_e_inf']:+.6f} ({f['rel_pct_of_parisi']:.2f}% of Parisi, err={f['err_vs_parisi']:+.5f}) | "
            f"A={f['fitted_A']:.4f} | R^2={f['r2_n23_fit']:.5f}",
            flush=True,
        )

    pareto_1024 = run_pareto_timing_benchmark(nat, 1024, n_instances=3, workers=4)
    pareto_2048 = run_pareto_timing_benchmark(nat, 2048, n_instances=2, workers=4)

    payload = dict(
        seed=2026,
        parisi_constant=PARISI_CONSTANT,
        ladder=rows,
        scaling_fits=fits,
        pareto_1024=pareto_1024,
        pareto_2048=pareto_2048,
    )
    out_path = out_dir / "sk_parisi_fem_summary.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nSaved full SK Parisi + FEM + Pareto benchmark to", out_path, flush=True)


if __name__ == "__main__":
    main()
