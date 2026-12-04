"""SK-FIM-VAN: Full Fill-in-the-Middle Variational Autoregressive Network (FIM-VAN)
specialized for Fully-Connected Sherrington-Kirkpatrick (SK) Spin Glass.

Directly extends our core `fim_van_cloud` architecture (4-spin 16-class block tokens,
BOS/SEP1/SEP2 Fill-in-the-Middle causal Transformer, and exact physics additive bias)
to dense O(N^2) SK interactions via ONE-GEMM exact causal & visible cavity fields:

  * AR Mode  (Left-to-Right exact normalized distribution q_theta(s)):
      [BOS, u_0, ..., u_{L-2}] -> predicts u_0..u_{L-1}
      Exact causal prefix field: h_pref = S @ J_strict_lower^T
      Strictly zero future leakage -> exact log q_theta(s), strict variational
      free-energy upper bound F_q(beta) >= F_exact(beta), and exact ESS!

  * FIM Mode (Fill-in-the-Middle bidirectional conditional window repair):
      [BOS] prefix(0..a-1) [SEP1] suffix(b..L-1) [SEP2] middle(a..b-1)
      For every middle block t in [a, b), BOTH prefix (< a) AND suffix (>= b)
      plus already-generated middle blocks [a, t) are strictly visible!
      Exact visible cavity field:
        h_vis_t = sum_{r < a} J_{t,r} s_r + sum_{r >= b} J_{t,r} s_r + sum_{a <= r < t} J_{t,r} s_r
      Enables exact conditional block-Gibbs / multi-window FIM repair on SK!
"""
from __future__ import annotations

import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# MSB-first 4-spin encoding matching fim_van_cloud/src/fim_energy.py
_CLASS_SPINS_NP = np.array(
    [[1.0 if ((u >> shift) & 1) else -1.0 for shift in (3, 2, 1, 0)] for u in range(16)],
    dtype=np.float32,
)
N_CLASSES = 16
BOS_TOKEN = 16
SEP1_TOKEN = 17
SEP2_TOKEN = 18
VOCAB_SIZE = 19  # 0..15 data tokens + BOS, SEP1, SEP2 (matching FIMTransformer!)


def spins_to_tokens(spins: np.ndarray) -> np.ndarray:
    """Convert spins [..., N] in {-1, +1} to 4-spin block tokens [..., N//4] in 0..15."""
    s = np.asarray(spins)
    assert s.shape[-1] % 4 == 0
    bits = (s > 0).astype(np.int64).reshape(*s.shape[:-1], -1, 4)
    return (bits[..., 0] << 3) | (bits[..., 1] << 2) | (bits[..., 2] << 1) | bits[..., 3]


def tokens_to_spins_torch(tokens: torch.Tensor, class_spins: torch.Tensor) -> torch.Tensor:
    return class_spins[tokens].reshape(tokens.shape[0], -1)


def compute_strong_bond_4spin_order(J32: np.ndarray) -> np.ndarray:
    """Greedy strong-bond 4-spin grouping for SK (exact graph isomorphism)."""
    n = J32.shape[0]
    assert n % 4 == 0
    absJ = np.abs(J32).copy()
    np.fill_diagonal(absJ, -1.0)
    used = np.zeros(n, dtype=bool)
    blocks = []
    for _ in range(n // 4):
        avail = np.flatnonzero(~used)
        sub_max = absJ[avail][:, avail].max(axis=1)
        seed_v = int(avail[int(np.argmax(sub_max))])
        used[seed_v] = True
        grp = [seed_v]
        for _k in range(3):
            rem = np.flatnonzero(~used)
            scores = absJ[rem][:, grp].sum(axis=1)
            nxt = int(rem[int(np.argmax(scores))])
            used[nxt] = True
            grp.append(nxt)
        blocks.append(grp)
    block_strength = [float(np.abs(J32[g]).sum()) for g in blocks]
    order_b = np.argsort(block_strength)[::-1]
    return np.concatenate([np.array(blocks[b], dtype=np.int64) for b in order_b])


class DenseSKPhysicsBias(nn.Module):
    """Exact causal AR prefix field AND FIM bidirectional visible field for dense SK."""

    def __init__(self, J32: np.ndarray):
        super().__init__()
        n = J32.shape[0]
        assert n % 4 == 0, f"N={n} must be divisible by 4 for 4-spin block FIM-VAN"
        L = n // 4
        self.n = n
        self.L = L

        J_low = np.zeros((n, n), dtype=np.float32)
        intra = np.zeros((L, 16), dtype=np.float32)
        C = _CLASS_SPINS_NP
        for t in range(L):
            r0, r1 = 4 * t, 4 * t + 4
            if r0 > 0:
                J_low[r0:r1, :r0] = J32[r0:r1, :r0]
            Jtt = J32[r0:r1, r0:r1].astype(np.float64)
            intra[t] = (0.5 * np.sum((C @ Jtt) * C, axis=1)).astype(np.float32)

        self.register_buffer("class_spins", torch.from_numpy(_CLASS_SPINS_NP))
        self.register_buffer("J_full", torch.from_numpy(np.ascontiguousarray(J32)))
        self.register_buffer("J_low_T", torch.from_numpy(np.ascontiguousarray(J_low.T)))
        self.register_buffer("intra_bias", torch.from_numpy(intra))

    @torch.no_grad()
    def prefix_fields_full(self, tokens: torch.Tensor) -> torch.Tensor:
        """AR mode: exact causal prefix field h_pref[:, t, :] depending ONLY on blocks < t."""
        spins = tokens_to_spins_torch(tokens, self.class_spins)  # [B, N]
        return torch.matmul(spins, self.J_low_T).view(tokens.shape[0], self.L, 4)

    @torch.no_grad()
    def fim_visible_fields(self, tokens: torch.Tensor, start: int, end: int) -> torch.Tensor:
        """FIM mode: exact visible cavity field for middle window blocks t in [start, end).
        All prefix blocks [0, start) and suffix blocks [end, L) are fixed & visible;
        within [start, end), block t sees only already-generated middle blocks [start, t).
        Returns h_vis_mid: [B, end - start, 4].
        """
        B = tokens.shape[0]
        spins = tokens_to_spins_torch(tokens, self.class_spins)  # [B, N]
        a, b = 4 * start, 4 * end
        # 1. Context field from strictly fixed prefix [0:a] and suffix [b:N] onto middle [a:b]
        s_ctx = spins.clone()
        s_ctx[:, a:b] = 0.0
        h_ctx = torch.matmul(s_ctx, self.J_full[:, a:b])  # [B, 4*(end-start)]
        # 2. Causal prefix field strictly inside middle window [a:b]
        s_mid = spins[:, a:b]
        h_mid_causal = torch.matmul(s_mid, self.J_low_T[a:b, a:b])  # [B, 4*(end-start)]
        return (h_ctx + h_mid_causal).view(B, end - start, 4)

    @torch.no_grad()
    def full_bias(self, h_pref: torch.Tensor) -> torch.Tensor:
        return torch.matmul(h_pref, self.class_spins.T) + self.intra_bias.unsqueeze(0)

    @torch.no_grad()
    def window_bias(self, h_vis_mid: torch.Tensor, start: int, end: int) -> torch.Tensor:
        return torch.matmul(h_vis_mid, self.class_spins.T) + self.intra_bias[start:end].unsqueeze(0)

    @torch.no_grad()
    def step_bias(self, t: int, h_pref_t: torch.Tensor) -> torch.Tensor:
        return torch.matmul(h_pref_t, self.class_spins.T) + self.intra_bias[t].unsqueeze(0)

    @torch.no_grad()
    def exact_energy(self, tokens: torch.Tensor) -> torch.Tensor:
        spins = tokens_to_spins_torch(tokens, self.class_spins).to(torch.float64)
        J64 = self.J_full.to(torch.float64)
        return -0.5 * torch.sum(spins * torch.matmul(spins, J64), dim=1)


class CausalKVCacheBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        qkv = self.qkv(self.ln1(x)).view(B, L, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        a = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        a = a.transpose(1, 2).reshape(B, L, D)
        x = x + self.proj(a)
        x = x + self.mlp(self.ln2(x))
        return x

    def forward_step(
        self,
        x_t: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        t: int,
    ) -> torch.Tensor:
        B, D = x_t.shape
        qkv = self.qkv(self.ln1(x_t)).view(B, 3, self.n_heads, self.head_dim)
        q = qkv[:, 0].unsqueeze(2)
        k = qkv[:, 1]
        v = qkv[:, 2]
        k_cache[:, :, t, :] = k
        v_cache[:, :, t, :] = v
        a = F.scaled_dot_product_attention(
            q, k_cache[:, :, : t + 1, :], v_cache[:, :, : t + 1, :], is_causal=False
        )
        a = a.squeeze(2).reshape(B, D)
        x_t = x_t + self.proj(a)
        x_t = x_t + self.mlp(self.ln2(x_t))
        return x_t

    def prefill(
        self,
        x_ctx: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> torch.Tensor:
        """Prefill KV-Cache with [BOS] prefix [SEP1] suffix [SEP2] in ONE parallel pass!"""
        B, P, D = x_ctx.shape
        qkv = self.qkv(self.ln1(x_ctx)).view(B, P, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        k_cache[:, :, :P, :] = k
        v_cache[:, :, :P, :] = v
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        a = a.transpose(1, 2).reshape(B, P, D)
        x_ctx = x_ctx + self.proj(a)
        x_ctx = x_ctx + self.mlp(self.ln2(x_ctx))
        return x_ctx


class SKFIMVAN(nn.Module):
    """Full Fill-in-the-Middle Variational Autoregressive Network (FIM-VAN) for SK.

    Position IDs match `fim_van_cloud/src/fim_model.py`:
      - data block p in 0..L-1 -> pos id p
      - BOS  -> L
      - SEP1 -> L + 1
      - SEP2 -> L + 2
    """

    def __init__(
        self,
        J32: np.ndarray,
        *,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        use_physics_bias: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()
        n = J32.shape[0]
        assert n % 4 == 0
        self.n = n
        self.L = n // 4
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_physics_bias = use_physics_bias

        self.phys = DenseSKPhysicsBias(J32)
        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.pos_emb = nn.Embedding(self.L + 3, d_model)
        if use_physics_bias:
            self.field_proj = nn.Sequential(
                nn.Linear(4, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            self.phys_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        else:
            self.field_proj = None
            self.phys_scale = None

        self.blocks = nn.ModuleList(
            [CausalKVCacheBlock(d_model, n_heads, 4 * d_model, dropout=dropout) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, N_CLASSES)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
        if self.use_physics_bias:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    # ------------------------------------------------------------------
    # AR Mode: Exact Normalized Left-to-Right Distribution
    # ------------------------------------------------------------------
    def logits_from_tokens(self, tokens: torch.Tensor, beta: float) -> torch.Tensor:
        B, L = tokens.shape
        device = tokens.device
        bos = torch.full((B, 1), BOS_TOKEN, dtype=torch.long, device=device)
        in_tok = torch.cat([bos, tokens[:, :-1]], dim=1)
        pos = torch.cat([
            torch.full((1, 1), L, dtype=torch.long, device=device),
            torch.arange(L - 1, dtype=torch.long, device=device).unsqueeze(0),
        ], dim=1)

        x = self.tok_emb(in_tok) + self.pos_emb(pos)
        if self.use_physics_bias:
            h_pref = self.phys.prefix_fields_full(tokens)  # [B, L, 4]
            x = x + self.field_proj(h_pref)

        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x))
        if self.use_physics_bias:
            logits = logits + (beta * self.phys_scale) * self.phys.full_bias(h_pref)
        return logits

    def log_prob(self, tokens: torch.Tensor, beta: float) -> torch.Tensor:
        logits = self.logits_from_tokens(tokens, beta)
        logp = F.log_softmax(logits, dim=-1)
        return logp.gather(-1, tokens.unsqueeze(-1)).squeeze(-1).sum(dim=1)

    def log_prob_z2(self, tokens: torch.Tensor, beta: float) -> torch.Tensor:
        lp_pos = self.log_prob(tokens, beta)
        lp_neg = self.log_prob(15 - tokens, beta)
        return torch.logaddexp(lp_pos, lp_neg) - math.log(2.0)

    # ------------------------------------------------------------------
    # FIM Mode: Fill-in-the-Middle Conditional Window Training & Repair
    # ------------------------------------------------------------------
    def fim_window_logits(self, tokens: torch.Tensor, start: int, end: int, beta: float) -> torch.Tensor:
        """Compute FIM conditional logits [B, end - start, 16] for middle window [start, end)
        given BOTH prefix [0, start) and suffix [end, L):
            Sequence: [BOS] prefix [SEP1] suffix [SEP2] middle[:-1]
            Length:   L + 2
        """
        B, L = tokens.shape
        W = end - start
        assert 0 <= start < end <= L
        device = tokens.device

        bos = torch.full((B, 1), BOS_TOKEN, dtype=torch.long, device=device)
        sep1 = torch.full((B, 1), SEP1_TOKEN, dtype=torch.long, device=device)
        sep2 = torch.full((B, 1), SEP2_TOKEN, dtype=torch.long, device=device)
        prefix = tokens[:, :start]
        suffix = tokens[:, end:]
        mid_in = tokens[:, start : end - 1]
        in_tok = torch.cat([bos, prefix, sep1, suffix, sep2, mid_in], dim=1)  # [B, L + 2]

        pos_list = [
            torch.tensor([L], dtype=torch.long, device=device),
            torch.arange(0, start, dtype=torch.long, device=device),
            torch.tensor([L + 1], dtype=torch.long, device=device),
            torch.arange(end, L, dtype=torch.long, device=device),
            torch.tensor([L + 2], dtype=torch.long, device=device),
            torch.arange(start, end - 1, dtype=torch.long, device=device),
        ]
        pos = torch.cat(pos_list, dim=0).unsqueeze(0)  # [1, L + 2]

        x = self.tok_emb(in_tok) + self.pos_emb(pos)
        if self.use_physics_bias:
            h_vis_mid = self.phys.fim_visible_fields(tokens, start, end)  # [B, W, 4]
            # Inject exact visible field into the last W positions (SEP2 + mid_in) that predict middle!
            x = x.clone()
            x[:, -W:, :] = x[:, -W:, :] + self.field_proj(h_vis_mid)

        for blk in self.blocks:
            x = blk(x)
        mid_logits = self.head(self.ln_f(x[:, -W:, :]))  # [B, W, 16]
        if self.use_physics_bias:
            mid_logits = mid_logits + (beta * self.phys_scale) * self.phys.window_bias(h_vis_mid, start, end)
        return mid_logits

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        beta: float,
        *,
        decode_temp: float = 1.0,
        inhomo_strength: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact AR sampling with preallocated KV-Cache + incremental exact prefix field."""
        device = self.phys.J_full.device
        dtype = self.tok_emb.weight.dtype
        L, n = self.L, self.n

        k_caches = [torch.empty((batch_size, self.n_heads, L, self.head_dim), device=device, dtype=dtype) for _ in range(self.n_layers)]
        v_caches = [torch.empty((batch_size, self.n_heads, L, self.head_dim), device=device, dtype=dtype) for _ in range(self.n_layers)]

        tokens = torch.empty((batch_size, L), dtype=torch.long, device=device)
        log_prob_acc = torch.zeros(batch_size, dtype=torch.float32, device=device)
        h_buf = torch.zeros((batch_size, n), dtype=torch.float32, device=device)

        prev_tok = torch.full((batch_size,), BOS_TOKEN, dtype=torch.long, device=device)
        J_full = self.phys.J_full
        C = self.phys.class_spins
        pos_w = self.pos_emb.weight  # [L+3, D], zero CPU-GPU sync inside loop!

        for t in range(L):
            r0, r1 = 4 * t, 4 * t + 4
            h_pref_t = h_buf[:, r0:r1]
            pos_id = L if t == 0 else (t - 1)
            x_t = self.tok_emb(prev_tok) + pos_w[pos_id].unsqueeze(0)
            if self.use_physics_bias:
                x_t = x_t + self.field_proj(h_pref_t)

            for li, blk in enumerate(self.blocks):
                x_t = blk.forward_step(x_t, k_caches[li], v_caches[li], t)
            logits_t = self.head(self.ln_f(x_t))
            if self.use_physics_bias:
                logits_t = logits_t + (beta * self.phys_scale) * self.phys.step_bias(t, h_pref_t)

            if decode_temp != 1.0 or inhomo_strength != 0.0:
                scale_t = torch.full((batch_size, 1), 1.0 / decode_temp, device=device)
                if inhomo_strength != 0.0:
                    mag = h_pref_t.abs().mean(dim=1, keepdim=True)
                    mag_norm = mag / (mag.mean() + 1e-6)
                    scale_t = scale_t * torch.clamp(1.0 + inhomo_strength * (mag_norm - 1.0), min=0.4, max=2.0)
                sample_logits = logits_t * scale_t
            else:
                sample_logits = logits_t

            logp_t = F.log_softmax(sample_logits, dim=-1)
            u_t = torch.multinomial(logp_t.exp(), num_samples=1).squeeze(1)
            tokens[:, t] = u_t
            log_prob_acc += logp_t.gather(-1, u_t.unsqueeze(-1)).squeeze(-1)

            if r1 < n:
                h_buf[:, r1:] += torch.matmul(C[u_t], J_full[r0:r1, r1:])
            prev_tok = u_t

        return tokens, log_prob_acc

    @torch.no_grad()
    def fim_repair_window(
        self,
        tokens: torch.Tensor,
        start: int,
        end: int,
        beta: float,
        *,
        decode_temp: float = 0.7,
        accept_improving_only: bool = True,
    ) -> torch.Tensor:
        """True Fill-in-the-Middle (FIM) conditional window resampling with KV-Cache prefill!
        Fixes prefix [0, start) and suffix [end, L), prefills context in ONE pass,
        and autoregressively resamples middle window [start, end) conditioned on BOTH sides!
        """
        B, L = tokens.shape
        W = end - start
        assert 0 <= start < end <= L
        device = tokens.device
        dtype = self.tok_emb.weight.dtype
        J_full = self.phys.J_full
        C = self.phys.class_spins

        # Prefill context: [BOS] prefix [SEP1] suffix (length P = L - W + 2)
        bos = torch.full((B, 1), BOS_TOKEN, dtype=torch.long, device=device)
        sep1 = torch.full((B, 1), SEP1_TOKEN, dtype=torch.long, device=device)
        ctx_tok = torch.cat([bos, tokens[:, :start], sep1, tokens[:, end:]], dim=1)
        P = ctx_tok.shape[1]
        ctx_pos = torch.cat([
            torch.tensor([L], dtype=torch.long, device=device),
            torch.arange(0, start, dtype=torch.long, device=device),
            torch.tensor([L + 1], dtype=torch.long, device=device),
            torch.arange(end, L, dtype=torch.long, device=device),
        ], dim=0).unsqueeze(0)

        total_len = P + W
        k_caches = [torch.empty((B, self.n_heads, total_len, self.head_dim), device=device, dtype=dtype) for _ in range(self.n_layers)]
        v_caches = [torch.empty((B, self.n_heads, total_len, self.head_dim), device=device, dtype=dtype) for _ in range(self.n_layers)]

        x_ctx = self.tok_emb(ctx_tok) + self.pos_emb(ctx_pos)
        for li, blk in enumerate(self.blocks):
            x_ctx = blk.prefill(x_ctx, k_caches[li], v_caches[li])

        # Exact static bidirectional context cavity field from prefix + suffix onto middle [4*start : 4*end]
        a, b = 4 * start, 4 * end
        spins = tokens_to_spins_torch(tokens, C)
        s_ctx = spins.clone()
        s_ctx[:, a:b] = 0.0
        h_mid_buf = torch.matmul(s_ctx, J_full[:, a:b])  # [B, 4*W]

        cand = tokens.clone()
        prev_tok = torch.full((B,), SEP2_TOKEN, dtype=torch.long, device=device)
        pos_w = self.pos_emb.weight

        for k in range(W):
            t_blk = start + k
            pos_id = (L + 2) if k == 0 else (t_blk - 1)
            h_vis_t = h_mid_buf[:, 4 * k : 4 * k + 4]
            x_t = self.tok_emb(prev_tok) + pos_w[pos_id].unsqueeze(0)
            if self.use_physics_bias:
                x_t = x_t + self.field_proj(h_vis_t)
            for li, blk in enumerate(self.blocks):
                x_t = blk.forward_step(x_t, k_caches[li], v_caches[li], P + k)
            logits_t = self.head(self.ln_f(x_t))
            if self.use_physics_bias:
                logits_t = logits_t + (beta * self.phys_scale) * self.phys.step_bias(t_blk, h_vis_t)
            probs_t = F.softmax(logits_t / decode_temp, dim=-1)
            u_t = torch.multinomial(probs_t, num_samples=1).squeeze(1)
            cand[:, t_blk] = u_t
            if k + 1 < W:
                # Incremental update onto remaining middle blocks [k+1 : W]
                r0, r1 = 4 * t_blk, 4 * t_blk + 4
                h_mid_buf[:, 4 * (k + 1) :] += torch.matmul(C[u_t], J_full[r0:r1, r1:b])
            prev_tok = u_t

        if not accept_improving_only:
            return cand
        e_old = self.phys.exact_energy(tokens)
        e_new = self.phys.exact_energy(cand)
        better = (e_new < e_old).unsqueeze(1)
        return torch.where(better, cand, tokens)

    @torch.no_grad()
    def fim_multi_window_polish(
        self,
        tokens: torch.Tensor,
        beta: float,
        *,
        n_rounds: int = 2,
        window_blocks: int = 4,
        decode_temp: float = 0.55,
        max_windows_per_round: int = 40,
    ) -> torch.Tensor:
        """Sweep FIM windows across the SK configuration to refine ground states.
        When L is large (e.g. N=2048..4096), prioritizes the most frustrated / lowest-stability
        blocks so FIM repair stays fast (< 2s) and maximally effective!
        """
        cur = tokens.clone()
        L = self.L
        w = max(2, min(window_blocks, L // 2))
        stride = max(1, w // 2)
        all_starts = list(range(0, L - w + 1, stride))
        for _ in range(n_rounds):
            if len(all_starts) <= max_windows_per_round:
                starts = all_starts
            else:
                # Score each block by mean frustration (lowest s_i * h_i) on the current best state
                spins = tokens_to_spins_torch(cur[:1], self.phys.class_spins)  # [1, N]
                h_full = torch.matmul(spins, self.phys.J_full)                 # [1, N]
                stab_blk = (spins * h_full).view(L, 4).mean(dim=1)             # [L]
                win_scores = torch.tensor([float(stab_blk[s : s + w].mean().item()) for s in all_starts])
                pick = torch.argsort(win_scores)[:max_windows_per_round].tolist()
                starts = [all_starts[i] for i in pick]
            for start in starts:
                cur = self.fim_repair_window(cur, start, start + w, beta, decode_temp=decode_temp, accept_improving_only=True)
        return cur

    @torch.no_grad()
    def _fim_window_sample_and_logq(
        self,
        tokens: torch.Tensor,
        start: int,
        end: int,
        beta: float,
        h_ctx: torch.Tensor,
        *,
        decode_temp: float = 1.0,
        compute_old_logq: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Single prefill of [BOS] prefix [SEP1] suffix, sample new middle tokens [B, W]
        with exact incremental cavity field, and (if compute_old_logq) reuse the SAME
        prefilled KV-Cache prefix to evaluate exact log q_theta(old_mid | ctx) in W-1 steps.
        """
        B, L = tokens.shape
        W = end - start
        device = tokens.device
        dtype = self.tok_emb.weight.dtype
        J_full = self.phys.J_full
        C = self.phys.class_spins
        pos_w = self.pos_emb.weight
        a, b = 4 * start, 4 * end

        # 1. Prefill context once: [BOS] prefix [SEP1] suffix (length P = L - W + 2)
        bos = torch.full((B, 1), BOS_TOKEN, dtype=torch.long, device=device)
        sep1 = torch.full((B, 1), SEP1_TOKEN, dtype=torch.long, device=device)
        ctx_tok = torch.cat([bos, tokens[:, :start], sep1, tokens[:, end:]], dim=1)
        P = ctx_tok.shape[1]
        ctx_pos = torch.cat([
            torch.tensor([L], dtype=torch.long, device=device),
            torch.arange(0, start, dtype=torch.long, device=device),
            torch.tensor([L + 1], dtype=torch.long, device=device),
            torch.arange(end, L, dtype=torch.long, device=device),
        ], dim=0).unsqueeze(0)

        total_len = P + W
        k_caches = [torch.empty((B, self.n_heads, total_len, self.head_dim), device=device, dtype=dtype) for _ in range(self.n_layers)]
        v_caches = [torch.empty((B, self.n_heads, total_len, self.head_dim), device=device, dtype=dtype) for _ in range(self.n_layers)]

        x_ctx = self.tok_emb(ctx_tok) + self.pos_emb(ctx_pos)
        for li, blk in enumerate(self.blocks):
            x_ctx = blk.prefill(x_ctx, k_caches[li], v_caches[li])

        # 2. Sample new middle tokens + exact log q(new | ctx)
        h_mid_new = h_ctx.clone()
        new_mid = torch.empty((B, W), dtype=torch.long, device=device)
        logq_new = torch.zeros(B, dtype=torch.float64, device=device)
        logq_old = torch.zeros(B, dtype=torch.float64, device=device) if compute_old_logq else None
        old_mid = tokens[:, start:end]

        prev_tok = torch.full((B,), SEP2_TOKEN, dtype=torch.long, device=device)
        inv_dt = 1.0 / float(decode_temp)
        for k in range(W):
            t_blk = start + k
            pos_id = (L + 2) if k == 0 else (t_blk - 1)
            h_vis_t = h_mid_new[:, 4 * k : 4 * k + 4]
            x_t = self.tok_emb(prev_tok) + pos_w[pos_id].unsqueeze(0)
            if self.use_physics_bias:
                x_t = x_t + self.field_proj(h_vis_t)
            for li, blk in enumerate(self.blocks):
                x_t = blk.forward_step(x_t, k_caches[li], v_caches[li], P + k)
            logits_t = self.head(self.ln_f(x_t))
            if self.use_physics_bias:
                logits_t = logits_t + (beta * self.phys_scale) * self.phys.step_bias(t_blk, h_vis_t)
            scaled_logits = logits_t * inv_dt
            logp_t = F.log_softmax(scaled_logits, dim=-1)
            u_t = torch.multinomial(logp_t.exp(), num_samples=1).squeeze(1)
            new_mid[:, k] = u_t
            logq_new += logp_t.gather(-1, u_t.unsqueeze(-1)).squeeze(-1).to(torch.float64)
            if compute_old_logq and k == 0:
                # k=0 depends ONLY on prefix+suffix context, so logp_0 is identical for old & new!
                logq_old += logp_t.gather(-1, old_mid[:, 0:1]).squeeze(-1).to(torch.float64)
            if k + 1 < W:
                r0, r1 = 4 * t_blk, 4 * t_blk + 4
                h_mid_new[:, 4 * (k + 1) :] += torch.matmul(C[u_t], J_full[r0:r1, r1:b])
            prev_tok = u_t

        # 3. Exact log q(old | ctx) for k = 1..W-1 reusing prefilled context KV-Cache [:, :, :P, :]
        if compute_old_logq and W > 1:
            h_mid_old = h_ctx.clone()
            # Apply k=0 old spin contribution onto remaining middle blocks [1..W-1]
            r0_0, r1_0 = 4 * start, 4 * start + 4
            h_mid_old[:, 4:] += torch.matmul(C[old_mid[:, 0]], J_full[r0_0:r1_0, r1_0:b])
            # Slot P (SEP2) in k_caches/v_caches was identical for old and new; overwrite only P+1..P+W-1!
            prev_old = old_mid[:, 0]
            for k in range(1, W):
                t_blk = start + k
                pos_id = t_blk - 1
                h_vis_t = h_mid_old[:, 4 * k : 4 * k + 4]
                x_t = self.tok_emb(prev_old) + pos_w[pos_id].unsqueeze(0)
                if self.use_physics_bias:
                    x_t = x_t + self.field_proj(h_vis_t)
                for li, blk in enumerate(self.blocks):
                    x_t = blk.forward_step(x_t, k_caches[li], v_caches[li], P + k)
                logits_t = self.head(self.ln_f(x_t))
                if self.use_physics_bias:
                    logits_t = logits_t + (beta * self.phys_scale) * self.phys.step_bias(t_blk, h_vis_t)
                logp_t = F.log_softmax(logits_t * inv_dt, dim=-1)
                u_old = old_mid[:, k]
                logq_old += logp_t.gather(-1, u_old.unsqueeze(-1)).squeeze(-1).to(torch.float64)
                if k + 1 < W:
                    r0, r1 = 4 * t_blk, 4 * t_blk + 4
                    h_mid_old[:, 4 * (k + 1) :] += torch.matmul(C[u_old], J_full[r0:r1, r1:b])
                prev_old = u_old

        return new_mid, logq_new, logq_old

    @torch.no_grad()
    def fim_global_sweep(
        self,
        tokens: torch.Tensor,
        beta: float,
        *,
        n_sweeps: int = 1,
        window_blocks: int = 4,
        accept_mode: str = "mh",
        decode_temp: float = 1.0,
        beta_schedule: list[float] | None = None,
        rng: np.random.Generator | None = None,
        stagger_tiles: bool = True,
    ) -> tuple[torch.Tensor, dict]:
        """Full-chain GLOBAL Fill-in-the-Middle sweep with temperature-gated accept/reject.

        Covers 100% of all L blocks on every sweep (disjoint full-chain partition with
        optional staggered boundary shifts across rounds + randomized tile order).
        Uses incremental full-field tracking h_full = spins @ J_full so exact local dE
        for a full global sweep costs O(B * N^2) total instead of O(B * L * N^2).

        accept_mode:
          - "mh"         : Exact detailed-balance Neural Block Metropolis-Hastings:
                           alpha = min(1, exp(-beta*dE + log q(old|c) - log q(new|c)))
          - "metropolis" : Temperature-gated annealed Metropolis (no q-ratio):
                           alpha = min(1, exp(-beta*dE))
          - "greedy"     : Zero-temperature strict energy descent (dE < 0)
        """
        assert accept_mode in ("mh", "metropolis", "greedy"), f"Unknown accept_mode={accept_mode}"
        cur = tokens.clone()
        B, L = cur.shape
        device = cur.device
        J_full = self.phys.J_full
        J64 = J_full.to(torch.float64)
        C = self.phys.class_spins
        w = max(1, min(int(window_blocks), max(1, L // 2)))
        if rng is None:
            rng = np.random.default_rng(2026)

        # Maintain exact running full field h_full = spins @ J_full (float64 for exact dE!)
        spins64 = tokens_to_spins_torch(cur, C).to(torch.float64)
        h_full64 = torch.matmul(spins64, J64)

        betas = beta_schedule if beta_schedule is not None else [float(beta)] * int(n_sweeps)
        total_props = 0
        total_acc = 0
        total_changed = 0

        for r_idx, beta_r in enumerate(betas):
            # Build 100%-coverage disjoint tile partition covering [0, L)
            offset = (w // 2) if (stagger_tiles and w > 1 and (r_idx % 2 == 1) and L > w) else 0
            tiles: list[tuple[int, int]] = []
            if offset > 0:
                tiles.append((0, offset))
            pos = offset
            while pos < L:
                nxt = min(L, pos + w)
                tiles.append((pos, nxt))
                pos = nxt
            # Shuffle tile order for symmetry / ergodicity
            perm_idx = rng.permutation(len(tiles))
            need_old_lq = (accept_mode == "mh")

            for ti in perm_idx:
                start, end = tiles[int(ti)]
                a, b = 4 * start, 4 * end
                J_ww64 = J64[a:b, a:b]

                # Exact context field h_ctx = h_full[:, a:b] - s_old @ J_ww (no O(N^2) matmul!)
                s_old64 = spins64[:, a:b]
                h_ctx64 = h_full64[:, a:b] - torch.matmul(s_old64, J_ww64)
                h_ctx32 = h_ctx64.to(torch.float32)

                new_mid, logq_new, logq_old = self._fim_window_sample_and_logq(
                    cur, start, end, beta_r, h_ctx32,
                    decode_temp=decode_temp,
                    compute_old_logq=need_old_lq,
                )

                s_new64 = C[new_mid].reshape(B, b - a).to(torch.float64)
                # Exact local energy of window [a:b] given fixed context:
                # E_win(s_m; s_c) = -sum(h_ctx * s_m) - 0.5 * sum(s_m * (s_m @ J_ww))
                e_old_win = -torch.sum(h_ctx64 * s_old64, dim=1) - 0.5 * torch.sum(s_old64 * torch.matmul(s_old64, J_ww64), dim=1)
                e_new_win = -torch.sum(h_ctx64 * s_new64, dim=1) - 0.5 * torch.sum(s_new64 * torch.matmul(s_new64, J_ww64), dim=1)
                dE = e_new_win - e_old_win

                if accept_mode == "greedy":
                    acc = dE < -1e-12
                elif accept_mode == "metropolis":
                    log_alpha = -float(beta_r) * dE
                    u_rand = torch.rand(B, device=device, dtype=torch.float64)
                    acc = (log_alpha >= 0.0) | (torch.log(u_rand.clamp_min(1e-30)) < log_alpha)
                else:  # exact "mh"
                    assert logq_old is not None
                    log_alpha = -float(beta_r) * dE + (logq_old - logq_new)
                    u_rand = torch.rand(B, device=device, dtype=torch.float64)
                    acc = (log_alpha >= 0.0) | (torch.log(u_rand.clamp_min(1e-30)) < log_alpha)

                diff_mask = torch.any(new_mid != cur[:, start:end], dim=1)
                total_props += B
                total_acc += int(acc.sum().item())
                total_changed += int((acc & diff_mask).sum().item())

                if acc.any():
                    cur[:, start:end] = torch.where(acc.unsqueeze(1), new_mid, cur[:, start:end])
                    ds64 = torch.where(acc.unsqueeze(1), s_new64 - s_old64, torch.zeros_like(s_old64))
                    spins64[:, a:b] = torch.where(acc.unsqueeze(1), s_new64, s_old64)
                    # Incremental O(B * W * N) update of running full field
                    h_full64 += torch.matmul(ds64, J64[a:b, :])

        stats = dict(
            n_sweeps=len(betas),
            window_blocks=w,
            accept_mode=accept_mode,
            accept_rate=round(total_acc / max(1, total_props), 4),
            effective_move_rate=round(total_changed / max(1, total_props), 4),
        )
        return cur, stats


# Backwards-compatible alias
SKBlockPhysicsVAN = SKFIMVAN


# =============================================================================
# Faithful Single-Spin FlashVAN Baseline (1-Spin Binary Autoregressive Transformer
# with Concatenated Token+Position Embeddings, Flash-SDPA, and Preallocated KV-Cache)
# =============================================================================

class FlashVAN1Spin(nn.Module):
    """Faithful single-spin FlashVAN baseline for SK (sequence length L = N):
    - Binary spin vocabulary: 0 (-1), 1 (+1), 2 (BOS)
    - Concatenated [tok_emb, pos_emb] (FlashVAN signature embedding)
    - PyTorch SDPA (FlashAttention-2 on GPU) + Preallocated KV-Cache
    - Pure single-spin variational free-energy REINFORCE (no 4-spin block, no physics bias, no FIM)
    """

    def __init__(self, J32: np.ndarray, *, tok_dim: int = 32, pos_dim: int = 96, n_layers: int = 2, n_heads: int = 4):
        super().__init__()
        n = J32.shape[0]
        self.n = n
        self.d_model = tok_dim + pos_dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = self.d_model // n_heads
        self.register_buffer("J_full", torch.from_numpy(np.ascontiguousarray(J32)))
        self.tok_emb = nn.Embedding(3, tok_dim)
        self.pos_emb = nn.Embedding(n, pos_dim)
        self.in_proj = nn.Linear(self.d_model, self.d_model)
        self.blocks = nn.ModuleList(
            [CausalKVCacheBlock(self.d_model, n_heads, 4 * self.d_model, dropout=0.0) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(self.d_model)
        self.head = nn.Linear(self.d_model, 1)  # Bernoulli logit for s_i = +1

    def forward_logits(self, bits: torch.Tensor) -> torch.Tensor:
        """bits [B, N] in {0, 1} -> Bernoulli logits [B, N] for bit=1 (spin=+1)."""
        B, N = bits.shape
        device = bits.device
        bos = torch.full((B, 1), 2, dtype=torch.long, device=device)
        in_tok = torch.cat([bos, bits[:, :-1]], dim=1)
        pos = torch.arange(N, device=device).unsqueeze(0).expand(B, -1)
        x = self.in_proj(torch.cat([self.tok_emb(in_tok), self.pos_emb(pos)], dim=-1))
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x)).squeeze(-1)

    def log_prob(self, bits: torch.Tensor) -> torch.Tensor:
        logits = self.forward_logits(bits)
        # log p(bit) = -BCE_with_logits(logits, bits)
        return -F.binary_cross_entropy_with_logits(logits, bits.to(logits.dtype), reduction="none").sum(dim=1)

    @torch.no_grad()
    def exact_energy(self, bits: torch.Tensor) -> torch.Tensor:
        spins = (2.0 * bits.to(torch.float64) - 1.0)
        J64 = self.J_full.to(torch.float64)
        return -0.5 * torch.sum(spins * torch.matmul(spins, J64), dim=1)

    @torch.no_grad()
    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.J_full.device
        dtype = self.tok_emb.weight.dtype
        N = self.n
        k_caches = [torch.empty((batch_size, self.n_heads, N, self.head_dim), device=device, dtype=dtype) for _ in range(self.n_layers)]
        v_caches = [torch.empty((batch_size, self.n_heads, N, self.head_dim), device=device, dtype=dtype) for _ in range(self.n_layers)]
        bits = torch.empty((batch_size, N), dtype=torch.long, device=device)
        lp_acc = torch.zeros(batch_size, dtype=torch.float32, device=device)
        prev = torch.full((batch_size,), 2, dtype=torch.long, device=device)
        pos_w = self.pos_emb.weight  # [N, pos_dim], zero CPU-GPU sync!

        for t in range(N):
            pe = pos_w[t].unsqueeze(0).expand(batch_size, -1)
            x_t = self.in_proj(torch.cat([self.tok_emb(prev), pe], dim=-1))
            for li, blk in enumerate(self.blocks):
                x_t = blk.forward_step(x_t, k_caches[li], v_caches[li], t)
            logit_t = self.head(self.ln_f(x_t)).squeeze(-1)
            prob1 = torch.sigmoid(logit_t)
            b_t = torch.bernoulli(prob1).to(torch.long)
            bits[:, t] = b_t
            lp_acc -= F.binary_cross_entropy_with_logits(logit_t, b_t.to(logit_t.dtype), reduction="none")
            prev = b_t
        return bits, lp_acc


def train_and_eval_flashvan_1spin(
    J32: np.ndarray,
    device: torch.device,
    *,
    beta_target: float = 2.5,
    beta_start: float = 0.5,
    steps: int = 300,
    batch_size: int = 256,
    lr: float = 3e-3,
    seed: int = 2026,
) -> dict:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    model = FlashVAN1Spin(J32).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)
    anneal_steps = int(0.6 * steps)

    for st in range(1, steps + 1):
        beta_cur = (beta_start + (beta_target - beta_start) * (st / float(anneal_steps))) if (st <= anneal_steps and anneal_steps > 0) else beta_target
        model.eval()
        with torch.no_grad():
            bits, _ = model.sample(batch_size)
            energies = model.exact_energy(bits).to(torch.float32)
        model.train()
        log_q = model.log_prob(bits)
        with torch.no_grad():
            local_f = beta_cur * energies + log_q.detach()
            adv = local_f - local_f.mean()
        loss = torch.mean(adv * log_q)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

    train_sec = time.perf_counter() - t0
    model.eval()
    with torch.no_grad():
        all_e, all_lq = [], []
        rem = 512
        while rem > 0:
            bs = min(batch_size, rem)
            bits, lq = model.sample(bs)
            all_e.append(model.exact_energy(bits).cpu().numpy())
            # Exact Z2 symmetrization
            lq_neg = model.log_prob(1 - bits)
            lq_z2 = torch.logaddexp(lq, lq_neg) - math.log(2.0)
            all_lq.append(lq_z2.to(torch.float64).cpu().numpy())
            rem -= bs
    E = np.concatenate(all_e)
    log_q = np.concatenate(all_lq)
    n = J32.shape[0]
    log_w = -beta_target * E - log_q
    w_s = np.exp(log_w - float(log_w.max()))
    ess = float((w_s.sum() ** 2) / (len(w_s) * np.sum(w_s ** 2)))
    f_var = float(np.mean(E + log_q / beta_target) / n)
    return dict(
        e=round(float(E.min() / n), 6),
        mean_e=round(float(E.mean() / n), 6),
        f_var=round(f_var, 6),
        ess=round(ess, 5),
        sec=round(train_sec, 3),
    )


# =============================================================================
# Joint AR + FIM Variational Training & Exact Distribution Auditor
# =============================================================================

def train_sk_van_variational(
    model: SKFIMVAN,
    *,
    beta_target: float = 2.5,
    beta_start: float = 0.5,
    steps: int = 300,
    batch_size: int = 256,
    lr: float = 3e-3,
    warm_tokens: np.ndarray | None = None,
    warm_steps: int = 0,
    fim_prob: float = 0.5,
    seed: int = 2026,
    log_every: int = 100,
) -> dict:
    """Train SK-FIM-VAN:
      Stage 1 (optional): Fast joint AR + FIM supervised warm-start (with Z2 augmentation).
      Stage 2 (always):   Strict unbiased Variational Free-Energy REINFORCE (AR) +
                          self-generated low-energy FIM conditional repair objective!
    """
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = model.phys.J_full.device
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    L = model.L

    warm_sec = 0.0
    if warm_tokens is not None and warm_steps > 0:
        tw0 = time.perf_counter()
        wt = torch.as_tensor(warm_tokens, dtype=torch.long, device=device)
        n_pool = wt.shape[0]
        model.train()
        for _ in range(warm_steps):
            idx = torch.randint(0, n_pool, (min(batch_size, n_pool),), device=device)
            batch_tok = wt[idx]
            flip_mask = (torch.rand(batch_tok.shape[0], 1, device=device) < 0.5)
            batch_tok = torch.where(flip_mask, 15 - batch_tok, batch_tok)

            logits = model.logits_from_tokens(batch_tok, beta_target)
            loss = F.cross_entropy(logits.reshape(-1, 16), batch_tok.reshape(-1))
            if fim_prob > 0.0 and L >= 4:
                w = int(rng.integers(max(2, L // 8), max(3, L // 3) + 1))
                w = min(w, L - 2)
                start = int(rng.integers(1, L - w))
                mid_logits = model.fim_window_logits(batch_tok, start, start + w, beta_target)
                loss = loss + 0.35 * F.cross_entropy(mid_logits.reshape(-1, 16), batch_tok[:, start : start + w].reshape(-1))

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        warm_sec = time.perf_counter() - tw0

    tv0 = time.perf_counter()
    var_lr = lr * 0.18 if (warm_tokens is not None and warm_steps > 0) else lr
    opt_var = torch.optim.AdamW(model.parameters(), lr=var_lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt_var, T_max=max(1, steps), eta_min=var_lr * 0.1)
    history = []
    anneal_steps = int(0.6 * steps) if (warm_tokens is None or warm_steps == 0) else 0
    b0 = beta_start if (warm_tokens is None or warm_steps == 0) else beta_target
    best_f_seen = float("inf")
    best_state_dict = None

    for st in range(1, steps + 1):
        beta_cur = (b0 + (beta_target - b0) * (st / float(anneal_steps))) if (st <= anneal_steps and anneal_steps > 0) else beta_target

        model.eval()
        with torch.no_grad():
            toks, _ = model.sample(batch_size, beta_cur)
            energies = model.phys.exact_energy(toks).to(torch.float32)

        model.train()
        log_q = model.log_prob(toks, beta_cur)
        with torch.no_grad():
            local_f = beta_cur * energies + log_q.detach()
            f_dens_cur = float(local_f.mean().item()) / (beta_cur * model.n)
            # Size-invariant standardized advantage (prevents O(N) REINFORCE explosion at N=1024..4096!)
            adv = (local_f - local_f.mean()) / (local_f.std() + 1e-6)
            if beta_cur >= beta_target - 1e-6 and f_dens_cur < best_f_seen:
                best_f_seen = f_dens_cur
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        loss = torch.mean(adv * (log_q / float(L)))

        # Joint FIM self-distillation on top-25% lowest-energy self-generated states (keeps FIM head sharp!)
        if fim_prob > 0.0 and L >= 4 and (st % 2 == 0):
            top_k = max(8, batch_size // 4)
            elite_idx = torch.topk(-energies, k=top_k).indices
            elite_tok = toks[elite_idx]
            w = int(rng.integers(max(2, L // 8), max(3, L // 3) + 1))
            w = min(w, L - 2)
            start = int(rng.integers(1, L - w))
            mid_logits = model.fim_window_logits(elite_tok, start, start + w, beta_cur)
            fim_loss = F.cross_entropy(mid_logits.reshape(-1, 16), elite_tok[:, start : start + w].reshape(-1))
            loss = loss + 0.15 * fim_loss

        opt_var.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_var.step()
        scheduler.step()

        if log_every > 0 and (st == 1 or st % log_every == 0 or st == steps):
            history.append(dict(
                step=st,
                beta=round(beta_cur, 3),
                f_var=round(f_dens_cur, 6),
                mean_e=round(float(energies.mean().item()) / model.n, 6),
            ))

    # Restore best variational free-energy checkpoint seen at beta_target
    if best_state_dict is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})

    var_sec = time.perf_counter() - tv0
    total_sec = time.perf_counter() - t0
    return dict(warm_sec=round(warm_sec, 3), var_sec=round(var_sec, 3), total_sec=round(total_sec, 3), history=history)


def train_sk_van_closed_loop(
    model: SKFIMVAN,
    *,
    beta_target: float = 2.5,
    beta_start: float = 0.5,
    steps: int = 300,
    batch_size: int = 256,
    lr: float = 3e-3,
    loop_accept_mode: str = "mh",
    window_blocks: int = 4,
    sweep_every: int = 10,
    sweep_batch: int = 32,
    n_loop_sweeps: int = 2,
    distill_weight: float = 0.08,
    persistent_chains: bool = True,
    seed: int = 2026,
    log_every: int = 100,
) -> dict:
    """Closed-loop Persistent Neural Variational Markov Distillation for SK-FIM-VAN:
    Interleaves standard unbiased AR Variational Free-Energy REINFORCE with periodic
    GLOBAL temperature-gated FIM sweeps (exact MH or annealed Metropolis) at beta_cur.
    When persistent_chains=True, half of the Markov buffer persists across annealing steps
    (Persistent FIM-MCMC) and half refreshes from fresh AR samples, so global sweeps
    accumulate smoothly across the annealing schedule without collapsing diversity!
    """
    assert loop_accept_mode in ("mh", "metropolis", "greedy")
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = model.phys.J_full.device
    L = model.L

    opt_var = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt_var, T_max=max(1, steps), eta_min=lr * 0.1)
    anneal_steps = int(0.6 * steps)
    best_f_seen = float("inf")
    best_state_dict = None
    history = []

    buf_toks: torch.Tensor | None = None
    sweep_sec_total = 0.0
    acc_rates: list[float] = []
    move_rates: list[float] = []

    for st in range(1, steps + 1):
        beta_cur = (
            beta_start + (beta_target - beta_start) * (st / float(anneal_steps))
            if (st <= anneal_steps and anneal_steps > 0)
            else beta_target
        )

        model.eval()
        with torch.no_grad():
            toks, _ = model.sample(batch_size, beta_cur)
            energies = model.phys.exact_energy(toks).to(torch.float32)

            # Periodically run GLOBAL full-chain temperature-gated FIM sweeps at beta_cur
            if st == 1 or (st % max(1, sweep_every) == 0):
                ts0 = time.perf_counter()
                k_sw = min(batch_size, max(8, sweep_batch))
                if persistent_chains and buf_toks is not None and buf_toks.shape[0] == k_sw:
                    # Keep top half of persistent chains + inject fresh top/random AR chains
                    e_buf = model.phys.exact_energy(buf_toks)
                    k_keep = k_sw // 2
                    keep_idx = torch.topk(-e_buf, k=k_keep).indices
                    k_fresh = k_sw - k_keep
                    k_top = max(1, k_fresh // 2)
                    top_idx = torch.topk(-energies, k=k_top).indices
                    rand_idx = torch.randperm(batch_size, device=device)[: k_fresh - k_top]
                    seed_toks = torch.cat([buf_toks[keep_idx], toks[top_idx], toks[rand_idx]], dim=0)
                else:
                    k_top = k_sw // 2
                    top_idx = torch.topk(-energies, k=k_top).indices
                    rand_idx = torch.randperm(batch_size, device=device)[: k_sw - k_top]
                    seed_toks = torch.cat([toks[top_idx], toks[rand_idx]], dim=0)
                repaired, sw_stats = model.fim_global_sweep(
                    seed_toks,
                    beta_cur,
                    n_sweeps=n_loop_sweeps,
                    window_blocks=window_blocks,
                    accept_mode=loop_accept_mode,
                    decode_temp=1.0,
                    rng=rng,
                    stagger_tiles=True,
                )
                sweep_sec_total += time.perf_counter() - ts0
                acc_rates.append(float(sw_stats["accept_rate"]))
                move_rates.append(float(sw_stats["effective_move_rate"]))
                buf_toks = repaired

        model.train()
        log_q = model.log_prob(toks, beta_cur)
        with torch.no_grad():
            local_f = beta_cur * energies + log_q.detach()
            f_dens_cur = float(local_f.mean().item()) / (beta_cur * model.n)
            adv = (local_f - local_f.mean()) / (local_f.std() + 1e-6)
            if beta_cur >= beta_target - 1e-6 and f_dens_cur < best_f_seen:
                best_f_seen = f_dens_cur
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        loss = torch.mean(adv * (log_q / float(L)))

        # Gently distill globally FIM-repaired states back into AR + FIM heads (Z2 augmented)
        if buf_toks is not None and distill_weight > 0.0 and (st % 2 == 0):
            flip_mask = (torch.rand(buf_toks.shape[0], 1, device=device) < 0.5)
            b_aug = torch.where(flip_mask, 15 - buf_toks, buf_toks)
            ar_logits = model.logits_from_tokens(b_aug, beta_cur)
            loss_ar_d = F.cross_entropy(ar_logits.reshape(-1, 16), b_aug.reshape(-1))
            loss_d = loss_ar_d
            if L >= 4:
                w_f = int(rng.integers(max(1, min(window_blocks, L // 2)), max(2, min(window_blocks + 2, L // 2)) + 1))
                w_f = max(1, min(w_f, L - 1))
                start_f = int(rng.integers(0, L - w_f + 1))
                mid_logits = model.fim_window_logits(b_aug, start_f, start_f + w_f, beta_cur)
                loss_fim_d = F.cross_entropy(
                    mid_logits.reshape(-1, 16),
                    b_aug[:, start_f : start_f + w_f].reshape(-1),
                )
                loss_d = loss_d + 0.5 * loss_fim_d
            loss = loss + float(distill_weight) * loss_d

        opt_var.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_var.step()
        scheduler.step()

        if log_every > 0 and (st == 1 or st % log_every == 0 or st == steps):
            history.append(dict(
                step=st,
                beta=round(beta_cur, 3),
                f_var=round(f_dens_cur, 6),
                mean_e=round(float(energies.mean().item()) / model.n, 6),
                last_acc=acc_rates[-1] if acc_rates else None,
            ))

    if best_state_dict is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})

    total_sec = time.perf_counter() - t0
    buf_best_e = round(float(model.phys.exact_energy(buf_toks).min().item()) / model.n, 6) if buf_toks is not None else None
    return dict(
        total_sec=round(total_sec, 3),
        sweep_sec=round(sweep_sec_total, 3),
        mean_accept_rate=round(float(np.mean(acc_rates)), 4) if acc_rates else 0.0,
        mean_move_rate=round(float(np.mean(move_rates)), 4) if move_rates else 0.0,
        persistent_buf_best_e=buf_best_e,
        history=history,
    )


@torch.no_grad()
def audit_sk_van_distribution(
    model: SKFIMVAN,
    *,
    beta: float,
    n_samples: int = 512,
    batch_size: int = 256,
    use_z2: bool = True,
) -> dict:
    model.eval()
    all_e, all_lq, all_s, all_t = [], [], [], []
    rem = n_samples
    while rem > 0:
        bs = min(batch_size, rem)
        toks, lq_raw = model.sample(bs, beta)
        e = model.phys.exact_energy(toks)
        lq = model.log_prob_z2(toks, beta).to(torch.float64) if use_z2 else lq_raw.to(torch.float64)
        s = tokens_to_spins_torch(toks, model.phys.class_spins).cpu().numpy().astype(np.float64)
        all_e.append(e.cpu().numpy())
        all_lq.append(lq.cpu().numpy())
        all_s.append(s)
        all_t.append(toks.cpu())
        rem -= bs

    E = np.concatenate(all_e)
    log_q = np.concatenate(all_lq)
    S = np.concatenate(all_s, axis=0)
    T_all = torch.cat(all_t, dim=0)
    n = model.n

    log_w = -beta * E - log_q
    max_lw = float(log_w.max())
    w_shifted = np.exp(log_w - max_lw)
    ess = float((w_shifted.sum() ** 2) / (len(w_shifted) * np.sum(w_shifted ** 2)))

    f_var = float(np.mean(E + log_q / beta) / n)
    log_z_hat = max_lw + math.log(float(np.mean(w_shifted)))
    f_nis = float(-log_z_hat / (beta * n))

    # Pure FIM-VAN global temperature-gated sweep on top-32 AR states (NO LocalMC, NO external heuristics!)
    top_idx = np.argsort(E)[: min(32, len(E))]
    top_toks = T_all[top_idx].to(model.phys.J_full.device)
    w_blk = max(2, min(6, max(2, model.L // 4)))
    rng_aud = np.random.default_rng(2026)
    beta_sched = np.linspace(1.0, max(8.0, beta * 3.0), 7).tolist()
    polished, _ = model.fim_global_sweep(
        top_toks, beta, window_blocks=w_blk, accept_mode="metropolis",
        decode_temp=0.85, beta_schedule=beta_sched, rng=rng_aud,
    )
    polished, _ = model.fim_global_sweep(
        polished, max(8.0, beta * 3.0), n_sweeps=1, window_blocks=w_blk,
        accept_mode="greedy", decode_temp=0.50, rng=rng_aud,
    )
    e_fim_polish = float(model.phys.exact_energy(polished).min().item()) / n

    sub = S[: min(256, len(S))]
    G = np.abs((sub @ sub.T) / n)
    q_vals = G[np.triu_indices(len(sub), k=1)]

    return dict(
        n=n,
        beta=beta,
        n_samples=len(E),
        f_var=round(f_var, 6),
        f_nis=round(f_nis, 6),
        ess=round(ess, 5),
        mean_e=round(float(E.mean() / n), 6),
        best_e_ar=round(float(E.min() / n), 6),
        best_e_fim=round(min(float(E.min() / n), e_fim_polish), 6),
        overlap_p50_q=round(float(np.median(q_vals)), 4),
    )
