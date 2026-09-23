"""
Mamba-2 ([Dao & Gu, 2024](https://arxiv.org/abs/2405.21060), the
state-space-duality / SSD architecture) written out **by hand** and trained
**from scratch** on TinyStories - no `mamba-ssm`, no `causal-conv1d`, no
`transformers`. The selective state-space layer, its chunked SSD scan, the
naive sequential scan the chunked one is *numerically asserted against*, the
gating, the tied-embedding LM head, the tokenizer's detokenizer, the sampling
loop and the matched-parameter transformer this is A/B'd against are all plain
`torch.nn` below. torch supplies tensor ops, autograd and GPU execution - the
same role it plays in `training/vit-cifar10` and `training/rvq-audio-codec`.

Why this pipeline exists
------------------------
Every other sequence model in `training/` is a conv net, an autoencoder, a GAN
or a transformer over a fixed grid. `training/vit-cifar10` established the
from-scratch transformer; this is the from-scratch *recurrent* counterpart, and
its whole point is the controlled comparison against that transformer at
matched parameter count and matched token budget. `training/librispeech-speaker-id`
has the cautionary tale: its ECAPA-vs-x-vector A/B **inverted** the expected
answer, because the number that selected the checkpoint was not the number that
mattered. A loss curve is not a comparison. Same-shaped models, same data
order, same step count, same tokens - that is a comparison.

The layer, in full
------------------
Per block (pre-norm + residual, `--expand 2`, `d_inner = expand * dim`):

    u -> LayerNorm
    in_proj  ->  x, z (gate), B, C, dt
    x -> causal depthwise conv1d (kernel 4) -> SiLU
    dt = softplus(dt + dt_bias)              # per-head
    A  = -exp(A_log)                         # scalar per head, NOT per state
    dA = exp(dt * A)                         # (b, l, h)
    dB = dt * B                              # (b, l, h, n)
    h_t = dA_t * h_{t-1} + dB_t (x) x_t      # h: (b, h, n, d_head)
    y_t = C_t . h_t
    y -> out_proj(y * SiLU(z))
    u = u + y

`A` being a **scalar per head** is the thing that makes this Mamba-2 rather
than Mamba-1: `dA_t` is a scalar per (batch, time, head), so the whole
recurrence is a scalar-times-identity decay. That is exactly what lets the
linear recurrence be re-associated into a chunked, matmul-shaped form (SSD)
instead of a sequential scan, and it is why the intra-chunk term below looks
like masked attention.

Two scans, and the assertion between them
-----------------------------------------
`mamba2_ssd` is the **chunked** form. A chunk of Q timesteps is processed in
closed form: the intra-chunk contribution is a masked, decay-weighted quadratic
`(C_j . B_i)` term (attention-like, `i <= j`), and the inter-chunk contribution
is a sequential pass carrying one `(h, n, d_head)` state per chunk - a loop over
*n_chunks*, not over *timesteps*. `mamba2_scan_reference` is the naive
per-timestep recurrence, written straight from the four equations above.

The chunked form is the one that trains and the naive one is the oracle. That
ordering is the point: a fast approximate scan that silently disagrees with the
equation it claims to implement is the classic way an SSM implementation is
wrong, and the way to catch it is to *assert* the agreement, not to assume it.
`--selftest` (also run once at startup by default, `--no-selftest` to skip)
compares forward values and input gradients over a sweep of chunk sizes,
sequence lengths (including ones that need padding) and dtypes, prints the
measured maximum absolute error, and refuses to train if fp32 exceeds 1e-3.

Sizing
------
`--dim 256 --depth 8 --seq-len 512 --batch-size 64` is 3,514,880 params at the
defaults (`--expand 2 --d-state 64 --d-head 64`) - the ~10-minute config.
`--dim 512 --depth 10 --seq-len 1024` is ~16.6M - the ~30-minute config. The
transformer leg is parameter-matched automatically: `--arch transformer
--match-params 1` (the default) solves the transformer's MLP width so its
parameter count lands on the Mamba-2 model's, and prints both counts and the
residual mismatch. Both legs read the *same* token windows in the *same* order
(`--data-seed` is independent of `--seed`), so the comparison is matched on
parameters, tokens and data order.

Usage:
    uv run --directory training/mamba2-tinystories python train_mamba.py \
        --data-dir data \
        --arch mamba2 \
        --dim 256 --depth 8 --seq-len 512 --batch-size 64 \
        --output-dir runs/mamba2_tinystories
"""

import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LN_EPS = 1e-5

# dt_bias is initialized so that softplus(dt + dt_bias) lands in this range,
# i.e. dt_bias = softplus_inverse(uniform lower, upper). Mamba's own init: the
# per-head timescale starts spread over two decades instead of at one value, so
# the model begins with a mix of fast and slow channels rather than a single
# uniform decay.
DT_INIT_MIN = 1e-3
DT_INIT_MAX = 1e-1

# A_log is initialized as log(uniform(1, 16)), i.e. A = -exp(A_log) in
# [-16, -1] per head: a spread of decay rates, all stable (A < 0 is what keeps
# dA = exp(dt * A) in (0, 1) and the recurrence contractive).
A_INIT_MAX = 16.0


# ---------------------------------------------------------------------------
# The selective scan: chunked SSD form, and the naive reference it is checked
# against.
# ---------------------------------------------------------------------------

def mamba2_ssd(x, dt, A, B, C, chunk_size):
    """Chunked SSD (state-space duality) scan.

    Shapes:  x (b, l, h, dh)   dt (b, l, h)   A (h,)   B (b, l, n)   C (b, l, n)
    Returns  y (b, l, h, dh)

    Derivation, for one chunk of local length Q. With a_t = exp(dt_t A) and
    b_t = dt_t * B_t (the discretization above), the recurrence
    h_t = a_t h_{t-1} + b_t (x) x_t unrolls to

        h_j = P_j h_-1 + sum_{i<=j} exp(cs_j - cs_i) * dt_i * B_i (x) x_i

    with cs_j = sum_{k<=j} dt_k A the cumulative log-decay. Applying C_j:

        y_j = exp(cs_j) * (C_j . h_-1)                        <- inter-chunk
            + sum_{i<=j} (C_j . B_i) exp(cs_j - cs_i) dt_i x_i  <- intra-chunk

    The intra-chunk sum is the masked quadratic term; the inter-chunk term is
    the state carried in from the previous chunks, decayed to position j. The
    state handed to the next chunk is the same unrolling at j = Q-1.

    Padding: a full chunk is required, so the sequence is zero-padded on the
    right. Padding is exactly the identity here (dt = 0 -> a = 1, b = 0, x = 0),
    so the padded positions neither change the state nor contribute output.

    Precision: this runs at fp32 or wider regardless of the caller's dtype.
    `torch.cumsum` over bf16 loses the low bits that the decay exponentials
    depend on, and the whole point of this pipeline is that the scan is
    trustworthy. fp64 input stays fp64, so the self-test's fp64 column is a real
    control rather than a second fp32 run (it was the latter first, and the two
    columns printing the *same* error is what gave it away).
    """
    in_dtype = x.dtype
    compute_dtype = torch.float64 if in_dtype == torch.float64 else torch.float32
    if in_dtype != compute_dtype:
        x, dt, B, C = (t.to(compute_dtype) for t in (x, dt, B, C))
        A = A.to(compute_dtype)

    b, l, h, dh = x.shape
    n = B.shape[-1]
    Q = chunk_size

    pad = (-l) % Q
    if pad:
        x = F.pad(x, (0, 0, 0, 0, 0, pad))
        dt = F.pad(dt, (0, 0, 0, pad))
        B = F.pad(B, (0, 0, 0, pad))
        C = F.pad(C, (0, 0, 0, pad))
    L = l + pad
    nc = L // Q

    x = x.reshape(b, nc, Q, h, dh)
    dt = dt.reshape(b, nc, Q, h)
    B = B.reshape(b, nc, Q, n)
    C = C.reshape(b, nc, Q, n)

    # cs: cumulative log-decay inside each chunk, (b, nc, Q, h). dt >= 0 and
    # A < 0, so cs is non-increasing and exp(cs) is in (0, 1] - no overflow.
    cs = torch.cumsum(dt * A.view(1, 1, 1, h), dim=2)
    decay = torch.exp(cs)

    idx = torch.arange(Q, device=x.device)
    # causal[j, i] is True for i <= j: position j may attend to position i.
    # (Written as rows>=cols; the transposed form silently builds an
    # anti-causal mask, which is the bug the self-test exists to catch.)
    causal = idx.view(Q, 1) >= idx.view(1, Q)

    # The accumulator must follow the compute dtype. Hardcoding float32 here
    # silently truncated the fp64 self-test control back to fp32, which showed
    # up as a *regime-independent* ~6e-08 relative disagreement between the two
    # scans - the tell that it was a dtype bug and not rounding.
    y = torch.empty(b, nc, Q, h, dh, device=x.device, dtype=x.dtype)
    state = x.new_zeros(b, h, n, dh)

    for c in range(nc):
        xc, dtc, Bc, Cc = x[:, c], dt[:, c], B[:, c], C[:, c]
        csc = cs[:, c]                                  # (b, Q, h)

        # (1) intra-chunk: masked quadratic term, i <= j
        cb = torch.einsum("bjn,bin->bji", Cc, Bc)       # (b, Q, Q)
        diff = csc.unsqueeze(2) - csc.unsqueeze(1)      # (b, Q, Q, h) [j, i, h]
        # -inf (not a post-hoc multiply) so exp() cannot overflow before the
        # mask is applied: for i > j the raw difference is positive.
        diff = diff.masked_fill(~causal.view(1, Q, Q, 1), float("-inf"))
        score = cb.unsqueeze(-1) * torch.exp(diff) * dtc.unsqueeze(1)
        y_intra = torch.einsum("bjih,biht->bjht", score, xc)

        # (2) inter-chunk: the state entering this chunk, decayed to each j
        base = torch.einsum("bjn,bhnd->bjhd", Cc, state)
        y[:, c] = y_intra + base * decay[:, c].unsqueeze(-1)

        # (3) carry the state to the next chunk
        last = csc[:, -1, :]                            # (b, h)
        weight = torch.exp(last.unsqueeze(1) - csc) * dtc   # (b, Q, h)
        state = (decay[:, c, -1, :].unsqueeze(-1).unsqueeze(-1) * state
                 + torch.einsum("bih,bin,biht->bhnt", weight, Bc, xc))

    return y.reshape(b, L, h, dh)[:, :l].to(in_dtype)


def mamba2_scan_reference(x, dt, A, B, C):
    """The naive per-timestep recurrence, written straight from

        dA = exp(dt * A);  dB = dt * B
        h_t = dA_t * h_{t-1} + dB_t (x) x_t
        y_t = C_t . h_t

    This is the oracle. It is far too slow to train (one Python iteration per
    timestep, no matmul), and that is exactly why it exists: it is the thing
    the chunked form is asserted against rather than a second implementation to
    maintain. Same shapes as `mamba2_ssd`, fp32.
    """
    in_dtype = x.dtype
    compute_dtype = torch.float64 if in_dtype == torch.float64 else torch.float32
    if in_dtype != compute_dtype:
        x, dt, B, C = (t.to(compute_dtype) for t in (x, dt, B, C))
        A = A.to(compute_dtype)

    b, l, h, dh = x.shape
    n = B.shape[-1]
    state = x.new_zeros(b, h, n, dh)
    ys = []
    for t in range(l):
        dA = torch.exp(dt[:, t] * A).unsqueeze(-1).unsqueeze(-1)          # (b,h,1,1)
        dB = (dt[:, t].unsqueeze(-1) * B[:, t].unsqueeze(1)).unsqueeze(-1)  # (b,h,n,1)
        state = dA * state + dB * x[:, t].unsqueeze(-2)                   # (b,h,n,dh)
        ys.append(torch.einsum("bhnd,bn->bhd", state, C[:, t]))
    return torch.stack(ys, dim=1).to(in_dtype)


class Mamba2Block(nn.Module):
    """One Mamba-2 block: pre-norm, in_proj -> conv -> selective scan -> gate ->
    out_proj, residual. See the module docstring for the equations."""

    def __init__(self, dim, d_state=64, d_head=64, expand=2, conv_kernel=4,
                 chunk_size=64, dropout=0.0):
        super().__init__()
        self.dim = dim
        self.d_state = d_state
        self.d_head = d_head
        self.expand = expand
        self.d_inner = expand * dim
        if self.d_inner % d_head != 0:
            raise ValueError(f"expand*dim ({self.d_inner}) must be divisible by "
                             f"d_head ({d_head})")
        self.n_heads = self.d_inner // d_head
        self.conv_kernel = conv_kernel
        self.chunk_size = chunk_size

        self.norm = nn.LayerNorm(dim, eps=LN_EPS)
        # x, z, B, C, dt in one projection, in that order. B and C are shared
        # across heads (Mamba-2's multi-value-head layout: heads share the
        # state-space basis, which is what keeps the SSD term a single (b,l,n)
        # pair rather than a per-head one); dt and A are per head.
        d_in_proj = 2 * self.d_inner + 2 * d_state + self.n_heads
        self.in_proj = nn.Linear(dim, d_in_proj, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=conv_kernel,
                                groups=self.d_inner, padding=conv_kernel - 1,
                                bias=True)
        self.dt_bias = nn.Parameter(torch.zeros(self.n_heads))
        self.A_log = nn.Parameter(torch.zeros(self.n_heads))
        self.out_proj = nn.Linear(self.d_inner, dim, bias=False)
        self.drop = nn.Dropout(dropout)

        with torch.no_grad():
            dt = torch.exp(
                torch.rand(self.n_heads) * (math.log(DT_INIT_MAX) - math.log(DT_INIT_MIN))
                + math.log(DT_INIT_MIN)
            )
            # inverse softplus: dt_bias such that softplus(0 + dt_bias) == dt
            self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))
            self.A_log.copy_(torch.log(torch.empty(self.n_heads).uniform_(1.0, A_INIT_MAX)))

    def forward(self, u):
        b, l, _ = u.shape
        residual = u
        h = self.norm(u)

        x, z, B, C, dt = torch.split(
            self.in_proj(h),
            [self.d_inner, self.d_inner, self.d_state, self.d_state, self.n_heads],
            dim=-1,
        )

        # Causal depthwise conv over the time axis, then SiLU. nn.Conv1d pads
        # both sides; the causal conv pads only the left, so the right-hand
        # kernel_size-1 outputs are trimmed off.
        x = self.conv1d(x.transpose(1, 2))[..., :l].transpose(1, 2)
        x = F.silu(x).reshape(b, l, self.n_heads, self.d_head)

        dt = F.softplus(dt + self.dt_bias)
        A = -torch.exp(self.A_log)

        y = mamba2_ssd(x, dt, A, B, C, self.chunk_size)
        y = y.reshape(b, l, self.d_inner)
        # The gate: z is computed from the same pre-conv path but is NOT
        # convolved or SiLU'd before the multiply - it is the gate, SiLU'd at
        # the point of use.
        return residual + self.drop(self.out_proj(y * F.silu(z)))


# ---------------------------------------------------------------------------
# The A/B: a hand-written pre-LN transformer LM at matched parameters.
# Copied in by hand from training/vit-cifar10's MultiHeadAttention / Block
# (pipelines never import each other's code), minus the CLS token, plus a
# causal mask, learned positional embeddings and a tied LM head.
# ---------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    """Scaled dot-product causal self-attention, written out: one QKV
    projection, reshape to (heads, head_dim), masked softmax, output
    projection. No nn.MultiheadAttention, no flash-attn."""

    def __init__(self, dim, heads, dropout=0.0):
        super().__init__()
        assert dim % heads == 0, "dim must be divisible by heads"
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)

    def forward(self, x):
        b, t, c = x.shape
        qkv = self.qkv(x).reshape(b, t, 3, self.heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        mask = torch.ones(t, t, device=x.device, dtype=torch.bool).tril()
        attn = attn.masked_fill(~mask, float("-inf"))
        attn = self.attn_drop(torch.softmax(attn, dim=-1))
        return self.out((attn @ v).transpose(1, 2).reshape(b, t, c))


class TransformerBlock(nn.Module):
    """Pre-LN (norm-first) transformer block - the stable-from-scratch
    layout, same as training/vit-cifar10's."""

    def __init__(self, dim, heads, mlp_hidden, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=LN_EPS)
        self.attn = CausalSelfAttention(dim, heads, dropout)
        self.norm2 = nn.LayerNorm(dim, eps=LN_EPS)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class TransformerLM(nn.Module):
    """Token embed + learned absolute positional embed + N pre-LN blocks +
    final norm + tied LM head. Deliberately the standard from-scratch
    transformer, so the A/B is against the architecture this repo already
    trusts (vit-cifar10's) rather than against something weakened."""

    def __init__(self, vocab_size, dim, depth, heads, mlp_hidden, max_seq_len,
                 dropout=0.0):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.embed = nn.Embedding(vocab_size, dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_seq_len, dim))
        self.blocks = nn.ModuleList(
            [TransformerBlock(dim, heads, mlp_hidden, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim, eps=LN_EPS)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight          # tied

    def positions(self, t, dtype):
        if t <= self.max_seq_len:
            return self.pos_embed[:, :t].to(dtype)
        # Beyond the trained length the learned table is linearly interpolated
        # (the standard "position interpolation" fix). Without it the A/B's
        # length-extrapolation leg would fail purely because there is no
        # embedding row to read, which would be a bug report, not a finding.
        pe = self.pos_embed.detach().transpose(1, 2)
        pe = F.interpolate(pe, size=t, mode="linear", align_corners=False)
        return pe.transpose(1, 2).to(dtype)

    def forward(self, idx):
        t = idx.shape[1]
        x = self.embed(idx) + self.positions(t, self.embed.weight.dtype)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.norm(x))


class MambaLM(nn.Module):
    """Byte embedding (tied LM head) -> N Mamba-2 blocks -> final norm -> LM
    head. No positional embedding: position is carried implicitly by the
    recurrence, which is one of the things the A/B is testing."""

    def __init__(self, vocab_size, dim, depth, d_state=64, d_head=64, expand=2,
                 conv_kernel=4, chunk_size=64, dropout=0.0, max_seq_len=512):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.embed = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList(
            [Mamba2Block(dim, d_state, d_head, expand, conv_kernel, chunk_size,
                         dropout) for _ in range(depth)]
        )
        self.norm_f = nn.LayerNorm(dim, eps=LN_EPS)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight          # tied

    def forward(self, idx):
        x = self.embed(idx)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.norm_f(x))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def init_weights(model, depth, std=0.02, residual_scale=True):
    """Hand-written init: N(0, 0.02) on every Linear/Conv/Embedding weight (the
    GPT-2 / ViT-from-scratch default this repo already uses), zeros on biases,
    ones on LayerNorm scales - then the output projection of each residual
    branch is scaled by 1/sqrt(2 * depth), which is what keeps a 8-12 layer
    pre-norm net from accumulating variance down the residual stream. The
    Mamba-specific parameters (A_log, dt_bias) are set in the block itself and
    deliberately NOT touched here."""
    for name, m in model.named_modules():
        if isinstance(m, (nn.Linear, nn.Conv1d, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=std)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
    if residual_scale and depth > 0:
        scale = 1.0 / math.sqrt(2.0 * depth)
        for name, p in model.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("attn.out.weight"):
                with torch.no_grad():
                    p.mul_(scale)
            elif name.endswith("mlp.3.weight"):          # the MLP down-projection
                with torch.no_grad():
                    p.mul_(scale)


def solve_mlp_hidden(target_params, vocab_size, dim, depth, seq_len):
    """Parameter count of TransformerLM is *linear* in the MLP hidden width:

        V*dim  +  seq_len*dim  +  2*dim
            + depth * (4*dim^2 + 9*dim + (2*dim + 1) * mlp_hidden)

    (token embed shared with the tied head; per block: 2 norms, qkv, out, 2
    norms, up, down.) So matching a target parameter count is a one-line solve,
    not a search. Returns the nearest multiple of 8."""
    fixed = (vocab_size * dim + seq_len * dim + 2 * dim
             + depth * (4 * dim * dim + 9 * dim))
    per_width = depth * (2 * dim + 1)
    hidden = (target_params - fixed) / per_width
    hidden = int(round(hidden / 8.0)) * 8
    return max(8, hidden)


def build_model(arch, vocab_size, seq_len, args, ref_params=None):
    """Build one leg of the A/B. Returns (model, info dict)."""
    if arch == "mamba2":
        model = MambaLM(
            vocab_size=vocab_size, dim=args.dim, depth=args.depth,
            d_state=args.d_state, d_head=args.d_head, expand=args.expand,
            conv_kernel=args.conv_kernel, chunk_size=args.chunk_size,
            dropout=args.dropout, max_seq_len=seq_len,
        )
        info = {"arch": arch, "dim": args.dim, "depth": args.depth,
                "d_state": args.d_state, "d_head": args.d_head,
                "expand": args.expand, "conv_kernel": args.conv_kernel,
                "chunk_size": args.chunk_size, "vocab_size": vocab_size,
                "seq_len": seq_len}
    else:
        heads = args.heads if args.heads > 0 else max(1, args.dim // 64)
        if ref_params is not None and args.match_params:
            mlp_hidden = solve_mlp_hidden(ref_params, vocab_size, args.dim,
                                          args.depth, seq_len)
        else:
            mlp_hidden = int(round(args.dim * args.mlp_ratio / 8.0)) * 8
        model = TransformerLM(
            vocab_size=vocab_size, dim=args.dim, depth=args.depth, heads=heads,
            mlp_hidden=mlp_hidden, max_seq_len=seq_len, dropout=args.dropout,
        )
        info = {"arch": arch, "dim": args.dim, "depth": args.depth,
                "heads": heads, "mlp_hidden": mlp_hidden,
                "vocab_size": vocab_size, "seq_len": seq_len}
    init_weights(model, args.depth, std=args.init_std,
                 residual_scale=args.residual_scale == 1)
    info["num_params"] = count_parameters(model)
    return model, info


# ---------------------------------------------------------------------------
# The correctness guardrail
# ---------------------------------------------------------------------------

def _scan_case(b, l, h, dh, n, device, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, l, h, dh, generator=g)
    # dt is softplus-distributed (positive, ~0.1..3) and A in [-16, -1]: the
    # real operating range, so the check exercises the exponentials rather than
    # a numerically trivial case.
    dt = F.softplus(torch.randn(b, l, h, generator=g) + 0.5)
    B = torch.randn(b, l, n, generator=g)
    C = torch.randn(b, l, n, generator=g)
    A = -torch.exp(torch.rand(h, generator=g) * math.log(A_INIT_MAX))
    ins = [t.to(device=device, dtype=dtype) for t in (x, dt, B, C)]
    return ins, A.to(device=device, dtype=dtype)


def _scan_pair(ins, A, chunk):
    """Run both scans on the same inputs, with the argument order written out
    explicitly. (`mamba2_ssd` takes (x, dt, A, B, C, chunk) - splatting the
    input list into it silently swapped A/B/C and produced a broadcast error
    that looked like a padding bug.)"""
    x, dt, B, C = ins
    y_chunk = mamba2_ssd(x, dt, A, B, C, chunk)
    y_ref = mamba2_scan_reference(x, dt, A, B, C)
    return y_chunk, y_ref


def run_scan_selftest(device, dtype=torch.float32,
                      chunk_sizes=(8, 16, 64, 128),
                      lengths=(1, 7, 63, 64, 197, 512),
                      check_grad=True, verbose=True):
    """Compare the chunked SSD scan against the naive sequential reference over
    a sweep of chunk sizes and sequence lengths. Returns (worst_abs_err,
    worst_grad_err, worst_case).

    Both an absolute and a scale-relative error are tracked: the absolute one is
    the stated tolerance, and the relative one is what says whether the
    difference is reassociation rounding or two different algorithms. In fp32
    the absolute error grows with sequence length (accumulating ~512 quadratic
    terms), which is expected; in fp64 it should collapse to ~1e-15, and if it
    does not, the two scans are not computing the same thing."""
    worst_fwd, worst_rel, worst_grad, worst_grad_rel, worst_grad_scale = \
        0.0, 0.0, 0.0, 0.0, 0.0
    worst_case = None
    for chunk in chunk_sizes:
        for l in lengths:
            ins, A = _scan_case(2, l, 4, 16, 32, device, dtype, seed=1000 * l + chunk)
            y_chunk, y_ref = _scan_pair(ins, A, chunk)
            err = (y_chunk - y_ref).abs().max().item()
            scale = y_ref.abs().max().item()
            rel = err / max(scale, 1e-12)
            if err > worst_fwd:
                worst_fwd, worst_rel, worst_case = err, rel, (chunk, l)
            if check_grad and l <= 128:
                c_ins = [t.detach().clone().requires_grad_(True) for t in ins]
                r_ins = [t.detach().clone().requires_grad_(True) for t in ins]
                (_scan_pair(c_ins, A, chunk)[0] ** 2).sum().backward()
                (_scan_pair(r_ins, A, chunk)[1] ** 2).sum().backward()
                gerr = max((a.grad - b.grad).abs().max().item()
                           for a, b in zip(c_ins, r_ins))
                gscale = max(b.grad.abs().max().item() for b in r_ins)
                # Reported RELATIVE, next to the gradient's own scale: an
                # absolute gradient error is unreadable on its own (8e-02 reads
                # as a failure when it is 1e-6 of a gradient of magnitude ~1e4).
                grel = gerr / max(gscale, 1e-12)
                if grel > worst_grad_rel:
                    worst_grad, worst_grad_rel, worst_grad_scale = \
                        gerr, grel, gscale
    if verbose:
        print(f"  chunked SSD vs naive sequential scan: forward max abs "
              f"{worst_fwd:.3e} = {worst_rel:.3e} relative (at chunk="
              f"{worst_case[0]}, len={worst_case[1]}); input-grad max abs "
              f"{worst_grad:.3e} = {worst_grad_rel:.3e} relative "
              f"(|grad| max {worst_grad_scale:.3e}) "
              f"[{str(dtype).replace('torch.', '')}]")
    return worst_fwd, worst_grad, worst_case


def scan_selftest(device, verbose=True):
    """The full guardrail: fp32 is asserted, fp64 is reported as a control (a
    large fp64 error would mean two different algorithms, not rounding), and
    the bf16 path is reported without being asserted (bf16 autocast around the
    scan is not used - the scan always runs fp32 internally)."""
    print("Selective-scan self-test (chunked SSD vs naive sequential recurrence)")
    fp32_fwd, fp32_grad, _ = run_scan_selftest(device, torch.float32, verbose=verbose)
    # fp64 gets the gradient check too: it is the evidence that the *backward*
    # pass is exact rather than merely close, and it costs one extra backward
    # over the short (<=128) lengths.
    run_scan_selftest(device, torch.float64, check_grad=True, verbose=verbose)
    run_scan_selftest(device, torch.bfloat16, check_grad=False, verbose=verbose)
    tol = 1e-3
    if not fp32_fwd < tol:
        raise RuntimeError(
            f"Selective-scan self-test FAILED: max abs error {fp32_fwd:.3e} in "
            f"fp32 exceeds the {tol:.0e} tolerance. The chunked SSD form and the "
            f"naive recurrence do not agree - do not train on this."
        )
    print(f"  fp32 max abs error {fp32_fwd:.3e} < {tol:.0e}: PASS")
    return fp32_fwd


# ---------------------------------------------------------------------------
# Data: memmapped byte-level tokens, story-aligned windows, no DataLoader
# ---------------------------------------------------------------------------

def load_corpus(data_dir):
    index = np.load(os.path.join(data_dir, "tinystories_index.npz"))
    tokens = np.memmap(os.path.join(data_dir, "tinystories_train.u16"),
                       dtype="<u2", mode="r")
    return tokens, index


def sample_windows(tokens, offsets, story_idx, seq_len):
    """One window of seq_len+1 tokens per story, starting at the story's own
    first byte.

    Story-*aligned* rather than uniformly random over the stream: every training
    window then begins where a story begins, which is the standard TinyStories
    recipe and means the model never sees a story's opening only as a
    mid-sequence fragment. Windows are allowed to run past the end of their
    story into the next one - the separators are in the stream precisely so the
    model learns where a story ends.

    Plain numpy indexing into the memmap, no torch DataLoader, the same choice
    every other pipeline in training/ makes.
    """
    need = seq_len + 1
    n_total = tokens.shape[0]
    rows = []
    for i in story_idx:
        start = int(offsets[i])
        if start + need > n_total:
            start = n_total - need
        rows.append(np.asarray(tokens[start:start + need], dtype=np.int64))
    return np.stack(rows)


def batch_tensors(tokens, offsets, story_idx, seq_len, device):
    """-> (x, y), each (b, seq_len) long tensors, y shifted by one."""
    win = sample_windows(tokens, offsets, story_idx, seq_len)
    x = torch.from_numpy(win[:, :-1]).to(device)
    y = torch.from_numpy(win[:, 1:]).to(device)
    return x, y


def split_indices(index, split_value):
    return np.nonzero(index["split"] == split_value)[0]


@torch.no_grad()
def evaluate_loss(model, tokens, index, seq_len, batch_size, n_batches, device,
                  data_seed, bf16=False):
    """Mean cross-entropy on held-out validation stories.

    The batches are rebuilt from the same seed on every call, so the val loss
    is comparable across epochs (a fresh random draw each epoch would make the
    "best checkpoint" decision partly a lottery - the same reason
    training/librispeech-speaker-id evaluates on centred crops)."""
    model.eval()
    val_idx = split_indices(index, 1)
    if val_idx.size == 0:
        raise RuntimeError("index has no validation stories (split == 1)")
    rng = np.random.default_rng(data_seed + 7)
    total, seen = 0.0, 0
    for _ in range(n_batches):
        take = min(batch_size, val_idx.size)
        idx = rng.choice(val_idx, size=take, replace=False)
        x, y = batch_tensors(tokens, index["offsets"], idx, seq_len, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            logits = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                               y.reshape(-1))
        total += loss.item() * y.numel()
        seen += y.numel()
    model.train()
    return total / seen


# ---------------------------------------------------------------------------
# Optimizer / schedule / EMA
# ---------------------------------------------------------------------------

def build_param_groups(model, weight_decay):
    """AdamW with weight decay only on the weights that scale a signal path.
    Everything 1-D or lower (LayerNorm scales and biases, conv biases), plus
    A_log and dt_bias, is excluded: decaying a bias toward zero is not a
    regularizer, and decaying A_log toward zero would drive exp(A_log) to 1 and
    silently overwrite the decay-rate init."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or name.endswith("A_log") or name.endswith("dt_bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def lr_multiplier(step, warmup_steps, max_steps, min_ratio):
    """Linear warmup then cosine decay, per *step* (a 10-minute language-model
    budget is far shorter than an epoch, so an epoch-granular schedule would
    never finish its warmup). The warmup is the part vit-cifar10 already
    established is required for from-scratch stability; the cosine tail is the
    shape the rest of training/ uses."""
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / float(warmup_steps)
    progress = (step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def clip_grad_norm_(parameters, max_norm):
    """Hand-written global-norm gradient clipping. Returns the pre-clip norm so
    the log says how often clipping actually fired."""
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return 0.0
    total = torch.sqrt(sum((g.detach().float() ** 2).sum() for g in grads))
    norm = float(total)
    if max_norm > 0 and norm > max_norm:
        scale = max_norm / (norm + 1e-6)
        for g in grads:
            g.mul_(scale)
    return norm


class EMA:
    """Exponential moving average of the weights.

    Off by default here, unlike training/rvq-audio-codec. That pipeline's
    measured finding applies directly: after n steps the EMA still carries
    decay**n of the random init, and a few-thousand-step language-model run
    leaves a large share of it (0.999**2000 = 13%). An EMA only becomes the
    better weights after the live weights have stopped moving, which a
    10-minute run never reaches."""

    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for name, value in model.state_dict().items():
            if value.dtype.is_floating_point:
                self.shadow[name].mul_(self.decay).add_(value.detach(),
                                                        alpha=1.0 - self.decay)
            else:
                self.shadow[name].copy_(value)


# ---------------------------------------------------------------------------
# Sampling (hand-written temperature / top-k)
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate(model, prompt_ids, max_new_tokens, temperature, top_k, device,
             context_limit=0, bf16=False):
    """Autoregressive sampling, one token at a time, re-running the whole
    forward pass each step (no KV cache, no recurrent state cache). At a few
    hundred tokens per sample that is cheap, and it keeps the sampling code
    readable instead of adding a second, subtly different inference path that
    nothing would check against the training path.

    `context_limit > 0` slides the window, which is only needed to bound cost;
    the Mamba-2 leg itself has no fixed context length.
    """
    model.eval()
    ids = torch.as_tensor(prompt_ids, dtype=torch.long, device=device)[None]
    for _ in range(max_new_tokens):
        ctx = ids[:, -context_limit:] if context_limit > 0 else ids
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            logits = model(ctx)[:, -1, :].float()
        if temperature <= 0:
            nxt = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k and top_k > 0:
                kth = torch.topk(logits, min(top_k, logits.shape[-1]), dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            nxt = torch.multinomial(torch.softmax(logits, dim=-1), 1)
        ids = torch.cat([ids, nxt], dim=1)
    return ids[0].tolist()


def decode_bytes(ids):
    """Byte-level detokenizer: id -> byte, then UTF-8 with replacement. The
    vocabulary is exactly the byte values, so this is a cast and a decode -
    there is no merges table to invert."""
    return bytes(int(i) & 0xFF for i in ids).decode("utf-8", errors="replace")


def write_samples(model, tokens, index, output_path, prompts, num_samples,
                  max_new_tokens, temperature, top_k, device, context_limit,
                  bf16, seed):
    """Write temperature/top-k samples to a text file, with the exact prompt
    echoed so a reader can see where the model's text starts."""
    torch.manual_seed(seed)
    val_idx = split_indices(index, 1)
    rng = np.random.default_rng(seed)
    chunks = []
    for s in range(num_samples):
        if s < len(prompts):
            prompt_ids = list(prompts[s].encode("utf-8"))
            label = f"prompt {s}: {prompts[s]!r}"
        else:
            i = int(rng.choice(val_idx))
            start = int(index["offsets"][i])
            prompt_ids = [int(t) for t in tokens[start:start + 64]]
            label = (f"prompt {s}: first 64 bytes of a held-out valid story "
                     f"(#{int(i)})")
        out = generate(model, prompt_ids, max_new_tokens, temperature, top_k,
                       device, context_limit=context_limit, bf16=bf16)
        text = decode_bytes(out)
        chunks.append(f"=== sample {s}  ({label}) ===\n{text}\n")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"# arch={getattr(model, 'arch_name', '?')} "
                f"temperature={temperature} top_k={top_k} "
                f"max_new_tokens={max_new_tokens}\n\n")
        f.write("\n".join(chunks))
    return output_path


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def throughput(steps, tokens_seen, wall_seconds):
    """Throughput fields recorded *in the checkpoint*.

    A "10-minute config" is a claim about wall clock, and a claim nobody can
    check from the artifacts is not worth much. These are saved next to the
    weights so the rate that produced them is auditable after the fact.

    Caveat that belongs with the number: this is a single RTX 3090 shared with
    whatever else is running on the machine. The rate is wall-clock, so
    concurrent GPU work from another process inflates s/step. Check it against
    `nvidia-smi` before quoting it, and prefer a run measured on an idle GPU.
    """
    return {
        "wall_seconds": float(wall_seconds),
        "sec_per_step": float(wall_seconds) / max(1, steps),
        "tokens_per_second": float(tokens_seen) / max(1e-9, wall_seconds),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data",
                        help="Folder with tinystories_train.u16 + "
                             "tinystories_index.npz from "
                             "build_tinystories_dataset.py.")
    parser.add_argument("--output-dir", default="runs/mamba2_tinystories")
    parser.add_argument("--arch", choices=["mamba2", "transformer"],
                        default="mamba2",
                        help="mamba2 (selective state space, SSD) or the "
                             "matched-parameter transformer A/B.")
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--heads", type=int, default=0,
                        help="Transformer attention heads (0 = dim/64).")
    parser.add_argument("--mlp-ratio", type=float, default=4.0,
                        help="Transformer MLP width as a multiple of --dim, "
                             "used only when --match-params 0.")
    parser.add_argument("--match-params", type=int, default=1,
                        help="Solve the transformer MLP width so the A/B lands "
                             "on the mamba2 leg's parameter count (1, default).")
    parser.add_argument("--d-state", type=int, default=64,
                        help="SSM state size n per head.")
    parser.add_argument("--d-head", type=int, default=64)
    parser.add_argument("--expand", type=int, default=2,
                        help="d_inner = expand * dim.")
    parser.add_argument("--conv-kernel", type=int, default=4,
                        help="Causal depthwise conv width over x.")
    parser.add_argument("--chunk-size", type=int, default=64,
                        help="SSD chunk length Q.")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--num-epochs", type=int, default=8,
                        help="Epochs, where one epoch = --steps-per-epoch "
                             "optimizer steps and ends in a validation pass.")
    parser.add_argument("--steps-per-epoch", type=int, default=250)
    parser.add_argument("--max-steps", type=int, default=0,
                        help="Override num_epochs*steps_per_epoch (0 = use it).")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--init-std", type=float, default=0.02)
    parser.add_argument("--residual-scale", type=int, default=1,
                        help="Scale each residual branch's output projection by "
                             "1/sqrt(2*depth) (1, default).")
    parser.add_argument("--bf16", type=int, default=0,
                        help="bf16 autocast for the linear/conv layers. The SSD "
                             "scan itself always runs fp32 - see mamba2_ssd.")
    parser.add_argument("--use-ema", type=int, default=0)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--val-batches", type=int, default=16,
                        help="Validation batches per epoch (fixed seed, so the "
                             "number is comparable across epochs).")
    parser.add_argument("--log-every", type=int, default=50,
                        help="Optimizer steps between progress lines (0 = only "
                             "per-epoch lines).")
    parser.add_argument("--sample-every", type=int, default=5,
                        help="Epochs between sample dumps (0 = only the final "
                             "dump from the best checkpoint).")
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--sample-context", type=int, default=0,
                        help="Sliding-window cap for sampling (0 = the "
                             "checkpoint's seq_len).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-seed", type=int, default=1234,
                        help="Batch-sampling RNG, deliberately independent of "
                             "--seed so the mamba2 and transformer legs of the "
                             "A/B see identical tokens in identical order.")
    parser.add_argument("--selftest", action="store_true",
                        help="Run the chunked-vs-naive scan check and exit.")
    parser.add_argument("--no-selftest", action="store_true",
                        help="Skip the scan check that otherwise runs at "
                             "startup.")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if args.selftest:
        scan_selftest(device)
        return

    if not args.no_selftest:
        scan_selftest(device)

    tokens, index = load_corpus(args.data_dir)
    vocab_size = int(index["vocab_size"])
    train_idx = split_indices(index, 0)
    val_idx = split_indices(index, 1)
    n_train_tokens = int(index["lengths"][index["split"] == 0].sum())

    max_steps = args.max_steps if args.max_steps > 0 else \
        args.num_epochs * args.steps_per_epoch
    # Keep the two consistent: the loop is epoch-major, so the run length is
    # always num_epochs * steps_per_epoch, and the LR schedule is built on the
    # same total.
    steps_per_epoch = max(1, math.ceil(max_steps / max(1, args.num_epochs)))
    max_steps = steps_per_epoch * args.num_epochs

    print(f"Corpus: {tokens.shape[0]:,} tokens, {train_idx.size:,} train / "
          f"{val_idx.size:,} valid stories, vocab {vocab_size} (byte-level)")

    # Build the mamba2 leg first whenever it is needed for the parameter match,
    # so the two legs genuinely land on the same count.
    ref_params = None
    if args.arch == "transformer" and args.match_params:
        _probe, ref_info = build_model("mamba2", vocab_size, args.seq_len, args)
        ref_params = ref_info["num_params"]
        print(f"Parameter match target (mamba2 leg): {ref_params:,}")

    model, info = build_model(args.arch, vocab_size, args.seq_len, args,
                              ref_params=ref_params)
    model.arch_name = args.arch
    model = model.to(device)

    print(f"Architecture: {info}")
    print(f"Model parameters: {info['num_params']:,}")
    if args.arch == "transformer" and ref_params is not None:
        delta = info["num_params"] - ref_params
        print(f"  vs mamba2 {ref_params:,}: {delta:+,} params "
              f"({100.0 * delta / ref_params:+.3f}%)")
        args.matched_params = ref_params
    else:
        args.matched_params = info["num_params"]

    tokens_per_step = args.batch_size * args.seq_len * args.grad_accum
    total_tokens = max_steps * tokens_per_step
    steps_per_pass = max(1, n_train_tokens // tokens_per_step)
    print(f"Budget: {max_steps} steps x {tokens_per_step:,} tokens = "
          f"{total_tokens:,} tokens "
          f"({100.0 * total_tokens / max(1, n_train_tokens):.2f}% of one pass "
          f"over the train split, which is {steps_per_pass:,} steps at this "
          f"batch size)")
    print(f"Validation every {steps_per_epoch} steps "
          f"({args.val_batches} fixed batches)")

    optimizer = torch.optim.AdamW(
        build_param_groups(model, args.weight_decay), lr=args.learning_rate,
        betas=(0.9, 0.95), eps=1e-8,
    )
    ema = EMA(model, args.ema_decay) if args.use_ema else None
    if ema is not None:
        share = args.ema_decay ** max_steps
        print(f"EMA on (decay {args.ema_decay}): after {max_steps} steps the "
              f"shadow still carries {100 * share:.1f}% of the random init")

    os.makedirs(args.output_dir, exist_ok=True)
    best_path = os.path.join(args.output_dir, f"{args.arch}_best.pt")
    final_path = os.path.join(args.output_dir, f"{args.arch}_final.pt")

    ckpt_meta = {**info, "arch_name": args.arch,
                 "seq_len": args.seq_len, "vocab_size": vocab_size}
    prompts = ["Once upon a time", "One day,", "The little girl",
               "Tom and his friend", "There was a small dog"]

    rng = np.random.default_rng(args.data_seed)
    os.makedirs(args.output_dir, exist_ok=True)
    model.train()
    best_val = float("inf")
    # Two separate accumulators on purpose. Resetting one shared pair at both
    # the step-log boundary and the epoch boundary made the per-epoch train loss
    # print as nan whenever the last step of an epoch was also a logged step
    # (the log had already zeroed the counter) - a logging bug that looks
    # exactly like a diverged run.
    window_loss, window_n = 0.0, 0
    epoch_loss, epoch_n = 0.0, 0
    tokens_seen = 0
    start_time = time.time()
    step = 0
    last_val = float("nan")
    last_train = float("nan")

    for epoch in range(1, args.num_epochs + 1):
        for _ in range(steps_per_epoch):
            step += 1
            lr = args.learning_rate * lr_multiplier(
                step, args.warmup_steps, max_steps, args.min_lr_ratio)
            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for _ in range(args.grad_accum):
                idx = rng.choice(train_idx, size=args.batch_size, replace=False)
                x, y = batch_tensors(tokens, index["offsets"], idx,
                                     args.seq_len, device)
                with torch.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=bool(args.bf16)):
                    logits = model(x)
                    loss = F.cross_entropy(
                        logits.float().reshape(-1, logits.shape[-1]),
                        y.reshape(-1))
                (loss / args.grad_accum).backward()
                accum_loss += loss.item() / args.grad_accum
            grad_norm = clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            if ema is not None:
                ema.update(model)

            window_loss += accum_loss
            window_n += 1
            epoch_loss += accum_loss
            epoch_n += 1
            tokens_seen += tokens_per_step

            if args.log_every and step % args.log_every == 0:
                elapsed = time.time() - start_time
                print(f"  step {step:6d}/{max_steps}  "
                      f"loss {window_loss / window_n:.4f}  "
                      f"lr {lr:.2e}  |g| {grad_norm:.3f}  "
                      f"{tokens_seen / 1e6:.1f}M tok  "
                      f"{elapsed:.0f}s ({step / max(1e-9, elapsed):.2f} it/s)")
                window_loss, window_n = 0.0, 0

        last_train = epoch_loss / epoch_n if epoch_n else float("nan")
        epoch_loss, epoch_n = 0.0, 0
        last_val = evaluate_loss(model, tokens, index, args.seq_len,
                                 args.batch_size, args.val_batches, device,
                                 args.data_seed, bf16=bool(args.bf16))
        elapsed = time.time() - start_time
        ppl = math.exp(min(20.0, last_val))
        print(f"epoch {epoch:3d}/{args.num_epochs}  step {step:6d}  "
              f"train_loss {last_train:.4f}  val_loss {last_val:.4f}  "
              f"val_ppl {ppl:.2f}  val_bpb {last_val / math.log(2):.4f}  "
              f"({elapsed:.0f}s)")

        state = ema.shadow if ema is not None else model.state_dict()
        if last_val < best_val:
            best_val = last_val
            torch.save({"model_state": state, "global_step": step,
                        "epoch": epoch, "val_loss": last_val,
                        "train_loss": last_train, "tokens_seen": tokens_seen,
                        "ema_decay": args.ema_decay if ema else 0.0,
                        **throughput(step, tokens_seen, time.time() - start_time),
                        **ckpt_meta}, best_path)
            print(f"  saved new best ({best_val:.4f}) -> {best_path}")

        if args.sample_every and epoch % args.sample_every == 0:
            path = os.path.join(args.output_dir, f"samples_epoch{epoch}.txt")
            write_samples(model, tokens, index, path, prompts, args.num_samples,
                          args.max_new_tokens, args.temperature, args.top_k,
                          device, args.sample_context, bool(args.bf16),
                          seed=args.seed + epoch)
            print(f"  wrote {path}")

    torch.save({"model_state": ema.shadow if ema is not None else model.state_dict(),
                "global_step": step, "epoch": args.num_epochs,
                "val_loss": last_val, "train_loss": last_train,
                "tokens_seen": tokens_seen,
                "ema_decay": args.ema_decay if ema else 0.0,
                **throughput(step, tokens_seen, time.time() - start_time),
                **ckpt_meta}, final_path)

    # Final samples come from the best checkpoint, not from whatever the last
    # step happened to land on.
    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model_state"])
    sample_path = os.path.join(args.output_dir, "samples_best.txt")
    write_samples(model, tokens, index, sample_path, prompts, args.num_samples,
                  args.max_new_tokens, args.temperature, args.top_k, device,
                  args.sample_context, bool(args.bf16), seed=args.seed)
    print(f"  wrote {sample_path} (from {best_path})")

    wall = time.time() - start_time
    print(f"\nDone. {step} steps, {tokens_seen / 1e6:.1f}M tokens, "
          f"{wall:.0f}s ({wall / max(1, step):.3f} s/step). "
          f"Best val loss {best_val:.4f} "
          f"(ppl {math.exp(min(20.0, best_val)):.2f}, "
          f"bpb {best_val / math.log(2):.4f}).")
    print(f"Saved {best_path} and {final_path}")
    print("Run evaluate_mamba.py against the held-out valid stories next.")


if __name__ == "__main__":
    main()
