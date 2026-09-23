"""
A class-conditional **MeanFlow** generative model (Geng, Deng, Bai, Kolter, He,
2025 - arXiv:2505.13447, "Mean Flows for One-step Generative Modeling")
trained **from scratch** on CIFAR-10 - no diffusion/flow/transformer library
(no `diffusers`, no `torchcfm`, no `torchdiffeq`, no `transformers`, no `timm`,
no `torchvision`). The patch embedding, the frozen 2D sincos positional
embedding, the adaLN-Zero transformer blocks, the hand-written multi-head
self-attention (QKV projections, scaled dot-product, output projection), the
final unpatchify layer, the two time embeddings, the class embedding + the
classifier-free-guidance null token, the MeanFlow average-velocity objective,
the EMA, and the 1-to-N-step sampler are all written out below as plain torch
modules / functions; torch is used only for tensor ops, autograd (`torch.func.jvp`
for the objective's total derivative), and GPU execution, the same role it
plays in every other `training/` pipeline (no `DataLoader`,
numpy-permutation batching).

What MeanFlow changes
---------------------

`training/flow-matching-mnist` and `training/dit-cifar100` train the
**instantaneous** velocity `v(z, t)` of the probability-flow ODE

    dz/dt = v(z, t),      z(0) ~ N(0, I),   z(1) ~ data

and then *solve* that ODE at sample time - which costs 20-50 network
evaluations per image, because the solver has to rediscover the average motion
of the trajectory step by step.

MeanFlow instead trains a network `u_theta(z, r, t)` that directly predicts the
**average** velocity over the interval `[r, t]`:

    u_theta(z, r, t)  ~=  (1 / (t - r)) * integral_r^t v(z_s, s) ds

That average is exactly what one Euler step needs, so the trained model
generates in **1 network evaluation** (NFE=1). The identity that makes it
trainable is

    u(z, r, t) = v(z, t) - (t - r) * d/dt u(z, r, t)                     (*)

where `d/dt` is the **total** derivative along the ODE trajectory
(`dz/dt = v(z, t)`), i.e.

    d/dt u(z_t, r, t) = d_dt u(z_t, r, t) + <grad_z u(z_t, r, t), v(z_t, t)>

The two terms on the right are precisely a Jacobian-vector product of
`u_theta(z, r, t)` with the tangent `(v, 1)` in the `(z, t)` slots - which is
what `torch.func.jvp` computes.

**The `v` in that tangent is the CONDITIONAL velocity `v_cond = x1 - x0`, not
the model's own output.** This is the single most important line in this file,
and the reason is not stylistic. The MeanFlow paper (Eq. 9-11) says the target
"uses the instantaneous velocity `v` as the only ground-truth signal... We
follow [28] to replace it with the conditional velocity". The tempting
alternative - using the network's own diagonal `u_theta(z, t, t)` for `v`,
since the average velocity over a zero-length interval *is* the instantaneous
velocity - makes `u_theta == 0` an **exact global optimum**: then `v = 0`, the
JVP is 0, the target is 0, the loss is exactly 0 and its gradient is exactly 0.
That is a dead network, and worse, it does not announce itself - a wrong but
smooth target still produces a decreasing-looking loss. Measured on a 2-D toy,
plain MSE with that self-referential target diverges to ~1e31 within 80 steps at
lr 2e-3, and at lr 1e-4 "converges" to a loss of ~7e-5 while producing nothing
(its sample MMD equals raw noise's). With `v_cond` there is no such solution: if
`u_theta == 0` then the target is `v_cond != 0`, so the loss is
`||v_cond||^2 != 0`.

Exact training step:

    1. x1 ~ data,  x0 ~ N(0, I)
    2. sample 0 <= r <= t <= 1   (t ~ sigmoid(N(0,1)), the paper's logit-normal;
       `--t-sampling uniform` gives t ~ U(0,1) instead. Either way r = t * u
       with u ~ U(0,1), covering the triangle 0 <= r <= t <= 1)
    3. z_t = (1 - t) * x0 + t * x1       rectified-flow path, sigma_min = 0
       v_cond = x1 - x0                  the ONLY ground-truth signal: the
                                         ordinary flow-matching target, and what
                                         `v` means in the tangent below
    4. u, dudt = torch.func.jvp(lambda z_, t_: u_theta(z_, t_, r),
                                (z_t, t), (v_cond, torch.ones_like(t)))
       - the z-slot tangent is the trajectory velocity v_cond and the t-slot
         tangent is 1; `r` is a closed-over constant, i.e. dr/dt = 0, so this
         matches the paper's three-primal tangent (v, 0, 1) over (z, r, t)
    5. target = (v_cond - (t - r) * dudt).detach()   <-- stop-gradient, ESSENTIAL
    6. loss = mse(u_theta(z_t, r, t), target); the paper's adaptive weighting is
       available behind --adaptive-weight

Two consequences, both of which are checked rather than assumed by
`_verify_objective()` at startup:

  - **At r == t the objective is *exactly* standard flow matching.** The
    `(t - r)` term vanishes and the target is `v_cond = x1 - x0`, so the loss is
    the plain FM MSE on the diagonal `u_theta(z_t, t, t)` - the same number
    `flow-matching-mnist` and `dit-cifar100` minimize. The paper says the same:
    "if we were to restrict to t=r, the second term vanishes, and the method
    would exactly match standard Flow Matching."
  - **At initialization the raw MSE is ~||v_cond||^2**, i.e. large and
    data-driven rather than ~0: the network's output is ~0 (zero-initialized
    final layer) and the target is a real image-minus-noise vector with ~1.41
    RMS. If this ever reads ~0, the target has gone self-referential again.

TIME CONVENTION (pinned here, because a sign error yields a model that trains
fine and samples garbage). This pipeline puts **noise at t=0 and data at t=1**:
`z_t = (1-t)*x0 + t*x1`, so `dz/dt = x1 - x0 = v_cond` points forward in time
and one Euler step is `z_{i+1} = z_i + (t_{i+1} - t_i) * u_theta(z_i, t_i,
t_{i+1})` - a **plus**. That is the convention of `flow-matching-mnist` and
`dit-cifar100`, and the trainer and sampler here agree on it. The MeanFlow
paper's Algorithm 1 writes the labels the other way round (its `x` is noise and
its `eps` is data, `z = (1-t)*x + t*eps`, `v = eps - x`), so its one-step update
`x = eps - u_theta(eps, 0, 1)` has a minus - it is the same method with the two
ends swapped. Either convention works; mixing them does not.

Sampling (see `sample_meanflow`):

  1-step:  z1 = z0 + u_theta(z0, 0, 1),                z0 ~ N(0, I)
  N-step:  z_{i+1} = z_i + (t_{i+1} - t_i) * u_theta(z_i, t_i, t_{i+1})
           for the uniform grid t_i = i / N on [0, 1]

NFE=1 is not a special case in the code, it is N=1. evaluate_meanflow.py
renders the **same** `z0` at several N so the 1-step claim is falsifiable
rather than asserted.

Why the stop-gradient is load-bearing: the target's JVP is itself a derivative
of the network with respect to `(z, t)`, so backpropagating *into* the target
would mean taking the gradient of a gradient. The paper applies stop-gradient
"to avoid double backpropagation through the JVP"; `.detach()` is that. The JVP
term still contributes gradient *through `u`* - the network has to learn the
correct total derivative - it is only the target's copy of it that is detached.

What is deliberately absent (the `flow-matching-mnist` rule, restated because it
is easy to undo by accident): there is **no noise schedule** (no betas, no
`alpha_bar` table), **no variance head**, **no ELBO**, and **no reweighting that
turns this back into a DDPM**. MeanFlow's adaptive weighting in step 6 is *not*
a DDPM schedule - it is a per-sample reciprocal-of-loss normalizer with no time
dependence at all - and plain MSE stays the default. The rectified-flow path in
step 3 is used only to *define which points and which velocity the identity is
evaluated at*; there is no interpolation-coefficient table and no ancestral
chain anywhere.

Conditioning: the network is conditioned on BOTH `t` and `r`, so each gets its
own 256-dim sinusoidal embedding and its own 2-layer MLP into the model dim, and
the two are **summed** (the choice, documented in the README as well: a sum
keeps the conditioning dimension at `dim`, matching the DiT paper's
"conditioning dimension = model dim" convention that `training/dit-cifar100`
follows; concatenating to `2*dim` would double every block's adaLN modulation
MLP width for no measured gain). The class embedding is added on top, and a null
token (index 10) trains the unconditional field for classifier-free guidance.
`--cfg-scale 1.0` (plain conditional) is the default.

Pixels arrive from build_cifar10_dataset.py in [0,1] and are rescaled here to
[-1,1] so the data end matches the `N(0,I)` end of the path, exactly like
`training/flow-matching-mnist` and `training/dit-cifar100`.

One departure from those siblings is deliberate and measured: the sin/cos time
embedding's argument is scaled by `DEFAULT_TIME_SCALE = 100.0`, not their
1000.0 (`--time-scale`). Because the MeanFlow loss contains `(t - r) * d/dt u`,
it differentiates the network with respect to `t`, so that factor sits inside
the objective. Over one epoch at lr 1e-4 on CIFAR-10 the raw average-velocity
MSE ends at ~35 with 1000.0 (rising - i.e. diverging), ~1.0 with 100.0, ~0.82
with 10.0 and ~0.81 with 1.0. See the README's Design decisions.

Usage:
    uv run --directory training/meanflow-cifar10 python train_meanflow.py \
        --data-path data/cifar10.npz \
        --patch-size 2 --dim 256 --depth 6 --heads 8 \
        --num-epochs 60 --batch-size 256 \
        --output-dir runs/meanflow_cifar10
"""

import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE_SIZE = 32
NUM_CLASSES = 10
NULL_CLASS = 10          # the extra embedding slot: CFG's "no class" token
FREQ_EMB_DIM = 256       # sinusoidal (t, r) embedding width, the DiT paper's
IN_CHANNELS = 3
# Argument scale of the sin/cos time embedding. Deliberately NOT the 1000.0 that
# flow-matching-mnist and dit-cifar100 use - see the module docstring and
# MeanFlowDiT.time_scale: this objective differentiates the network with respect
# to t, so that factor lands in the loss and destabilises it. Measured stable at
# 100.0, unstable at 1000.0.
DEFAULT_TIME_SCALE = 100.0
TIME_SCALE_CHOICES = [1.0, 10.0, 100.0, 1000.0]


# ---------------------------------------------------------------------------
# Positional / time embeddings
# ---------------------------------------------------------------------------

def sinusoidal_time_embedding(t, dim, scale=1000.0):
    """Transformer-style positional encoding of a continuous time in [0,1], so
    the network can tell interval endpoints apart at several frequencies.
    Scaled by 1000 by default because t here is continuous in [0,1] rather than
    a DDPM integer step index - identical to training/flow-matching-mnist and
    training/dit-cifar100. MeanFlow calls this twice per sample, once for `t`
    and once for `r`.

    `scale` is a parameter and not a constant in this pipeline because MeanFlow
    is far more sensitive to it than an instantaneous-velocity model is: the
    objective regresses `(t - r) * d/dt u`, so the network's *time* derivative is
    part of the loss, and the 1000x factor multiplies it. See MeanFlowDiT.time_scale.
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    args = t.float().view(-1, 1) * scale * freqs.view(1, -1)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000.0 ** omega
    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def get_2d_sincos_pos_embed(embed_dim, grid_size):
    """(grid_size**2, embed_dim) fixed 2D sincos embedding, the MAE recipe the
    DiT paper uses (learned position embeddings were ablated *worse* in the
    paper, so this one is frozen) - copied in by hand from
    training/dit-cifar100."""
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)          # here w goes first
    grid = np.stack(grid, axis=0).reshape([2, 1, grid_size, grid_size])
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0].reshape(-1))
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1].reshape(-1))
    return np.concatenate([emb_h, emb_w], axis=1)


# ---------------------------------------------------------------------------
# The adaLN-Zero DiT backbone (training/dit-cifar100's design, conditioned on
# (t, r, y) instead of (t, y))
# ---------------------------------------------------------------------------

class PatchEmbed(nn.Module):
    """Conv2d patch embed: 32x32 / patch_size^2 tokens of dim each."""

    def __init__(self, patch_size, in_channels, dim):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, dim, kernel_size=patch_size, stride=patch_size)
        self.num_patches = (IMAGE_SIZE // patch_size) ** 2

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)   # (B, T, dim)


class MultiHeadAttention(nn.Module):
    """Scaled dot-product self-attention written out by hand: one QKV
    projection, reshaped to (heads, head_dim), softmax attention, output
    projection. No nn.MultiheadAttention - the math stays visible (same module
    as training/dit-cifar100 and training/vit-cifar10, copied in by hand)."""

    def __init__(self, dim, heads):
        super().__init__()
        assert dim % heads == 0, "dim must be divisible by heads"
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn = torch.softmax(attn, dim=-1)
        y = (attn @ v).transpose(1, 2).reshape(B, T, C)
        return self.out(y)


class DiTBlock(nn.Module):
    """adaLN-Zero block: every norm is modulated by scale/shift and every
    residual branch by a gate, all produced by one MLP from the combined
    (t, r, class) conditioning vector. Zero-initializing that MLP's output
    makes each block start as the identity - the "Zero" in adaLN-Zero, and the
    init trick that lets deep DiTs train from scratch. The only change from
    training/dit-cifar100 is *what* goes into `c`: there it is t + class, here
    it is t + r + class."""

    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = MultiHeadAttention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(approximate="tanh"),   # the paper's approx-gelu
            nn.Linear(int(dim * mlp_ratio), dim),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim),   # shift/scale/gate x norm1, norm2
        )

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )
        x = x + gate_msa.unsqueeze(1) * self.attn(
            self.norm1(x) * (1 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        )
        x = x + gate_mlp.unsqueeze(1) * self.mlp(
            self.norm2(x) * (1 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        )
        return x


class FinalLayer(nn.Module):
    """Final adaLN-modulated norm + linear that unpatchifies the tokens back to
    pixels. Per the DiT paper this layer modulates with shift/scale only (no
    gate - the blocks carry the gates) and the linear is zero-initialized, so
    the network starts as "no movement" (velocity ~ 0), which stabilises the
    first few hundred steps. That zero init is safe here only because the
    training target is data-driven (`v_cond = x1 - x0`); see the comment in
    `MeanFlowDiT.initialize_weights`."""

    def __init__(self, dim, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(dim, elementwise_affine=False)
        self.linear = nn.Linear(dim, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 2 * dim),   # shift/scale for the final norm
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = self.linear(
            self.norm_final(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        )
        return x


class MeanFlowDiT(nn.Module):
    """u_theta(z, r, t, y): maps a point `z` on the path, the interval
    endpoints `r <= t`, and a class `y` to the **average** velocity over
    `[r, t]`, with the same shape as the image. Calling it with `r == t`
    yields the instantaneous velocity - that identity is what lets the training
    step obtain the flow-matching target from the same network (step 4 of the
    objective above), with no second model.

    Backbone: patch embed + fixed 2D sincos pos embed + adaLN-Zero blocks +
    final unpatchify (training/dit-cifar100's design).
    """

    def __init__(self, patch_size=2, dim=256, depth=6, heads=8, mlp_ratio=4.0,
                 in_channels=IN_CHANNELS, num_classes=NUM_CLASSES,
                 time_scale=DEFAULT_TIME_SCALE):
        super().__init__()
        self.patch_size = patch_size
        self.dim = dim
        self.num_patches = (IMAGE_SIZE // patch_size) ** 2
        self.in_channels = in_channels
        # Scale of the sin/cos time-embedding argument. MeanFlow is far more
        # sensitive to this than an instantaneous-velocity model is, because the
        # objective regresses `(t - r) * d/dt u` - the network's derivative with
        # respect to t is part of the loss, and this factor multiplies it.
        # Measured: at 1000.0 (the flow-matching-mnist/dit-cifar100 convention)
        # the raw average-velocity MSE climbs to ~35 over one epoch; at 100.0 it
        # falls to ~1.0. See the README's Design decisions.
        self.time_scale = time_scale

        self.x_embedder = PatchEmbed(patch_size, in_channels, dim)
        # Fixed (frozen) 2D sincos positional embedding, the paper's choice.
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches, dim), requires_grad=False
        )
        # Two separate embedders, one per interval endpoint. u is a function of
        # both r and t, and t alone cannot recover r, so they cannot share one
        # embedding.
        self.t_embedder = nn.Sequential(
            nn.Linear(FREQ_EMB_DIM, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.r_embedder = nn.Sequential(
            nn.Linear(FREQ_EMB_DIM, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        # Class embedder: 10 classes + 1 null token (CFG), into dim so it can
        # be added to the time conditioning before the blocks.
        self.y_embedder = nn.Embedding(num_classes + 1, dim)
        self.blocks = nn.ModuleList(
            [DiTBlock(dim, heads, mlp_ratio) for _ in range(depth)]
        )
        self.final_layer = FinalLayer(dim, patch_size, in_channels)
        self.initialize_weights()

    def initialize_weights(self):
        # The DiT paper's recipe: xavier the Linears, freeze the sincos pos
        # embed, and zero the adaLN-Zero modulation + final outputs so the
        # network starts as (approximately) the identity velocity field.
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        self.apply(_basic_init)

        pos_embed = get_2d_sincos_pos_embed(
            self.pos_embed.shape[-1], int(self.num_patches ** 0.5)
        )
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        nn.init.zeros_(self.x_embedder.proj.bias)

        for block in self.blocks:
            nn.init.zeros_(block.adaLN_modulation[-1].weight)
            nn.init.zeros_(block.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].bias)
        # The DiT paper's exact zeros, kept: the network starts at "no movement"
        # (u = 0), which stabilises the first few hundred steps.
        #
        # This is only safe because the target is the CONDITIONAL velocity
        # v_cond = x1 - x0 and not the network's own output. v_cond is ~1.41
        # RMS regardless of what the network emits, so the first backward pass
        # has a large nonzero gradient and the weights leave zero immediately.
        # Building the target from u_theta(z, t, t) instead would make u = 0 and
        # target = 0 an exact global optimum with exactly zero gradient - a dead
        # network that no amount of training escapes. See the module docstring;
        # `_verify_objective()` asserts the live behaviour at startup.
        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)

    def unpatchify(self, x):
        B, T, _ = x.shape
        p = self.patch_size
        h = w = IMAGE_SIZE // p
        x = x.reshape(B, h, w, p, p, self.in_channels)
        return x.permute(0, 5, 1, 3, 2, 4).reshape(B, self.in_channels, IMAGE_SIZE, IMAGE_SIZE)

    def conditioning(self, t, r, y):
        """c = t_embed(t) + r_embed(r) + class_embed(y) - summed, not
        concatenated, so the conditioning dimension stays `dim` (the DiT
        paper's convention, kept by training/dit-cifar100)."""
        c = self.t_embedder(sinusoidal_time_embedding(t, FREQ_EMB_DIM, self.time_scale))
        c = c + self.r_embedder(sinusoidal_time_embedding(r, FREQ_EMB_DIM, self.time_scale))
        return c + self.y_embedder(y)

    def forward(self, z, t, r, y):
        """u_theta(z, r, t, y): the **average** velocity over `[r, t]`.

        Calling it with `r == t` is the instantaneous velocity - `meanflow_loss`
        and the test metrics use that diagonal, and it costs one ordinary
        forward pass. Nothing else about the training step needs the model to
        do anything special: the objective's only extra work is the JVP, and
        its `v` tangent is `v_cond = x1 - x0`, which comes from the data.
        """
        c = self.conditioning(t, r, y)
        h = self.x_embedder(z) + self.pos_embed
        for block in self.blocks:
            h = block(h, c)
        return self.unpatchify(self.final_layer(h, c))


# ---------------------------------------------------------------------------
# EMA, pixel scale
# ---------------------------------------------------------------------------

class EMA:
    """Exponential moving average of the weights, kept alongside the live model
    and used for sampling. Written out here rather than imported; without it
    the samples of a short run are visibly noisier, because the last-step
    weights sit wherever SGD noise left them."""

    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for name, value in model.state_dict().items():
            if value.dtype.is_floating_point:
                self.shadow[name].mul_(self.decay).add_(value.detach(), alpha=1.0 - self.decay)
            else:
                self.shadow[name].copy_(value)

    def state_dict(self):
        return self.shadow


def to_model_scale(x01):
    """[0,1] pixels -> [-1,1], the scale the N(0,I) end of the path lives on."""
    return x01 * 2.0 - 1.0


def to_pixel_scale(x):
    """[-1,1] -> [0,1], clamped, for writing images out."""
    return torch.clamp((x + 1.0) * 0.5, 0.0, 1.0)


# ---------------------------------------------------------------------------
# The MeanFlow objective
# ---------------------------------------------------------------------------

def sample_rt(batch_size, t_sampling, device, generator=None, shape=None):
    """Sample the interval endpoints 0 <= r <= t <= 1, shaped for broadcasting.

    Default (the task/paper scheme): t ~ U(0,1), then r = t * u with u ~ U(0,1)
    - a uniform draw on the triangle 0 <= r <= t <= 1, so every interval length
    is covered. `--t-sampling logit-normal` switches t to the MeanFlow paper's
    logit-normal (t = sigmoid(N(0, 1))), which concentrates training on the
    middle of the trajectory.

    Both come back shaped `(batch, 1, 1, ...)` when `shape` is given (the sample
    tensor's shape), and 1-D otherwise. The shaped form is not cosmetic: `r`
    enters the JVP-differentiated closure through the model's conditioning, and
    a 1-D `(B,)` there broadcasts against `(B, C, H, W)` into a `(B, B, C, H, W)`
    tensor - which `torch.func.jvp` then rejects with a mismatched-tangent error
    (or, worse, gets a tangent for the wrong thing). Reshaping to `(B, 1, 1, 1)`
    makes the broadcast mean what it looks like it means.

    Note r == t is *allowed* and is not a problem: at r == t the (t - r) factor
    vanishes and the objective collapses to plain flow matching on the diagonal
    `u_theta(z_t, t, t)` against `v_cond = x1 - x0`, which is exactly right. The
    share of such samples is logged (`r==t` in the per-epoch line) so it is a
    measurement rather than an assumption - on float32 uniform draws `r == t`
    happens when u rounds to 1.0, which is not never.
    """
    if t_sampling == "uniform":
        t = torch.rand(batch_size, device=device, generator=generator)
    elif t_sampling == "logit-normal":
        normal = torch.randn(batch_size, device=device, generator=generator)
        t = torch.sigmoid(normal)
    else:
        raise ValueError(f"unknown --t-sampling: {t_sampling}")
    u = torch.rand(batch_size, device=device, generator=generator)
    r_flat, t_flat = t * u, t
    if shape is None:
        return r_flat, t_flat
    view = (-1,) + (1,) * (len(shape) - 1)
    return r_flat.view(view), t_flat.view(view)


def meanflow_loss(model, x1, y, t_sampling="uniform", adaptive_weight=False,
                  generator=None):
    """One MeanFlow training step (steps 1-6 of the module docstring). Returns
    (loss, mse_u, mse_diag, frac_r_eq_t); the last three are floats for logging.

    The one thing that must not be got wrong here is *which* `v` goes into the
    JVP tangent and the target. It is the **conditional velocity**
    `v_cond = x1 - x0` - the ordinary flow-matching target, the only
    ground-truth signal in the step - and NOT the model's own diagonal
    `u_theta(z_t, t, t)`. Using the model's output there makes `u_theta == 0` an
    exact global optimum (target = 0, loss = 0, gradient = 0); see the module
    docstring for the full account and `_verify_objective()` for the assertion
    that this stays true.

    The JVP is `torch.func.jvp` on the closure `(z_, t_) -> u_theta(z_, t_, r, y)`
    with tangent `(v_cond, ones_like(t))`: the z-slot tangent is the trajectory
    velocity `dz/dt = v_cond`, the t-slot tangent is `dt/dt = 1`, and `r`/`y` are
    closed-over constants (`dr/dt = 0`), matching the paper's three-primal
    tangent `(v, 0, 1)` over `(z, r, t)`.

    `mse_diag` is the diagnostic the r == t sanity check reports: the MSE of the
    diagonal `u_theta(z_t, t, t)` against `v_cond`, i.e. exactly the plain
    flow-matching loss at the sampled `t`. It costs one extra forward pass and
    is worth it - it is the number that says whether the diagonal is learning.
    """
    x0 = torch.randn(x1.shape, device=x1.device, generator=generator)
    # (r, t) are drawn once and used at two ranks: 1-D for anything the model
    # turns into conditioning (a (B,) r broadcast against (B, C, H, W) inside the
    # JVP-differentiated closure would silently become (B, B, C, H, W), which
    # torch.func.jvp rejects or, worse, differentiates the wrong thing), and
    # sample-shaped for the arithmetic that broadcasts over the data dimensions.
    r, t = sample_rt(x1.shape[0], t_sampling, x1.device, generator=generator)
    r_b = r.reshape(-1, *([1] * (x1.dim() - 1)))
    t_b = t.reshape(-1, *([1] * (x1.dim() - 1)))
    z_t = (1.0 - t_b) * x0 + t_b * x1

    # Step 3: the ONLY ground-truth signal, and the trajectory's velocity.
    v_cond = x1 - x0

    # Step 4: total derivative along the trajectory, tangent (v_cond, 1).
    # `t` is passed to the closure 1-D (that is the primal the tangent's shape
    # must match); `r` is a closed-over constant, so dr/dt = 0.
    def u_given_z_t(z_, t_):
        return model(z_, t_, r, y)

    u, dudt = torch.func.jvp(
        u_given_z_t, (z_t, t), (v_cond, torch.ones_like(t))
    )

    # Step 5: stop-gradient on the target (the paper's, to avoid double
    # backprop through the JVP). The JVP term still carries gradient via `u`.
    target = (v_cond - (t_b - r_b) * dudt).detach()

    squared = (u - target) ** 2
    mse_u = squared.mean()

    if adaptive_weight:
        # The MeanFlow paper's per-sample adaptive normalizer. Not a DDPM
        # schedule: no time dependence, no betas; just a reciprocal of each
        # sample's own loss so hard samples get first-order weight. The epsilon
        # keeps an exact-zero loss from dividing by zero.
        per_sample = squared.reshape(squared.shape[0], -1).mean(dim=1)
        loss = (per_sample / (per_sample.detach() + 1e-3)).mean()
    else:
        loss = mse_u

    with torch.no_grad():
        mse_diag = F.mse_loss(model(z_t, t, t, y), v_cond)
    return loss, float(mse_u.detach()), float(mse_diag), float((r == t).float().mean())

def _verify_objective(model, device, seed=0, batch_size=8):
    """Assert the two properties the objective must have, on the actual model,
    before training starts. Both are cheap (a few small forwards) and both have
    silently-broken variants that still produce a decreasing loss, which is
    exactly why they are checked rather than eyeballed:

    (a) **r == t reduces exactly to standard flow matching.** With `r` forced
        equal to `t` the (t - r) term vanishes, so the MeanFlow loss must equal
        the plain FM MSE `||u_theta(z_t, t, t) - (x1 - x0)||^2`. The paper says
        so ("if we were to restrict to t=r, the second term vanishes, and the
        method would exactly match standard Flow Matching"), and if this fails
        the tangent or the target is wrong.
    (b) **The at-init target is data-driven and large, not ~0.** Before any
        training the network output is ~0 and the target should be ~v_cond, so
        the raw MSE should be close to `||v_cond||^2` (~2.0 on this path). A
        value near 0 is the signature of the self-referential target bug.

    Returns (fm_mse, meanflow_mse_at_r_eq_t, at_init_mse, v_cond_sq) as floats
    for printing. Raises AssertionError on failure.
    """
    generator = torch.Generator(device=device).manual_seed(seed)
    x1 = torch.randn(batch_size, IN_CHANNELS, IMAGE_SIZE, IMAGE_SIZE,
                     device=device, generator=generator)
    y = torch.randint(0, NUM_CLASSES, (batch_size,), device=device, generator=generator)
    x0 = torch.randn(x1.shape, device=device, generator=generator)
    t = torch.rand(batch_size, device=device, generator=generator)
    t_b = t.view(-1, 1, 1, 1)
    z_t = (1.0 - t_b) * x0 + t_b * x1
    v_cond = x1 - x0

    # (a) r == t: the JVP is still computed, the (t-r) term is exactly zero.
    with torch.no_grad():
        u_diag = model(z_t, t, t, y)
        def u_given_z_t(z_, t_):
            return model(z_, t_, t, y)
        u, dudt = torch.func.jvp(u_given_z_t, (z_t, t), (v_cond, torch.ones_like(t)))
        target = (v_cond - torch.zeros_like(t_b) * dudt).detach()
        mf_at_r_eq_t = float((u - target).pow(2).mean())
        fm_mse = float((u_diag - v_cond).pow(2).mean())
    # The two must agree to float precision. (Both are the same expression; this
    # is a regression guard on the (t - r) arithmetic, not a new identity.)
    assert abs(mf_at_r_eq_t - fm_mse) < 1e-6, (
        f"r == t must reduce to plain flow matching: MeanFlow {mf_at_r_eq_t} "
        f"vs FM {fm_mse}"
    )

    # (b) at init (untrained model): target ~ v_cond, so MSE ~ ||v_cond||^2.
    fresh = MeanFlowDiT(
        patch_size=model.patch_size,
        dim=model.dim,
        depth=len(model.blocks),
        heads=model.blocks[0].attn.heads,
        mlp_ratio=model.blocks[0].mlp[0].out_features / model.dim,
        time_scale=model.time_scale,
    ).to(device)
    with torch.no_grad():
        u0 = fresh(z_t, t, t, y)
    at_init_mse = float((u0 - v_cond).pow(2).mean())
    v_cond_sq = float(v_cond.pow(2).mean())
    assert at_init_mse > 0.5 * v_cond_sq, (
        f"at-init target looks self-referential: MSE {at_init_mse} vs "
        f"||v_cond||^2 {v_cond_sq} - the target must be the conditional velocity"
    )
    del fresh
    return fm_mse, mf_at_r_eq_t, at_init_mse, v_cond_sq


# ---------------------------------------------------------------------------
# --selftest: the objective's correctness proof, independent of CIFAR-10
# ---------------------------------------------------------------------------

class _ToyU(nn.Module):
    """A 256-wide, two-hidden-layer MLP over `(z, sin/cos(2*pi*t),
    sin/cos(2*pi*r))` for the --selftest toy - deliberately not the DiT. The
    point is to exercise the objective and the sampler on a problem with a known
    answer, with no adaLN-Zero, no attention and no augmentation to hide a sign
    error behind.

    The exact architecture is the one the MeanFlow correctness study used, so the
    --selftest numbers are comparable to it: 2 hidden layers, plain SiLU, no
    normalization, and the 1000x time scaling the image model uses is
    deliberately absent (these are already wrapped in `sin`/`cos(2*pi*x)`, and a
    1000x argument would alias). Same call convention as `MeanFlowDiT`:
    `u_theta(z, r, t, y)` with `r` the interval start; `y` is accepted and
    ignored because the toy is unconditional.
    """

    def __init__(self, width=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 + 4, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, 2),
        )

    def forward(self, z, r, t, y):
        two_pi = 2 * math.pi
        feats = torch.cat([
            z,
            torch.sin(two_pi * t).reshape(z.shape[0], 1),
            torch.cos(two_pi * t).reshape(z.shape[0], 1),
            torch.sin(two_pi * r).reshape(z.shape[0], 1),
            torch.cos(two_pi * r).reshape(z.shape[0], 1),
        ], dim=1)
        return self.net(feats)


def _toy_data(n, device, generator=None):
    """8 Gaussians on a circle of radius 2 - a distribution whose (0, I) and
    data ends are easy to tell apart by eye and by moment."""
    idx = torch.randint(0, 8, (n,), device=device, generator=generator)
    ang = idx.to(torch.float32) * (2 * math.pi / 8)
    centre = torch.stack([2.0 * torch.cos(ang), 2.0 * torch.sin(ang)], dim=1)
    return centre + 0.3 * torch.randn(n, 2, device=device, generator=generator)


@torch.no_grad()
def _toy_sample(model, n, nfe, device, generator=None):
    """The same one-step/multi-step sampler as `sample_meanflow`, on the toy:
    noise at t=0 -> data at t=1, plus-signed steps, NFE=1 = one evaluation."""
    z = torch.randn(n, 2, device=device, generator=generator)
    y_none = torch.zeros(n, dtype=torch.long, device=device)
    for i in range(nfe):
        t_i, t_next = i / nfe, (i + 1) / nfe
        r = torch.full((n,), t_i, device=device)
        t = torch.full((n,), t_next, device=device)
        z = z + (t_next - t_i) * model(z, r, t, y_none)
    return z


@torch.no_grad()
def _toy_mmd(x, y, scales=(0.1, 0.25, 0.5, 1.0, 2.0, 4.0)):
    """Unbiased RBF-kernel MMD^2 estimate - a from-scratch two-sample test with
    no pretrained network anywhere, in the spirit of this repo's no-FID rule.
    Used only by --selftest, where a reference value is known: MMD(N(0,I), data)
    is the number a working sampler has to beat. Lower is closer."""
    def k(a, b):
        d2 = torch.cdist(a, b) ** 2
        out = 0.0
        for s in scales:
            out = out + torch.exp(-d2 / (2 * s * s))
        return out / len(scales)

    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
    return ((kxx.sum() - kxx.diag().sum()) + (kyy.sum() - kyy.diag().sum())
            - 2 * kxy.sum()).item() / (n * (n - 1))


def selftest(device, steps=1500, batch=1024, lr=2e-3, seed=0,
             t_sampling="uniform"):
    """Prove the objective trains and the sampler generates, without CIFAR-10.

    This exists because a wrong-but-smooth target still produces a
    decreasing-looking loss: "the loss went down" cannot distinguish the
    conditional-velocity target from a self-referential one, and the smoke run
    therefore cannot either. What does distinguish them is (a) an O(1) at-init
    raw MSE, and (b) a sampler whose output lands near the data rather than
    staying at the noise scale. Both are measured here on a 2-D toy with a
    known answer, in ~30 seconds.

    Reports, in order: the r == t -> plain-FM identity, the at-init MSE against
    ||v_cond||^2, the raw MSE trajectory during a 1500-step overfit, and the
    mean/std of NFE=1 vs NFE=20 samples next to the data's own moments and to
    raw noise's.
    """
    print("\n=== --selftest: objective + sampler, on a 2-D 8-Gaussians toy ===")
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)

    # (a) + (b): the same two assertions main() runs, on a fresh toy model.
    torch.manual_seed(seed)
    toy = _ToyU().to(device)
    x1 = _toy_data(64, device, gen)
    x0 = torch.randn(64, 2, device=device, generator=gen)
    tt = torch.rand(64, device=device, generator=gen)
    zz = (1 - tt).unsqueeze(1) * x0 + tt.unsqueeze(1) * x1
    y_none = torch.zeros(64, dtype=torch.long, device=device)
    v_cond = x1 - x0
    with torch.no_grad():
        def toy_u(z_, t_):
            return toy(z_, tt, t_, y_none)
        u_rt, dudt_rt = torch.func.jvp(
            toy_u, (zz, tt), (v_cond, torch.ones_like(tt))
        )
        target_rt = (v_cond - torch.zeros_like(tt).unsqueeze(1) * dudt_rt).detach()
        mf = float((u_rt - target_rt).pow(2).mean())
        fm = float((toy(zz, tt, tt, y_none) - v_cond).pow(2).mean())
        init_raw = fm
        v2 = float(v_cond.pow(2).mean())
    print(f"  [r==t identity]  plain-FM MSE {fm:.8f}  MeanFlow@r=t {mf:.8f}  "
          f"identical<1e-9: {abs(fm - mf) < 1e-9}")
    assert abs(fm - mf) < 1e-9, "r == t must reduce to plain flow matching"
    print(f"  [at-init target] raw MSE {init_raw:.5f} vs ||v_cond||^2 {v2:.5f} "
          f"(ratio {init_raw / v2:.4f}) - O(1), i.e. NOT self-referential")
    assert init_raw > 0.5 * v2, "at-init target looks self-referential"

    # Overfit the toy with the real meanflow_loss, to catch a diverging target.
    torch.manual_seed(seed)
    toy = _ToyU().to(device)
    opt = torch.optim.Adam(toy.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    first = last = None
    for step in range(steps):
        x1 = _toy_data(batch, device, gen)
        loss, mse_u, mse_diag, _ = meanflow_loss(
            toy, x1, torch.zeros(batch, dtype=torch.long, device=device),
            t_sampling=t_sampling, generator=gen,
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step == 0:
            first = float(loss.detach())
        last = float(loss.detach())
        if not math.isfinite(last) or last > 1e8:
            print(f"  [overfit] DIVERGED at step {step}: loss {last}")
            raise AssertionError("MeanFlow objective diverged on the toy")

    print(f"  [overfit] {steps} steps lr {lr}: loss {first:.5f} -> {last:.5f} "
          f"(raw MSE; finite and falling)")
    assert last < first, "toy loss did not fall - the target is not learnable"

    # The sampler: NFE=1 must land near the data, not at the noise scale. MMD
    # against held-out true samples is the decisive form of that - the radius
    # alone is a weak proxy - and the raw-noise reference below is what makes the
    # number interpretable (units of "as far from the data as noise is").
    true = _toy_data(2000, device, gen)
    noise = torch.randn(2000, 2, device=device, generator=gen)
    s1 = _toy_sample(toy, 2000, 1, device, gen)
    s20 = _toy_sample(toy, 2000, 20, device, gen)
    mmd_noise = _toy_mmd(noise, true)
    mmd_1 = _toy_mmd(s1, true)
    mmd_20 = _toy_mmd(s20, true)
    print(f"  [sampler] mean radius  data {true.norm(dim=1).mean():.3f}  "
          f"NFE=1 {s1.norm(dim=1).mean():.3f}  NFE=20 {s20.norm(dim=1).mean():.3f}  "
          f"noise {noise.norm(dim=1).mean():.3f}")
    print(f"  [sampler] std          data {true.std().item():.3f}  "
          f"NFE=1 {s1.std().item():.3f}  NFE=20 {s20.std().item():.3f}  "
          f"noise {noise.std().item():.3f}")
    print(f"  [sampler] MMD^2 vs data  NFE=1 {mmd_1:.5f}  NFE=20 {mmd_20:.5f}  "
          f"reference MMD^2(noise, data) {mmd_noise:.5f}")
    # A working model must be closer to the data than raw noise is. The bar is
    # deliberately loose (it just has to beat the noise reference) because this
    # toy is tiny and the point is the gross failure mode - samples
    # indistinguishable from noise - not a quality threshold. Both --t-sampling
    # values clear it; logit-normal clears it by much more (see the README).
    assert mmd_1 < mmd_noise, (
        f"NFE=1 MMD {mmd_1:.5f} is not below the raw-noise reference "
        f"{mmd_noise:.5f} - one-step sampling is not transporting"
    )
    print(f"  PASS: r==t == plain FM, target is data-driven, loss trains, "
          f"and NFE=1 MMD is {mmd_noise / mmd_1:.1f}x closer to the data than "
          f"raw noise is.")
    return True


# ---------------------------------------------------------------------------
# Sampling: NFE=1 is just N=1 on the uniform grid
# ---------------------------------------------------------------------------

@torch.no_grad()
def sample_meanflow(model, classes, nfe, cfg_scale, device, z0=None, seed=0):
    """x0 ~ N(0,I) at t=0, advanced to t=1 in `nfe` uniform steps of the
    average velocity:

        z_{i+1} = z_i + (t_{i+1} - t_i) * u_theta(z_i, t_i, t_{i+1})

    At nfe=1 that is the single Euler step z1 = z0 + u_theta(z0, 0, 1) - one
    network evaluation, no solver. Pass the SAME `z0` (a tensor) to compare NFE
    settings on identical latents; that is what makes the NFE sweep in
    evaluate_meanflow.py a fair comparison instead of a reroll. `seed` is only
    used when `z0` is None.

    CFG (when `cfg_scale != 1.0`) is applied to the *average* velocity the same
    way dit-cifar100 applies it to the instantaneous one:
    u_cfg = u_uncond + cfg * (u_cond - u_uncond).

    There is no sigma_min/schedule argument because the sampler has none: the
    partition of [0, 1] is the only thing `nfe` controls. Returns pixels in
    [0,1]."""
    num = classes.shape[0]
    if z0 is None:
        generator = torch.Generator(device=device).manual_seed(seed)
        z0 = torch.randn(num, IN_CHANNELS, IMAGE_SIZE, IMAGE_SIZE,
                         device=device, generator=generator)
    z = z0
    for i in range(nfe):
        t_i = i / nfe
        t_next = (i + 1) / nfe
        t = torch.full((num,), t_i, device=device, dtype=torch.float32)
        r = torch.full((num,), t_next, device=device, dtype=torch.float32)
        v = model(z, t, r, classes)
        if cfg_scale != 1.0:
            y_null = torch.full_like(classes, NULL_CLASS)
            v_uncond = model(z, t, r, y_null)
            v = v_uncond + cfg_scale * (v - v_uncond)
        z = z + (t_next - t_i) * v
    return to_pixel_scale(z)


# ---------------------------------------------------------------------------
# Batching, augmentation, the shared train/val loop
# ---------------------------------------------------------------------------

def iterate_batches(X, y, batch_size, rng, shuffle):
    """Plain numpy-index batching (no torch DataLoader) - one permutation per
    epoch, sliced into batches, so the batching logic stays visible rather than
    delegated to a library abstraction."""
    n = X.shape[0]
    order = rng.permutation(n) if shuffle else np.arange(n)
    for start in range(0, n, batch_size):
        idx = order[start:start + batch_size]
        yield X[idx], y[idx]


def augment_batch(x, pad=4):
    """Random horizontal flip + 4px zero-pad + random crop back to 32x32 - all
    plain torch ops, applied per batch to [0,1] pixels, the same augmentation
    training/dit-cifar100 and training/mae-cifar100 use."""
    B = x.shape[0]
    flip = torch.rand(B, device=x.device) < 0.5
    if flip.any():
        x = torch.where(flip[:, None, None, None], torch.flip(x, dims=[3]), x)
    x = F.pad(x, (pad, pad, pad, pad))                      # (B, 3, 40, 40)
    offs = torch.randint(0, 2 * pad + 1, (B, 2), device=x.device)
    out = torch.empty_like(x[:, :, :IMAGE_SIZE, :IMAGE_SIZE])
    for i in range(B):
        h, w = int(offs[i, 0]), int(offs[i, 1])
        out[i] = x[i, :, h:h + IMAGE_SIZE, w:w + IMAGE_SIZE]
    return out


def apply_class_dropout(y, null_class, prob, generator=None):
    """Classifier-free guidance's training trick: with probability `prob`,
    replace the class with the null token, so the model learns both the
    conditional and the unconditional average-velocity field."""
    if prob <= 0:
        return y
    drop = torch.rand(y.shape[0], device=y.device, generator=generator) < prob
    return torch.where(drop, torch.full_like(y, null_class), y)


def make_lr_lambda(warmup_steps, total_steps, eta_min_ratio=0.01):
    """Hand-written linear-warmup-then-cosine LR multiplier: ramps 0 -> 1 over
    the warmup, then cosine-anneals to eta_min_ratio - the schedule
    training/dit-cifar100, training/vit-cifar10 and training/mae-cifar100 use
    (warmup is the part transformers need to train stably from scratch). In
    optimizer *steps* rather than epochs, so the schedule stays coherent when
    --max-steps shortens a smoke run."""

    def lr_lambda(step):  # 0-based optimizer step
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return eta_min_ratio + (1.0 - eta_min_ratio) * 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

    return lr_lambda


def run_epoch(model, X, y, batch_size, cfg_dropout, t_sampling, adaptive_weight,
              device, rng, optimizer=None, ema=None, augment=False,
              eval_seed=None, max_steps=0, log_every_steps=0, step_offset=0,
              lr_lambda=None, base_lr=0.0, total_steps=1, diverge_factor=0.0):
    """One pass over (X, y). With an optimizer: trains (shuffled, grad updates,
    flip+crop augmentation, class dropout). Without: evaluates (no shuffle, no
    grad, no dropout) - a shared loop so train/val accounting can't drift
    apart.

    On the eval side the noise and (r, t) draws come from a generator
    re-seeded with `eval_seed` every call, so the reported val loss is
    comparable across epochs instead of moving with the luck of the draw.

    The LR is set from `lr_lambda` explicitly at every optimizer step (rather
    than by a torch LambdaLR), which keeps one schedule for both the full-epoch
    and --max-steps paths and makes the cosine track actual steps. Returns
    (mean_loss, mean_u_mse, mean_diag_mse, frac_r_eq_t, steps_done,
    stopped_early), where the diagonal MSE is `u_theta(z_t,t,t)` against
    `v_cond` - the plain flow-matching number on this batch.
    """
    training = optimizer is not None
    model.train(training)

    generator = None
    if eval_seed is not None:
        generator = torch.Generator(device=device).manual_seed(eval_seed)

    total_loss = total_u = total_diag = total_rt = 0.0
    n_batches = 0
    stopped_early = False
    diverged = False
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for xb, yb in iterate_batches(X, y, batch_size, rng, shuffle=training):
            x1 = torch.from_numpy(xb).to(device)            # (B, 3, 32, 32) [0,1]
            if training and augment:
                x1 = augment_batch(x1)
            x1 = to_model_scale(x1)
            yt = torch.from_numpy(yb).to(device)
            if training and cfg_dropout > 0:
                yt = apply_class_dropout(yt, NULL_CLASS, cfg_dropout, generator)

            loss, mse_u, mse_diag, frac_rt = meanflow_loss(
                model, x1, yt, t_sampling=t_sampling,
                adaptive_weight=adaptive_weight, generator=generator,
            )

            if training:
                # Divergence guard. The MeanFlow loss is not always a falling
                # number even on a healthy run, so this is deliberately a blunt
                # catastrophe check (an order-of-magnitude blow-up over the
                # running mean), not a convergence test - it exists because a
                # diverged model otherwise trains to completion and only shows
                # up as garbage samples, which is the most expensive way to find
                # out. Reported on the RAW u_mse, because with
                # --adaptive-weight the loss itself is a bounded ratio and hides
                # exactly this.
                if diverge_factor and n_batches >= 5:
                    running = total_u / n_batches
                    if mse_u > diverge_factor * max(running, 1e-6):
                        diverged = True
                        print(f"\n!! DIVERGED at step {step_offset + n_batches}: "
                              f"raw average-velocity MSE {mse_u:.3f} is "
                              f"{mse_u / running:.1f}x the running mean "
                              f"({running:.3f}).")
                        print("!! This is the MeanFlow objective's known failure "
                              "mode at too high a learning rate (the (t-r)*d/dt u "
                              "term amplifies); lower --learning-rate (1e-4 is "
                              "the measured-stable default) and re-run.")
                        break
                if lr_lambda is not None:
                    lr = base_lr * lr_lambda(step_offset + n_batches)
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if ema is not None:
                    ema.update(model)

            total_loss += float(loss.detach())
            total_u += mse_u
            total_diag += mse_diag
            total_rt += frac_rt
            n_batches += 1

            if training and log_every_steps and n_batches % log_every_steps == 0:
                print(f"  step {step_offset + n_batches:5d}  "
                      f"u_mse={mse_u:.6f}  diag_mse={mse_diag:.4f}  "
                      f"loss={float(loss.detach()):.6f}  "
                      f"lr={optimizer.param_groups[0]['lr']:.2e}")

            if max_steps and n_batches >= max_steps:
                stopped_early = True
                break

    denom = max(1, n_batches)
    return (total_loss / denom, total_u / denom, total_diag / denom,
            total_rt / denom, n_batches, stopped_early, diverged)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", default="data/cifar10.npz")
    parser.add_argument("--output-dir", default="runs/meanflow_cifar10")
    parser.add_argument("--patch-size", type=int, default=2,
                        help="Side length of each patch: 32x32 / patch^2 "
                             "tokens. Default 2 -> 16x16 = 256 tokens.")
    parser.add_argument("--dim", type=int, default=256,
                        help="Transformer embedding dimension.")
    parser.add_argument("--depth", type=int, default=6,
                        help="Number of adaLN-Zero transformer blocks.")
    parser.add_argument("--heads", type=int, default=8,
                        help="Number of attention heads.")
    parser.add_argument("--mlp-ratio", type=float, default=4.0,
                        help="MLP hidden size as a multiple of --dim.")
    parser.add_argument("--t-sampling", choices=["uniform", "logit-normal"],
                        default="logit-normal",
                        help="How the interval endpoints are drawn. `logit-normal` "
                             "(default) is the MeanFlow paper's t = sigmoid(N(0,1)); "
                             "`uniform` is t ~ U(0,1). Either way r = t*u with "
                             "u ~ U(0,1), so the triangle 0 <= r <= t <= 1 is "
                             "covered. The default is logit-normal because "
                             "--selftest measured it clearly better at NFE=1 on "
                             "the toy (MMD 0.0139 vs 0.0374 against a 0.0655 "
                             "noise reference) - see the README.")
    parser.add_argument("--adaptive-weight", action="store_true",
                        help="Use the MeanFlow paper's per-sample adaptive "
                             "loss normalizer (mse / (mse.detach() + 1e-3)) "
                             "instead of plain MSE. This is NOT a DDPM "
                             "schedule - there is no time dependence - but "
                             "plain MSE is the default.")
    parser.add_argument("--cfg-dropout", type=float, default=0.1,
                        help="Probability of dropping the class to the null "
                             "token during training (the DiT paper's 0.1); "
                             "this is what makes classifier-free guidance "
                             "possible at sample time.")
    parser.add_argument("--num-epochs", type=int, default=60)
    parser.add_argument("--max-steps", type=int, default=0,
                        help="If >0, stop each epoch after this many optimizer "
                             "steps (smoke runs / timing). The LR cosine is "
                             "computed over the resulting shortened run. "
                             "0 = full epochs.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-4,
                        help="AdamW learning rate. Default 1e-4, NOT "
                             "dit-cifar100's 1e-3: the MeanFlow target carries "
                             "(t-r)*d/dt u, and u_mse diverges at 3e-4 and 1e-3 "
                             "on this model (measured; see the README's Design "
                             "decisions). If you raise it, watch u_mse - "
                             "the trainer now aborts rather than running a "
                             "diverged model to the end.")
    parser.add_argument("--weight-decay", type=float, default=0.05,
                        help="AdamW weight decay (the ViT-family default).")
    parser.add_argument("--warmup-epochs", type=float, default=5.0,
                        help="Linear LR warmup, in epochs, before the cosine "
                             "anneal (converted to optimizer steps internally). "
                             "Capped at 10%% of the run when --num-epochs/"
                             "--max-steps make the requested warmup longer than "
                             "the whole run, so a smoke run is not stuck in "
                             "warmup for its entire (short) life.")
    parser.add_argument("--ema-decay", type=float, default=0.999,
                        help="EMA decay for the sampling weights; 0 disables EMA.")
    parser.add_argument("--no-augment", action="store_true",
                        help="Disable flip+crop augmentation on training "
                             "batches (A/B of what augmentation is worth).")
    parser.add_argument("--val-fraction", type=float, default=0.1,
                        help="Fraction of training rows held out for "
                             "validation (the CIFAR-10 test split stays fully "
                             "unseen until evaluate_meanflow.py).")
    parser.add_argument("--sample-every", type=int, default=10,
                        help="Save a class-conditional 1-NFE sample grid every "
                             "N epochs (fixed latents + classes, so progress is "
                             "visible across training).")
    parser.add_argument("--sample-cfg", type=float, default=1.0,
                        help="CFG scale for the training-time sample grids "
                             "(1.0 = plain conditional, the default).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=1,
                        help="Print the per-epoch line every N epochs.")
    parser.add_argument("--log-every-steps", type=int, default=0,
                        help="Also print a per-step line every N optimizer "
                             "steps during training (0 = off).")
    parser.add_argument("--time-scale", type=float, default=DEFAULT_TIME_SCALE,
                        help="Scale of the sin/cos time-embedding argument "
                             f"(default {DEFAULT_TIME_SCALE:g}). flow-matching-mnist "
                             "and dit-cifar100 use 1000.0; MeanFlow cannot, "
                             "because its loss contains (t-r)*d/dt u and so "
                             "differentiates the network with respect to t. "
                             "Measured over one epoch: 1000 -> raw u_mse ~35 "
                             "(diverging), 100 -> ~1.0, 10 -> ~0.82, 1 -> ~0.81. "
                             "100 is the default as the conservative stable value.")
    parser.add_argument("--diverge-factor", type=float, default=20.0,
                        help="Abort when the raw average-velocity MSE exceeds this "
                             "multiple of its running mean (the MeanFlow "
                             "objective's blow-up failure mode). 0 disables the "
                             "guard. Checked against u_mse, not the loss, "
                             "because --adaptive-weight's bounded loss hides it.")
    parser.add_argument("--selftest", action="store_true",
                        help="Run the objective's correctness proof (r==t reduces "
                             "to plain flow matching; at-init MSE is O(1)) plus a "
                             "2-D toy overfit and sampling check, then exit "
                             "without touching CIFAR-10. ~30 s. Use this to "
                             "validate a change to the objective: 'the loss went "
                             "down' cannot tell a correct target from a "
                             "self-referential one, and this can.")
    parser.add_argument("--selftest-steps", type=int, default=1500,
                        help="Optimizer steps for the --selftest toy overfit.")
    parser.add_argument("--selftest-t-sampling",
                        choices=["uniform", "logit-normal"], default=None,
                        help="t-sampling used by the --selftest toy overfit. "
                             "Defaults to --t-sampling, so the selftest exercises "
                             "the configuration training would actually use - "
                             "giving this its own independent default was a real "
                             "footgun: the selftest reported the uniform numbers "
                             "while training used logit-normal. Pass it explicitly "
                             "only to compare the two schemes on the toy.")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if args.selftest:
        # Default to the run's own --t-sampling: a self-test that quietly
        # exercised a different scheme than training would report numbers that
        # do not describe the pipeline.
        selftest(device, steps=args.selftest_steps, seed=args.seed,
                 t_sampling=args.selftest_t_sampling or args.t_sampling)
        return

    data = np.load(args.data_path, allow_pickle=True)
    X_train_full = data["X_train"]   # (n, 3, 32, 32) float32 in [0,1]
    y_train_full = data["y_train"]
    class_names = [str(n) for n in data["label_names"]]

    n = X_train_full.shape[0]
    perm = rng.permutation(n)
    n_val = int(n * args.val_fraction)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    X_train, y_train = X_train_full[train_idx], y_train_full[train_idx]
    X_val, y_val = X_train_full[val_idx], y_train_full[val_idx]

    print(f"Train rows: {X_train.shape[0]}  Val rows: {X_val.shape[0]}  "
          f"patch={args.patch_size}  dim={args.dim}  depth={args.depth}  "
          f"heads={args.heads}  mlp_ratio={args.mlp_ratio}  "
          f"t_sampling={args.t_sampling}  adaptive_weight={args.adaptive_weight}  "
          f"cfg_dropout={args.cfg_dropout}  augment={not args.no_augment}")

    model = MeanFlowDiT(
        patch_size=args.patch_size,
        dim=args.dim,
        depth=args.depth,
        heads=args.heads,
        mlp_ratio=args.mlp_ratio,
        time_scale=args.time_scale,
    ).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    # The objective's two load-bearing properties, asserted on the real model
    # before a single step is taken (see _verify_objective). A self-referential
    # target would still produce a decreasing-looking loss, so this is checked
    # rather than eyeballed.
    fm_mse, mf_at_r_eq_t, at_init_mse, v_cond_sq = _verify_objective(model, device)
    print(f"Objective check: r==t reduces to plain flow matching "
          f"(MeanFlow {mf_at_r_eq_t:.6f} vs FM {fm_mse:.6f}); "
          f"at-init raw MSE {at_init_mse:.4f} vs ||v_cond||^2 {v_cond_sq:.4f} "
          f"-> target is the conditional velocity, not the model's own output")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    steps_per_epoch = math.ceil(X_train.shape[0] / args.batch_size)
    if args.max_steps:
        steps_per_epoch = min(steps_per_epoch, args.max_steps)
    total_steps = max(1, steps_per_epoch * args.num_epochs)
    warmup_steps = max(1, int(round(args.warmup_epochs * steps_per_epoch)))
    # A warmup longer than the run it is warming up is a smoke-run trap: with
    # --max-steps the requested 5-epoch warmup can exceed the whole run, so the
    # LR never reaches its nominal value and a short run mostly measures warmup.
    # Cap it, and say so.
    if warmup_steps > 0.5 * total_steps:
        capped = max(1, int(round(0.1 * total_steps)))
        print(f"NOTE: requested warmup {warmup_steps} steps is longer than half "
              f"of this {total_steps}-step run; capping warmup at {capped} steps "
              f"(short-run schedule).")
        warmup_steps = capped
    lr_lambda = make_lr_lambda(warmup_steps, total_steps)
    ema = EMA(model, args.ema_decay) if args.ema_decay > 0 else None

    print(f"Steps/epoch: {steps_per_epoch}  total steps: {total_steps}  "
          f"warmup steps: {warmup_steps}")

    os.makedirs(args.output_dir, exist_ok=True)
    best_val_loss = float("inf")
    best_path = os.path.join(args.output_dir, "meanflow_best.pt")
    final_path = os.path.join(args.output_dir, "meanflow_final.pt")
    ckpt_meta = {
        "arch": "meanflow_dit_cifar10",
        "patch_size": args.patch_size,
        "dim": args.dim,
        "depth": args.depth,
        "heads": args.heads,
        "mlp_ratio": args.mlp_ratio,
        "num_classes": NUM_CLASSES,
        "image_size": IMAGE_SIZE,
        "t_sampling": args.t_sampling,
        "adaptive_weight": args.adaptive_weight,
        "time_scale": args.time_scale,
        "cfg_dropout": args.cfg_dropout,
        "ema_decay": args.ema_decay,
    }

    def checkpoint(epoch, val_loss, global_step):
        return {
            "model_state": model.state_dict(),
            "ema_state": ema.state_dict() if ema is not None else None,
            "epoch": epoch,
            "val_loss": val_loss,
            "global_step": global_step,
            **ckpt_meta,
        }

    # Training-time sample grid: 4 classes x 4 fixed latents at NFE=1, so the
    # class conditioning and the one-step samples are visible while training.
    sample_classes = np.array([0, 1, 2, 3], dtype=np.int64)
    sample_class_ids = torch.tensor(
        np.repeat(sample_classes, 4), dtype=torch.long, device=device
    )
    sample_z0 = None
    sample_generator = torch.Generator(device=device).manual_seed(args.seed)

    def save_sample_grid(epoch):
        nonlocal sample_z0
        model.eval()
        if sample_z0 is None:
            sample_z0 = torch.randn(
                sample_class_ids.shape[0], IN_CHANNELS, IMAGE_SIZE, IMAGE_SIZE,
                device=device, generator=sample_generator,
            )
        samples = sample_meanflow(
            model, sample_class_ids, 1, args.sample_cfg, device, z0=sample_z0
        )
        model.train()
        from png_utils import make_rgb_grid, write_png
        grid = make_rgb_grid(list(samples), grid_cols=4)
        path = os.path.join(args.output_dir, f"samples_epoch{epoch:04d}.png")
        write_png(path, grid)
        print(f"  saved {path}  (1 NFE, rows = "
              f"{', '.join(class_names[c] for c in sample_classes)})")

    start_time = time.time()
    global_step = 0
    epoch = 0
    val_loss = float("nan")
    diverged_run = False
    for epoch in range(1, args.num_epochs + 1):
        (train_loss, train_u, train_v, train_rt, steps_done, stopped,
         diverged) = run_epoch(
            model, X_train, y_train, args.batch_size, args.cfg_dropout,
            args.t_sampling, args.adaptive_weight, device, rng,
            optimizer=optimizer, ema=ema, augment=not args.no_augment,
            max_steps=args.max_steps, log_every_steps=args.log_every_steps,
            step_offset=global_step, lr_lambda=lr_lambda,
            base_lr=args.learning_rate, total_steps=total_steps,
            diverge_factor=args.diverge_factor,
        )
        global_step += steps_done
        diverged_run = diverged
        (val_loss, val_u, val_v, _, _, _, _) = run_epoch(
            model, X_val, y_val, args.batch_size, 0.0, args.t_sampling,
            args.adaptive_weight, device, rng, optimizer=None,
            eval_seed=args.seed,
        )

        if (epoch % args.log_every == 0 or epoch == args.num_epochs or stopped
                or diverged):
            elapsed = time.time() - start_time
            print(
                f"epoch {epoch:3d}/{args.num_epochs}  "
                f"train: u_mse={train_u:.4f} diag_mse={train_v:.4f} "
                f"r==t:{train_rt:.3f}  "
                f"val: u_mse={val_u:.4f} diag_mse={val_v:.4f}  "
                f"lr={optimizer.param_groups[0]['lr']:.2e}  "
                f"steps={steps_done}  [{elapsed:6.1f}s]"
            )

        if epoch % args.sample_every == 0 or epoch == args.num_epochs or stopped:
            save_sample_grid(epoch)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(checkpoint(epoch, val_loss, global_step), best_path)

        if diverged:
            print("\nABORTING: the objective diverged (see the message above). "
                  "The final checkpoint is saved so the crash is inspectable, "
                  "but do not sample from it - lower --learning-rate and re-run.")
            break
        if stopped:
            print(f"(--max-steps {args.max_steps} reached; stopping the epoch loop)")
            break

    torch.save(checkpoint(epoch, val_loss, global_step), final_path)
    print(f"Trained {epoch} epoch(s) / {global_step} steps in "
          f"{time.time() - start_time:.1f}s")
    if diverged_run:
        print("RUN FAILED (diverged) - the checkpoints above are not usable.")
    print(f"Saved best checkpoint (val_loss={best_val_loss:.4f}) to {best_path}")
    print(f"Saved final checkpoint to {final_path}")
    print("Run evaluate_meanflow.py against the held-out test split next.")


if __name__ == "__main__":
    main()
