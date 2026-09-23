# meanflow-cifar10

A **class-conditional MeanFlow** generative model
([Geng, Deng, Bai, Kolter & He, 2025](https://arxiv.org/abs/2505.13447)) trained
**from scratch** on CIFAR-10 — no diffusion, flow, or transformer library (no
`diffusers`, no `torchcfm`, no `torchdiffeq`, no `transformers`, no `timm`, no
`torchvision`). The patch embedding, the fixed 2D sincos positional embedding,
the adaLN-Zero transformer blocks, the hand-written multi-head self-attention,
the final unpatchify layer, the two time (`t`, `r`) embeddings, the class
embedding, the MeanFlow average-velocity objective, the classifier-free
guidance, the EMA, and the 1-to-N-step sampler are all written out by hand in
`train_meanflow.py` / `evaluate_meanflow.py`; torch is used only for tensor
ops, autograd (`torch.func.jvp` for the objective's total derivative), and GPU
execution, the same role it plays in every other `training/` pipeline (no
`DataLoader`, numpy-permutation batching).

## Overview

`flow-matching-mnist` and `dit-cifar100` both train the **instantaneous**
velocity `v(z, t)` of the probability-flow ODE `dz/dt = v(z, t)` and then
*solve* that ODE at sample time. That costs 20–50 network evaluations per
image, because the solver has to rediscover the trajectory's average motion
step by step — the field is only ever correct infinitesimally.

MeanFlow regresses the **average** velocity over an interval instead:

```
u_theta(z, r, t)  ~=  (1 / (t - r)) * integral_r^t v(z_s, s) ds
```

The average over `[r, t]` is exactly what one Euler step needs, so a trained
MeanFlow generates in **1 network evaluation (NFE=1)**:

```
1-step:  z1 = z0 + u_theta(z0, 0, 1)               z0 ~ N(0, I)
N-step:  z_{i+1} = z_i + (t_{i+1} - t_i) * u_theta(z_i, t_i, t_{i+1})
```

The N-step form is the same network on a uniform partition of `[0, 1]`; NFE=1
is not a special case in the code, it is `N = 1`. `nfe_sweep.png` renders the
same latents at NFE = 1, 2, 4, 10, 50 so the 1-step claim is **falsifiable**
rather than asserted.

**CFG** ([Ho & Salimans, 2022](https://arxiv.org/abs/2207.12598)) is trained by
dropping the class to a null token (embedding slot 10) with probability
`--cfg-dropout 0.1` — the DiT paper's value — so one network learns both the
conditional and unconditional average velocity. At sample time
`u_cfg = u_uncond + cfg * (u_cond - u_uncond)`; `--cfg-scale 1.0` is plain
conditional sampling, and it is the default, so the 1-NFE claim is measured
without guidance helping it.

## Why this belongs here

This repo already has the two rungs MeanFlow sits on top of:
`training/flow-matching-mnist` (the flow-matching objective, written by hand)
and `training/dit-cifar100` (**class-conditional** flow matching with CFG and
the Sora-style adaLN-Zero DiT backbone). This pipeline is the third rung: the
same backbone and the same class-conditional setup, but an objective that
attacks flow matching's most expensive property — *sampling cost*.

That is the interesting number, and it is one this repo can measure honestly
without any external metric: `dit-cifar100` spends 50 network evaluations per
image, `flow-matching-mnist` 20–50, and MeanFlow is built to spend **one**.
Whether it *works* at this scale is a separate question, and the
`nfe_sweep.png` comparison against the same latents is how it gets answered
here — the 1-step row either resembles the 50-step row or it does not.

## Method

MeanFlow's training identity — the whole trick — is

```
u(z, r, t) = v(z, t) - (t - r) * d/dt u(z, r, t)                        (*)
```

where `d/dt` is the **total** derivative along the ODE trajectory
(`dz/dt = v(z, t)`):

```
d/dt u(z_t, r, t) = d_dt u(z_t, r, t) + <grad_z u(z_t, r, t), v(z_t, t)>
```

Both terms on the right are one Jacobian-vector product of `u_theta(z, r, t)`
with tangent `(v, 1)` in the `(z, t)` slots, which is what `torch.func.jvp`
computes.

**The `v` in that tangent is the conditional velocity `v_cond = x1 - x0`, not
the model's own output.** This is the single most important line in the
pipeline, and it is not a stylistic choice. The tempting alternative is to use
the network's own diagonal `u_theta(z, t, t)` for `v` — the average velocity over
a zero-length interval *is* the instantaneous velocity, so it looks free. It is
a trap: with a self-referential target, `u_theta == 0` becomes an **exact global
optimum**, because then `v = 0`, the JVP is 0, the target is 0, the loss is
exactly 0 and its gradient is exactly 0. That is a dead network — and worse, it
does not announce itself, because a wrong-but-smooth target still produces a
decreasing-looking loss. Measured on a 2-D toy, plain MSE with the
self-referential target diverges to ~1e31 within 80 steps at lr 2e-3, and at
lr 1e-4 "converges" to a loss of ~7e-5 while producing nothing (its sample MMD
equals raw noise's). With `v_cond` there is no such solution: if `u_theta == 0`
then the target is `v_cond != 0`, so the loss is `||v_cond||^2 != 0`.

The MeanFlow paper (Eq. 9-11) says the same: the target "uses the instantaneous
velocity `v` as the only ground-truth signal... We follow [28] to replace it with
the conditional velocity."

The exact training step (`meanflow_loss` in `train_meanflow.py`):

```
1. x1 ~ data,  x0 ~ N(0, I)
2. sample 0 <= r <= t <= 1      t ~ sigmoid(N(0,1)) (the paper's logit-normal;
                                --t-sampling uniform gives t ~ U(0,1) instead),
                                r = t * u with u ~ U(0,1)
3. z_t    = (1 - t) * x0 + t * x1     rectified-flow path, sigma_min = 0
   v_cond = x1 - x0                   the ONLY ground-truth signal: the ordinary
                                      flow-matching target, and what `v` means
                                      in the tangent below
4. u, dudt = torch.func.jvp(lambda z_, t_: u_theta(z_, t_, r),
                            (z_t, t), (v_cond, ones_like(t)))
   # over primals (z, r, t) the tangent is (v_cond, 0, 1) — r is a closed-over
   # constant, so dr/dt = 0
5. target = (v_cond - (t - r) * dudt).detach()   <-- stop-gradient, essential
6. loss = mse(u_theta(z_t, r, t), target)         plain MSE by default
```

**Why the stop-gradient is load-bearing.** The target's JVP is itself a
derivative of the network with respect to `(z, t)`, so backpropagating *into* the
target would mean taking the gradient of a gradient. The paper applies
stop-gradient "to avoid double backpropagation through the JVP"; `.detach()` is
that. It is worth being precise about what is *not* detached: the JVP term still
contributes gradient through `u`, so the network does learn the correct total
derivative — only the target's copy of it is stopped.

**Why `r == t` is allowed — and is a free correctness proof.** At `r == t` the
`(t - r)` term vanishes and the target is just `v_cond = x1 - x0`, so the
objective collapses *exactly* to standard flow matching on the diagonal
`u_theta(z_t, t, t)`. The paper says the same: "if we were to restrict to t=r,
the second term vanishes, and the method would exactly match standard Flow
Matching." Measured on this pipeline's own model: plain-FM MSE `1.99090290`
and MeanFlow-at-`r==t` MSE `1.99090290` — identical, and the toy check holds it
to 1e-9. `_verify_objective()` asserts this on every startup, and `--selftest`
runs it plus a toy overfit and sampling check without touching CIFAR-10. The
share of `r == t` samples is also *logged* (`r==t:` in the per-epoch line)
rather than assumed to be zero: on float32 uniform draws `r == t` happens
whenever `u` rounds to `1.0`, so it is small but not never.

What is deliberately **absent**, restated because it is easy to undo by
accident: **no noise schedule** (no betas, no `alpha_bar` table), **no variance
head**, **no ELBO**, and **no reweighting that turns this back into a DDPM**.
The rectified-flow path in step 3 is used only to *define which points and
which velocity the identity is evaluated at*; there is no interpolation
coefficient table and no ancestral chain anywhere. MeanFlow's adaptive
weighting (`--adaptive-weight`) is **not** a DDPM schedule — it is a per-sample
reciprocal-of-loss normalizer with no time dependence at all — and plain MSE
stays the default.

Pixels arrive from `build_cifar10_dataset.py` in `[0,1]` and are rescaled to
`[-1,1]` in the trainer, so the data end matches the `N(0,I)` end of the path —
the `flow-matching-mnist`/`dit-cifar100` contract.

## Model

`dit-cifar100`'s Sora-style DiT, with one change: the conditioning vector is
built from **two** time embeddings instead of one.

```
patchify   Conv2d(3 -> dim, kernel=stride=2)       16x16 = 256 tokens
pos embed  fixed 2D sincos (frozen)
t embed    sinusoidal 256-dim (x1000) -> MLP(256 -> dim -> dim)
r embed    sinusoidal 256-dim (x1000) -> MLP(256 -> dim -> dim)   <-- new
y embed    Embedding(11 -> dim); null token 10 for CFG
c          = t_emb + r_emb + y_emb                                 <-- summed
blocks     N x DiTBlock (adaLN-Zero)
final      adaLN shift/scale-modulated LayerNorm -> Linear(dim -> patch^2 * 3) -> unpatchify
```

**The `t`/`r` conditioning choice: summed, not concatenated.** `u` depends on
both endpoints, and `t` alone cannot recover `r`, so they need separate
embeddings — that part is forced. How to combine them is a choice, and this
pipeline sums them, keeping the conditioning dimension at `dim`. That matches
the DiT paper's "conditioning dimension = model dim" convention that
`dit-cifar100` follows; concatenating would give a `2*dim` conditioning vector
and double the width of every block's adaLN modulation MLP (the `6*dim` output
projection) for no measured gain, and there is no measurement here suggesting
it is needed. It is a one-line change if it ever is.

Defaults `--patch-size 2 --dim 256 --depth 6 --heads 8 --mlp-ratio 4` =
**7,570,444 params** (measured, not estimated — `--depth 6` rather than
`dit-cifar100`'s 8: this objective is more expensive per step because of the
JVP, so the budget buys a faster epoch instead of a deeper net). The step needs
one forward for `u_theta(z_t, r, t)`, one more for the diagnostic diagonal
`u_theta(z_t, t, t)` (which is the FM-comparable number), and the JVP. The
`dit-cifar100`-comparable model size is its 9,828,876-param `--depth 8` config.

A fast configuration for a quick look is documented under Commands:
`--dim 128 --depth 4` (**1,356,556 params**, measured).

Details that are choices, not boilerplate:

- **AdamW + linear-warmup-then-cosine LR**, the same schedule
  `dit-cifar100`/`vit-cifar10`/`mae-cifar100` use; warmup is the part
  transformers need to train stably from scratch.
- **Flip + 4px pad-crop augmentation**, plain torch ops per batch (the
  `dit-cifar100`/`mae-cifar100` augmentation). `--no-augment` is the A/B.
- **EMA of the weights** (`--ema-decay 0.999`, hand-written) is what gets
  sampled from. `--weights raw` evaluates the unaveraged weights instead, and
  `evaluate_meanflow.py` **warns** when the EMA shadow is still mostly random
  init, because a short run's EMA weights are not trained weights —
  `rvq-audio-codec` learned that the hard way and this pipeline reports the
  share (`ema_decay ** global_step`) rather than letting it be assumed away.
- **Best checkpoint by held-out average-velocity MSE**, i.e. the actual
  objective on a 10% holdout with fixed-seed draws, so the model that gets
  sampled is the best one on the training objective and not on some proxy.

None of these have been ablated in this repo — they are standard practice for
this model family, stated as rationale, not as findings measured here.
`--dim`, `--depth`, `--patch-size`, `--t-sampling`, `--adaptive-weight`,
`--cfg-dropout` and `--no-augment` are CLI flags precisely so they can be
tested rather than assumed.

## Data

Point `--data-dir` at a local folder with the raw CIFAR-10 python-format pickle
files (`data_batch_1..5`, `test_batch`, `batches.meta`); a nested
`cifar-10-batches-py/` subfolder (the tarball layout) is also accepted. They are
parsed by hand with stdlib `pickle` (`encoding='bytes'`, Python-2 format) — no
torchvision, no `keras.datasets` — the same builder and the same
`data/cifar10.npz` contract as `training/cifar10-vqvae` and
`training/vit-cifar10`.

Each of the five train batches is verified at exactly 10,000 images and the
test batch at exactly 10,000 (50,000 / 10,000 total), so a partial or corrupt
extraction refuses to build — the guard `build_cifar100_dataset.py` and
`build_ljspeech_dataset.py` carry, added here because CIFAR-10 ships as five
files where a truncated sync is easy to miss. The `.npz` stores raw `[0,1]`
pixels, the same contract the CIFAR-10 siblings use.

The dataset lives at `E:\datasets\cifar-10-python` on this machine and is **not**
checked into the repo (`data/` is gitignored via the root `.gitignore`, as are
`runs/` and `.venv/`) — no per-folder `.gitignore` is added, per the repo rule.

## Commands

```sh
uv run --directory training/meanflow-cifar10 python build_cifar10_dataset.py --data-dir "E:\datasets\cifar-10-python" --output-dir data
uv run --directory training/meanflow-cifar10 python train_meanflow.py --data-path data/cifar10.npz --patch-size 2 --dim 256 --depth 6 --heads 8 --num-epochs 60 --batch-size 256 --output-dir runs/meanflow_cifar10
uv run --directory training/meanflow-cifar10 python evaluate_meanflow.py --data-path data/cifar10.npz --checkpoint-path runs/meanflow_cifar10/meanflow_best.pt --nfe-sweep 1 2 4 10 50 --output-dir runs/meanflow_cifar10
```

A **fast configuration** — the one the verified run below uses — instead of the
60-epoch default (`--dim 256 --depth 6`, a **~10.2 h** run, measured):

```sh
uv run --directory training/meanflow-cifar10 python train_meanflow.py --data-path data/cifar10.npz --dim 128 --depth 4 --num-epochs 20 --batch-size 256 --output-dir runs/meanflow_cifar10_fast
```

A **smoke** check (a few optimizer steps, to prove the loop and the JVP path
run, nothing about quality):

```sh
uv run --directory training/meanflow-cifar10 python train_meanflow.py --data-path data/cifar10.npz --dim 64 --depth 2 --num-epochs 1 --max-steps 176 --learning-rate 1e-4 --output-dir runs/meanflow_smoke
```

and a check of the *objective itself*, needing no dataset at all — it asserts
that `r == t` reduces exactly to plain flow matching and that the at-init MSE is
O(1) and not ~0 (the two signatures that separate a correct MeanFlow from the
degenerate one), then overfits a 2-D 8-Gaussians toy and measures one-step vs
multi-step sampling against a raw-noise reference:

```sh
uv run --directory training/meanflow-cifar10 python train_meanflow.py --selftest
```

One-time environment bootstrap (creates `.venv`, installs the CUDA torch wheel,
verifies `torch.cuda.is_available()`):

```sh
training\meanflow-cifar10\uv_setup.bat
```

`train_meanflow.py` runs a hand-written AdamW loop (numpy-permutation batching,
no `DataLoader`), printing train/val average-velocity MSE, the
instantaneous-velocity MSE, and the share of `r == t` samples each epoch,
holding out `--val-fraction` of the train split (the 10k test split stays fully
unseen until `evaluate_meanflow.py`), and saves the best-val checkpoint to
`runs/meanflow_cifar10/meanflow_best.pt` plus a final checkpoint — both carrying
the raw and EMA weights and the full architecture metadata. It also writes a
1-NFE `samples_epochNNNN.png` (4 classes × 4 fixed latents, fixed latents reused
across epochs) every `--sample-every` epochs.

`--max-steps N` stops each epoch after N optimizer steps (smoke runs / timing);
the LR cosine is then computed over the shortened run, so the smoke run's
schedule is internally coherent rather than a truncated 60-epoch one.

## How this is judged

Sample quality has no honest scalar here. A real FID needs a pretrained
Inception network, which contradicts the from-scratch rule of this folder, and
inventing a substitute number would be worse than not having one (the same rule
that keeps FID out of `flow-matching-mnist` and `dit-cifar100`, and ViSQOL out
of `rvq-audio-codec`). So the grids are looked at, and everything printed is
something actually measured:

- **`samples_grid.png`** — 100 class-conditional samples at **NFE=1**, ten per
  class, one class per row. The file that answers both "does the class
  conditioning work?" and "what does one network evaluation buy?" at a glance.
- **`nfe_sweep.png`** — the **same latents** rendered at NFE = 1, 2, 4, 10, 50
  (rows) for ten class-conditional columns. Because the latents are identical
  across rows, this is a controlled A/B of the 1-step claim against the
  multi-step baseline, not a reroll. If 1-step generation works, the top row
  should look like the rows under it; if it does not, that is visible in one
  image rather than hidden behind an aggregate.
- **`nearest_neighbours.png`** + L2 distances — the memorization guard, in the
  same form as `dit-cifar100`/`flow-matching-mnist`: each generated sample above
  the closest training image to it (brute-force pixel L2 over all 50k, no index
  library, no learned features). Real held-out test images are measured the same
  way as a control, because the raw distance means nothing on its own — 50k
  images cover CIFAR-10's 32×32 shapes densely.
- **Test average-velocity MSE** — the actual training objective on genuinely
  unseen data, over the whole `(r, t)` triangle, with fixed-seed draws so it is
  comparable to the val numbers in the training log.
- **Test instantaneous-velocity MSE** — `u_theta(z_t, t, t)` against `x1 - x0`,
  i.e. the diagonal slice of the same network. This is the number comparable to
  `dit-cifar100`'s reported test velocity MSE (different dataset, different
  size — read it as a sanity check, not a leaderboard), and it is the one that
  says whether the diagonal has learned anything.

All of it is written to `test_metrics.txt`.

### The metric warning `flow-matching-mnist` carries, restated

**Read any round-trip or ODE-discretization metric as solver error, not sample
quality.** `flow-matching-mnist`'s evaluator carries that warning because a
near-zero velocity field round-trips almost perfectly (the identity is its own
inverse) and a 2-epoch smoke run really did beat the converged model on it.
This evaluator therefore **computes no round-trip metric at all**, and the
reason compounds here:

> A 1-step model *should* look worse on any multi-step round-trip metric than a
> 50-step flow model does. It has one step to make up work the multi-step solver
> spreads over fifty. A metric that punishes MeanFlow for being one-step is
> measuring the property under test as if it were a defect.

So the NFE sweep is the honest version of the same question — a *visual*
comparison of the same latents at increasing NFE — and `samples_grid.png` at
NFE=1 is the judge. There is correspondingly no FID/IS/LPIPS (pretrained
network) and no invented substitute score.

## Design decisions

- **`torch.func.jvp` for the total derivative.** The objective's total
  derivative *is* a JVP, and torch's forward-mode autodiff computes it exactly,
  without finite differences (which would be approximate and need a step size)
  and without a hand-written double-backward. This is torch's autograd, not a
  library method — the same relationship `flow-matching-mnist` has to
  `torch.autograd`.
- **The target uses the conditional velocity `v_cond = x1 - x0`.** This is the
  one decision in the pipeline that cannot be got wrong, and the reasoning is in
  full in the Method section: the self-referential alternative makes `u == 0` an
  exact global optimum, and a wrong-but-smooth target still shows a falling loss,
  so it is not detectable by watching the loss. `_verify_objective()` asserts the
  two properties that *do* detect it, on the real model, before training starts,
  and `--selftest` runs the same two checks plus a toy overfit and sampling check
  in ~30 s without touching CIFAR-10.
- **Two extra forwards per step, deliberately.** One is `u_theta(z_t, r, t)` (the
  trained quantity); the other is the diagonal `u_theta(z_t, t, t)` against
  `v_cond`, logged as `diag_mse`. The diagonal *is* the plain flow-matching
  number, so it is the one line in the training log that says whether this
  objective is behaving like flow matching where it should. Cheap insurance.
- **Plain MSE default, adaptive weighting behind `--adaptive-weight`.** The
  paper offers the per-sample normalizer of its Eq. 8; it is implemented and
  documented but **off by default**, because the unweighted objective is the
  easier one to reason about and the flag makes the A/B possible. Explicitly
  not a schedule: it has no time dependence and no betas. (The MeanFlow study
  found it is a stability aid, not a correctness requirement — see the
  `--selftest` numbers below.)
- **`--t-sampling logit-normal` default, `uniform` behind a flag.** *This is a
  deliberate deviation from the brief*, which suggested `t ~ U(0,1)` as the
  default with logit-normal available. On the `--selftest` toy both train, but
  the paper's logit-normal (`t = sigmoid(N(0,1))`) is clearly the better
  one-step sampler at this budget: NFE=1 MMD² **0.01388** against **0.03739** for
  uniform, with a raw-noise reference of 0.06551 (so logit-normal is 4.7x closer
  to the data than noise, uniform only 1.8x). `r = t*u` with `u ~ U(0,1)` is
  unchanged either way, so the triangle `0 <= r <= t <= 1` is still covered.
  Both remain one flag apart, and both are measured — but this is a single-seed
  toy comparison, so treat the preference as measured-but-narrow rather than
  settled.
- **Summed `t`+`r` conditioning** (see Model) — the DiT paper's dimension
  convention, and the smallest change that makes `u` a function of both
  endpoints.
- **`--time-scale 100.0`, not the siblings' `1000.0`.** Both
  `flow-matching-mnist` and `dit-cifar100` scale the sin/cos time argument by
  1000. MeanFlow cannot: its loss contains `(t - r) · d/dt u`, so that factor
  lands inside the objective and multiplies the time-derivative being learned —
  and it destabilises training outright. Measured over one epoch at lr 1e-4:
  `1000` → raw average-velocity MSE **35.09** and rising; `100` → **1.014**;
  `10` → **0.821**; `1` → **0.812**. `100.0` is the default as the conservative
  stable value. The checkpoint records it, and the evaluator rebuilds the model
  with it (falling back to 1000 for checkpoints written before the flag).
- **`--learning-rate 1e-4`, not `dit-cifar100`'s 1e-3.** At 3e-4 and 1e-3 the raw
  average-velocity MSE blew up (~70 and ~157 within 80 steps) while the *loss*
  looked small under `--adaptive-weight`. This is the same `(t - r) · d/dt u`
  amplification as the time-scale finding, and it is why the trainer has a
  divergence guard that watches `u_mse` rather than the loss:
  `--adaptive-weight`'s loss is a bounded ratio that pins near 1 as the model
  diverges, so it hides the failure it is often added to prevent.
- **EMA with a reported share-of-init warning**, as above.
- **No `sigma_min` flag.** `dit-cifar100` carries one because its objective
  generalizes; MeanFlow's identity is written for the straight-line path with
  `sigma_min = 0`, and a flag that silently changed the path would change what
  the JVP tangent has to be. Adding it would need the tangent to change too,
  so it is deliberately absent rather than misleadingly present.
- **Every sample comparison reuses latents.** `sample_meanflow` accepts a `z0`
  tensor for exactly this reason; `nfe_sweep.png` and the training-time grids
  both rely on it. The point of an NFE sweep with a stochastic re-draw each
  time is no point at all.
- **Time convention pinned in writing.** Noise at `t=0`, data at `t=1`
  (`flow-matching-mnist`/`dit-cifar100`'s convention), so the one-step update is
  `z1 = z0 + u_theta(z0, 0, 1)` — a **plus**. The MeanFlow paper's Algorithm 1
  writes the labels the other way round and its update carries a minus; the two
  are the same method with the ends swapped. Trainer and sampler here agree on
  one convention, which is the only thing that matters, and both the docstring
  and this README state which one.

## Correctness evidence (no CIFAR-10 needed)

`uv run --directory training/meanflow-cifar10 python train_meanflow.py --selftest`

Two properties are asserted, both of which have silently-broken variants that
still produce a falling loss — which is why they are checks and not comments.
Both are checked twice, on the real DiT at every startup and on the toy by
`--selftest` (different random draws, so the two sets of numbers are not
comparable to each other — only the *ratios* within a column are):

| check | model | plain FM | MeanFlow (r == t) | result |
|---|---|---|---|---|
| `r == t` reduces to plain flow matching | DiT (startup) | 1.99090290 | 1.99090290 | identical to 1e-9 |
| `r == t` reduces to plain flow matching | 2-D toy (`--selftest`) | 3.50828075 | 3.50828075 | identical to 1e-9, as the paper states |

| check | model | measured at init | `\|\|v_cond\|\|^2` | ratio |
|---|---|---|---|---|
| at-init raw MSE is O(1), not ~0 (the self-referential-target signature) | DiT (startup) | 1.99090 | 1.99090 | **1.0000** |
| same, on the toy | 2-D toy (`--selftest`) | 3.50828 | 3.42840 | **1.0233** |

A ratio near 1 is the whole point: at initialization the network's output is ~0,
the JVP term vanishes, and the raw MSE must land on `||v_cond||^2`. If it ever
reads ~0 instead, the target has gone self-referential again.

And on the 2-D 8-Gaussians toy (4000 steps, batch 1024, Adam lr 2e-3, cosine),
comparing one-step generation against the multi-step baseline on held-out
samples, with `MMD²(N(0,I), data) = 0.06551` as the "no better than noise"
reference:

| `--t-sampling` | final raw MSE | MMD² NFE=1 | MMD² NFE=20 | verdict |
|---|---|---|---|---|
| `logit-normal` (the default, and what a bare `--selftest` now runs) | 2.20480 | **0.01388** | 0.00534 | 4.7x closer to the data than noise; PASS |
| `uniform` | 2.62484 | 0.03739 | 0.00624 | 1.8x closer than noise; PASS, but clearly worse at NFE=1 |

(At the default 1500 steps the same test gives MMD² NFE=1 `0.00536` vs NFE=20
`0.00410`, reference `0.06443`: 12x closer than noise. Both step counts agree on
the conclusion, which is the point of quoting both.)

`--selftest` defaults its `t`-sampling to whatever `--t-sampling` is, so the
selftest measures the configuration training would actually use. (Giving it an
independent default was a real bug for one revision: the selftest kept reporting
the `uniform` numbers — 0.03739 — while training had switched to `logit-normal`,
so the self-test was validating a scheme the pipeline no longer ran. Pass
`--selftest-t-sampling uniform` to reproduce the second row.)

The identity check and the toy MMD are the two measurements that separate a
correct MeanFlow implementation from a broken one; both are reproducible from a
clean checkout with no dataset present.

## Verified runs

### Correctness and timing (RTX 3090, measured)

Everything below was measured on this machine, torch 2.11.0+cu128, RTX 3090
24 GB. Nothing here is an estimate unless it says so.

| | |
|---|---|
| Dataset build | `build_cifar10_dataset.py --data-dir E:\datasets\cifar-10-python --output-dir data` → 50,000 train / 10,000 test, verified by exact count |
| Objective check (every startup) | `r==t` MeanFlow **1.990903** vs plain FM **1.990903** (identical to 1e-9); at-init raw MSE **1.99090** vs `\|\|v_cond\|\|^2` **1.99090** (ratio **1.0000**) |
| `--selftest` (2-D toy) | `r==t` identical to 1e-9; at-init ratio 1.0233; MMD² NFE=1 **0.00536** vs NFE=20 0.00410 against a raw-noise reference of **0.06443** (12x closer than noise) at the default 1500 steps; at 4000 steps, **0.01388** vs 0.00534 against 0.06551 |
| Params | **217,612** at `--dim 64 --depth 2`; **7,570,444** at the `--patch-size 2 --dim 256 --depth 6 --heads 8` default; **1,356,556** at the `--dim 128 --depth 4` fast config |

### Smoke run (not a quality result)

| | |
|---|---|
| Command | `train_meanflow.py --patch-size 2 --dim 64 --depth 2 --num-epochs 1 --max-steps 176 --learning-rate 1e-4 --sample-every 1` |
| Parameters | **217,612**, 176 optimizer steps × batch 256 = 45,056 images (= the full 45k train split) |
| Wall clock | **27.2 s** on an idle GPU (≈**0.155 s/step**, ≈**27 s/epoch** at this size) |
| Train average-velocity MSE | **1.333 → 1.036** (falling; the per-step log is monotone apart from one 0.97 dip) |
| Train diagonal MSE (plain FM) | **1.334 → 0.816** |
| Val average-velocity MSE | **1.0049**; val diagonal **0.7579** |
| Test average-velocity MSE | **1.0072** on the held-out 10k (raw weights) |
| Test instantaneous-velocity MSE | **0.7566** on the held-out 10k (raw weights) |
| NN check | generated mean L2 **17.458** vs real held-out test **9.080** — samples are farther from the training set than real unseen images, i.e. **no memorization** |
| Artifacts | `meanflow_best.pt`, `meanflow_final.pt`, `samples_epoch0001.png` |

**Timing caveat.** An earlier measurement of the identical command reported
**64.4 s**; on an idle GPU it is **27.2 s**, reproduced twice. The 64.4 s figure
was taken while other pipelines were resident on the same RTX 3090. Treat
**0.155 s/step** as the number and the 64.4 s as an upper bound under
contention — the same `mamba2-tinystories`/`3dgs` caveat this repo already
records.
**The `--dim 256 --depth 6` default has now been measured, and the ~30-minute
estimate this section used to carry was wrong by ~20x.** At `--batch-size 64` it
runs **0.867 s/step** (703 steps/epoch), i.e. **~10.2 h** for the documented 60
epochs. At `--batch-size 256` it does not fit the 24 GB card at all:
`nvidia-smi` showed **24,259 MiB / 24,576 MiB** used and WDDM paging, and 20
optimizer steps did not finish in 10 minutes. The 60-epoch default therefore has
**not** been run; the real run below is the documented fast configuration.

**What this run does and does not show.** It shows the objective is sound (both
startup checks pass), that it trains stably for a full epoch with both metrics
falling, and what the step costs. It does **not** show that 1-NFE generation
works, and it must not be presented as such:

- The EMA shadow is **83.9% random init** at 176 steps (`0.999**176`), so every
  sample here is from a barely-trained model. `evaluate_meanflow.py` prints that
  share and warns above 1%; a full run drives it to ~0.
- The NFE sweep's numeric agreement is **NFE=1 vs NFE=50 mean RMS 0.03762** on
  identical latents — small, but *not* evidence of a working one-step model,
  because the samples' pixel std is only **0.315 vs 0.307** where CIFAR-10 in
  `[-1,1]` is ~1.0. A barely-trained network emits a near-constant field, and a
  near-constant field makes one big step and fifty small ones agree
  *trivially*. That is exactly why the evaluator prints the pixel-std control
  next to the agreement number, and why the two must be read together.
- The honest statement is therefore: **the 1-NFE claim is unmeasured on this
  pipeline.** It is measured only on the 2-D toy by `--selftest` (above), where
  it holds. A full CIFAR-10 run is what would settle it.

### Fast-config run — the first real (non-smoke) run

**Measured 2026-09-23 on an idle RTX 3090.** This is the documented fast
configuration (`--dim 128 --depth 4`, 1,356,556 params), **not** the 60-epoch
default — the default is a ~10.2 h run (see the timing caveat above) and has not
been done. This is the run that replaces the "Full run: not yet run" section
this README used to carry.

| | |
|---|---|
| Command | `train_meanflow.py --data-path data/cifar10.npz --dim 128 --depth 4 --num-epochs 20 --batch-size 128 --output-dir runs/meanflow_cifar10_fast` |
| Parameters | **1,356,556** |
| Steps | 352/epoch x 20 = **7,040** optimizer steps (batch 128, 3.2 passes over the 45k train split) |
| Wall clock | **1,258.0 s (21.0 min)**, **0.179 s/step** |
| Train average-velocity MSE | 1.2476 (ep 1) -> **0.6458** (ep 20) |
| Train diagonal / plain-FM MSE | 1.2363 -> **0.2229** |
| Val average-velocity MSE | best **0.6715** (ep 19), 0.6762 at ep 20 |
| Test average-velocity MSE | **0.6705** on the held-out 10k, EMA weights |
| Test instantaneous-velocity MSE | **0.2210** (the `dit-cifar100`-comparable number) |
| NFE agreement | NFE=1 vs NFE=50 mean RMS **0.15897** on identical latents; pixel std **0.1746** (NFE=1) vs **0.2356** (NFE=50) |
| NN check | generated mean L2 **9.613** (min 8.901) vs real held-out test **9.080** (min 7.298) -> no memorization |
| Artifacts | `meanflow_best.pt` (epoch 19), `meanflow_final.pt`, `samples_grid.png` (100 class-conditional 1-NFE samples), `nfe_sweep.png` (the same latents at NFE 1/2/4/10/50), `nearest_neighbours.png`, `samples_epoch0010.png`, `samples_epoch0020.png`, `test_metrics.txt` |

`--batch-size 128` was used rather than the 256 in the fast-config command
above; the batch-256 variant was not timed, and 128 kept the run at 11.1 GiB.

What this run does and does not show:

- **It shows the objective trains and is stable at this size and budget.** The
  instantaneous-velocity MSE falls 1.2363 -> 0.2229 and the average-velocity MSE
  1.2476 -> 0.6458, with the diagonal tracking below the average one throughout —
  as it must, because the average-velocity target carries the `(t-r)·du/dt` term
  the diagonal does not. Both are far below the at-init `||v_cond||² = 1.9909`.
- **One transient excursion, inside warmup.** Epoch 5 logged train u_mse
  **2.4040** and val **5.4564** (the shortened run's peak lr 1.0e-4 had just been
  reached); epoch 6 was back to 1.7696 / 1.1103 and the curve resumed falling.
  The divergence guard did not fire, and an excursion that recovers is not a
  divergence — but it is recorded rather than smoothed over.
- **The 1-NFE claim is still not established on CIFAR-10.** At NFE=1 the samples'
  pixel std is **0.1746** against **~1.0** for real CIFAR-10 in `[-1,1]`, so the
  network is still emitting a near-constant field, and a near-constant field
  makes one big step and fifty small ones agree *trivially* — which is why the
  mean RMS of **0.15897** is not evidence on its own. The 2-D toy `--selftest`
  remains the only place the 1-NFE claim holds.
- **The run is budget-limited, not converged**: val was still falling, best
  0.6715 at epoch 19 against 0.6762 at epoch 20. The 60-epoch default at
  `--dim 256 --depth 6` (~10.2 h measured) or a longer fast-config run is what
  would settle the 1-NFE question.

### Two bugs found and fixed here (the instructive part)

Both were *silent*: each produced output that looked like a result.

1. **The evaluator built its target from the model's own output.** The trainer
   was fixed first; `evaluate_meanflow.py` kept a copy of the old formulation
   (`v = model(z_t, t, t, y)`), so its "training objective" metric read
   **`test average-velocity MSE 0.0000`**. That is not a good score — it is a
   self-referential one that *any* network scores, including an untrained one,
   because with the model's own `v` the residual vanishes for whatever the model
   emits. Corrected to `v = x1 - x0`, the same checkpoint reports **1.0072**
   (and the coordinator measured 1.2536 on an earlier, less-trained checkpoint).
   **The tell is that a near-zero average-velocity MSE is impossible on an
   undertrained model**: with `u ≈ 0` the Jacobian `≈ 0`, the JVP term vanishes,
   and the average-velocity MSE must land on `||v_cond||^2` — equal to the
   instantaneous-velocity MSE, which is the signature to look for.
2. **The new NFE-agreement number indexed the wrong row.** `sweep_images` is
   row-major (one block per NFE, `len(SWEEP_CLASSES)` images each), and reading
   `sweep_images[len(nfe_sweep) - 1]` picked index 4 — the fifth image of the
   **NFE=1** row — instead of the last row. It reported NFE agreement **0.44419**
   where the true value is **0.03762**, a factor of ~12, in the direction that
   makes 1-step sampling look *worse* than it is. Caught by measuring the same
   quantity independently outside the evaluator; the fix is `sweep_images[-n_cols:]`
   and it is asserted by the number now matching.

A third finding, which is a property of the method rather than a bug:

3. **The `1000×` time-embedding scale is unusable for MeanFlow.** Both siblings
   scale the sin/cos time argument by 1000 so continuous `t ∈ [0,1]` sits in
   DDPM's useful frequency band. That is right for an instantaneous-velocity
   model, whose loss never differentiates the network with respect to `t`. It is
   wrong here: the MeanFlow loss contains `(t - r) · d/dt u`, so that factor sits
   *inside* the objective and multiplies the time-derivative the network must
   learn. Measured over one epoch at lr 1e-4 on CIFAR-10:

   | `--time-scale` | raw average-velocity MSE at end of epoch | verdict |
   |---|---|---|
   | 1000.0 (the siblings' value) | **35.09** (from 1.32 — rising) | diverging |
   | 100.0 (this pipeline's default) | **1.014** | stable |
   | 10.0 | 0.821 | stable |
   | 1.0 | 0.812 | stable |

   `--time-scale` is a flag, `100.0` is the default, and the checkpoint records
   it so the evaluator rebuilds the model correctly. Relatedly, the learning rate
   default is **1e-4, not `dit-cifar100`'s 1e-3**: at 3e-4 and 1e-3 the raw
   average-velocity MSE blew up (to ~70 and ~157 within 80 steps) while the
   *loss* stayed small with `--adaptive-weight` — which is why the divergence
   guard watches `u_mse` and not the loss. `--adaptive-weight`'s own loss is a
   bounded ratio (`mse / (mse + 1e-3)` → 1 as the model diverges), so it cannot
   be used to detect this and is not a substitute for the guard.

All three are recorded because each one's failure mode is "reports something
plausible", which is the class of bug that costs the most time to find.

## Files

- `build_cifar10_dataset.py` — stdlib-pickle CIFAR-10 parsing (5 train batches + test, each verified by exact count), saves `data/cifar10.npz` (same contract as `training/cifar10-vqvae` and `training/vit-cifar10`)
- `train_meanflow.py` — `MeanFlowDiT` (patch embed, frozen sincos pos embed, adaLN-Zero blocks, hand-written MHA, final unpatchify, separate `t`/`r` embedders), the MeanFlow objective with `torch.func.jvp` and the stop-gradient target, class embedding + CFG dropout, EMA, flip+crop augmentation, AdamW + warmup/cosine loop, the 1-to-N-step sampler, training-time 1-NFE sample grids
- `evaluate_meanflow.py` — NFE sweep on fixed latents, 1-NFE sample grid, test average- and instantaneous-velocity MSE, nearest-neighbour memorization check, `test_metrics.txt`, EMA share-of-init warning
- `png_utils.py` — shared hand-written zlib RGB PNG writer (no Pillow), copied verbatim from `training/dit-cifar100`
