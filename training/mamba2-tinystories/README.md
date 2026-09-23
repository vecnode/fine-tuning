# mamba2-tinystories

**Mamba-2** ([Dao & Gu, 2024](https://arxiv.org/abs/2405.21060) — the
state-space-duality / SSD architecture) written out **by hand** and trained
**from scratch** on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories),
with a **parameter- and token-matched transformer A/B** as the headline result.

No `mamba-ssm`, no `causal-conv1d`, no `transformers`, no `tokenizers`, no
`timm`/`torchvision`/`datasets`, and no `DataLoader`. The selective state-space
layer, its chunked SSD scan, the **naive sequential scan the chunked one is
numerically asserted against**, the gating, the tied-embedding LM head, the
byte-level tokenizer, the sampling loop, the synthetic associative-recall probe
and the transformer it is compared to are all plain `torch.nn` in
`train_mamba.py` / `evaluate_mamba.py`. torch supplies tensor ops, autograd and
GPU execution — the same role it plays in `training/vit-cifar10` and
`training/rvq-audio-codec`.

This is a `training/` pipeline: an independent `uv` project with its own
`pyproject.toml` (pinned to the CUDA 12.8 torch build) and its own
`.python-version`, no shared root environment.

## Overview

Mamba-2 is a **linear-time sequence model with a recurrent state**, and this
pipeline exists to put it next to attention on the same data at the same size
and ask which one actually wins. It is the repo's first recurrent / state-space
sequence model — `training/vit-cifar10` established the from-scratch transformer,
this is its recurrent counterpart.

Per block (pre-norm + residual, `d_inner = --expand * dim`):

```
u -> LayerNorm
in_proj -> x, z (gate), B, C, dt
x -> causal depthwise conv1d (kernel 4) -> SiLU
dt = softplus(dt + dt_bias)            # per head
A  = -exp(A_log)                       # SCALAR PER HEAD (this is what makes it Mamba-2)
dA = exp(dt * A)                       # (b, l, h)
dB = dt * B                            # (b, l, h, n)
h_t = dA_t * h_{t-1} + dB_t (x) x_t    # h: (b, h, n, d_head)
y_t = C_t . h_t
y -> out_proj(y * SiLU(z))
u = u + y
```

`A` being a **scalar per head** rather than a per-state vector is the whole
difference from Mamba-1: `dA_t` is then a scalar per `(batch, time, head)`, so
the recurrence is a scalar-times-identity decay. That is exactly what allows the
linear recurrence to be re-associated into a chunked, matmul-shaped form (SSD)
instead of a sequential scan, and it is why the intra-chunk term below looks
like masked attention.

Two scans are implemented, and one asserts the other:

- `mamba2_ssd` — the **chunked** form that trains. A chunk of `Q` timesteps is
  solved in closed form: the intra-chunk contribution is a masked, decay-
  weighted quadratic `(C_j · B_i)` term for `i <= j`, and the inter-chunk
  contribution is a **sequential pass over chunks** (a loop over `n_chunks`,
  not over timesteps) carrying one `(h, n, d_head)` state.
- `mamba2_scan_reference` — the naive **per-timestep** recurrence, transcribed
  straight from the four equations. Far too slow to train, and that is the
  point: it is the oracle, not a second implementation to maintain.

`--selftest` compares the two over a sweep of chunk sizes, sequence lengths
(including ones that need padding) and dtypes, prints the measured maximum error
as both absolute and scale-relative, and **refuses to train** if fp32 exceeds
1e-3. It also runs once at startup by default (`--no-selftest` to skip).

## Why this belongs here

`training/` has a from-scratch transformer (`vit-cifar10`), and the obvious next
question is what the *other* family of sequence models does. Mamba-2 is the one
worth writing: it is the architecture that made linear-time sequence modelling
credible, its SSD form is a genuinely different computation from attention
(associative scan vs. quadratic addressing), and — unlike a plain RNN — its
recurrence can be written as matmuls, so a hand-written version is actually
trainable rather than a curiosity.

The A/B is not decoration. `training/librispeech-speaker-id` is this repo's
cautionary tale: its ECAPA-vs-x-vector comparison **inverted** the expected
answer, because the metric that selected the checkpoint was not the metric that
mattered. A loss curve is not a comparison. So here the two legs are matched on
**parameters** (the transformer's MLP width is solved analytically to hit the
Mamba-2 leg's count, and both counts and the residual mismatch are printed),
**tokens** (same `seq_len`, batch, step count) and **data order** (`--data-seed`
is deliberately independent of `--seed`, so both legs see identical story
windows in identical order). What is left is the architecture.

## Data

`E:\datasets\TinyStories\` (or wherever `--data-dir` points), from
[roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories):
four `.txt` files, v1 and v2, train and valid, stories separated by the literal
13-byte `<|endoftext|>` on its own line.

`build_tinystories_dataset.py` verifies the canonical counts and byte sizes and
**refuses to build on a mismatch** — the same guardrail as
`build_ljspeech_dataset.py`'s 13,100-wav check and `build_imdb_dataset.py`'s
12,500-file check. It writes a **memmapped** `data/tinystories_train.u16`
(uint16 token ids) plus a small `data/tinystories_index.npz`, following
`training/rvq-audio-codec` and `training/librispeech-speaker-id`: 1.92 GB of text
becomes 3.89 GB of uint16, which is not something to hold in RAM, and it is
certainly not an `.npz`.

### The tokenizer is the byte-level identity

There is deliberately **no pretrained tokenizer** anywhere in this pipeline. The
tokenizer is: token id **is** the byte value, vocabulary is exactly the 256 byte
values, and the `<|endoftext|>` separators stay in the stream as their literal
13 bytes rather than being folded into a 257th "document boundary" id.

That choice has a property worth stating explicitly, because it is what makes
the A/B clean: **one token is one byte**, so the model's cross-entropy in
nats/token *is* its cross-entropy in nats/byte, and

```
bits-per-byte == bits-per-token == loss / ln(2)
```

with no fertility factor, no "tokens per word" correction and no
tokenizer-specific fudge. A BPE would compress better per token but would make
the bits-per-byte conversion depend on a learned merge table this repo would then
also have to hand-write and justify — and the comparison would be between two
tokenizers as much as between two architectures.

### What the canonical counts actually are

The published counts (2,119,718 train / 21,989 valid for v1) are
**`<|endoftext|>` separator counts**, not non-empty-story counts. This builder
was written the wrong way round first — it assumed `stories = separators + 1`
and predicted 2,119,719 against the canonical 2,119,718 — and the guardrail
**refused to build**, which is how the distinction was established rather than
guessed. The fix was to assert the quantity that is verifiable and matches, not
to widen the tolerance until the number agreed.

Measured on this drop, and printed by the builder as a "Count accounting
(the reproducibility contract)" block:

| file | bytes | separators | spans | empty spans | stories |
|---|---|---|---|---|---|
| `TinyStories-train.txt` | 1,924,281,556 | 2,119,718 | 2,119,719 | 230 | 2,119,489 |
| `TinyStories-valid.txt` | 19,447,282 | 21,989 | 21,990 | 0 | 21,990 |

- **spans = separators + 1** because neither file opens nor closes with a
  separator (asserted during the scan, not assumed), and that structural fact is
  checked so a file that gained a leading/trailing separator fails the
  *structure* check instead of silently shifting every offset.
- **empty spans** come from runs of consecutive separators; the 230 of them in
  train are dropped from the index. Nothing else is dropped — there is no
  minimum-length filter. The shortest surviving entry is a genuine 24-byte
  story, `'Once upon a time, there\n'` (min 24 / max 5,496 / mean 893 bytes).
- index entries: **2,141,479** = 2,119,489 train + 21,990 valid.
- All of this is stored in the index itself (`train_separators`,
  `valid_separators`, `train_spans`, `train_stories`, `empty_spans_dropped`, …)
  so it is auditable without re-scanning 2 GB of text.

Train and valid stories live in the **same** memmap (valid follows train,
separated by one real `<|endoftext|>` so the last train story and the first
valid story cannot run together); `split` says which is which. One mmap to open,
one index to read. Val comes entirely from the valid file; no slice of train is
held out, so the reported validation number is on stories the model never saw in
any form.

**Measured after the full v1 build:** 1,943,728,852 tokens (3.89 GB),
1,893,412,695 train / 19,127,766 val tokens. `--max-stories` /
`--max-val-stories` truncate the *output* for a smoke build — the canonical
count and byte-size checks always run over the **whole** file, so a smoke build
cannot mask a bad download.

## Commands

```sh
# 1. build the memmapped corpus (verifies counts, refuses on mismatch)
uv run --directory training/mamba2-tinystories python build_tinystories_dataset.py --data-dir "E:\datasets\TinyStories" --version v1 --output-dir data

# 2. the correctness guardrail, standalone - no data, no training
uv run --directory training/mamba2-tinystories python train_mamba.py --selftest

# 3. train (mamba2 is the default --arch)
uv run --directory training/mamba2-tinystories python train_mamba.py --data-dir data --arch mamba2 --dim 256 --depth 8 --seq-len 512 --batch-size 64 --num-epochs 8 --steps-per-epoch 138 --output-dir runs/mamba2_tinystories

# 3b. the matched A/B leg (same seed/data-seed => identical tokens, same order)
uv run --directory training/mamba2-tinystories python train_mamba.py --data-dir data --arch transformer --dim 256 --depth 8 --seq-len 512 --batch-size 64 --num-epochs 8 --steps-per-epoch 138 --output-dir runs/transformer_tinystories

# 4. evaluate one checkpoint, plus the A/B table and the recall probe
uv run --directory training/mamba2-tinystories python evaluate_mamba.py --data-dir data --checkpoint-path runs/mamba2_tinystories/mamba2_best.pt --ab-checkpoint-path runs/transformer_tinystories/transformer_best.pt --output-dir runs/mamba2_tinystories
```

`train_mamba.py` prints the corpus, the model config and parameter count, the
parameter match against the other leg, the token budget **and what fraction of
one pass over the train split it represents**, then logs per epoch (train loss,
val loss, val perplexity, val bits-per-byte) and saves the best-val checkpoint.
A TinyStories "epoch" at batch 64 × 512 tokens is ~57,800 optimizer steps, so a
10–30 minute run is a few percent of one pass — which is why the run is
specified in steps, and why the log says what fraction it is.

`evaluate_mamba.py` writes `eval_metrics.txt` and `samples.txt`, and reports the
matched A/B table, a length-extrapolation table and the recall probe.

## Design decisions

### The two scans, and why the assertion is the point

A fast approximate scan that silently disagrees with the equation it claims to
implement is the classic way an SSM implementation is wrong. The way to catch it
is to assert agreement, not to assume it — so the naive recurrence is part of the
shipped code and the chunked form is checked against it on every run.

That guardrail earned its keep immediately. It caught, in order:

1. The causal mask built **transposed** (`idx.view(1,Q) >= idx.view(Q,1)` gives
   `i >= j`, the anti-causal mask).
2. The self-test **splatted its input list** into
   `mamba2_ssd(x, dt, A, B, C, chunk)`, silently swapping `A`/`B`/`C`.
3. The scan's output accumulator was **hardcoded to float32**, so every fp64
   call was truncated to fp32 on the way out. This is the interesting one: the
   symptom was that the fp64 error was *identical across four different decay
   regimes and present even for a single chunk*, which cannot be accumulation or
   conditioning — the regime-independence is what identified it as a dtype bug
   rather than rounding.

After the fix, the numbers the self-test prints (and refuses to train on if fp32
exceeds 1e-3):

| dtype | forward max abs | forward relative | input-grad max abs | input-grad relative |
|---|---|---|---|---|
| float32 | 4.349e-04 | 3.797e-06 | 8.008e-02 | 3.043e-06 |
| float64 | 7.532e-13 | 6.576e-15 | 8.413e-11 | 3.706e-15 |
| bfloat16 | 6.250e-02 | 5.459e-04 | (not asserted) | — |

The **fp64 column is the real evidence**: at 6.6e-15 relative the two
algorithms are algebraically identical, so the fp32 residual is reassociation
rounding, not a different computation. The absolute fp32 gradient figure
(8.008e-02) looks alarming and is meaningless on its own — the gradient's own
scale is 2.6e+04, so it is 3.0e-06 relative, which is why the self-test prints
both.

### Everything else, and why

- **No positional embedding in the Mamba-2 leg.** Position is carried implicitly
  by the recurrence. The transformer leg has learned absolute embeddings, and
  that asymmetry is part of what the length-extrapolation table measures.
- **`A_log` and `dt_bias` are excluded from weight decay.** Decaying a bias
  toward zero is not a regularizer, and decaying `A_log` toward zero would drive
  `exp(A_log)` to 1 and quietly overwrite the decay-rate initialization.
- **`dt_bias` is initialized as `softplus_inverse(uniform(1e-3, 1e-1))`, and
  `A_log` as `log(uniform(1, 16))`** (so `A = -exp(A_log)` in `[-16, -1]` per
  head). The timescales start spread over two decades instead of at one value,
  so the model begins with a mix of fast and slow channels.
- **Residual output projections are scaled by `1/sqrt(2*depth)`** (GPT-2's
  rule), which is what keeps an 8–10 layer pre-norm net from accumulating
  variance down the residual stream. `--residual-scale 0` is the A/B.
- **Per-*step* linear warmup then cosine**, not per-epoch: a 10-minute budget is
  far shorter than an epoch, so an epoch-granular schedule would never finish its
  warmup. Warmup from scratch is the part `vit-cifar10` already established is
  required; the cosine tail is the shape the rest of `training/` uses.
- **The SSD scan always runs at fp32 or wider**, even under `--bf16`. `cumsum`
  over bf16 loses the low bits the decay exponentials depend on, and the whole
  point of this pipeline is that the scan is trustworthy. `--bf16` is off by
  default; TF32 is left off too, deliberately, so the fp32 self-test number
  means what it says.
- **EMA is off by default** (`--use-ema 0`), and the trainer prints the share of
  random init the shadow would still carry. This applies
  `training/rvq-audio-codec`'s measured finding directly: at 0.999 decay over
  2,000 steps the shadow is still 13% initialization, and an EMA only becomes
  the better weights once the live weights have stopped moving — which a
  10-minute run never reaches.
- **No `DataLoader`.** Story-aligned windows are gathered by plain numpy
  indexing into the memmap. Every training window starts at a *story* start
  (the standard TinyStories recipe) and may run past the end of its story into
  the next one — the separators are in the stream precisely so the model learns
  where a story ends.
- **Validation batches are rebuilt from a fixed seed on every call**, so the val
  loss is comparable across epochs. A fresh random draw each epoch would make
  "best checkpoint" partly a lottery.
- **Parameter matching is solved, not searched.** The transformer's parameter
  count is linear in its MLP width, so
  `mlp_hidden = (target - fixed) / (depth * (2*dim + 1))` lands on the Mamba-2
  count directly; the trainer prints both counts and the residual mismatch.
- **Sampling re-runs the full forward pass per token** — no KV cache, no
  recurrent state cache. At a few hundred tokens per sample that is cheap, and
  it avoids a second, subtly different inference path that nothing would check
  against the training path.

### Evaluation

- **Held-out perplexity and bits-per-byte** on the validation stories, at a
  constant token budget across context lengths (a fixed batch at 4× the context
  is 4× the memory and is how an extrapolation table becomes an OOM error).
- **Hand-written sampling** (temperature + top-k) to `samples.txt`, prompt
  echoed so where the model starts is visible.
- **Length extrapolation**: the same held-out stories at several context
  lengths. The transformer's learned absolute positional embeddings are
  **linearly interpolated** past its trained length (the standard position-
  interpolation fix), stated rather than hidden — without it the transformer
  would fail for a reason that says nothing about attention.
- **A multi-query associative-recall (MQAR) probe**, generated in code and never
  downloaded: sequences of key/value bindings followed by shuffled queries, with
  labels exact by construction and chance = 1/512. A TinyStories checkpoint
  cannot do this task — it has never seen a key/value binding — so the probe
  **trains its own small model of each architecture from scratch at matched
  parameters** and reports accuracy against sequence length. That is what a
  probe is for.
- **Deliberately no pretrained judge model.** No generative-perplexity scorer,
  no GPT-2 comparison, no BERTScore: each needs a pretrained LM, the same rule
  that keeps FID out of `training/flow-matching-mnist` and ViSQOL out of
  `training/rvq-audio-codec`. A from-scratch pipeline is judged by held-out loss
  on its own data, by samples a human reads, and by a synthetic task with exact
  labels.

### Known limitation: the hand-written scan is not fast

The chunked SSD here is pure PyTorch with a **Python loop over chunks**. It is
fast enough to train front-to-back on a 3090, but it is not a fused CUDA kernel
and it does not beat cuDNN attention at short sequence lengths — measured, not
assumed, and reported in "Verified runs" below. That is the honest cost of the
no-`mamba-ssm` rule this repo is built on, and it is the main reason the
10-minute config is a *small* model.

## Verified runs (RTX 3090)

Everything in this section is **measured** unless a line explicitly says
"extrapolated". Nothing here is a claim about what TinyStories-33M-class quality
looks like: a 10-minute run is a few percent of one pass over the corpus, and the
honest expectation is grammatical but weakly coherent text at best.

### 1. Dataset build — measured, run twice, byte-identical

`build_tinystories_dataset.py --data-dir E:\datasets\TinyStories --version v1
--output-dir data`, run twice: identical token counts and identical story
counts both times.

- Count guardrail: 2,119,718 / 21,989 separators, verified against the canonical
  counts; byte sizes 1,924,281,556 / 19,447,282 verified as well.
- Output: **1,943,728,852 uint16 tokens, 3.89 GB**, in
  `data/tinystories_train.u16`; 1,893,412,695 train + 19,127,766 val tokens.
- Index: **2,141,479 entries** (2,119,489 train + 21,990 valid), 230 empty
  train spans dropped, 0 in valid.
- Story lengths: mean 893, min 24, max 5,496 bytes.
- The corpus is never held in RAM: one 64 MiB streaming scan pass, then a
  chunked widening write into a `np.memmap`.

### 2. Scan self-test — measured

`uv run --directory training/mamba2-tinystories python train_mamba.py --selftest`
(a standalone flag: it runs and exits before any data is loaded or any training
starts). fp32 max abs error **4.349e-04** < 1e-3 → **PASS**, at 3.797e-06
relative; fp64 6.576e-15 relative. Full table and interpretation above.

### 3. Smoke A/B — measured, and it is a *smoke* A/B, not a finding

300 optimizer steps, `--dim 128 --depth 4 --seq-len 256 --batch-size 32`,
2,457,600 tokens (**0.13% of one pass** over the train split), fixed seeds,
identical `--data-seed` for both legs so they saw the same windows in the same
order.

| leg | params | Δ vs mamba2 | wall | s/step | val loss (ep1 → ep6) | val ppl | val bits/byte | train loss (ep6) |
|---|---|---|---|---|---|---|---|---|
| mamba2 | 500,000 | — | 35 s | 0.116 | 3.5652 → **1.9208** | 35.35 → 6.83 | 5.1434 → 2.7711 | 1.9577 |
| transformer | 497,024 | −2,976 (−0.595%) | 16 s | 0.052 | 3.2335 → 2.1656 | 25.37 → 8.72 | 4.6649 → 3.1243 | 2.1842 |

**Lower is better, so at this budget mamba2 won by 0.245 nats** (1.9208 vs
2.1656), while the transformer was **2.2× faster per step**. Both are far below
`ln(256) = 5.545` (the uniform-prediction level), so both genuinely learned, and
neither shows instability or a diverging gradient.

Both legs have **val below train** (1.9208 < 1.9577 and 2.1656 < 2.1842), which
is worth one sentence rather than a paragraph: the train figure is the *average
over the whole epoch*, including the early high-loss steps, while the val figure
is measured once at the epoch end — and the loss is still falling, so
val < train is the expected artifact of a falling curve sampled at two different
points. It says nothing about generalization here.

**This is not a finding and must not be read as one.** 300 optimizer steps at
~0.5M params and 2.46M tokens cannot separate two architecture families; it
cannot distinguish "Mamba-2 is better" from "Mamba-2 is better at this step
count, this LR schedule and this warmup length, at 256-token contexts", which is
exactly the regime where attention is strongest. `training/librispeech-speaker-id`
is the precedent for this caution: its ECAPA-vs-x-vector A/B produced *opposite*
answers on two different held-out splits. **The comparison is unmeasured at the
target 10/30-minute budget**, and the numbers that would carry the claim are the
ones from that budget — not these. What this run does establish is that the A/B
plumbing is genuinely matched (parameters to 0.6%, tokens and data order exactly)
and that the comparison is real rather than nominal.

Samples at 300 steps are word-like gibberish — English word shapes and
sentence-ish punctuation, no coherent story. Full text in
`runs/smoke_mamba2/samples_best.txt` and
`runs/smoke_transformer/samples_best.txt`.

Parameter counts here are `sum(model.parameters())`, which counts the **tied**
token-embedding/LM-head weight once. Note that the checkpoint's `state_dict`
stores it under both `embed.weight` and `lm_head.weight`, so summing *state-dict*
entries gives 532,768 / 529,792 — the same tensors, counted twice. 500,000 and
497,024 are the real counts.

### 3b. The documented 10-minute config, run to completion

Both legs of the **Commands** config were run to completion on an **idle** RTX
3090 — this is the run the §4 extrapolations existed to be replaced by:

```sh
uv run --directory training/mamba2-tinystories python train_mamba.py --data-dir data \
    --arch <mamba2|transformer> --dim 256 --depth 8 --seq-len 512 \
    --batch-size 64 --num-epochs 8 --steps-per-epoch 138 --output-dir runs/<leg>_tinystories
```

| leg | params | wall | s/step | best val loss | val ppl | val bits/byte |
|---|---|---|---|---|---|---|
| mamba2 | 3,515,008 | **379 s** (6.3 min) | **0.343** | **0.8004** | **2.23** | **1.1547** |
| transformer | 3,527,488 (+0.355%) | **235 s** (3.9 min) | **0.213** | 1.0053 | 2.73 | 1.4503 |

1,104 optimizer steps x 32,768 tokens = 36,175,872 tokens = **1.91% of one pass**
over the train split (57,782 steps at this batch size — the log says so). The
fp32 scan self-test passed before each leg with the same numbers as §2
(4.349e-04 abs / 3.797e-06 relative).

Both legs are far below the uniform-prediction level `ln(256) = 5.545`. mamba2
finished **0.205 nats better** at this budget while the transformer was **1.6x
faster per step** — the same direction as the §3 smoke A/B. It is still **not a
finding**: 1.91% of one pass cannot separate two architecture families, for the
reasons §3 sets out. What has changed is that the documented command is now a
completed run with a **measured** wall clock (6.3 / 3.9 min, not the ~10 min the
contended s/step implied), and that both legs now have real samples and a full
evaluator pass behind them.

`evaluate_mamba.py` (`--checkpoint-path runs/mamba2_tinystories/mamba2_best.pt
--ab-checkpoint-path runs/transformer_tinystories/transformer_best.pt`) produced:

| arch | params | step | val loss | ppl | bits/byte |
|---|---|---|---|---|---|
| mamba2 | 3,515,008 | 1104 | **0.8197** | **2.27** | **1.1825** |
| transformer | 3,527,488 | 1104 | 1.0002 | 2.72 | 1.4431 |

The evaluator's val loss differs slightly from the trainer's epoch-end best
(0.8004 / 1.0053) because it re-scores the checkpoint with its own fixed batch
construction; both numbers are the model's own held-out cross-entropy on the
21,990 valid stories, and neither is a pretrained-judge score.

**Length extrapolation** (constant 8,192-token budget per cell, cross-entropy
per token, both trained at L=512):

| arch | L=256 | L=512 | L=1024 | L=2048 |
|---|---|---|---|---|
| mamba2 | **0.6871** | **0.8197** | **0.9078** | **0.8539** |
| transformer | 0.8849 | 1.0002 | 1.6273 | 2.4854 |

This is the one place the two legs separate beyond the headline loss, and it is
worth stating precisely: the transformer's learned absolute positional
embeddings degrade hard past its training length (1.63 nats at L=1024, 2.49 at
L=2048 — the evaluator states that they are linearly interpolated), while
mamba2's recurrence stays roughly flat out to 2048. **That is a property of this
checkpoint outside its training regime, not a general claim about the two
architectures**, and the transformer leg deliberately has no RoPE/ALiBi, so it
was not given a fair shot at extrapolation.

**The MQAR recall probe is a negative result for both legs**, reported as it
came out:

| arch | params | acc@256 | acc@512 | acc@1024 |
|---|---|---|---|---|
| mamba2 | 598,304 | 0.001 | 0.000 | 0.002 |
| transformer | 595,328 | 0.003 | 0.001 | 0.003 |

chance = 0.0020 (1/512), trained from scratch on the synthetic task for 1,500
steps. Neither architecture solves associative recall at that budget. It is
recorded because "both at chance" is the honest outcome, not because it
separates the legs.

**Samples** (`runs/mamba2_tinystories/samples_best.txt` and `samples.txt`:
temperature 0.8, top-k 40, 200 new tokens, 8 prompts) are grammatical
TinyStories-shaped English that drifts within a sentence or two, e.g. from the
best checkpoint:

> Once upon a time, there was a little girl named Lily. She loved to explore the
> world around her barn. One day, Lily went to her mommy and daddy she had a boat.
> She took out shirt and the same playing out of the thing

and, on a held-out valid story's opening 64 bytes, a continuation in the right
register that stops making sense:

> Once upon a time, there was a group of animals who lived in the forest. The top
> was owned in the miller on a human who ares. One day, they went to the grass and
> test.

That is what 1.91% of one pass buys. It is **not** a coherent-story claim, and
the 300-step §3 samples are visibly worse than these, which is the only
comparison between the two budgets worth making.

### 4. Documented configs — throughput measured, wall clock extrapolated

**The small config has now been run to completion (§3b: 0.343 s/step mamba2,
0.213 s/step transformer on an idle GPU).** The table below is kept because it
was measured **under contention**, and the two agree in ordering while the
contended figures are 1.6-2.4x slower per step. The larger `--dim 512` config is
still **not run to completion**; its s/step was measured (each config timed
twice, at a short and a longer step count) and every wall-clock figure for it is
arithmetic from those timings and is labelled as extrapolation.

**These timings were taken on a shared GPU.** `nvidia-smi` showed sibling
pipelines (`meanflow-cifar10`, `3dgs-nerf-synthetic`) resident on the same RTX
3090 for part of the measurement window (GPU utilisation swung between 19% and
99% *during* a single 55-step run). Wall-clock s/step on a contended device is
therefore **pessimistic and noisy**, and the ranges below reflect that rather
than a clean measurement. The throughput fields are now written into every
checkpoint (`sec_per_step`, `tokens_per_second`, `wall_seconds`) so the rate
behind any wall-clock claim is auditable after the fact.

| config | params | batch × seq | measured s/step | token rate | ~10 min = | ~30 min = |
|---|---|---|---|---|---|---|
| `--dim 256 --depth 8 --seq-len 512` (mamba2) | **3,515,008** | 64 × 512 | 0.53 (12 steps) / 0.81 (55 steps) | 40–62k tok/s | ~740–1,120 steps | ~2,200–3,400 steps |
| same shape, transformer leg | **3,527,488** (+0.355%) | 64 × 512 | 0.41 (12 steps) / 0.53 (55 steps) | 62–80k tok/s | ~1,130–1,460 steps | ~3,400–4,400 steps |
| `--dim 512 --depth 10 --seq-len 1024` (mamba2) | **16,659,776** | 16 × 1024 | 1.17 (8 steps) / 1.25 (25 steps) | ~13k tok/s | ~480 steps | ~1,440 steps |

Three honest corrections to the brief's sizing, all measured:

- **The `--dim 256 --depth 8` config is ~3.5M params, not ~4M** (3,515,008).
- **`--dim 512 --depth 12` is not ~15M params.** Measured: `--dim 512 --depth 10`
  is **16,659,776**. The literal `--depth 12` is ~19–20M (still comfortable on
  24 GB, but a different model); `--expand 1` at that shape is ~10.5M.
- **A literal 2,000-step "10-minute" run is not 10 minutes.** At the measured
  rates, 2,000 steps is ~17.6–27 min for mamba2 and ~13.7–17.6 min for the
  transformer. The command in **Commands** uses **1,104 steps**
  (`--num-epochs 8 --steps-per-epoch 138`), which is ~10 min at the fast end of
  the measured range and ~15 min at the slow (contended) end.
- **The 30-minute config is the worse use of a fixed time budget**, not the
  better one: 16,384 tokens/step at ~1.2 s/step is ~13k tokens/s against the
  small config's ~40–62k, so ~30 minutes buys it ~24M tokens — *fewer than the
  small config reaches in 10*. Raising its batch is the obvious fix if that
  config is ever run for real; batch 16 was what fit comfortably alongside the
  other jobs on the device.

Also measured while timing (partial runs, **not** results): the 10-min config
reached val 2.8257 in 55 steps (transformer leg 2.5853), the 30-min config
val 2.9914 in 25 steps, and the same 10-min config reached val 1.3533 at 200
steps. All are far too short to be quoted as outcomes; they are here only so the
"these probes are undertrained" claim has numbers behind it.

### 5. Degenerate samples, and a GPU-contention failure — reported, not hidden

#### 5a. The throughput probes wrote degenerate checkpoints, and why

The first throughput probe of the 10-minute config ran **12 optimizer steps** and
produced `Once upon a timeeeeeeeeeeeeIIIIII...` — a single byte repeated to the
token cap. The 30-minute probe ran **8 steps** and did the same. Neither is a
training run and neither may be quoted as one.

This was investigated rather than left as a curiosity, because "the
longest-configured job produced the least coherent text" is exactly the kind of
number that gets quoted later. It is **undertraining — not instability, and not
a checkpoint-selection artifact**:

- **Step count, directly.** 12 and 8 optimizer steps. Val loss 5.4284 against
  the uniform-prediction level `ln(256) = 5.545`: the model had learned almost
  nothing.
- **Not a selection artifact.** `mamba2_best.pt` and `mamba2_final.pt` in both
  probe directories were **the same step**, and re-sampling both at matched
  settings gave byte-identical output. With one epoch the only evaluation *was*
  the final step, so best == final by construction.
- **Not instability.** Monotone loss decrease in both (5.8793 → 5.4681 and
  9.9185 → 8.2425) with gradient norms ~3.2 and ~7.6 before clipping, and the
  LR warmup was 5 of 12 and 4 of 8 steps — these models were still *inside
  warmup*.
- **The 24-token cap was not the cause.** Re-sampled at the smoke runs' own
  settings (120 new tokens, temperature 0.8, top-k 40, the same prompt), the
  12-step model still collapsed to a repeated byte. Like-for-like comparison,
  real difference.

**The decisive evidence is the same config trained further.** Same prompt, same
seed, same 120-token budget, sampled from checkpoints at increasing step counts
(`runs/probe_10min_400steps/` is the 10-minute config trained for 400 steps, and
the timing directories were later re-written by the longer timing runs, so the
numbers below are the ones currently on disk):

| steps | config | val loss | continuation of `Once upon a time` (120 tokens) |
|---|---|---|---|
| 12 | dim 256 / d 8 | 5.4284 | `Once upon a timeeeeeeeeeeeeIIIIIIIIIIIII...` (byte collapse) |
| 25 | dim 512 / d 10 | 2.9914 | `Once upon a time in pue hinhe l a t l ow  en inuf gao.iter a loge te orl e...` |
| 55 | dim 256 / d 8 | 2.8257 | `Once upon a time irre wohind alhe toled hine iduf gey. tto a loge thilrl e tootead...` |
| 100 | dim 256 / d 8 | 2.0354 | `Once upon a time pxe a hay wocted the pre mn the fucl bas.. be the dalud a to tike...` |
| 200 | dim 256 / d 8 | **1.3533** | `Once upon a time, there with her make owrien in friends. She loved to ran fur the palause with her mom was they had she kite. He playing` |

The collapse is a step-count artifact, full stop: at 25 steps the output is
already word-shaped, and by 200 steps it has clauses, punctuation and dialogue.
Note the 200-step checkpoint (val 1.3533) is the best model in this whole set
and it is a *partial* run — the config was never broken, it was never trained.

#### 5b. The 400-step probe crashed — because the GPU is shared

The 400-step probe died at ~step 200 with

```
RuntimeError: CUDA error: CUBLAS_STATUS_INTERNAL_ERROR when calling `cublasSgemm(...)`
```

This is **not** a numerical instability in this pipeline, and the evidence is
direct: `nvidia-smi` showed two *other* training jobs from sibling pipelines
(`training/meanflow-cifar10/train_meanflow.py` and
`training/3dgs-nerf-synthetic/train_3dgs.py`) resident on the same RTX 3090 at
the same time, holding ~11 GB of the 24 GB between them. The 400-step probe's
own throughput drifted from 3.15 it/s down to 1.61 it/s across the run — a
signature of contention, not of the model. cuBLAS raises
`CUBLAS_STATUS_INTERNAL_ERROR` when an allocation inside the library fails, which
is what sharing the device produces.

**Consequence for every timing number on this page: they are wall-clock
measurements taken on a contended GPU and are therefore pessimistic and noisy.**
A clean measurement needs an idle device. The 400-step probe's results up to the
crash are still valid (val 1.3533 at step 200, samples above) — the failure was
in the environment, not the run.

### 6. Evaluator: A/B table, length extrapolation, recall probe — measured

**This section is the evaluator run on the 300-step smoke checkpoints. The same
evaluator was also run on the documented-budget checkpoints — see §3b, which is
the version of these tables that belongs to a real run (mamba2 0.8197 vs
transformer 1.0002 at step 1104, and the same MQAR-at-chance result).**

`evaluate_mamba.py` was run on the two smoke checkpoints with both legs, a
65,536-token validation budget and the MQAR probe. It writes
`runs/smoke_mamba2/eval_metrics.txt` (the tables below) and `samples.txt`.
Re-running at this larger budget reproduces the trainer's own val losses
**exactly** (1.9208 / 2.1656), which is a useful cross-check that the evaluator
rebuilds each model faithfully from the config stored in its checkpoint rather
than from CLI flags.

**Matched A/B** (identical parameters, steps, tokens, data order):

| arch | params | val loss | perplexity | bits/byte |
|---|---|---|---|---|
| mamba2 | 500,000 | **1.9208** | **6.83** | **2.7711** |
| transformer | 497,024 (−0.60%) | 2.1656 | 8.72 | 3.1243 |

mamba2 ahead by 0.2448 nats — subject to the smoke-A/B caveat in section 3.

**Length extrapolation**, constant 65,536-token budget per cell, trained at
L=256 (`*`):

| arch | L=128 | L=256 * | L=512 | L=1024 | degradation 256 → 1024 |
|---|---|---|---|---|---|
| mamba2 | 1.7560 | **1.9208** | 2.0342 | **2.0906** | +0.170 |
| transformer | 1.9436 | 2.1656 | 2.3529 | 2.4197 | +0.254 |

mamba2 is lower at **every** length and degrades more slowly, which is the
direction the architecture would predict. Two caveats keep this from being a
claim: the transformer is handicapped here by its learned absolute positional
embeddings being linearly interpolated past L=256 (stated in the output file,
not hidden — but still a handicap the Mamba-2 leg does not have, since it has no
positional embedding at all), and **both** legs degrade with length. Neither
extrapolates cleanly, and at a 300-step training budget this is a shape, not a
result.

**MQAR probe** — generated in code, 512 keys / 512 values, 8 queries, chance
1/512 = 0.0020, trained from scratch at matched parameters:

| arch | params | acc@256 | acc@512 | acc@1024 |
|---|---|---|---|---|
| mamba2 | 598,304 | 0.003 | 0.003 | 0.001 |
| transformer | 595,328 | 0.003 | 0.003 | 0.001 |

**The probe did not learn the task, so it currently discriminates nothing, and
that is reported rather than dressed up.** The training loss did fall from
`ln(1024) = 6.93` to ≈6.23, so the models learned the marginal value
distribution — but accuracy stayed at chance across 2,000 steps and 4,000 steps
(64,000 sequences at batch 32), for both architectures. MQAR at this difficulty
(120 bindings per sequence, answers ~240 tokens away from their keys, a 0.6M-param
4-layer model, and a loss computed on only 8 of 256 positions) needs a
substantially larger budget than a smoke run can give it. The probe is wired,
its data generation is correct by construction, and it reports honestly; it is
simply not yet an experiment that answers anything. Raising `--mqar-steps` by an
order of magnitude, or shrinking the key space so the task is learnable at this
model size, is the next step if this is to become evidence.

The length-extrapolation table is therefore the honest place to look for what a
recurrent state buys over attention here — and, at this budget, what it shows is
a consistent but small advantage that is not yet separable from noise.

## Files

- `build_tinystories_dataset.py` — canonical-count guardrail, byte-level
  tokenizer, streaming memmap writer, audited index
- `train_mamba.py` — the Mamba-2 layer, the chunked SSD scan, the naive
  reference scan and the `--selftest` assertion between them, the matched-
  parameter transformer A/B, and the training loop
- `evaluate_mamba.py` — held-out perplexity / bits-per-byte, sampling, length
  extrapolation, the MQAR probe, the matched A/B table
- `uv_setup.bat` — one-time local `uv` environment + CUDA torch check
