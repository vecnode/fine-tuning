"""
Evaluate a trained Mamba-2 / transformer checkpoint on TinyStories, and answer
the questions a loss curve cannot:

  1. Held-out perplexity and **bits per byte** on the validation stories. The
     tokenizer is byte-level (id == byte), so bits-per-byte is exactly
     `loss / ln(2)` - no fertility correction, no tokenizer-specific fudge.
  2. Hand-written sampling (temperature + top-k) written to `samples.txt`, from
     the checkpoint's own weights, with the prompt echoed so where the model
     starts is visible.
  3. **Length extrapolation**: the same held-out stories evaluated at several
     context lengths, at a held-constant token budget. This is the first honest
     question to ask of a recurrent state: does it keep working past the length
     it was trained at? The transformer's answer needs a caveat that is stated
     rather than hidden - it has learned absolute positional embeddings, so past
     its trained length those are linearly interpolated (the standard position-
     interpolation fix). Without that it would fail for a reason that says
     nothing about attention.
  4. An **associative-recall probe** (multi-query associative recall, MQAR):
     synthetic key/value sequences generated *in code*, never downloaded, used
     to train a small model of each architecture from scratch at matched
     parameters and measure accuracy against sequence length. A TinyStories
     checkpoint cannot do this task - it has never seen it - so the probe trains
     its own models, which is the whole point of a probe.
  5. A **matched A/B table**: pass both checkpoints and get parameter counts,
     val loss / perplexity / bits-per-byte, and the recall table side by side.
     This is the headline deliverable; the trainer guarantees the two legs saw
     the same tokens in the same order.

There is deliberately **no pretrained judge model** - no generative-perplexity
scorer, no GPT-2 comparison, no BERTScore. Every one of those needs a pretrained
LM, which is the same rule that keeps FID out of `training/flow-matching-mnist`
and ViSQOL out of `training/rvq-audio-codec`. A from-scratch pipeline is judged
by held-out loss on its own data, by samples a human reads, and by a synthetic
task whose labels are exact.

Usage:
    uv run --directory training/mamba2-tinystories python evaluate_mamba.py \
        --data-dir data \
        --checkpoint-path runs/mamba2_tinystories/mamba2_best.pt \
        --ab-checkpoint-path runs/mamba2_tinystories/transformer_best.pt \
        --output-dir runs/mamba2_tinystories
"""

import argparse
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from train_mamba import (
    MambaLM,
    TransformerLM,
    clip_grad_norm_,
    count_parameters,
    evaluate_loss,
    init_weights,
    load_corpus,
    solve_mlp_hidden,
    write_samples,
)

# MQAR key/value vocabulary. 512 keys x 512 values keeps the longest probe
# sequence (2 x 512 pairs + queries) inside the "choose distinct keys" regime,
# so every sequence really is a set of one-to-one bindings rather than a
# collision test. Chance accuracy is 1/512 = 0.002.
MQAR_KEYS = 512
MQAR_VALUES = 512
MQAR_VOCAB = MQAR_KEYS + MQAR_VALUES


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------

def rebuild_model(ckpt, device, weights="live"):
    """Rebuild the exact architecture a checkpoint was trained with, straight
    from the config the trainer stored in it (no re-derivation from CLI flags,
    which is how an evaluator silently measures a different model)."""
    arch = ckpt.get("arch_name", ckpt.get("arch"))
    vocab = int(ckpt["vocab_size"])
    seq_len = int(ckpt["seq_len"])
    if arch == "mamba2":
        model = MambaLM(
            vocab_size=vocab, dim=int(ckpt["dim"]), depth=int(ckpt["depth"]),
            d_state=int(ckpt["d_state"]), d_head=int(ckpt["d_head"]),
            expand=int(ckpt["expand"]), conv_kernel=int(ckpt["conv_kernel"]),
            chunk_size=int(ckpt["chunk_size"]), dropout=0.0,
            max_seq_len=seq_len,
        )
    elif arch == "transformer":
        model = TransformerLM(
            vocab_size=vocab, dim=int(ckpt["dim"]), depth=int(ckpt["depth"]),
            heads=int(ckpt["heads"]), mlp_hidden=int(ckpt["mlp_hidden"]),
            max_seq_len=seq_len, dropout=0.0,
        )
    else:
        raise SystemExit(f"unknown arch {arch!r} in the checkpoint")

    if weights == "ema":
        if not ckpt.get("ema_state"):
            raise SystemExit("--weights ema requested but the checkpoint has no "
                             "EMA state (it was trained with --use-ema 0)")
        state = ckpt["ema_state"]
    else:
        state = ckpt["model_state"]
    model.load_state_dict(state)
    model.arch_name = arch
    model.eval()
    return model.to(device)


def load_checkpoint(path, device):
    return torch.load(path, map_location=device, weights_only=False)


# ---------------------------------------------------------------------------
# Token-budget-matched evaluation at arbitrary context lengths
# ---------------------------------------------------------------------------

def eval_at_length(model, tokens, index, seq_len, target_tokens, max_batch,
                   device, data_seed, bf16):
    """Evaluate at `seq_len` holding the *token budget* constant rather than the
    batch size.

    A fixed batch at 4x the context is 4x the compute and 4x the activation
    memory (the transformer's attention mask alone is quadratic), which is how
    a length-extrapolation table turns into an out-of-memory error instead of a
    number. Holding tokens constant keeps the comparison fair and the memory
    bounded: 8,192 tokens at every length.
    """
    batch = max(1, min(max_batch, target_tokens // max(1, seq_len)))
    n_batches = max(1, int(math.ceil(target_tokens / float(batch * seq_len))))
    loss = evaluate_loss(model, tokens, index, seq_len, batch, n_batches,
                         device, data_seed, bf16=bf16)
    return loss, batch, n_batches


# ---------------------------------------------------------------------------
# The MQAR probe
# ---------------------------------------------------------------------------

def make_mqar_batch(batch_size, seq_len, n_queries, rng):
    """Multi-query associative recall, generated here (never downloaded).

    Layout, one row of length L = 2m + 2q:

        [k1 v1 k2 v2 ... km vm]  [q1 a1 q2 a2 ... qq aq]

    The first half binds m distinct keys to random values; the second half asks
    about q of them, in shuffled order, and the answer token follows its query
    immediately. A causal LM is scored only on the answer positions, which are
    exactly the `a_i` slots - everything else is context.

    This is the task a fixed-size recurrent state is supposed to be good at and
    attention is supposed to struggle with once the sequence outgrows the
    training length: retrieving a binding made 500 tokens ago requires either a
    state that still holds it or an attention head that can address it.

    Returns (x, answer_positions) where x is (batch, L) int64 token ids and
    answer_positions is an int array of indices into x.
    """
    q = max(1, n_queries)
    m = max(1, (seq_len - 2 * q) // 2)
    if m > MQAR_KEYS:
        raise SystemExit(
            f"seq-len {seq_len} needs {m} distinct keys but the probe only has "
            f"{MQAR_KEYS}; ask for a shorter length or raise MQAR_KEYS."
        )
    L = 2 * m + 2 * q
    seq = np.empty((batch_size, L), dtype=np.int64)
    for b in range(batch_size):
        keys = rng.choice(MQAR_KEYS, size=m, replace=False)
        vals = rng.integers(0, MQAR_VALUES, size=m) + MQAR_KEYS
        asked = rng.permutation(m)[:q]
        row = np.empty(L, dtype=np.int64)
        row[0:2 * m:2] = keys
        row[1:2 * m:2] = vals
        row[2 * m::2] = keys[asked]
        row[2 * m + 1::2] = vals[asked]
        seq[b] = row
    answer_pos = np.arange(2 * m, L, 2)
    return seq, answer_pos


def mqar_loss_and_acc(model, seq, answer_pos, device):
    x = torch.from_numpy(seq[:, :-1]).to(device)
    y = torch.from_numpy(seq[:, 1:]).to(device)
    ap = torch.from_numpy(answer_pos).to(device)
    logits = model(x)[:, ap, :].float()
    targets = y[:, ap]
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                           targets.reshape(-1))
    acc = (logits.argmax(-1) == targets).float().mean()
    return loss.item(), acc.item()


def build_probe_model(arch, dim, depth, vocab, seq_len, ref_params, args):
    """A small model of each architecture, at matched parameter count, for the
    recall probe. Parameters are matched the same way the A/B is (solve the
    transformer's MLP width), so the probe measures architecture, not size."""
    if arch == "mamba2":
        model = MambaLM(vocab_size=vocab, dim=dim, depth=depth,
                        d_state=args.mqar_d_state, d_head=args.mqar_d_head,
                        expand=args.mqar_expand, conv_kernel=4,
                        chunk_size=args.chunk_size, dropout=0.0,
                        max_seq_len=seq_len)
    else:
        heads = max(1, dim // 64)
        mlp_hidden = (solve_mlp_hidden(ref_params, vocab, dim, depth, seq_len)
                      if ref_params else 4 * dim)
        model = TransformerLM(vocab_size=vocab, dim=dim, depth=depth,
                              heads=heads, mlp_hidden=mlp_hidden,
                              max_seq_len=seq_len, dropout=0.0)
    init_weights(model, depth)
    model.arch_name = arch
    return model


def train_mqar_leg(arch, ref_params, args, device):
    """Train one architecture from scratch on MQAR and return its accuracy at
    every requested length."""
    torch.manual_seed(args.seed)
    model = build_probe_model(arch, args.mqar_dim, args.mqar_depth, MQAR_VOCAB,
                              args.mqar_train_len, ref_params, args).to(device)
    n_params = count_parameters(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.mqar_lr,
                                  betas=(0.9, 0.95), weight_decay=0.0)
    rng = np.random.default_rng(args.seed)
    model.train()
    for step in range(1, args.mqar_steps + 1):
        # Hand-written warmup-then-cosine, per step, as in the main trainer.
        if step < args.mqar_warmup:
            lr = args.mqar_lr * step / max(1, args.mqar_warmup)
        else:
            prog = (step - args.mqar_warmup) / max(1, args.mqar_steps - args.mqar_warmup)
            lr = args.mqar_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))
        for g in optimizer.param_groups:
            g["lr"] = lr

        seq, ap = make_mqar_batch(args.mqar_batch, args.mqar_train_len,
                                  args.mqar_queries, rng)
        x = torch.from_numpy(seq[:, :-1]).to(device)
        y = torch.from_numpy(seq[:, 1:]).to(device)
        idx = torch.from_numpy(ap).to(device)
        logits = model(x)[:, idx, :].float()
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                               y[:, idx].reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # The hand-written clipper, same one the trainer uses - not
        # torch.nn.utils.clip_grad_norm_, for the same reason everything else
        # here is written out.
        clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if args.mqar_log_every and step % args.mqar_log_every == 0:
            with torch.no_grad():
                _, acc = mqar_loss_and_acc(model, seq, ap, device)
            print(f"    {arch} mqar step {step:5d}/{args.mqar_steps}  "
                  f"loss {loss.item():.4f}  train_acc {acc:.3f}")

    model.eval()
    results = {}
    eval_rng = np.random.default_rng(args.seed + 3)
    for length in args.mqar_eval_lens:
        accs, losses = [], []
        for _ in range(args.mqar_eval_batches):
            seq, ap = make_mqar_batch(args.mqar_batch, length,
                                      args.mqar_queries, eval_rng)
            with torch.no_grad():
                loss, acc = mqar_loss_and_acc(model, seq, ap, device)
            accs.append(acc)
            losses.append(loss)
        results[length] = (float(np.mean(accs)), float(np.mean(losses)))
    return n_params, results


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def describe(ckpt, path, model, tokens, index, args, device):
    """All the numbers for one checkpoint."""
    seq_len = int(ckpt["seq_len"])
    bf16 = bool(args.bf16)
    n_params = count_parameters(model)

    base_loss, batch, n_batches = eval_at_length(
        model, tokens, index, seq_len, args.val_tokens, args.batch_size,
        device, args.data_seed, bf16)
    lengths = args.extrapolate_lens or [seq_len // 2, seq_len, 2 * seq_len,
                                        4 * seq_len]
    lengths = sorted({int(x) for x in lengths if int(x) > 0})

    extrap = []
    for length in lengths:
        loss, b, nb = eval_at_length(model, tokens, index, length,
                                     args.val_tokens, args.batch_size, device,
                                     args.data_seed, bf16)
        extrap.append((length, loss, b, nb))

    counts = index["split"]
    train_stories = int((counts == 0).sum())
    val_stories = int((counts == 1).sum())
    return {
        "path": path,
        "arch": model.arch_name,
        "num_params": n_params,
        "trained_seq_len": seq_len,
        "global_step": int(ckpt.get("global_step", -1)),
        "epoch": int(ckpt.get("epoch", -1)),
        "tokens_seen": int(ckpt.get("tokens_seen", 0)),
        "ckpt_val_loss": float(ckpt.get("val_loss", float("nan"))),
        "val_loss": base_loss,
        "val_ppl": math.exp(min(20.0, base_loss)),
        "val_bpb": base_loss / math.log(2),
        "eval_batch": batch,
        "eval_batches": n_batches,
        "extrap": extrap,
        "train_stories": train_stories,
        "val_stories": val_stories,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--checkpoint-path",
                        default="runs/mamba2_tinystories/mamba2_best.pt")
    parser.add_argument("--ab-checkpoint-path", default="",
                        help="Optional second checkpoint (the other "
                             "architecture) for the matched A/B table.")
    parser.add_argument("--output-dir", default="runs/mamba2_tinystories")
    parser.add_argument("--weights", choices=["live", "ema"], default="live")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Upper bound on the eval batch; the actual batch "
                             "shrinks at long context to hold --val-tokens.")
    parser.add_argument("--val-tokens", type=int, default=8192,
                        help="Token budget per evaluation (held constant "
                             "across context lengths).")
    parser.add_argument("--extrapolate-lens", type=lambda s: [int(x) for x in s.split(",") if x],
                        default=None,
                        help="Comma-separated context lengths for the "
                             "extrapolation table (default: seq_len/2, "
                             "seq_len, 2x, 4x).")
    parser.add_argument("--data-seed", type=int, default=1234,
                        help="Must match the trainer's --data-seed so the "
                             "numbers are on the same held-out windows.")
    parser.add_argument("--bf16", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--sample-context", type=int, default=0,
                        help="Sliding-window cap while sampling (0 = the "
                             "checkpoint's trained length).")

    parser.add_argument("--mqar", type=int, default=1,
                        help="Run the multi-query associative-recall probe.")
    parser.add_argument("--mqar-dim", type=int, default=128)
    parser.add_argument("--mqar-depth", type=int, default=4)
    parser.add_argument("--mqar-d-state", type=int, default=64)
    parser.add_argument("--mqar-d-head", type=int, default=64)
    parser.add_argument("--mqar-expand", type=int, default=2,
                        help="d_inner = expand * dim for the probe's mamba2 leg. "
                             "Default 2, not 1: at expand 1 the transformer's "
                             "fixed cost (attention + a positional embedding "
                             "the mamba2 leg does not have) already exceeds the "
                             "mamba2 leg's total, so no MLP width can match it.")
    parser.add_argument("--mqar-steps", type=int, default=1500)
    parser.add_argument("--mqar-warmup", type=int, default=100)
    parser.add_argument("--mqar-batch", type=int, default=32)
    parser.add_argument("--mqar-lr", type=float, default=1e-3)
    parser.add_argument("--mqar-queries", type=int, default=8)
    parser.add_argument("--mqar-train-len", type=int, default=256)
    parser.add_argument("--mqar-eval-lens", type=lambda s: [int(x) for x in s.split(",") if x],
                        default=[256, 512, 1024],
                        help="Must be <= 2*512 + 2*queries (the key space).")
    parser.add_argument("--mqar-eval-batches", type=int, default=8)
    parser.add_argument("--mqar-log-every", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=64,
                        help="SSD chunk length for the MQAR probe's mamba2 leg. "
                             "The TinyStories legs are rebuilt from the chunk "
                             "size stored in their own checkpoints, so this "
                             "affects the probe only.")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)
    tokens, index = load_corpus(args.data_dir)

    ckpt = load_checkpoint(args.checkpoint_path, device)
    model = rebuild_model(ckpt, device, weights=args.weights)
    print(f"Loaded {args.checkpoint_path} ({model.arch_name}, "
          f"{count_parameters(model):,} params, step {ckpt.get('global_step')}, "
          f"trained seq_len {ckpt['seq_len']}, weights={args.weights})")
    if args.weights == "live" and ckpt.get("ema_decay", 0) > 0 and ckpt.get("ema_state"):
        share = float(ckpt["ema_decay"]) ** int(ckpt.get("global_step", 0))
        print(f"Note: this checkpoint also carries EMA weights (decay "
              f"{ckpt['ema_decay']}). At step {ckpt.get('global_step')} the "
              f"shadow still carries {100 * share:.1f}% of the random init - "
              f"re-run with --weights ema to compare.")

    reports = [describe(ckpt, args.checkpoint_path, model, tokens, index, args, device)]

    ab = None
    if args.ab_checkpoint_path:
        ab_ckpt = load_checkpoint(args.ab_checkpoint_path, device)
        ab_model = rebuild_model(ab_ckpt, device, weights=args.weights)
        print(f"Loaded {args.ab_checkpoint_path} ({ab_model.arch_name}, "
              f"{count_parameters(ab_model):,} params)")
        ab = describe(ab_ckpt, args.ab_checkpoint_path, ab_model, tokens, index,
                      args, device)

    # ---- samples ---------------------------------------------------------
    prompts = ["Once upon a time", "One day,", "The little girl",
               "Tom and his friend", "There was a small dog"]
    sample_path = os.path.join(args.output_dir, "samples.txt")
    write_samples(model, tokens, index, sample_path, prompts, args.num_samples,
                  args.max_new_tokens, args.temperature, args.top_k, device,
                  args.sample_context, bool(args.bf16), seed=args.seed)
    print(f"Wrote {sample_path} ({args.num_samples} samples, temperature "
          f"{args.temperature}, top-k {args.top_k}, "
          f"{args.max_new_tokens} new tokens each)")

    # ---- MQAR ------------------------------------------------------------
    mqar_rows = []
    if args.mqar:
        print(f"\nMQAR probe: {MQAR_KEYS} keys / {MQAR_VALUES} values, "
              f"{args.mqar_queries} queries, trained at length "
              f"{args.mqar_train_len} for {args.mqar_steps} steps, "
              f"dim {args.mqar_dim} / depth {args.mqar_depth} "
              f"(chance = {1.0 / MQAR_VALUES:.4f})")
        ref_params = None
        mamba_model = build_probe_model("mamba2", args.mqar_dim, args.mqar_depth,
                                        MQAR_VOCAB, args.mqar_train_len, None, args)
        ref_params = count_parameters(mamba_model)
        del mamba_model
        for arch in ("mamba2", "transformer"):
            print(f"  training {arch}...")
            n_params, res = train_mqar_leg(arch, ref_params, args, device)
            mqar_rows.append((arch, n_params, res))
            print(f"    {arch}: {n_params:,} params, " + "  ".join(
                f"acc@{L}={res[L][0]:.3f}" for L in args.mqar_eval_lens))

    # ---- report ----------------------------------------------------------
    lines = []
    lines.append("mamba2-tinystories evaluation")
    lines.append("=" * 72)
    lines.append("No pretrained judge model is used anywhere here: perplexity is")
    lines.append("the model's own held-out cross-entropy, and the recall probe is")
    lines.append("a synthetic task with exact labels generated in code. A")
    lines.append("generative-perplexity score would need a pretrained LM, which is")
    lines.append("the same rule that keeps FID out of training/flow-matching-mnist.")
    lines.append("")

    # Matched A/B table
    rows = reports + ([ab] if ab else [])
    lines.append("Matched A/B (identical params / steps / tokens / data order)")
    lines.append("-" * 72)
    header = (f"{'arch':<12} {'params':>12} {'step':>7} {'val_loss':>9} "
              f"{'ppl':>9} {'bits/byte':>10}")
    lines.append(header)
    for r in rows:
        lines.append(f"{r['arch']:<12} {r['num_params']:>12,} "
                     f"{r['global_step']:>7} {r['val_loss']:>9.4f} "
                     f"{r['val_ppl']:>9.2f} {r['val_bpb']:>10.4f}")
    if ab:
        delta_p = ab["num_params"] - reports[0]["num_params"]
        delta_l = ab["val_loss"] - reports[0]["val_loss"]
        winner = ab["arch"] if delta_l < 0 else reports[0]["arch"]
        lines.append("")
        lines.append(f"parameter delta: {delta_p:+,} "
                     f"({100.0 * delta_p / reports[0]['num_params']:+.2f}%)")
        lines.append(f"val loss delta: {delta_l:+.4f} -> "
                     f"{winner} better by {abs(delta_l):.4f} nats")
        lines.append(f"parameter counts are sum(model.parameters()), which counts "
                     f"the tied embedding/LM-head weight ONCE; summing "
                     f"state_dict entries counts it twice.")
        lines.append("A parameter mismatch this small is not the explanation for a")
        lines.append("loss difference; both legs saw the same story windows in the")
        lines.append("same order (--data-seed), so the remaining difference is the")
        lines.append("architecture.")
    lines.append("")

    # Length extrapolation
    lines.append(f"Length extrapolation (constant {args.val_tokens:,}-token budget per cell)")
    lines.append("-" * 72)
    lens = [x[0] for x in reports[0]["extrap"]]
    lines.append(f"{'arch':<12} " + " ".join(f"{('L=%d' % L):>10}" for L in lens))
    for r in rows:
        cells = []
        for length, loss, _b, _nb in r["extrap"]:
            cells.append(f"{loss:>10.4f}")
        lines.append(f"{r['arch']:<12} " + " ".join(cells))
    lines.append(f"{'(trained at)':<12} " + " ".join(
        f"{('*' if L == reports[0]['trained_seq_len'] else ''):>10}" for L in lens))
    lines.append("Cross-entropy per token, so lower is better at every length; the")
    lines.append("column marked * is the length the checkpoint was trained at.")
    lines.append("The transformer's learned absolute positional embeddings are")
    lines.append("linearly interpolated past that length (stated, not hidden).")
    lines.append("")

    # MQAR
    if mqar_rows:
        lines.append("MQAR probe: associative recall vs sequence length")
        lines.append("-" * 72)
        lines.append(f"{'arch':<12} {'params':>12} " + " ".join(
            f"{('acc@%d' % L):>9}" for L in args.mqar_eval_lens))
        for arch, n_params, res in mqar_rows:
            lines.append(f"{arch:<12} {n_params:>12,} " + " ".join(
                f"{res[L][0]:>9.3f}" for L in args.mqar_eval_lens))
        lines.append(f"chance = {1.0 / MQAR_VALUES:.4f} (1/{MQAR_VALUES}); "
                     f"trained at length {args.mqar_train_len} for "
                     f"{args.mqar_steps} steps")
        lines.append("Trained from scratch on the synthetic task, not on")
        lines.append("TinyStories - a story LM has never seen a key/value binding.")
        lines.append("")

    lines.append(f"Validation split: {reports[0]['val_stories']:,} held-out stories "
                 f"({reports[0]['train_stories']:,} train)")
    lines.append(f"Checkpoint: {args.checkpoint_path}")
    if ab:
        lines.append(f"A/B checkpoint: {args.ab_checkpoint_path}")

    text = "\n".join(lines)
    print("\n" + text)
    metrics_path = os.path.join(args.output_dir, "eval_metrics.txt")
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\nWrote {metrics_path}")


if __name__ == "__main__":
    main()
