"""
Evaluate a trained class-conditional MeanFlow checkpoint against the held-out
CIFAR-10 test split, and save PNGs so generation quality can actually be
looked at (all hand-written zlib RGB PNGs, no imaging library):

  - samples_grid.png - 100 class-conditional samples, ten per class, at
    **NFE=1** (one network evaluation each - the whole point of MeanFlow). Row
    = class, so the class conditioning is visible at a glance.
  - nfe_sweep.png - the SAME latents rendered at NFE = 1, 2, 4, 10, 50 (rows,
    top to bottom) for ten class-conditional columns. Because the latents are
    identical across rows, the picture is a direct A/B of the 1-step claim
    against the multi-step baseline instead of a reroll that happens to look
    different. If 1-step generation works, the top row should look like the
    rows under it.
  - nearest_neighbours.png + L2 distances - the memorization guard, in the same
    form as training/dit-cifar100 and training/flow-matching-mnist: each
    generated sample above the closest training image to it (brute-force pixel
    L2 over all 50k, no index library, no learned features), with real held-out
    test images measured the same way as a control - the raw distance means
    nothing on its own, because 50k images cover CIFAR-10's 32x32 shapes
    densely. Samples much closer than the control would mean memorization.

It also reports, on the held-out 10k test split with fixed-seed draws:
  - the **average-velocity** MSE - the actual training objective, i.e.
    u_theta(z_t, r, t) against the stopped-gradient target
    v - (t-r)*du/dt, over the whole (r, t) triangle;
  - the **instantaneous-velocity** MSE - v_theta(z_t, t) = u_theta(z_t, t, t)
    against the rectified-flow target x1 - x0. This is the number that is
    directly comparable to training/dit-cifar100's reported test velocity MSE,
    and it is the *diagonal* (r == t) slice of the same network.
Both are printed and written to test_metrics.txt.

What this evaluator deliberately does NOT do: it computes no round-trip or
ODE-discretization metric, and there is no FID/IS/LPIPS. FID needs a pretrained
Inception network, which contradicts the from-scratch rule of this folder (the
same rule that keeps FID out of training/flow-matching-mnist,
training/dit-cifar100 and training/fashion-mnist-dcgan). And the
`flow-matching-mnist` warning applies with extra force here: a round-trip error
metric measures **solver error, not sample quality**, and a 1-step model
*should* look worse on any multi-step round-trip metric than a 50-step flow
model does - it has one step to make up work the multi-step solver spreads
over fifty. That comparison would punish the model for being the thing it was
built to be. The NFE sweep above is the honest visual version of the same
question, and `samples_grid.png` is the judge.

Usage:
    uv run --directory training/meanflow-cifar10 python evaluate_meanflow.py \
        --data-path data/cifar10.npz \
        --checkpoint-path runs/meanflow_cifar10/meanflow_best.pt \
        --nfe-sweep 1 2 4 10 50 \
        --output-dir runs/meanflow_cifar10
"""

import argparse
import os

import numpy as np
import torch

from png_utils import make_rgb_grid, write_png
from train_meanflow import (
    IMAGE_SIZE,
    IN_CHANNELS,
    NULL_CLASS,
    MeanFlowDiT,
    apply_class_dropout,
    to_model_scale,
    sample_meanflow,
    sample_rt,
)

SWEEP_CLASSES = list(range(10))       # ten columns, one per CIFAR-10 class


@torch.no_grad()
def nearest_training_neighbours(samples01, X_train, device, batch_size=4096):
    """For each generated sample, the L2-nearest training image and that
    distance. Brute force over the whole training set on the GPU (50k x 3072 is
    small); no index library, and no pretrained feature extractor - plain pixel
    distance, which is what makes "is this a copy?" answerable.
    samples01: (n, 3, 32, 32) float [0,1] on CPU."""
    flat_samples = samples01.reshape(samples01.shape[0], -1).to(device)
    best_distance = torch.full((flat_samples.shape[0],), float("inf"), device=device)
    best_index = torch.zeros(flat_samples.shape[0], dtype=torch.long, device=device)

    for start in range(0, X_train.shape[0], batch_size):
        block = torch.from_numpy(X_train[start:start + batch_size]).to(device)
        block = block.reshape(block.shape[0], -1)
        distances = torch.cdist(flat_samples, block)          # (n, block)
        block_best, block_argmin = distances.min(dim=1)
        improved = block_best < best_distance
        best_distance = torch.where(improved, block_best, best_distance)
        best_index = torch.where(improved, block_argmin + start, best_index)

    return best_distance.cpu().numpy(), best_index.cpu().numpy()


@torch.no_grad()
def test_velocity_metrics(model, X_test, y_test, t_sampling, cfg_dropout, device,
                          batch_size, seed):
    """Average-velocity MSE (the training objective) and instantaneous-velocity
    MSE (the DiT-comparable number) on the held-out test split.

    Draws come from a generator re-seeded with `seed`, so the numbers are
    comparable to the val numbers `train_meanflow.py` logged. Class dropout is
    OFF here (the model is scored conditional on the true class, like
    dit-cifar100); pass `cfg_dropout > 0` to score the unconditional field too.

    The instantaneous target is `x1 - x0`: exact for the rectified-flow path
    `z_t = (1-t)*x0 + t*x1` at sigma_min = 0, and it is the diagonal slice
    `u_theta(z_t, t, t)` of this same network, so no separate model is needed.
    """
    generator = torch.Generator(device=device).manual_seed(seed)
    total_u = total_v = 0.0
    n_batches = 0
    for start in range(0, X_test.shape[0], batch_size):
        xb = X_test[start:start + batch_size]
        yb = y_test[start:start + batch_size]
        x1 = to_model_scale(torch.from_numpy(xb).to(device))
        y = torch.from_numpy(yb).to(device)
        if cfg_dropout > 0:
            y = apply_class_dropout(y, NULL_CLASS, cfg_dropout, generator)

        x0 = torch.randn(x1.shape, device=device, generator=generator)
        r, t = sample_rt(x1.shape[0], t_sampling, device, generator=generator)
        t_b = t.view(-1, 1, 1, 1)
        z_t = (1.0 - t_b) * x0 + t_b * x1

        u = model(z_t, t, r, y)
        # The target's `v` is the CONDITIONAL velocity x1 - x0, exactly as
        # train_meanflow.py builds it. It must NOT be model(z_t, t, t, y): with
        # the model's own output the target becomes u_theta == 0's fixed point,
        # so this "training objective" reads ~0.0000 for ANY model - including a
        # random one - because both sides of the residual vanish together. This
        # evaluator carried that formulation after the trainer was fixed, and
        # reported a meaningless 0.0000 until it was corrected. A near-zero
        # value here on an undertrained model is the tell.
        v = x1 - x0
        avg = (v - (t_b - r.view(-1, 1, 1, 1)) * _jvp(model, z_t, t, r, y, v)).detach()
        total_u += float((u - avg).pow(2).mean())
        total_v += float((model(z_t, t, t, y) - (x1 - x0)).pow(2).mean())
        n_batches += 1

    return total_u / n_batches, total_v / n_batches


def _jvp(model, z_t, t, r, y, v):
    """The training step's total derivative, recomputed here so the test
    average-velocity target is built exactly the way training builds it (so the
    reported number is the training objective, not an approximation of it).
    `torch.func.jvp` is torch's own forward-mode autodiff."""
    def u_given_z_t(z_, t_):
        return model(z_, t_, r, y)
    _, jvp = torch.func.jvp(u_given_z_t, (z_t, t), (v, torch.ones_like(t)))
    return jvp


@torch.no_grad()
def generate_fixed(model, classes, nfe, cfg_scale, device, z0):
    """One NFE setting on caller-supplied latents - the thing that makes the
    NFE sweep a controlled comparison."""
    return sample_meanflow(model, classes, nfe, cfg_scale, device, z0=z0)


def ema_share_of_init(checkpoint):
    """How much of the EMA shadow is still the random init after N steps:
    ema_decay ** global_step. Reported because a smoke run's EMA weights are
    mostly initialisation and it would be dishonest to present them as if they
    were trained (training/rvq-audio-codec makes the same disclosure)."""
    decay = checkpoint.get("ema_decay")
    step = checkpoint.get("global_step")
    if not decay or step is None:
        return None
    return decay ** step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", default="data/cifar10.npz")
    parser.add_argument("--checkpoint-path",
                        default="runs/meanflow_cifar10/meanflow_best.pt")
    parser.add_argument("--output-dir", default="runs/meanflow_cifar10")
    parser.add_argument("--weights", choices=["ema", "raw"], default="ema",
                        help="Which weights to evaluate: the EMA shadow (what the "
                             "training run keeps for sampling) or the raw last-step "
                             "weights.")
    parser.add_argument("--nfe-sweep", type=int, nargs="+", default=[1, 2, 4, 10, 50],
                        help="NFE values for nfe_sweep.png, on identical latents. "
                             "1 = the one-step claim; the rest are the multi-step "
                             "baseline on the same z0.")
    parser.add_argument("--grid-samples-per-class", type=int, default=10,
                        help="samples_grid.png is one row per class; this is the "
                             "number of distinct latents per class (10 -> 10x10).")
    parser.add_argument("--nfe", type=int, default=1,
                        help="NFE used for samples_grid.png (1 by default - the "
                             "claim under test).")
    parser.add_argument("--cfg-scale", type=float, default=1.0,
                        help="Classifier-free guidance strength (1.0 = plain "
                             "conditional sampling, the default).")
    parser.add_argument("--batch-size", type=int, default=256,
                        help="Batch size for the test velocity-MSE loop.")
    parser.add_argument("--nn-check-samples", type=int, default=8,
                        help="Generated samples to match against the training set "
                             "as a memorization check; 0 to skip.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    data = np.load(args.data_path, allow_pickle=True)
    X_test, y_test = data["X_test"], data["y_test"]
    X_train = data["X_train"]
    class_names = [str(n) for n in data["label_names"]]

    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    model = MeanFlowDiT(
        patch_size=checkpoint["patch_size"],
        dim=checkpoint["dim"],
        depth=checkpoint["depth"],
        heads=checkpoint["heads"],
        mlp_ratio=checkpoint["mlp_ratio"],
        num_classes=checkpoint["num_classes"],
        # Older checkpoints predate the time-embedding-scale flag; the original
        # 1000.0 is the right fallback for them (and for any checkpoint written
        # before the MeanFlow sensitivity to it was measured).
        time_scale=checkpoint.get("time_scale", 1000.0),
    ).to(device)
    if args.weights == "ema" and checkpoint.get("ema_state") is not None:
        model.load_state_dict(checkpoint["ema_state"])
    else:
        if args.weights == "ema":
            print("Checkpoint has no EMA weights; falling back to raw weights.")
        model.load_state_dict(checkpoint["model_state"])
    model.eval()
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']} "
          f"(val_loss={checkpoint['val_loss']:.4f}, dim={checkpoint['dim']}, "
          f"depth={checkpoint['depth']}, patch={checkpoint['patch_size']}, "
          f"t_sampling={checkpoint.get('t_sampling')}, "
          f"adaptive_weight={checkpoint.get('adaptive_weight')}, "
          f"time_scale={checkpoint.get('time_scale', '(pre-flag: 1000)')}, "
          f"weights={args.weights})")
    share = ema_share_of_init(checkpoint)
    if share is not None and share > 0.01:
        print(f"WARNING: the EMA shadow is still {share*100:.1f}% random init "
              f"(ema_decay**global_step with global_step={checkpoint['global_step']}, "
              f"ema_decay={checkpoint['ema_decay']}) - this is a smoke-length run, "
              f"so the EMA samples are largely untrained. A full 60-epoch run "
              f"drives this to ~0.")

    os.makedirs(args.output_dir, exist_ok=True)
    metrics_lines = []

    def record(line):
        print(line)
        metrics_lines.append(line)

    # ---- test-split velocity MSEs ----------------------------------------
    print("\nScoring the held-out 10k test split (fixed-seed draws, class "
          "dropout off - conditional on the true class):")
    avg_mse, inst_mse = test_velocity_metrics(
        model, X_test, y_test, checkpoint.get("t_sampling", "uniform"), 0.0,
        device, args.batch_size, args.seed,
    )
    record(f"test average-velocity MSE (training objective): {avg_mse:.4f}")
    record(f"test instantaneous-velocity MSE (r==t diagonal): {inst_mse:.4f}")
    print("  The average-velocity MSE is the actual objective. The instantaneous "
          "one is u_theta(z_t,t,t) vs x1-x0 - the number comparable to "
          "training/dit-cifar100's test velocity MSE, on a different dataset and "
          "a smaller model, so read it as a sanity check, not a leaderboard.")

    # ---- samples_grid.png: 10 per class, NFE=1 ---------------------------
    per_class = args.grid_samples_per_class
    classes = torch.arange(10, dtype=torch.long, device=device).repeat_interleave(per_class)
    grid_samples = sample_meanflow(
        model, classes, args.nfe, args.cfg_scale, device, seed=args.seed
    )
    grid = make_rgb_grid(list(grid_samples), grid_cols=per_class)
    sample_path = os.path.join(args.output_dir, "samples_grid.png")
    write_png(sample_path, grid)
    print(f"\nSaved {len(classes)} class-conditional samples at NFE={args.nfe}, "
          f"cfg={args.cfg_scale} to {sample_path}")
    print(f"Layout: 10 rows x {per_class} cols, row = class (row-major, 0..9), "
          f"each cell a fresh z0:")
    for r in range(10):
        print(f"  row {r}: {class_names[r]}")

    # ---- nfe_sweep.png: same latents, several NFE ------------------------
    # One latent per class column, drawn once and reused for every row, so the
    # rows differ only in how many network evaluations the sampler used.
    sweep_classes = torch.tensor(SWEEP_CLASSES, dtype=torch.long, device=device)
    gen = torch.Generator(device=device).manual_seed(args.seed + 1234)
    sweep_z0 = torch.randn(len(SWEEP_CLASSES), IN_CHANNELS, IMAGE_SIZE, IMAGE_SIZE,
                           device=device, generator=gen)
    sweep_images = []
    for nfe in args.nfe_sweep:
        imgs = generate_fixed(model, sweep_classes, nfe, args.cfg_scale, device, sweep_z0)
        sweep_images.extend(list(imgs))
    sweep_grid = make_rgb_grid(sweep_images, grid_cols=len(SWEEP_CLASSES))
    sweep_path = os.path.join(args.output_dir, "nfe_sweep.png")
    write_png(sweep_path, sweep_grid)
    print(f"\nSaved NFE sweep to {sweep_path}")
    print(f"Layout: rows = NFE {args.nfe_sweep} (top to bottom), cols = classes "
          f"{[class_names[c] for c in SWEEP_CLASSES]}, cfg={args.cfg_scale}.")
    print("The SAME z0 is reused across rows (and across columns per class), so "
          "row 0 vs the rows below is a controlled 1-step-vs-multi-step compare.")

    # The same comparison as a number, because "the rows look alike" is exactly
    # the judgement a PNG invites and cannot substantiate. Two things are
    # reported together on purpose: how far the cheap solver sits from the
    # expensive one, and how much structure the samples have at all. A model with
    # a near-constant velocity field gets a small first number *trivially* - one
    # big step and fifty small ones agree when the field barely moves - so the
    # pixel-std column is what stops that from being read as a 1-NFE success. It
    # is not a quality score (nothing here is); it is the control that makes the
    # first column mean something.
    # `sweep_images` is row-major: one block of len(SWEEP_CLASSES) images per NFE
    # value, so the last row starts at len(sweep_images) - len(SWEEP_CLASSES).
    # (Indexing this `sweep_images[len(nfe_sweep) - 1]` - i.e. index 4 - was a
    # real bug: that is the 5th image of the NFE=1 row, not the NFE=50 row, and
    # it reported an NFE agreement of 0.44 where the true value is 0.04.)
    n_cols = len(SWEEP_CLASSES)
    one = sweep_images[:n_cols]
    ref = sweep_images[-n_cols:]
    d_1_to_top = float(
        torch.stack([(a - b).pow(2).mean() for a, b in zip(one, ref)]).mean().sqrt()
    )
    one_std = float(torch.stack([a.std() for a in one]).mean())
    ref_std = float(torch.stack([a.std() for a in ref]).mean())
    print(f"\nNFE agreement on those fixed latents (mean RMS in [0,1] pixel "
          f"units): NFE={args.nfe_sweep[0]} vs NFE={args.nfe_sweep[-1]} = "
          f"{d_1_to_top:.5f}")
    print(f"  pixel std: NFE={args.nfe_sweep[0]} {one_std:.4f}  "
          f"NFE={args.nfe_sweep[-1]} {ref_std:.4f}   "
          f"(CIFAR-10 in [-1,1] is ~1.0; near 0 means the model emits a "
          f"near-constant field, which makes the NFE agreement above meaningless)")
    metrics_lines.append(
        f"NFE agreement: NFE={args.nfe_sweep[0]} vs NFE={args.nfe_sweep[-1]} "
        f"mean RMS {d_1_to_top:.5f}; pixel std {one_std:.4f} vs {ref_std:.4f}"
    )

    # ---- nearest-neighbour memorization check ----------------------------
    if args.nn_check_samples:
        check_classes = torch.tensor(
            np.arange(args.nn_check_samples) % 10, dtype=torch.long, device=device
        )
        check = sample_meanflow(
            model, check_classes, args.nfe, args.cfg_scale, device, seed=args.seed + 1
        )
        distances, indices = nearest_training_neighbours(check.cpu(), X_train, device)

        # Control: the same measurement for real held-out test images. Without
        # it the sample distance has no scale - 50k training images cover
        # CIFAR-10's simple shapes densely, so even a genuinely novel image
        # lands close to *something*. Samples are suspicious only if they sit
        # markedly closer than real unseen data does.
        real = torch.from_numpy(X_test[:args.nn_check_samples])
        real_distances, _ = nearest_training_neighbours(real, X_train, device)

        print(f"\nNearest-neighbour check ({args.nn_check_samples} fresh samples at "
              f"NFE={args.nfe} vs {X_train.shape[0]} training images, L2 on raw "
              f"pixels, cfg={args.cfg_scale}):")
        record(f"NN check (NFE={args.nfe}, cfg={args.cfg_scale}):")
        record(f"  generated:      mean {distances.mean():.3f}  min {distances.min():.3f}  "
               f"max {distances.max():.3f}")
        record(f"  real test data: mean {real_distances.mean():.3f}  "
               f"min {real_distances.min():.3f}  max {real_distances.max():.3f}   <- control")
        print("  Samples much closer than the control would mean memorization; a "
              "near-zero minimum would mean the model is reproducing training "
              "images outright.")

        pairs = list(check.cpu()) + [torch.from_numpy(X_train[i]) for i in indices]
        nn_path = os.path.join(args.output_dir, "nearest_neighbours.png")
        write_png(nn_path, make_rgb_grid(pairs, grid_cols=args.nn_check_samples))
        print(f"  Saved samples (top row) above their nearest training images "
              f"(bottom row) to {nn_path}")

    # ---- test_metrics.txt ------------------------------------------------
    metrics_path = os.path.join(args.output_dir, "test_metrics.txt")
    header = [
        f"checkpoint: {args.checkpoint_path}",
        f"weights: {args.weights}",
        f"epoch: {checkpoint['epoch']}  global_step: {checkpoint.get('global_step')}",
        f"val_loss (average-velocity MSE, at checkpoint time): {checkpoint['val_loss']:.4f}",
        f"params: {sum(p.numel() for p in model.parameters()):,}",
        f"patch_size: {checkpoint['patch_size']}  dim: {checkpoint['dim']}  "
        f"depth: {checkpoint['depth']}  heads: {checkpoint['heads']}",
        f"t_sampling: {checkpoint.get('t_sampling')}  "
        f"adaptive_weight: {checkpoint.get('adaptive_weight')}  "
        f"cfg_scale: {args.cfg_scale}",
        "note: no FID/IS/LPIPS (they need a pretrained network, against this "
        "folder's from-scratch rule).",
        "note: no round-trip/ODE-discretization metric - it measures solver "
        "error, and a 1-step model is expected to score worse on it than a "
        "multi-step one by construction. Judge by samples_grid.png and "
        "nfe_sweep.png.",
    ]
    if share is not None and share > 0.01:
        header.append(
            f"WARNING: EMA shadow still {share*100:.1f}% random init "
            f"(smoke-length run); samples are largely untrained."
        )
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("\n".join(header + [""] + metrics_lines) + "\n")
    print(f"\nWrote {metrics_path}")


if __name__ == "__main__":
    main()
