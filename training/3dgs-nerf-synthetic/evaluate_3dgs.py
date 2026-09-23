"""
Evaluate a trained 3D Gaussian Splatting checkpoint against the held-out
test split of a NeRF synthetic scene, and write out what the numbers alone
cannot show.

What it reports:

  * PSNR and SSIM on the **held-out test split**, using only the 200 frames
    `transforms_test.json` lists. The `test/` *folder* holds 600 PNGs; the
    other 400 are depth and normal maps, and they are never opened. Both
    metrics are written by hand (L1-free: PSNR from the MSE, SSIM from the
    11x11 Gaussian window) - no torchmetrics, no lpips.
  * The train-vs-test PSNR gap. This is the overfitting check: 3DGS is an
    optimisation with ~2-4 parameters per Gaussian and it *can* memorise 100
    training views. A test PSNR far below train is that happening.
  * The Gaussian count plus an opacity and scale summary, which is what shows
    whether densification did anything: a run that never densified sits at
    its initial point count with a single scale mode.
  * `render_vs_gt.png` - a strip of test cameras with the render on top and
    the ground truth directly beneath, written with the hand-written zlib PNG
    writer in png_utils.py.
  * `eval_metrics.txt` - everything above, in the same form, so the numbers
    are recorded next to the checkpoint rather than only in a terminal.

There is deliberately **no LPIPS** and no other pretrained metric. LPIPS
needs a pretrained VGG/AlexNet feature extractor, which contradicts this
folder's from-scratch rule; ARCHITECTURE.md already states that LPIPS is out
of scope for the 3DGS branch, and the same rule keeps FID out of
training/flow-matching-mnist and ViSQOL out of training/rvq-audio-codec.
Inventing a substitute perceptual score would be worse than not having one.

Usage:
    uv run --directory training/3dgs-nerf-synthetic python evaluate_3dgs.py \
        --data-dir data \
        --scene lego \
        --checkpoint-path runs/lego_ds4/3dgs_best.pt \
        --output-dir runs/lego_ds4
"""

import argparse
import math
import os
import time

import numpy as np
import torch

from png_utils import make_pair_grid, write_png
from train_3dgs import (
    PARAM_NAMES, SceneData, _gaussian_window, load_checkpoint, render_view,
    ssim,
)


@torch.no_grad()
def render_frame(scene, data, index, sh_degree, args, background):
    """One camera -> (H, W, 3) render, clamped at 0 only.

    Negative radiance is impossible, so clamping the bottom is strictly
    correct; the top is left free because an over-bright Gaussian is a real
    error the PSNR should be allowed to punish (the reference protocol
    measures the unclipped render).

    Wrapped in `torch.no_grad()`: evaluation never needs a graph, and without
    it every render keeps one alive (which is both slower and what makes
    `.numpy()` on the result raise).
    """
    image, _ = render_view(scene, data.camera(index), sh_degree,
                           args.tile_size, args.max_candidates,
                           args.tile_chunk, args.near_plane, background)
    return image.clamp(min=0.0)


def evaluate_split(scene, data, indices, sh_degree, args, background, window):
    """Mean PSNR / SSIM over a list of frame indices, plus the per-frame
    list. Returns (mean_psnr, mean_ssim, per_frame)."""
    per_frame = []
    for index in indices:
        image = render_frame(scene, data, index, sh_degree, args, background)
        target = data.target(index).permute(1, 2, 0)
        mse = float(torch.nn.functional.mse_loss(image.detach(), target))
        frame_psnr = (float("inf") if mse <= 0.0
                      else 10.0 * math.log10(1.0 / mse))
        frame_ssim = float(ssim(image.permute(2, 0, 1)[None],
                                target.permute(2, 0, 1)[None], window))
        per_frame.append((data.frame_key(index), frame_psnr, frame_ssim))
    mean_psnr = float(np.mean([p for _k, p, _s in per_frame]))
    mean_ssim = float(np.mean([s for _k, _p, s in per_frame]))
    return mean_psnr, mean_ssim, per_frame


def fmt_histogram(values, edges, width=40):
    """A plain text histogram with count bars, so a summary of the opacity /
    scale distribution can live in a text file next to the checkpoint."""
    counts, _ = np.histogram(values, bins=edges)
    total = max(int(counts.sum()), 1)
    lines = []
    for i, count in enumerate(counts):
        bar = "#" * int(round(width * count / total))
        lines.append(f"  [{edges[i]:>8.4f}, {edges[i + 1]:>8.4f})  "
                     f"{count:>8}  {100.0 * count / total:>6.2f}%  {bar}")
    return "\n".join(lines)


def gaussian_summary(scene):
    """Opacity and world-scale distributions, computed on the live
    parameters. `scale` here is the largest of the three axis lengths, which
    is the quantity the densification split/clone threshold compares against
    percent_dense * scene_extent."""
    with torch.no_grad():
        opacity = scene.opacity().detach().cpu().numpy()
        scales = scene.scaling().detach().cpu().numpy()
        max_scale = scales.max(axis=1)
        mean_scale = scales.mean(axis=1)
        quat_norm = scene.quats.detach().norm(dim=-1).cpu().numpy()
    summary = {
        "num_gaussians": int(opacity.shape[0]),
        "opacity": opacity,
        "max_scale": max_scale,
        "mean_scale": mean_scale,
        "quat_norm_min": float(quat_norm.min()),
        "quat_norm_max": float(quat_norm.max()),
    }
    return summary


def percentile_line(name, values):
    q = np.percentile(values, [0, 1, 25, 50, 75, 99, 100])
    return (f"  {name:<12} min {q[0]:>10.5f}  p1 {q[1]:>10.5f}  "
            f"p25 {q[2]:>10.5f}  median {q[3]:>10.5f}  p75 {q[4]:>10.5f}  "
            f"p99 {q[5]:>10.5f}  max {q[6]:>10.5f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--scene", default=None,
                        help="Default: the scene recorded in the checkpoint.")
    parser.add_argument("--checkpoint-path", default=None,
                        help="Default: runs/<scene>_ds<downscale>/3dgs_best.pt")
    parser.add_argument("--output-dir", default=None,
                        help="Default: the checkpoint's directory.")
    parser.add_argument("--splits", nargs="*", default=["train", "val", "test"],
                        help="Which splits to score. The headline number is "
                             "the test split; train and val are there to "
                             "measure the overfitting gap.")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Cap the frames scored per split (0 = all: 100 "
                             "train, 100 val, 200 test, i.e. only the frames "
                             "the JSONs list). A capped number is reported as "
                             "a subset, never as the split's score.")
    parser.add_argument("--grid-frames", type=int, default=6,
                        help="Test cameras to draw into render_vs_gt.png.")
    parser.add_argument("--grid-scale", type=int, default=1,
                        help="Integer scale applied to each grid cell on the "
                             "way out (1 = render resolution).")
    parser.add_argument("--downscale", type=int, default=None,
                        help="Default: whatever the checkpoint was trained at.")
    parser.add_argument("--sh-degree", type=int, default=None,
                        help="Default: the checkpoint's maximum degree. The "
                             "checkpoint stores the degree that was active at "
                             "the last evaluation, which is what it was "
                             "selected on.")
    parser.add_argument("--tile-size", type=int, default=None)
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument("--tile-chunk", type=int, default=None)
    parser.add_argument("--near-plane", type=float, default=None)
    parser.add_argument("--background", choices=["auto", "white", "black"],
                        default="auto")
    parser.add_argument("--max-cache-gb", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # First pass to learn the scene/downscale, since their defaults depend on
    # the checkpoint itself.
    if args.checkpoint_path is None:
        if args.scene is None:
            raise SystemExit("pass --scene or --checkpoint-path")
        args.checkpoint_path = os.path.join(
            "runs", f"{args.scene}_ds{args.downscale or 2}", "3dgs_best.pt")
    if not os.path.isfile(args.checkpoint_path):
        raise SystemExit(f"no checkpoint at {args.checkpoint_path} - train "
                         f"first, or pass --checkpoint-path")

    scene_model, checkpoint = load_checkpoint(args.checkpoint_path, device)
    saved = checkpoint.get("args", {})
    scene_name = args.scene or checkpoint["scene"]
    args.scene = scene_name
    downscale = args.downscale or checkpoint["downscale"]
    # Fill every render-geometry flag from the checkpoint unless overridden,
    # so an evaluation always renders with the same rasterizer settings the
    # checkpoint was trained with.
    for name in ("tile_size", "max_candidates", "tile_chunk", "near_plane"):
        if getattr(args, name) is None:
            setattr(args, name, checkpoint.get(name, saved.get(name)))
    if args.sh_degree is None:
        args.sh_degree = checkpoint.get("active_sh_degree")
        if args.sh_degree is None:
            args.sh_degree = checkpoint["sh_degree"]
    if args.output_dir is None:
        args.output_dir = os.path.dirname(os.path.abspath(args.checkpoint_path))
    os.makedirs(args.output_dir, exist_ok=True)

    data = SceneData(args.data_dir, scene_name, downscale, args.max_cache_gb,
                     device)
    background_name = (data.background_name if args.background == "auto"
                       else args.background)
    bg_value = 1.0 if background_name == "white" else 0.0
    background = torch.full((3,), bg_value, dtype=torch.float32, device=device)
    window = _gaussian_window(channels=3).to(device)

    print(f"Checkpoint: {args.checkpoint_path}")
    print(f"  scene {scene_name}, trained to step {checkpoint['step']} at "
          f"downscale {checkpoint['downscale']}, best val PSNR "
          f"{checkpoint['val_psnr']:.3f} dB, {checkpoint['num_gaussians']} "
          f"Gaussians at save time")
    print(f"  rendering at {data.height}x{data.width} with tile "
          f"{args.tile_size}, K={args.max_candidates}, "
          f"chunk {args.tile_chunk}, near plane {args.near_plane}, "
          f"background {background_name}, SH degree {args.sh_degree} "
          f"(of max {checkpoint['sh_degree']})")
    if args.sh_degree < checkpoint["sh_degree"]:
        print(f"  [note] the checkpoint holds degree-{checkpoint['sh_degree']} "
              f"coefficients but only degree {args.sh_degree} was active; "
              f"pass --sh-degree {checkpoint['sh_degree']} to use the rest")

    split_ids = {"train": 0, "val": 1, "test": 2}
    results = {}
    lines = []
    start = time.time()
    for split in args.splits:
        if split not in split_ids:
            raise SystemExit(f"unknown split {split!r}")
        indices = data.indices_for_split(split_ids[split])
        full_count = len(indices)
        if args.max_frames and len(indices) > args.max_frames:
            step = max(1, len(indices) // args.max_frames)
            indices = indices[::step][:args.max_frames]
        label = (f"{split} (all {full_count} JSON-listed frames)"
                 if len(indices) == full_count
                 else f"{split} (SUBSET: {len(indices)} of {full_count} "
                      f"JSON-listed frames)")
        t0 = time.time()
        mean_psnr, mean_ssim, per_frame = evaluate_split(
            scene_model, data, indices, args.sh_degree, args, background, window)
        results[split] = {"psnr": mean_psnr, "ssim": mean_ssim,
                          "count": len(indices), "full_count": full_count}
        lines.append(f"{label}: PSNR {mean_psnr:.3f} dB, "
                     f"SSIM {mean_ssim:.4f}  "
                     f"[{time.time() - t0:.1f}s, "
                     f"{1000 * (time.time() - t0) / len(indices):.0f} ms/frame]")
        print(lines[-1])
        best = max(per_frame, key=lambda r: r[1])
        worst = min(per_frame, key=lambda r: r[1])
        lines.append(f"    best  PSNR {best[1]:7.3f} dB  {best[0]}")
        lines.append(f"    worst PSNR {worst[1]:7.3f} dB  {worst[0]}")
        print(lines[-1])

    # ---- the overfitting check ------------------------------------------
    gap_lines = []
    if "train" in results and "test" in results:
        gap = results["train"]["psnr"] - results["test"]["psnr"]
        gap_ssim = results["train"]["ssim"] - results["test"]["ssim"]
        gap_lines.append(
            f"Train-vs-test gap (the overfitting check): "
            f"{gap:+.3f} dB PSNR, {gap_ssim:+.4f} SSIM "
            f"(train {results['train']['psnr']:.3f} / "
            f"test {results['test']['psnr']:.3f} dB).")
        gap_lines.append(
            "  A large positive gap means the Gaussians are fitting the 100 "
            "training views rather than the scene; a small or negative one "
            "means the test views are genuinely covered. With 100 training "
            "views and thousands of Gaussians this is the number to watch, "
            "not the train loss.")
        if results["train"]["count"] != results["train"]["full_count"]:
            gap_lines.append("  [note] at least one split was capped with "
                             "--max-frames, so this gap is a subset estimate.")
        for line in gap_lines:
            print(line)

    # ---- the Gaussians --------------------------------------------------
    stats = gaussian_summary(scene_model)
    opac = stats["opacity"]
    max_scale = stats["max_scale"]
    stat_lines = []
    stat_lines.append(f"Gaussians in the checkpoint: "
                      f"{stats['num_gaussians']} (initial point count was "
                      f"{saved.get('num_init_points', 'unknown')})")
    stat_lines.append(percentile_line("opacity", opac))
    stat_lines.append(percentile_line("max scale", max_scale))
    stat_lines.append(percentile_line("mean scale", stats["mean_scale"]))
    stat_lines.append(f"  quaternion norm range: "
                      f"{stats['quat_norm_min']:.6f} .. "
                      f"{stats['quat_norm_max']:.6f} "
                      f"(normalised at use, so a drift here is harmless)")
    extent = checkpoint.get("scene_extent")
    if extent:
        near_zero = int((opac < 0.01).sum())
        stat_lines.append(f"  opacity < 0.01: {near_zero} "
                          f"({100.0 * near_zero / len(opac):.2f}%) - these are "
                          f"candidates for the prune pass")
        big = int((max_scale > 0.1 * extent).sum())
        stat_lines.append(f"  max scale > 0.1 * scene_extent "
                          f"({0.1 * extent:.4f}): {big} "
                          f"({100.0 * big / len(max_scale):.2f}%) - these are "
                          f"candidates for the split pass")
    stat_lines.append("")
    stat_lines.append("opacity histogram (sigmoid of the opacity logit):")
    stat_lines.append(fmt_histogram(opac, np.linspace(0.0, 1.0, 11)))
    upper = float(max(np.percentile(max_scale, 99.5), 1e-6))
    stat_lines.append("")
    stat_lines.append(f"max-world-scale histogram (99.5th percentile "
                      f"{upper:.4f} as the last edge):")
    stat_lines.append(fmt_histogram(max_scale,
                                    np.linspace(float(max_scale.min()),
                                                upper, 11)))
    for line in stat_lines:
        print(line)

    # ---- the picture ----------------------------------------------------
    test_indices = data.indices_for_split(split_ids["test"])
    grid_indices = test_indices[:max(args.grid_frames, 0)]
    if grid_indices:
        renders, targets = [], []
        for index in grid_indices:
            image = render_frame(scene_model, data, index, args.sh_degree,
                                 args, background)
            renders.append(np.clip(image.detach().cpu().numpy() * 255.0, 0, 255)
                           .astype(np.uint8))
            targets.append(np.clip(
                data.target(index).permute(1, 2, 0).cpu().numpy() * 255.0,
                0, 255).astype(np.uint8))
        grid = make_pair_grid(renders, targets)
        if args.grid_scale != 1:
            from png_utils import downsample
            grid = downsample(grid, args.grid_scale)
        grid_path = os.path.join(args.output_dir, "render_vs_gt.png")
        write_png(grid_path, grid)
        keys = ", ".join(data.frame_key(i) for i in grid_indices)
        line = (f"Saved {grid_path}: {len(grid_indices)} held-out test cameras "
                f"({keys}), render on top and ground truth beneath. Encoded "
                f"by hand with stdlib zlib - no imaging library.")
        print(line)
        lines.append(line)

    # ---- record it ------------------------------------------------------
    header = [
        "3dgs-nerf-synthetic evaluation",
        "=" * 78,
        f"checkpoint        : {os.path.abspath(args.checkpoint_path)}",
        f"scene             : {scene_name}",
        f"trained to step   : {checkpoint['step']}",
        f"checkpoint's best val PSNR: {checkpoint['val_psnr']:.3f} dB",
        f"downscale         : {downscale} ({data.height}x{data.width})",
        f"tile / K / chunk  : {args.tile_size} / {args.max_candidates} / "
        f"{args.tile_chunk}",
        f"near plane        : {args.near_plane}",
        f"background        : {background_name}",
        f"SH degree         : {args.sh_degree} (checkpoint max "
        f"{checkpoint['sh_degree']})",
        f"test frames used  : only the frames transforms_test.json lists "
        f"(the test/ folder's other 400 PNGs are depth and normal maps)",
        f"wall clock        : {time.time() - start:.1f} s",
        "",
        "Metrics (PSNR in dB on [0,1] renders, SSIM with an 11x11 Gaussian",
        "window; both written by hand - no torchmetrics):",
        "",
    ]
    footer = [
        "",
        "Note on resolution: the published 3DGS figures are at 800x800 with a",
        "CUDA rasterizer and ~1-2M Gaussians. This pipeline renders with a",
        "pure-PyTorch tile rasterizer at a lower resolution, so these numbers",
        "are not comparable to those and are not presented as if they were.",
        "",
        "There is deliberately NO LPIPS (and no FID/Inception or any other",
        "pretrained metric): LPIPS needs a pretrained VGG/AlexNet feature",
        "extractor, which is against this folder's from-scratch rule.",
        "ARCHITECTURE.md states that LPIPS is out of scope for the 3DGS",
        "branch. Render quality is judged by render_vs_gt.png and by",
        "PSNR/SSIM on the held-out test split.",
        "",
        "The rasterizer bounds candidates to the top K per tile (here "
        f"K={args.max_candidates}),",
        "a deliberate approximation of the paper's CUDA tile rasterizer - see",
        "the pipeline README and train_3dgs.py --self-check.",
    ]
    metrics_path = os.path.join(args.output_dir, "eval_metrics.txt")
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("\n".join(header + lines + [""] + gap_lines + [""] + stat_lines
                          + footer) + "\n")
    print(f"Saved {metrics_path}")


if __name__ == "__main__":
    main()
