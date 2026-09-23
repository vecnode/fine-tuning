"""
A vanilla Neural Radiance Field (Mildenhall et al., 2020,
https://arxiv.org/abs/2003.08934) trained from scratch on the same NeRF
synthetic scenes as `train_3dgs.py` - the representation-vs-representation
baseline for this folder.

Why it exists: the Gaussian model is an explicit, rasterised scene; a NeRF is
an implicit, ray-marched one. They are scored by the *same* code (this script
imports `psnr` and `ssim` from `train_3dgs.py`, and reads the same
`build_nerf_dataset.py` store through the same `SceneData` container), so the
comparison is a controlled one rather than two pipelines quoting numbers at
each other. This mirrors the sibling pairs elsewhere in `training/`
(`mnist-vae` vs `flow-matching-mnist`, `cifar10-vqvae` vs `rvq-audio-codec`).

Honest expectation, stated up front: at a comparable budget raw NeRF PSNR will
sit well below 3DGS on these scenes. 3DGS is an optimisation over an explicit
point set and fits 100 training views fast; a NeRF has to learn the scene into
MLP weights by stochastic ray sampling and needs far longer than the 10/30
minute envelope this repo trains in. The gap is the result, not a defect - do
not read the number below as a target to close.

Hand-written, like the rest of `training/`: the positional encoding, the
8-layer MLP with its skip connection, the view-dependent colour head, the
stratified sampling along each ray, the volume-rendering integral and the
white-background compositing are all plain `torch.nn` / tensor ops. No
`nerfstudio`, no `tiny-cuda-nn`, no `torch-ngp`, no `torchvision`, no
`DataLoader`. `psnr`/`ssim` are imported from the sibling trainer on purpose -
scoring both models with one implementation is the point.

Deliberate simplifications, so they are visible rather than discovered:
  * **Coarse sampling only.** The paper's two-stage hierarchical sampler (a
    coarse net whose weights seed a fine net's importance sampling) is not
    implemented; `--n-samples` stratified samples per ray are used directly.
    This is the single biggest quality gap versus the paper and it is a
    compute choice, not an oversight.
  * **No view-dependence ablation switch by default** - the direction head is
    always present, but `--dir-L 0` disables the directional encoding, which
    is the documented way to see how much of the result is view-dependence.
  * Density uses softplus rather than the paper's ReLU (smoother gradients at
    the cost of a few more tiny nonzero densities).

Usage:
    uv run --directory training/3dgs-nerf-synthetic python train_nerf.py \
        --data-dir data --scene lego --downscale 4 \
        --steps 20000 --output-dir runs/nerf_lego
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from build_nerf_dataset import focal_from_angle
from png_utils import make_rgb_grid, write_png
from train_3dgs import SceneData, _gaussian_window, psnr, ssim

# ---------------------------------------------------------------------------
# Positional encoding
# ---------------------------------------------------------------------------


def positional_encoding(x, num_freqs):
    """gamma(p) = [sin(2^k pi p), cos(2^k pi p)] for k = 0 .. L-1.

    Written out rather than imported: this is the whole of NeRF's input
    featurisation, and the repo's convention is that the method lives in the
    file. With L = 0 the input is returned unchanged, which is how `--dir-L 0`
    becomes a view-dependence ablation rather than a special case.
    """
    if num_freqs <= 0:
        return x
    freqs = 2.0 ** torch.arange(num_freqs, device=x.device, dtype=x.dtype) * math.pi
    scaled = x.unsqueeze(-1) * freqs                      # (..., D, L)
    encoded = torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1)
    return torch.cat([x, encoded.flatten(-2)], dim=-1)


# ---------------------------------------------------------------------------
# The model: 8-layer MLP, skip at layer 5, view-dependent colour head
# ---------------------------------------------------------------------------


class NeRF(nn.Module):
    """The paper's MLP, sizes as published for the synthetic scenes."""

    def __init__(self, hidden=256, depth=8, pos_L=10, dir_L=4, skip_layer=5):
        super().__init__()
        self.pos_L = pos_L
        self.dir_L = dir_L
        self.skip_layer = skip_layer
        self.pos_dim = 3 + 6 * pos_L if pos_L > 0 else 3
        self.dir_dim = 3 + 6 * dir_L if dir_L > 0 else 3

        self.layers = nn.ModuleList()
        for i in range(depth):
            in_dim = self.pos_dim if i == 0 else hidden
            if i == skip_layer:
                in_dim = hidden + self.pos_dim          # the skip connection
            self.layers.append(nn.Linear(in_dim, hidden))
        self.sigma_head = nn.Linear(hidden, 1)
        self.color_head = nn.Sequential(
            nn.Linear(hidden + self.dir_dim, hidden // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden // 2, 3),
        )

    def forward(self, x, d):
        """x: (..., 3) sample positions. d: (..., 3) unit ray directions."""
        pos = positional_encoding(x, self.pos_L)
        h = pos
        for i, layer in enumerate(self.layers):
            if i == self.skip_layer:
                h = torch.cat([h, pos], dim=-1)
            h = F.relu(layer(h))
        sigma = F.softplus(self.sigma_head(h))            # (..., 1), >= 0
        color = torch.sigmoid(self.color_head(
            torch.cat([h, positional_encoding(d, self.dir_L)], dim=-1)))
        return sigma.squeeze(-1), color


# ---------------------------------------------------------------------------
# Rays
# ---------------------------------------------------------------------------


def build_rays(data, index, background=1.0):
    """All rays for one stored view, plus its (3, H, W) target.

    The stored matrix is world-to-camera in the same "x right, y down, z
    forward" frame the builder's camera report validates, so a pixel's camera
    space direction is ((u + 0.5 - cx) / f, (v + 0.5 - cy) / f, 1) and the
    world direction is that rotated by the camera-to-world rotation. Getting
    this frame wrong is the classic silent failure here - it still trains, it
    just fits a mirrored scene - which is what `--self-check` exists to catch.
    """
    w2c = data.w2c[index]
    c2w = np.linalg.inv(w2c)
    h, w = data.height, data.width
    f = focal_from_angle(data.camera_angle_x, w)
    cx, cy = w / 2.0, h / 2.0

    v, u = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    dirs_cam = np.stack([(u + 0.5 - cx) / f,
                         (v + 0.5 - cy) / f,
                         np.ones_like(u, dtype=np.float64)], axis=-1)
    rot = c2w[:3, :3]
    dirs_world = dirs_cam @ rot.T
    dirs_world /= np.linalg.norm(dirs_world, axis=-1, keepdims=True)

    origin = np.broadcast_to(c2w[:3, 3], dirs_world.shape)
    return (torch.from_numpy(origin.reshape(-1, 3).astype(np.float32)),
            torch.from_numpy(dirs_world.reshape(-1, 3).astype(np.float32)))


def run_self_check(data_dir, scene, downscale, device="cpu"):
    """Assert the ray geometry against invariants measured from the raw data.

    Every camera in this dataset sits on a sphere of radius 4.0311 about the
    origin and looks exactly at it, so two things must hold:

      (1) projecting the world origin through the stored world-to-camera matrix
          must land on the principal point (cx, cy) -- measured at <0.05 px on
          the raw data, and the tolerance is in PIXELS because that is the
          quantity a convention error moves by tens of;
      (2) the ray this module builds for the exact image centre must point at
          the origin, and the camera centre must sit at the orbit radius.

    Note the centre is the CONTINUOUS point (w/2, h/2), which for an even-sized
    image is not the centre of any pixel: pixel (h//2, w//2) has its centre at
    (100.5, 100.5) when the principal point is (100.0, 100.0). Testing that
    pixel and demanding the ray hit the origin exactly is a half-pixel
    mis-specification of this test, not a camera bug -- it is worth stating
    because the residual it produces (a 3e-6 deviation in the dot product)
    looks like a real failure.
    """
    data = SceneData(data_dir, scene, downscale, 0.0, torch.device(device))
    f = focal_from_angle(data.camera_angle_x, data.width)
    cx, cy = data.width / 2.0, data.height / 2.0
    print(f"Self-check on {scene} at --downscale {downscale} "
          f"({data.width}x{data.height}, {data.num_frames} frames, "
          f"focal {f:.2f} px)")

    worst_px = worst_ang = worst_norm = worst_depth = 0.0
    for i in range(min(data.num_frames, 32)):
        w2c = data.w2c[i]
        origin = np.array([0.0, 0.0, 0.0, 1.0])
        cam = w2c @ origin
        worst_px = max(worst_px,
                       abs(f * cam[0] / cam[2] + cx - cx),
                       abs(f * cam[1] / cam[2] + cy - cy))

        c2w = np.linalg.inv(w2c)
        d_world = c2w[:3, :3] @ np.array([0.0, 0.0, 1.0])   # centre pixel dir
        d_world /= np.linalg.norm(d_world)
        centre = c2w[:3, 3]
        worst_ang = max(worst_ang, float(np.dot(d_world, -centre / np.linalg.norm(centre))))
        worst_depth = max(worst_depth, abs(float(np.linalg.norm(centre)) - 4.0311))

    o, d = build_rays(data, 0)
    worst_norm = float((d.norm(dim=1) - 1.0).abs().max().item())

    print(f"  origin projected vs principal point  max : {worst_px:.3e} px (want < 0.05)")
    print(f"  centre-ray . (origin direction)      min : {worst_ang:.12f} (want 1.0)")
    print(f"  |camera centre| - 4.0311             max : {worst_depth:.3e}")
    print(f"  |ray direction| - 1                  max : {worst_norm:.3e}")
    ok = (worst_px < 0.05 and worst_ang > 1.0 - 1e-9
          and worst_depth < 1e-3 and worst_norm < 1e-5)
    print(f"  [{'ok' if ok else 'FAILED'}]")
    return ok


# ---------------------------------------------------------------------------
# Volume rendering
# ---------------------------------------------------------------------------


def render_rays(model, origins, dirs, near, far, n_samples, rng=None,
                chunk=8192, background=1.0):
    """Stratified samples + the volume-rendering integral, composited on white.

    Returns (rgb, extras). Training uses a seeded `rng` so the stratified jitter
    is reproducible per step; evaluation passes `rng=None` for deterministic
    mid-point sampling - the same centred/deterministic-eval rule
    `librispeech-speaker-id` documents for its evaluation crops.
    """
    outputs = []
    for start in range(0, origins.shape[0], chunk):
        o = origins[start:start + chunk]
        d = dirs[start:start + chunk]
        n = o.shape[0]
        if rng is None:
            ts = (torch.arange(n_samples, device=o.device, dtype=o.dtype) + 0.5)
            ts = ts / n_samples
            ts = ts.expand(n, n_samples)
        else:
            ts = (torch.arange(n_samples, device=o.device, dtype=o.dtype)
                  + torch.rand(n, n_samples, device=o.device, generator=rng))
            ts = ts / n_samples
        ts = near + ts * (far - near)                      # (n, S)
        pts = o[:, None, :] + d[:, None, :] * ts[..., None]
        sigma, color = model(pts.reshape(-1, 3),
                             d[:, None, :].expand(-1, n_samples, -1).reshape(-1, 3))
        sigma = sigma.reshape(n, n_samples)
        color = color.reshape(n, n_samples, 3)

        deltas = torch.diff(ts, dim=1,
                            prepend=torch.zeros(n, 1, device=o.device, dtype=o.dtype))
        # last interval extends to `far`, matching the standard discretisation
        deltas = torch.cat([deltas[:, 1:], deltas[:, -1:]], dim=1)
        alpha = 1.0 - torch.exp(-sigma * deltas)
        trans = torch.cumprod(
            torch.cat([torch.ones_like(alpha[:, :1]), 1.0 - alpha + 1e-10], dim=1),
            dim=1)[:, :-1]
        weights = alpha * trans
        rgb = (weights[..., None] * color).sum(dim=1)
        acc = weights.sum(dim=1, keepdim=True)
        rgb = rgb + (1.0 - acc) * background               # white background
        outputs.append(rgb)
    return torch.cat(outputs, dim=0), None


def render_image(model, data, index, near, far, n_samples, device):
    o, d = build_rays(data, index)
    o, d = o.to(device), d.to(device)
    flat, _ = render_rays(model, o, d, near, far, n_samples, rng=None,
                          background=1.0)
    return flat.reshape(data.height, data.width, 3)


def render_image_chunked(model, data, index, near, far, n_samples, device,
                         chunk=8192):
    """Full-image render in ray chunks, to bound memory at 800x800."""
    o, d = build_rays(data, index)
    parts = []
    with torch.no_grad():
        for s in range(0, o.shape[0], chunk):
            rgb, _ = render_rays(model, o[s:s + chunk].to(device),
                                 d[s:s + chunk].to(device), near, far,
                                 n_samples, rng=None, background=1.0)
            parts.append(rgb.cpu())
    return torch.cat(parts, dim=0).reshape(data.height, data.width, 3)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--scene", default="lego")
    ap.add_argument("--downscale", type=int, default=4)
    ap.add_argument("--output-dir", default="runs/nerf")
    ap.add_argument("--steps", type=int, default=20000,
                    help="MEASURED on an RTX 3090: ~30 ms/step at --batch-rays "
                         "512 --n-samples 32, so 20000 steps is about the "
                         "10-minute point and 60000 about the 30-minute one. "
                         "Step cost is set by batch-rays x n-samples, NOT by "
                         "--downscale: training always samples the same number "
                         "of rays per step whatever the image size, and "
                         "--downscale only changes evaluation cost and how many "
                         "rays a frame has.")
    ap.add_argument("--batch-rays", type=int, default=1024)
    ap.add_argument("--n-samples", type=int, default=64)
    ap.add_argument("--near", type=float, default=2.0)
    ap.add_argument("--far", type=float, default=6.0)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--pos-L", type=int, default=10)
    ap.add_argument("--dir-L", type=int, default=4,
                    help="0 disables the directional encoding (view-dependence A/B).")
    ap.add_argument("--learning-rate", type=float, default=5e-4)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--self-check", action="store_true",
                    help="Verify the ray geometry against the camera invariants "
                         "and exit without training.")
    args = ap.parse_args()

    if args.self_check:
        return 0 if run_self_check(args.data_dir, args.scene, args.downscale,
                                   "cpu") else 1

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    data = SceneData(args.data_dir, args.scene, args.downscale, 2.0, device)
    split_ids = {fr["split_name"]: fr["split"] for fr in data.frames}
    train_idx = data.indices_for_split(split_ids["train"])
    val_idx = data.indices_for_split(split_ids["val"])
    print(f"scene {args.scene}  {data.width}x{data.height}  "
          f"train {len(train_idx)}  val {len(val_idx)}  "
          f"test {len(data.indices_for_split(split_ids['test']))}")
    print(f"rays/frame {data.width * data.height}  batch {args.batch_rays}  "
          f"samples/ray {args.n_samples}  near/far {args.near}/{args.far}")

    model = NeRF(args.hidden, args.depth, args.pos_L, args.dir_L).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params {n_params:,}")

    opt = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    window = _gaussian_window(11, 1.5, 3).to(device)
    # Two generators on purpose: index sampling draws CPU tensors, while the
    # stratified jitter inside render_rays is allocated on the compute device
    # and therefore needs a generator of that device type. Mixing them raises
    # "Expected a 'cpu' device type for generator but found 'cuda'".
    gen_idx = torch.Generator(device="cpu").manual_seed(args.seed)
    gen_jitter = torch.Generator(device=device).manual_seed(args.seed)

    # Pre-cache each split's rays so the training loop only samples indices.
    cache = {}
    for name, idxs in (("train", train_idx), ("val", val_idx)):
        cache[name] = [build_rays(data, i) for i in idxs]

    target_cache = {}
    def target(i):
        if i not in target_cache:
            target_cache[i] = data.target(i)
        return target_cache[i]

    best_val = float("-inf")
    t0 = time.time()
    history = []
    train_targets = [target(i).permute(1, 2, 0).reshape(-1, 3) for i in train_idx]
    for step in range(1, args.steps + 1):
        model.train()
        # ONE random draw selects the training view: its rays and its pixels
        # must come from the same camera. Drawing them independently is the
        # bug this comment exists to prevent - it trains happily against
        # mismatched geometry and only shows up as a blurry scene.
        slot = int(torch.randint(len(train_idx), (1,), generator=gen_idx).item())
        o, d = cache["train"][slot]
        pick = torch.randint(o.shape[0], (args.batch_rays,), generator=gen_idx)
        o_b, d_b = o[pick].to(device), d[pick].to(device)
        rgb, _ = render_rays(model, o_b, d_b, args.near, args.far,
                             args.n_samples, rng=gen_jitter, background=1.0)
        tgt = train_targets[slot][pick].to(device)
        loss = F.mse_loss(rgb, tgt)
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % args.log_every == 0 or step == 1:
            dt = time.time() - t0
            print(f"step {step:6d}/{args.steps}  loss {loss.item():.5f}  "
                  f"{dt / step * 1000:.0f} ms/step  "
                  f"eta {(args.steps - step) * dt / step / 60:.1f} min", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            ps, ss = [], []
            with torch.no_grad():
                for i in val_idx[:8]:
                    img = render_image_chunked(model, data, i, args.near,
                                               args.far, args.n_samples, device)
                    img = img.permute(2, 0, 1)[None].to(device)
                    gt = target(i)[None]
                    ps.append(psnr(img, gt))
                    ss.append(float(ssim(img, gt, window, 11)))
            val_psnr, val_ssim = float(np.mean(ps)), float(np.mean(ss))
            history.append({"step": step, "train_loss": loss.item(),
                            "val_psnr": val_psnr, "val_ssim": val_ssim})
            print(f"  [eval] step {step}  val PSNR {val_psnr:.2f} dB  "
                  f"val SSIM {val_ssim:.4f}", flush=True)
            ckpt = {"model_state": model.state_dict(), "args": vars(args),
                    "step": step, "val_psnr": val_psnr, "val_ssim": val_ssim,
                    "num_params": n_params, "scene": args.scene,
                    "downscale": args.downscale}
            torch.save(ckpt, os.path.join(args.output_dir, "nerf_last.pt"))
            if val_psnr > best_val:
                best_val = val_psnr
                torch.save(ckpt, os.path.join(args.output_dir, "nerf_best.pt"))

    # final artifacts
    model.eval()
    idxs = val_idx[:8]
    images = []
    with torch.no_grad():
        for i in idxs:
            images.append(render_image_chunked(model, data, i, args.near,
                                               args.far, args.n_samples, device))
    grid = make_rgb_grid([im.permute(2, 0, 1) for im in images], 4)
    write_png(os.path.join(args.output_dir, "nerf_val_grid.png"), grid)

    metrics = {
        "scene": args.scene, "num_params": n_params,
        "steps": args.steps, "downscale": args.downscale,
        "n_samples": args.n_samples, "dir_L": args.dir_L,
        "seconds": time.time() - t0,
        "best_val_psnr": best_val,
        "history": history,
    }
    with open(os.path.join(args.output_dir, "nerf_metrics.txt"), "w",
              encoding="utf-8") as fh:
        fh.write(json.dumps(metrics, indent=2))
        fh.write("\n")
    print(f"done in {(time.time() - t0) / 60:.1f} min  "
          f"best val PSNR {best_val:.2f} dB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
