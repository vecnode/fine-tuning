"""
3D Gaussian Splatting (Kerbl et al., "3D Gaussian Splatting for Real-Time
Radiance Field Rendering", SIGGRAPH 2023), written by hand and trained from
scratch on the NeRF synthetic scenes.

No `nerfstudio`, no `gsplat`, no `diff-gaussian-rasterization`, no `plyfile`,
no `torchvision`, no `DataLoader`. Everything the reference implementation
hides in a CUDA kernel - the covariance projection, the tile binning, the
depth sort, the alpha compositing, the spherical-harmonics view dependence -
is plain PyTorch below, so the whole method is readable and every gradient
comes from autograd.

What is implemented here, in the order the forward pass needs it:

  1. The camera model. `camera_angle_x` (the only intrinsic the NeRF
     synthetic JSONs ship) becomes a focal length at the render resolution;
     the world-to-camera matrix was built and asserted in
     build_nerf_dataset.py.
  2. `build_cov3d`: Sigma = R S S^T R^T from the per-Gaussian log-scale and
     rotation quaternion.
  3. `project_gaussians`: the perspective projection
     Sigma' = J W Sigma W^T J^T with the standard Jacobian, upper-left 2x2,
     plus the paper's 0.3 anti-alias term on the diagonal.
  4. `rasterize`: a tile-based differentiable rasterizer. Per tile it scores
     every Gaussian by peak alpha where its 3-sigma bounding box overlaps,
     takes `torch.topk` to bound the candidates, sorts them by depth and
     composites front-to-back.
  5. `ssim` + `l1_ssim_loss`: L1 + 0.2 * (1 - SSIM), both metrics written by
     hand.
  6. `densify_and_prune`: the paper's adaptive density control - clone small
     Gaussians with large positional gradients, split large ones, prune low
     opacity, periodically reset opacities - with the Adam moments carried
     through the parameter surgery so the optimizer state survives.
  7. `scene_extent` from the camera orbit radius, `distCUDA2`-style random
     initialisation inside the scene bounding box (there is no COLMAP point
     cloud in this dataset), per-parameter Adam learning rates with the
     exponential position schedule, and the 0 -> max SH degree ramp.

THE DELIBERATE DEVIATION, stated here and in the README because it must not
be hidden: `rasterize` bounds the candidates per tile to the top K by peak
alpha (default 64). The CUDA tile rasterizer in the paper keeps *every*
Gaussian whose tile overlaps, sorted globally, so it is exact up to float
precision; this one is an approximation whose error grows with Gaussian
density and with how much the per-tile top-K misses (a faint Gaussian
underneath a bright one can be dropped, and the dropped transmittance shows
up as background bleeding through). `--self-check` measures what is left of
that error in the limit where it should be exactly zero: with K >= the number
of Gaussians the two paths must agree to float precision, and the discrepancy
actually measured is printed and recorded in the README.

Resolution is the other honest trade. The reference runs at 800x800 with a
CUDA kernel; a pure-PyTorch rasterizer doing the same is orders of magnitude
slower, so this defaults to --downscale 2 (400x400) and documents
--downscale 4 (200x200) as the fast configuration. The published 3DGS PSNR
figures are at 800x800 with ~30k iterations and ~1-2M Gaussians; the numbers
this pipeline reports are not comparable to them and the README says so.

Usage:
    uv run --directory training/3dgs-nerf-synthetic python train_3dgs.py \
        --data-dir data \
        --scene lego \
        --downscale 2 \
        --iters 8000 \
        --sh-degree 1 \
        --output-dir runs/lego_3dgs
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from png_utils import make_pair_grid, write_png
# The trainer imports the *builder's* camera conversion on purpose: the
# --self-check builds a synthetic camera through the same OpenGL -> forward
# path the dataset is built with, so it exercises the real convention instead
# of a second copy of it that could drift.
from build_nerf_dataset import world_to_camera


# --------------------------------------------------------------------------
# Spherical harmonics (real basis, degrees 0-3), written out
# --------------------------------------------------------------------------

SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005,
         -1.0925484305920792, 0.5462742152960396]
SH_C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658,
         0.3731763325901154, -0.4570457994644658, 1.445305721320277,
         -0.5900435899266435]
MAX_SH_COEFFS = 16          # degrees 0..3


def eval_sh(degree, sh_dc, sh_rest, dirs):
    """Evaluate the real spherical-harmonic colour basis up to `degree`.

    sh_dc is (N, 1, 3) and sh_rest is (N, 15, 3), so `sh_rest[:, k]` is the
    global coefficient k+1 - the same split the reference implementation uses,
    because the DC term gets its own learning rate. dirs are unit vectors.

    The result is the SH reconstruction in the same units as the stored
    features; the caller adds the 0.5 offset that `RGB2SH` removed, so a
    zero feature vector renders as mid grey. That is exactly the state this
    pipeline starts from, since the random initialisation has no colours.
    """
    result = SH_C0 * sh_dc[:, 0]                       # (N, 3)
    if degree > 0:
        x, y, z = dirs[:, 0:1], dirs[:, 1:2], dirs[:, 2:3]
        result = (result - SH_C1 * y * sh_rest[:, 0]
                  + SH_C1 * z * sh_rest[:, 1] - SH_C1 * x * sh_rest[:, 2])
        if degree > 1:
            xx, yy, zz = x * x, y * y, z * z
            xy, yz, xz = x * y, y * z, x * z
            result = (result
                      + SH_C2[0] * xy * sh_rest[:, 3]
                      + SH_C2[1] * yz * sh_rest[:, 4]
                      + SH_C2[2] * (2 * zz - xx - yy) * sh_rest[:, 5]
                      + SH_C2[3] * xz * sh_rest[:, 6]
                      + SH_C2[4] * (xx - yy) * sh_rest[:, 7])
            if degree > 2:
                result = (result
                          + SH_C3[0] * y * (3 * xx - yy) * sh_rest[:, 8]
                          + SH_C3[1] * xy * z * sh_rest[:, 9]
                          + SH_C3[2] * y * (4 * zz - xx - yy) * sh_rest[:, 10]
                          + SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * sh_rest[:, 11]
                          + SH_C3[4] * x * (4 * zz - xx - yy) * sh_rest[:, 12]
                          + SH_C3[5] * z * (xx - yy) * sh_rest[:, 13]
                          + SH_C3[6] * x * (xx - 3 * yy) * sh_rest[:, 14])
    return 0.5 + result


def rgb_to_sh(rgb):
    """The inverse of the DC term's `+ 0.5`, for reference / tests."""
    return (rgb - 0.5) / SH_C0


# --------------------------------------------------------------------------
# Geometry: quaternion -> rotation, scale+rotation -> covariance, projection
# --------------------------------------------------------------------------

def quat_to_rotmat(quats):
    """(N, 4) quaternion (w, x, y, z), normalized, -> (N, 3, 3) rotation
    matrices. Written out rather than taken from a library; this is the same
    wxyz convention the reference implementation stores."""
    q = quats / torch.clamp(quats.norm(dim=-1, keepdim=True), min=1e-12)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    n = q.shape[0]
    rot = torch.empty((n, 3, 3), dtype=q.dtype, device=q.device)
    rot[:, 0, 0] = 1 - 2 * (y * y + z * z)
    rot[:, 0, 1] = 2 * (x * y - w * z)
    rot[:, 0, 2] = 2 * (x * z + w * y)
    rot[:, 1, 0] = 2 * (x * y + w * z)
    rot[:, 1, 1] = 1 - 2 * (x * x + z * z)
    rot[:, 1, 2] = 2 * (y * z - w * x)
    rot[:, 2, 0] = 2 * (x * z - w * y)
    rot[:, 2, 1] = 2 * (y * z + w * x)
    rot[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return rot


def build_cov3d(log_scales, quats):
    """Sigma = R S S^T R^T, as (N, 3, 3) world-space covariances."""
    rot = quat_to_rotmat(quats)
    scaled = rot * torch.exp(log_scales)[:, None, :]      # R @ diag(s)
    return scaled @ scaled.transpose(1, 2)


def inverse_cov2d(cov2d):
    """(N, 2, 2) -> the inverse, returned as (N, 3) = (inv00, inv01, inv11)
    in the upper triangle. The rasterizer's exponent is
        -0.5 * (inv00*dx^2 + inv11*dy^2) - inv01*dx*dy
    which is -0.5 * d^T Sigma^-1 d written out, so the 2 is folded into the
    cross term instead of being applied twice."""
    a, b, c = cov2d[:, 0, 0], cov2d[:, 0, 1], cov2d[:, 1, 1]
    det = a * c - b * b
    det = torch.where(det.abs() < 1e-12, torch.full_like(det, 1e-12), det)
    inv_det = 1.0 / det
    return torch.stack([c * inv_det, -b * inv_det, a * inv_det], dim=-1)


def max_eigenvalue_2x2(cov2d):
    """Largest eigenvalue of a symmetric 2x2 [[a, b], [b, c]], in closed
    form: mid + sqrt(((a-c)/2)^2 + b^2). Used for the 3-sigma screen extent."""
    a, b, c = cov2d[:, 0, 0], cov2d[:, 0, 1], cov2d[:, 1, 1]
    mid = 0.5 * (a + c)
    rad = torch.sqrt(torch.clamp(0.25 * (a - c) ** 2 + b * b, min=0.0))
    return mid + rad


class Camera:
    """One NeRF-synthetic view: world-to-camera, focal length in pixels at
    the render resolution, principal point at the image centre."""

    def __init__(self, w2c, camera_angle_x, width, height, device,
                 dtype=torch.float32):
        self.w2c = torch.as_tensor(w2c, dtype=dtype, device=device)
        self.width = width
        self.height = height
        self.focal = 0.5 * width / math.tan(0.5 * camera_angle_x)
        self.cx = width / 2.0
        self.cy = height / 2.0
        # Camera centre in world space: C = -R^T t for a rigid world-to-camera.
        rot, trans = self.w2c[:3, :3], self.w2c[:3, 3]
        self.center = -rot.transpose(0, 1) @ trans

    def pixel_centers(self, device):
        ys = torch.arange(self.height, dtype=torch.float32, device=device)
        xs = torch.arange(self.width, dtype=torch.float32, device=device)
        return ys, xs


# --------------------------------------------------------------------------
# The Gaussian scene
# --------------------------------------------------------------------------

PARAM_NAMES = ["means", "log_scales", "quats", "opacity_logits", "sh_dc", "sh_rest"]


def nearest_neighbour_dist2(points):
    """Mean *squared* distance to the 3 nearest neighbours, the quantity the
    reference implementation's `distCUDA2` kernel produces to size the
    initial Gaussians. Brute force in row chunks - at the 5k-100k point
    counts this pipeline initialises from, an exact O(N^2) pass in blocks is
    a second or two, and writing it out keeps the heuristic visible.

    `torch.cdist` returns distances, not squared distances, so the squaring
    is explicit: taking sqrt of the distance instead would make the initial
    Gaussians ~4x too large (measured: 0.326 vs 0.087 world units for 2000
    points in lego's object box), and an initial Gaussian 0.33 units across
    at a 4-unit camera distance covers a sixth of the image on its own.
    """
    n = points.shape[0]
    k = min(3, n - 1)
    dist2 = torch.empty(n, dtype=points.dtype, device=points.device)
    chunk = max(1, int(2e6 // max(n, 1)))
    rows = torch.arange(n, device=points.device)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        d = torch.cdist(points[start:end], points).pow(2)      # (b, n)
        d[torch.arange(end - start, device=points.device),
          rows[start:end]] = float("inf")
        dist2[start:end] = d.topk(k, dim=1, largest=False).values.mean(dim=1)
    return dist2


class GaussianScene(nn.Module):
    """The optimizable parameters of the scene: one mean, one anisotropic
    log-scale, one rotation quaternion, one opacity logit and 16 SH
    coefficients (1 DC + 15 higher-order) per Gaussian."""

    def __init__(self, num_points, init_bbox_min, init_bbox_max, seed, device):
        super().__init__()
        gen = torch.Generator(device="cpu").manual_seed(seed)
        # Random initialisation inside the scene's object bounding box, which
        # build_nerf_dataset.py carved from the ground-truth silhouettes. The
        # NeRF synthetic drop ships no COLMAP points (and therefore no
        # per-point colours), so this is the paper's documented random-init
        # fallback: uniform points in a box, sized from the mean squared
        # distance to the 3 nearest neighbours, opacity at 0.1, and SH at zero
        # - which renders as uniform mid grey until the colours are learned.
        low = torch.as_tensor(init_bbox_min, dtype=torch.float32)
        high = torch.as_tensor(init_bbox_max, dtype=torch.float32)
        points = low + (high - low) * torch.rand(num_points, 3, generator=gen)
        dist2 = torch.clamp_min(nearest_neighbour_dist2(points), 1e-7)
        self.means = nn.Parameter(points.to(device))
        self.log_scales = nn.Parameter(torch.log(torch.sqrt(dist2))[:, None]
                                       .repeat(1, 3).to(device))
        quats = torch.zeros(num_points, 4)
        quats[:, 0] = 1.0
        self.quats = nn.Parameter(quats.to(device))
        self.opacity_logits = nn.Parameter(
            torch.full((num_points, 1), math.log(0.1 / 0.9), device=device)
        )
        self.sh_dc = nn.Parameter(torch.zeros(num_points, 1, 3, device=device))
        self.sh_rest = nn.Parameter(
            torch.zeros(num_points, MAX_SH_COEFFS - 1, 3, device=device)
        )

    def num_gaussians(self):
        return self.means.shape[0]

    def scaling(self):
        return torch.exp(self.log_scales)

    def opacity(self):
        return torch.sigmoid(self.opacity_logits)[:, 0]


class DensificationStats:
    """The running statistics the densification heuristic reads: the summed
    screen-space mean gradient, how many times each Gaussian was visible, and
    its largest screen radius since the last densification pass. All three
    are index-aligned with the parameters and are subset/extended in lockstep
    with them."""

    def __init__(self, num_points, device):
        self.xyz_gradient_accum = torch.zeros(num_points, 1, device=device)
        self.denom = torch.zeros(num_points, 1, device=device)
        self.max_radii2D = torch.zeros(num_points, device=device)

    def add(self, mean2d_grad, radius, visible):
        # Assert rather than assume: the statistics are index-aligned with the
        # parameters, so a densify/prune pass that resizes one and not the
        # other shows up here as a sentence instead of an IndexError deep in
        # an in-place update several hundred steps later. (That is exactly how
        # the prune path's missing stats resize was found.)
        if mean2d_grad is not None and mean2d_grad.shape[0] != self.denom.shape[0]:
            raise RuntimeError(
                f"densification statistics are out of sync with the scene: "
                f"{self.denom.shape[0]} rows of accumulator vs "
                f"{mean2d_grad.shape[0]} Gaussians. A densify/prune pass "
                f"resized the parameters without resizing the statistics."
            )
        if visible.shape[0] != self.denom.shape[0]:
            raise RuntimeError(
                f"visibility mask has {visible.shape[0]} entries but the "
                f"accumulator has {self.denom.shape[0]}"
            )
        if mean2d_grad is not None:
            norm = torch.norm(mean2d_grad[:, :2], dim=-1)
            self.xyz_gradient_accum[visible, 0] += norm[visible]
            self.denom[visible, 0] += 1.0
        self.max_radii2D[visible] = torch.maximum(self.max_radii2D[visible],
                                                  radius[visible])

    def subset(self, keep_mask, num_added):
        def take(t):
            kept = t[keep_mask]
            if num_added == 0:
                return kept
            pad = torch.zeros((num_added,) + tuple(t.shape[1:]),
                              dtype=t.dtype, device=t.device)
            return torch.cat([kept, pad], dim=0)

        new = DensificationStats.__new__(DensificationStats)
        new.xyz_gradient_accum = take(self.xyz_gradient_accum)
        new.denom = take(self.denom)
        new.max_radii2D = take(self.max_radii2D)
        return new

    def clear_gradient(self):
        self.xyz_gradient_accum.zero_()
        self.denom.zero_()


# --------------------------------------------------------------------------
# Projection
# --------------------------------------------------------------------------

def project_gaussians(scene, camera, near_plane=0.2):
    """Every per-Gaussian screen-space quantity the rasterizer needs.

    Sigma' = J W Sigma W^T J^T with

        J = [[ f/z,   0,  -f*x/z^2],
             [   0, f/z,  -f*y/z^2]]

    the standard perspective Jacobian at the Gaussian's own mean. The
    upper-left 2x2 is kept and the paper's 0.3 is added to its diagonal,
    which is the anti-aliasing term: it stops a Gaussian from collapsing to
    a sub-pixel spike as it approaches the image plane.

    The projection matrices W and J are **detached**. That is what the
    reference CUDA implementation does - it propagates dL/dSigma' back to
    Sigma through W and J but does not differentiate the projection itself -
    and it keeps the gradient path to scale/rotation clean. Gradients to the
    mean still flow through the full non-linear projection, because the
    screen-space mean is needed both for rendering and for the
    densification statistic.

    Returns a dict; `mean2d` is returned with `retain_grad()` set so the
    training loop can read its gradient after backward (that is the
    `xyz_gradient_accum` input to densification).
    """
    cov3d = build_cov3d(scene.log_scales, scene.quats)
    means = scene.means

    rot = camera.w2c[:3, :3]
    trans = camera.w2c[:3, 3]
    cam = means @ rot.transpose(0, 1) + trans                # (N, 3)
    x, y, z = cam[:, 0], cam[:, 1], cam[:, 2]

    # Rotate the covariance into camera space with the detached rotation.
    rot_d = rot.detach()
    cov_cam = rot_d @ cov3d @ rot_d.transpose(0, 1)

    # Perspective Jacobian, detached except for its role in mean2d below.
    z_safe = torch.clamp(z.detach(), min=1e-6)
    n = means.shape[0]
    jac = torch.zeros(n, 2, 3, dtype=means.dtype, device=means.device)
    jac[:, 0, 0] = camera.focal / z_safe
    jac[:, 0, 2] = -camera.focal * x.detach() / (z_safe * z_safe)
    jac[:, 1, 1] = camera.focal / z_safe
    jac[:, 1, 2] = -camera.focal * y.detach() / (z_safe * z_safe)

    cov2d = jac @ cov_cam @ jac.transpose(1, 2)              # (N, 2, 2)
    blur = torch.zeros_like(cov2d)
    blur[:, 0, 0] = 0.3                                      # anti-aliasing
    blur[:, 1, 1] = 0.3
    cov2d = cov2d + blur

    z_grad_safe = torch.clamp(z, min=1e-6)
    mean2d = torch.stack([camera.focal * x / z_grad_safe + camera.cx,
                          camera.focal * y / z_grad_safe + camera.cy], dim=-1)
    if mean2d.requires_grad:
        # Not under torch.no_grad() (evaluation / previews), where the tensor
        # has no graph to retain a gradient on.
        mean2d.retain_grad()

    radius = torch.ceil(3.0 * torch.sqrt(torch.clamp(
        max_eigenvalue_2x2(cov2d.detach()), min=0.0)))
    return {
        "mean2d": mean2d,
        "depth": z,
        "radius": radius,
        "inv_cov": inverse_cov2d(cov2d),
        "cov2d": cov2d,
    }


def gaussian_colors(scene, camera, sh_degree):
    """Per-Gaussian RGB from the SH coefficients.

    The view direction is a single constant per Gaussian - from the camera
    centre to the Gaussian's mean - rather than the paper's per-pixel
    direction. That is a documented approximation: at the resolutions this
    pipeline renders (200-400 px) a Gaussian covers few enough pixels that
    the direction barely changes across one, and the reference CUDA kernel
    likewise does not propagate any gradient through the direction (it
    treats it as a constant and only differentiates the SH coefficients), so
    the gradient path is identical. `--sh-degree 0` removes view dependence
    entirely and is the A/B for it.
    """
    direction = scene.means.detach() - camera.center
    direction = direction / torch.clamp(direction.norm(dim=-1, keepdim=True),
                                        min=1e-12)
    colors = eval_sh(sh_degree, scene.sh_dc, scene.sh_rest, direction)
    # Negative radiance is unphysical and only ever makes the loss worse, so
    # it is clamped at 0. The upper end is deliberately left unclamped: the
    # L1/SSIM objective is what should pull an over-bright Gaussian down.
    return torch.clamp_min(colors, 0.0)


# --------------------------------------------------------------------------
# The tile-based differentiable rasterizer
# --------------------------------------------------------------------------

def rasterize(mean2d, inv_cov, depth, opacity, colors, radius,
              width, height, tile_size, max_candidates, tile_chunk,
              near_plane, background):
    """Tile-based differentiable rasterizer, pure PyTorch.

    Algorithm, per chunk of tiles:

      1. Score every Gaussian by its peak alpha (its opacity, since the
         2D Gaussian's exponent is 0 at its own centre) where its 3-sigma
         bounding box overlaps the tile, and -inf everywhere else. The
         scoring pass runs under `torch.no_grad()`: which candidates a tile
         keeps is a hard, non-differentiable choice, exactly like the CUDA
         kernel's per-tile range assignment.
      2. `torch.topk` that (T, N) score matrix down to K candidates per tile.
         This is the deliberate approximation - see the module docstring.
      3. Gather the K candidates per tile, sort them by depth (front to
         back), and evaluate the 2D Gaussian at every pixel of the tile:
         alpha = min(0.99, opacity * exp(-0.5 d^T Sigma'^-1 d)).
         The reference kernel clamps at 0.99 for the same reason - a single
         Gaussian can never fully saturate a pixel's transmittance.
      4. Composite front to back with the standard weights
         w_i = alpha_i * prod_{j<i} (1 - alpha_j), and blend what is left of
         the transmittance against the background colour.
      5. Scatter the tiles back into the full image.

    Returns (image (H, W, 3), tile-transmittance map) where the transmittance
    is the composited prod(1 - alpha) over the retained candidates.
    """
    device = mean2d.device
    num_gaussians = mean2d.shape[0]
    k = int(min(max_candidates, num_gaussians))

    tiles_x = (width + tile_size - 1) // tile_size
    tiles_y = (height + tile_size - 1) // tile_size
    num_tiles = tiles_x * tiles_y

    tile_ids = torch.arange(num_tiles, device=device)
    tile_x0 = (tile_ids % tiles_x).float() * tile_size
    tile_y0 = torch.div(tile_ids, tiles_x, rounding_mode="floor").float() * tile_size

    # Pixel offsets inside a tile, (P, 2), pixel centres at integer coords.
    offs = torch.arange(tile_size, device=device, dtype=torch.float32)
    oy, ox = torch.meshgrid(offs, offs, indexing="ij")
    px_local = ox.reshape(-1)
    py_local = oy.reshape(-1)
    pixels_per_tile = tile_size * tile_size

    visible = (depth > near_plane) & (radius > 0)
    mu_x, mu_y = mean2d[:, 0], mean2d[:, 1]

    tile_images = torch.zeros(num_tiles, pixels_per_tile, 3,
                              dtype=mean2d.dtype, device=device)
    tile_trans = torch.zeros(num_tiles, pixels_per_tile,
                             dtype=mean2d.dtype, device=device)

    for start in range(0, num_tiles, tile_chunk):
        end = min(start + tile_chunk, num_tiles)
        tx0 = tile_x0[start:end]
        ty0 = tile_y0[start:end]

        with torch.no_grad():
            # Axis-aligned 3-sigma bounding box vs the tile's pixel extent.
            overlap_x = ((mu_x[None, :] + radius[None, :] >= tx0[:, None]) &
                         (mu_x[None, :] - radius[None, :]
                          <= tx0[:, None] + (tile_size - 1)))
            overlap_y = ((mu_y[None, :] + radius[None, :] >= ty0[:, None]) &
                         (mu_y[None, :] - radius[None, :]
                          <= ty0[:, None] + (tile_size - 1)))
            scores = torch.where(overlap_x & overlap_y & visible[None, :],
                                 opacity[None, :],
                                 torch.full((), float("-inf"),
                                            dtype=opacity.dtype, device=device))
            _top_scores, top_index = torch.topk(scores, k, dim=1)   # (T, K)
            # A tile with fewer than K overlapping Gaussians gets -inf
            # fillers; those must not contribute anything.
            cand_valid = torch.isfinite(_top_scores)

        idx = top_index
        cand_mean = mean2d[idx]                      # (T, K, 2)
        cand_inv = inv_cov[idx]                      # (T, K, 3)
        cand_depth = depth[idx]                      # (T, K)
        cand_alpha_peak = opacity[idx]               # (T, K)
        cand_color = colors[idx]                     # (T, K, 3)

        cand_valid = cand_valid & (cand_depth > near_plane)
        # Push invalid candidates to the far end so the front-to-back sort
        # leaves them last, where alpha = 0 makes them harmless.
        sort_depth = torch.where(cand_valid, cand_depth,
                                 torch.full_like(cand_depth, float("inf")))
        order = torch.argsort(sort_depth, dim=1)
        cand_mean = torch.take_along_dim(cand_mean, order[..., None], dim=1)
        cand_inv = torch.take_along_dim(cand_inv, order[..., None], dim=1)
        cand_alpha_peak = torch.gather(cand_alpha_peak, 1, order)
        cand_color = torch.take_along_dim(cand_color, order[..., None], dim=1)
        cand_valid = torch.gather(cand_valid, 1, order)

        px = tx0[:, None] + px_local[None, :]        # (T, P)
        py = ty0[:, None] + py_local[None, :]
        dx = px[:, None, :] - cand_mean[:, :, 0, None]   # (T, K, P)
        dy = py[:, None, :] - cand_mean[:, :, 1, None]

        inv00 = cand_inv[:, :, 0, None]
        inv01 = cand_inv[:, :, 1, None]
        inv11 = cand_inv[:, :, 2, None]
        power = (-0.5 * (inv00 * dx * dx + inv11 * dy * dy)
                 - inv01 * dx * dy)
        alpha = torch.clamp(cand_alpha_peak[:, :, None] * torch.exp(power),
                            max=0.99)
        alpha = torch.where(cand_valid[:, :, None], alpha,
                            torch.zeros_like(alpha))

        one_minus = 1.0 - alpha
        trans_incl = torch.cumprod(one_minus, dim=1)          # (T, K, P)
        trans_excl = torch.cat([torch.ones_like(trans_incl[:, :1]),
                                trans_incl[:, :-1]], dim=1)
        weights = alpha * trans_excl
        color = torch.einsum("tkp,tkc->tpc", weights, cand_color)

        tile_images[start:end] = color
        tile_trans[start:end] = trans_incl[:, -1]

    # Scatter the tiles back. Tile index t = ty * tiles_x + tx, so the flat
    # (num_tiles, P, 3) buffer reshapes to (tiles_y, tiles_x, ts, ts, 3) and
    # the two tile axes are then interleaved with the pixel axes.
    image = tile_images.reshape(tiles_y, tiles_x, tile_size, tile_size, 3)
    image = image.permute(0, 2, 1, 3, 4).reshape(tiles_y * tile_size,
                                                 tiles_x * tile_size, 3)
    trans = tile_trans.reshape(tiles_y, tiles_x, tile_size, tile_size)
    trans = trans.permute(0, 2, 1, 3).reshape(tiles_y * tile_size,
                                              tiles_x * tile_size)
    image = image[:height, :width]
    trans = trans[:height, :width]
    return image + trans[..., None] * background, trans


def brute_force_rasterize(mean2d, inv_cov, depth, opacity, colors, radius,
                          width, height, near_plane, background, tile_size=0):
    """Every Gaussian composited at every pixel, in global depth order.

    This is the reference the tile rasterizer is checked against by
    `--self-check`. It applies no top-K bound at all, so with K >= the number
    of Gaussians the two paths must agree to floating-point precision.

    Two reference modes, and the distinction matters for reading the number:

      * `tile_size=0` - no culling whatsoever. Compared against the tile
        rasterizer this measures the *3-sigma bounding-box truncation*, which
        is a real part of the algorithm (the CUDA kernel culls the same way),
        not an implementation error.
      * `tile_size=ts` - the identical bounding-box cull the tile rasterizer
        uses, evaluated per pixel from that pixel's tile. Compared against
        the tile rasterizer this isolates the top-K candidate bound, which is
        the only remaining difference, so the two must agree to float
        precision.

    Sorting the Gaussians once globally is equivalent to sorting them per
    pixel: a total order restricted to a subset is still that subset's order,
    and Gaussians with zero alpha at a pixel do not affect the composite.
    """
    device = mean2d.device
    ys = torch.arange(height, device=device, dtype=mean2d.dtype)
    xs = torch.arange(width, device=device, dtype=mean2d.dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")

    dx = gx[None, :, :] - mean2d[:, 0, None, None]        # (N, H, W)
    dy = gy[None, :, :] - mean2d[:, 1, None, None]
    inv00 = inv_cov[:, 0, None, None]
    inv01 = inv_cov[:, 1, None, None]
    inv11 = inv_cov[:, 2, None, None]
    power = -0.5 * (inv00 * dx * dx + inv11 * dy * dy) - inv01 * dx * dy
    alpha = torch.clamp(opacity[:, None, None] * torch.exp(power), max=0.99)
    # Exactly the tile path's cull, so the two are comparable.
    visible = ((depth > near_plane) & (radius > 0))[:, None, None]      # (N,1,1)
    if tile_size:
        tile_x0 = torch.div(torch.arange(width, device=device), tile_size,
                            rounding_mode="floor") * tile_size           # (W,)
        tile_y0 = torch.div(torch.arange(height, device=device), tile_size,
                            rounding_mode="floor") * tile_size           # (H,)
        overlap_x = ((mean2d[:, 0, None] + radius[:, None] >= tile_x0[None, :])
                     & (mean2d[:, 0, None] - radius[:, None]
                        <= tile_x0[None, :] + (tile_size - 1)))         # (N,W)
        overlap_y = ((mean2d[:, 1, None] + radius[:, None] >= tile_y0[None, :])
                     & (mean2d[:, 1, None] - radius[:, None]
                        <= tile_y0[None, :] + (tile_size - 1)))         # (N,H)
        visible = visible & (overlap_y[:, :, None] & overlap_x[:, None, :])
    alpha = torch.where(visible, alpha, torch.zeros_like(alpha))

    order = torch.argsort(depth)
    alpha = alpha[order]
    color = colors[order]
    trans_incl = torch.cumprod(1.0 - alpha, dim=0)
    trans_excl = torch.cat([torch.ones_like(trans_incl[:1]), trans_incl[:-1]],
                           dim=0)
    weights = alpha * trans_excl
    image = torch.einsum("nhw,nc->hwc", weights, color)
    image = image + trans_incl[-1][..., None] * background
    return image, trans_incl[-1]


# --------------------------------------------------------------------------
# Metrics, written by hand
# --------------------------------------------------------------------------

def _gaussian_window(window_size=11, sigma=1.5, channels=3):
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window = (g[:, None] @ g[None, :]).unsqueeze(0).unsqueeze(0)
    return window.expand(channels, 1, window_size, window_size).contiguous()


def ssim(image, reference, window, window_size=11):
    """Structural similarity, written out.

    The standard formula with the 11x11 Gaussian window, C1 = 0.01^2 and
    C2 = 0.03^2, computed per channel and averaged - the same
    `1 - SSIM` convention the reference implementation's loss uses (there is
    no factor of 2 and no per-channel weighting here).

    image and reference are (B, 3, H, W) in [0, 1].
    """
    channels = image.shape[1]
    pad = window_size // 2
    mu1 = F.conv2d(image, window, padding=pad, groups=channels)
    mu2 = F.conv2d(reference, window, padding=pad, groups=channels)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = F.conv2d(image * image, window, padding=pad, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(reference * reference, window,
                         padding=pad, groups=channels) - mu2_sq
    sigma12 = F.conv2d(image * reference, window,
                       padding=pad, groups=channels) - mu1_mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = (((2 * mu1_mu2 + c1) * (2 * sigma12 + c2))
                / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)))
    return ssim_map.mean()


def l1_ssim_loss(image, reference, window, window_size=11, ssim_weight=0.2):
    """L1 + 0.2 * (1 - SSIM) - the 3DGS objective, both terms by hand."""
    l1 = (image - reference).abs().mean()
    return l1, 1.0 - ssim(image, reference, window, window_size)


def psnr(image, reference):
    """10 log10(1 / MSE) on [0, 1] images, computed on the *unclamped*
    render - the same protocol the published 3DGS numbers use. A value above
    1 is therefore penalized rather than silently clipped, which is the
    honest reading of "the render overshot"."""
    mse = float(F.mse_loss(image, reference))
    if mse <= 0.0:
        return float("inf")
    return 10.0 * math.log10(1.0 / mse)


# --------------------------------------------------------------------------
# Rendering one view
# --------------------------------------------------------------------------

def render_view(scene, camera, sh_degree, tile_size, max_candidates, tile_chunk,
                near_plane, background):
    """Full forward pass for one camera. Returns (image, projection dict)."""
    proj = project_gaussians(scene, camera, near_plane=near_plane)
    colors = gaussian_colors(scene, camera, sh_degree)
    image, _trans = rasterize(
        proj["mean2d"], proj["inv_cov"], proj["depth"], scene.opacity(),
        colors, proj["radius"], camera.width, camera.height, tile_size,
        max_candidates, tile_chunk, near_plane, background,
    )
    return image, proj


# --------------------------------------------------------------------------
# Densification / pruning
# --------------------------------------------------------------------------

def _surgery(scene, optimizer, keep_mask, append):
    """Replace every parameter with `old[keep_mask]` followed by `append`,
    carrying the Adam moment estimates through.

    This is the fiddly part of adaptive density control done the faithful
    way. The reference implementation concatenates the new rows onto the
    parameter tensors and onto `exp_avg`/`exp_avg_sq` (zero-filled for the
    new rows) inside the optimizer's own state dict. Mutating a live
    optimizer's state in place is worse than rebuilding it here, where the
    mapping old-row -> new-row is explicit: kept rows keep their moments,
    pruned rows drop theirs, and every freshly created row - whether a clone
    or a split child - starts from zero. That last detail matters: a split
    child inherits its parent's position and colour but *not* its optimizer
    momentum.
    """
    with torch.no_grad():
        for group in optimizer.param_groups:
            name = group["name"]
            old_param = group["params"][0]
            old_state = optimizer.state.pop(old_param, None)
            kept = old_param.detach()[keep_mask]
            extra = append.get(name)
            if extra is not None and extra.shape[0]:
                new_value = torch.cat([kept, extra.detach()], dim=0)
            else:
                new_value = kept
            new_param = nn.Parameter(new_value.contiguous())
            if old_state is not None:
                step = old_state["step"]
                exp_avg = old_state["exp_avg"][keep_mask]
                exp_avg_sq = old_state["exp_avg_sq"][keep_mask]
                if extra is not None and extra.shape[0]:
                    exp_avg = torch.cat(
                        [exp_avg, torch.zeros_like(extra.detach())], dim=0)
                    exp_avg_sq = torch.cat(
                        [exp_avg_sq, torch.zeros_like(extra.detach())], dim=0)
                optimizer.state[new_param] = {
                    "step": step, "exp_avg": exp_avg, "exp_avg_sq": exp_avg_sq,
                }
            group["params"][0] = new_param
            setattr(scene, name, new_param)


def densify_and_prune(scene, optimizer, stats, grad_threshold, min_opacity,
                      scene_extent, percent_dense, max_screen_size):
    """The paper's adaptive density control, run every `--densify-every`
    steps between `--densify-from` and `--densify-until`.

    * clone  - Gaussians whose mean-gradient norm exceeds the threshold and
               whose largest scale is *below* percent_dense * scene_extent,
               i.e. under-reconstruction: copy them (new rows get zero
               optimizer moments).
    * split  - the same gradient condition but with a *large* scale, i.e.
               over-reconstruction: replace each with two children sampled
               from its own distribution and scaled down by 0.8 * 2.
    * prune  - opacity below min_opacity, screen radius over max_screen_size
               (only after the first opacity reset, as in the reference), or
               a world scale over 0.1 * scene_extent.
    * reset  - every opacity is lowered to at most --opacity-reset-value
               periodically, which stops the optimizer from parking everything
               at "opaque" and lets the prune pass remove what no longer earns
               its opacity. The reset value must stay **strictly above**
               --min-opacity: writing the floor *at* the prune threshold puts
               every low-confidence Gaussian exactly on the prune line, and the
               next densify pass then deletes the model wholesale.

    Returns (num_cloned, num_split, num_pruned, num_gaussians).
    """
    num_old = scene.num_gaussians()
    with torch.no_grad():
        denom = stats.denom.clamp(min=1.0)
        grads = (stats.xyz_gradient_accum / denom).squeeze(-1)
        grads[stats.denom.squeeze(-1) == 0] = 0.0

        scaling = scene.scaling()
        max_scale = scaling.max(dim=1).values
        threshold = percent_dense * scene_extent

        big_grad = grads >= grad_threshold
        clone_mask = big_grad & (max_scale <= threshold)
        split_mask = big_grad & (max_scale > threshold)

        num_cloned = int(clone_mask.sum())
        num_split = int(split_mask.sum())

        append = {}

        def add_rows(name, tensor):
            if name in append:
                append[name] = torch.cat([append[name], tensor], dim=0)
            else:
                append[name] = tensor

        if num_cloned:
            # A clone is an exact copy; the two then diverge under their own
            # gradients.
            for name in PARAM_NAMES:
                add_rows(name, getattr(scene, name).detach()[clone_mask])

        if num_split:
            # Children are sampled from the parent's own distribution, rotated
            # into world space by the parent's rotation, and scaled down.
            stds = scaling[split_mask].repeat(2, 1)
            samples = torch.normal(mean=torch.zeros_like(stds), std=stds)
            rot = quat_to_rotmat(scene.quats.detach()[split_mask].repeat(2, 1))
            new_means = (torch.bmm(rot, samples.unsqueeze(-1)).squeeze(-1)
                         + scene.means.detach()[split_mask].repeat(2, 1))
            add_rows("means", new_means)
            add_rows("log_scales", torch.log(
                scene.scaling()[split_mask].repeat(2, 1) / (0.8 * 2)))
            add_rows("quats", scene.quats.detach()[split_mask].repeat(2, 1))
            add_rows("opacity_logits",
                     scene.opacity_logits.detach()[split_mask].repeat(2, 1))
            add_rows("sh_dc", scene.sh_dc.detach()[split_mask].repeat(2, 1, 1))
            add_rows("sh_rest",
                     scene.sh_rest.detach()[split_mask].repeat(2, 1, 1))

        keep_mask = ~split_mask
        num_added = num_cloned + 2 * num_split
        info = {
            "grad_max": float(grads.max()) if grads.numel() else 0.0,
            "grad_median": float(grads.median()) if grads.numel() else 0.0,
            "grad_p99": float(grads.quantile(0.99)) if grads.numel() else 0.0,
            "over_threshold": int(big_grad.sum()),
            "visible": int((stats.denom.squeeze(-1) > 0).sum()),
            "scale_median": float(max_scale.detach().median()) if max_scale.numel() else 0.0,
            "scale_threshold": threshold,
        }
        _surgery(scene, optimizer, keep_mask, append)
        stats_new = stats.subset(keep_mask, num_added)

        # Prune after the surgery so the masks are in the new index space.
        prune_mask = scene.opacity().detach() < min_opacity
        if max_screen_size:
            prune_mask = prune_mask | (stats_new.max_radii2D > max_screen_size)
        prune_mask = prune_mask | (scene.scaling().detach().max(dim=1).values
                                   > 0.1 * scene_extent)
        num_pruned = int(prune_mask.sum())
        if num_pruned:
            _surgery(scene, optimizer, ~prune_mask, {})
            # The statistics are index-aligned with the parameters, so the
            # prune has to shrink them by the same mask - otherwise the next
            # step's visibility mask (sized from the scene) no longer matches
            # the accumulator and the update fails.
            stats_new = stats_new.subset(~prune_mask, 0)
        stats_new.max_radii2D.zero_()
        stats_new.clear_gradient()

    return num_cloned, num_split, num_pruned, scene.num_gaussians(), stats_new, info


def reset_opacity(scene, reset_value):
    """Lower every opacity to at most reset_value - the reference
    implementation's `min(opacity, 0.01)`. The parameter value changes, the
    optimizer moments do not, so the opacities are written directly.

    This is deliberately a *lowering*, not a floor: clamping the low opacities
    UP to the prune threshold leaves every weak Gaussian sitting exactly on the
    prune line with only floating-point noise deciding whether it survives. It
    was measured: at `--downscale 2`, a floor of 0.005 with the prune threshold
    also at 0.005 deleted 2,628 of 2,992 Gaussians (87.8%) in the densify pass
    after the step-3,000 reset, and the run never recovered its density (383
    Gaussians for the remaining 9,000 steps, val PSNR 20.41 -> 15.51 before
    climbing back to ~20.2).
    """
    with torch.no_grad():
        new_logits = torch.logit(
            torch.clamp(scene.opacity().detach(),
                        min=1e-6, max=reset_value))
        scene.opacity_logits.copy_(new_logits[:, None])


def make_optimizer(scene, args, scene_extent):
    """Per-parameter Adam with the paper's own learning rates. One param
    group per tensor, named, so the densification pass can map groups to
    parameters without guessing."""
    position_lr = args.position_lr * scene_extent
    return torch.optim.Adam([
        {"params": [scene.means], "lr": position_lr, "name": "means"},
        {"params": [scene.sh_dc], "lr": args.feature_lr, "name": "sh_dc"},
        {"params": [scene.sh_rest], "lr": args.feature_lr / 20.0,
         "name": "sh_rest"},
        {"params": [scene.opacity_logits], "lr": args.opacity_lr,
         "name": "opacity_logits"},
        {"params": [scene.log_scales], "lr": args.scaling_lr,
         "name": "log_scales"},
        {"params": [scene.quats], "lr": args.rotation_lr, "name": "quats"},
    ], lr=0.0, eps=1e-15)


def position_lr_at(step, lr_init, lr_final, max_steps):
    """The reference implementation's exponential decay for the position
    learning rate: geometric interpolation from lr_init to lr_final over the
    run in a log-space lerp (not a linear one)."""
    if max_steps <= 0:
        return lr_init
    t = min(max(step / max_steps, 0.0), 1.0)
    return float(math.exp(math.log(lr_init) * (1 - t) + math.log(lr_final) * t))


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

class SceneData:
    """The built dataset for one scene: the frame table, the camera-angle
    intrinsic, and the images at the render resolution."""

    def __init__(self, data_dir, scene, downscale, max_cache_gb, device):
        with open(os.path.join(data_dir, "metadata.json"), "r",
                  encoding="utf-8") as f:
            metadata = json.load(f)
        if scene not in metadata["scenes"]:
            raise KeyError(f"scene {scene!r} is not in "
                           f"{os.path.join(data_dir, 'metadata.json')} "
                           f"(have: {sorted(metadata['scenes'])})")
        block = metadata["scenes"][scene]
        self.scene = scene
        self.camera_angle_x = float(block["camera_angle_x"])
        self.background_name = metadata.get("background", "white")
        self.store_downscale = int(block["store_downscale"])
        src_h, src_w, _ = block["stored_image_shape"]

        if downscale % self.store_downscale or downscale < self.store_downscale:
            raise ValueError(
                f"--downscale {downscale} is not an integer multiple of the "
                f"store's downscale {self.store_downscale}. Rebuild the data "
                f"with --downscale {downscale}, or pass a multiple of "
                f"{self.store_downscale}."
            )
        factor = downscale // self.store_downscale
        self.downscale = downscale
        self.height = src_h // factor
        self.width = src_w // factor

        store_path = os.path.join(data_dir, block["file"])
        self.store = np.memmap(store_path, dtype=np.uint8, mode="r",
                               shape=(block["num_frames"], src_h, src_w, 3))
        self.frames = block["frames"]
        self.num_frames = block["num_frames"]
        self.factor = factor
        self.camera_report = block["camera_report"]
        self.w2c = np.asarray([fr["world_to_camera"] for fr in self.frames],
                              dtype=np.float64).reshape(-1, 4, 4)

        # Camera centres give the scene extent the same way the reference
        # implementation's getNerfppNorm does: the largest distance from the
        # mean camera centre. For these scenes that is the orbit radius ~4.03.
        centers = -np.einsum("nij,nj->ni", np.transpose(self.w2c[:, :3, :3],
                                                        (0, 2, 1)),
                             self.w2c[:, :3, 3])
        self.scene_extent = float(np.linalg.norm(
            centers - centers.mean(axis=0, keepdims=True), axis=1).max())

        # The object's bounding box, carved from the ground-truth silhouettes
        # by build_nerf_dataset.py. The camera cube spans [-4.03, 4.03]^3, some
        # fifty times the object's volume, so initialising from it would put
        # almost every Gaussian in empty space; this box is the data-derived
        # alternative and is what makes the paper's random-init fallback
        # workable on a dataset with no COLMAP points.
        silhouette = block.get("silhouette_report", {})
        if "object_bbox_min" in silhouette:
            self.init_bbox_min = np.asarray(silhouette["object_bbox_min"],
                                            dtype=np.float32)
            self.init_bbox_max = np.asarray(silhouette["object_bbox_max"],
                                            dtype=np.float32)
        else:
            self.init_bbox_min = np.full(3, -1.0, dtype=np.float32)
            self.init_bbox_max = np.full(3, 1.0, dtype=np.float32)

        # Preload the frames at the render resolution. At --downscale 2 that
        # is 400 x 400x400x3 = 192 MB, which is cheaper than re-reading and
        # box-filtering the memmap on every step.
        self.images = None
        needed = self.num_frames * self.height * self.width * 3
        if needed <= max_cache_gb * 1e9:
            cache = np.empty((self.num_frames, self.height, self.width, 3),
                             dtype=np.uint8)
            for i in range(self.num_frames):
                cache[i] = self.downsample(self.store[i])
            self.images = cache
            print(f"Cached {self.num_frames} frames at "
                  f"{self.height}x{self.width} ({needed / 1e6:.0f} MB)")
        else:
            print(f"Not caching images ({needed / 1e9:.2f} GB > "
                  f"--max-cache-gb {max_cache_gb}); box-filtering the memmap "
                  f"on the fly")

        self.cameras = {}
        self._device = device

    def downsample(self, img):
        if self.factor == 1:
            return img
        f = self.factor
        h, w = img.shape[0] // f, img.shape[1] // f
        block = img[:h * f, :w * f].astype(np.uint32)
        block = block.reshape(h, f, w, f, 3).mean(axis=(1, 3))
        return np.clip(np.round(block), 0, 255).astype(np.uint8)

    def camera(self, index):
        if index not in self.cameras:
            self.cameras[index] = Camera(
                self.w2c[index], self.camera_angle_x,
                self.width, self.height, self._device)
        return self.cameras[index]

    def target(self, index):
        if self.images is not None:
            img = self.images[index]
        else:
            img = self.downsample(self.store[index])
        return torch.from_numpy(np.ascontiguousarray(img)).to(
            self._device, non_blocking=True).permute(2, 0, 1).float() / 255.0

    def indices_for_split(self, split_id):
        return [i for i, fr in enumerate(self.frames) if fr["split"] == split_id]

    def frame_key(self, index):
        """`split/file_path` with the JSON's leading "./" stripped, so a key
        reads `test/test/r_125` rather than `test/./test/r_125`. The split is
        always part of the key: the three splits reuse the same filenames."""
        fr = self.frames[index]
        return f"{fr['split_name']}/{fr['file_path'].lstrip('./')}"


# --------------------------------------------------------------------------
# Self-check against the brute-force rasterizer
# --------------------------------------------------------------------------

def run_self_check(device, seed=0, tile_size=16, num_gaussians=40,
                   height=48, width=48, dtype=torch.float64):
    """Check the tile rasterizer against `brute_force_rasterize`.

    Two comparisons, both on a case where the top-K bound is inactive
    (K >= N) so the two paths are computing the same thing and must agree:

      * forward - max |tile render - brute-force render|
      * backward - max |d(loss)/d(param) difference| for every parameter, on
        a fixed random weighted-sum loss, so the two paths' gradients are
        compared elementwise rather than through one scalar.

    Run in float64 on the CPU, which is why the numbers are as small as they
    are - it measures the algorithm, not float32 rounding. The measured
    values are recorded in the README.
    """
    torch.manual_seed(seed)
    device = torch.device(device)

    def rnd(*shape, scale=1.0):
        return (torch.rand(*shape, dtype=dtype, device=device) * 2 - 1) * scale

    scene = GaussianScene.__new__(GaussianScene)
    nn.Module.__init__(scene)
    scene.means = nn.Parameter(rnd(num_gaussians, 3, scale=1.2))
    scene.log_scales = nn.Parameter(
        torch.log(torch.full((num_gaussians, 3), 0.25, dtype=dtype, device=device)
                  * (1.0 + 0.5 * rnd(num_gaussians, 3).abs())))
    scene.quats = nn.Parameter(torch.nn.functional.normalize(
        torch.randn(num_gaussians, 4, dtype=dtype, device=device), dim=-1))
    scene.opacity_logits = nn.Parameter(rnd(num_gaussians, 1, scale=2.0))
    scene.sh_dc = nn.Parameter(rnd(num_gaussians, 1, 3, scale=0.4))
    scene.sh_rest = nn.Parameter(rnd(num_gaussians, MAX_SH_COEFFS - 1, 3,
                                     scale=0.2))

    # A camera on the radius-4.0311 sphere looking at the origin, built
    # through the same OpenGL -> forward conversion the builder uses, so the
    # check also exercises the camera convention rather than inventing one.
    theta, phi = 0.7, 1.1
    radius = 4.0311
    eye = np.array([radius * math.sin(phi) * math.cos(theta),
                    radius * math.cos(phi),
                    radius * math.sin(phi) * math.sin(theta)])
    forward = -eye / np.linalg.norm(eye)
    right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    c2w_gl = np.eye(4)
    c2w_gl[:3, 0] = right
    c2w_gl[:3, 1] = -down          # OpenGL +y is up
    c2w_gl[:3, 2] = -forward       # OpenGL +z is back
    c2w_gl[:3, 3] = eye
    w2c, _ = world_to_camera(c2w_gl)

    camera = Camera(w2c, 0.6911112070083618, width, height, device, dtype=dtype)
    background = torch.full((3,), 1.0, dtype=dtype, device=device)
    near_plane = 0.2
    sh_degree = 3

    proj = project_gaussians(scene, camera, near_plane=near_plane)
    colors = gaussian_colors(scene, camera, sh_degree)
    tiled, _ = rasterize(proj["mean2d"], proj["inv_cov"], proj["depth"],
                         scene.opacity(), colors, proj["radius"], width, height,
                         tile_size, max_candidates=num_gaussians,
                         tile_chunk=8, near_plane=near_plane,
                         background=background)
    # Reference A: same tile bounding-box cull as the tile rasterizer, no
    # top-K. This is the equality that must hold - the only remaining
    # difference is the candidate bound, which is inactive here.
    brute_culled, _ = brute_force_rasterize(
        proj["mean2d"], proj["inv_cov"], proj["depth"], scene.opacity(),
        colors, proj["radius"], width, height, near_plane, background,
        tile_size=tile_size)
    # Reference B: no culling at all, which additionally exposes the 3-sigma
    # bounding-box truncation - a real part of the algorithm (the CUDA kernel
    # culls the same way), so this is reported separately and is NOT a
    # correctness criterion.
    brute_all, _ = brute_force_rasterize(
        proj["mean2d"], proj["inv_cov"], proj["depth"], scene.opacity(),
        colors, proj["radius"], width, height, near_plane, background)
    forward_diff = float((tiled.detach() - brute_culled.detach()).abs().max())
    truncation_diff = float((tiled.detach() - brute_all.detach()).abs().max())

    # Gradient comparison on a fixed weighted sum so every output pixel
    # contributes and no single pixel's zero gradient can hide a bug.
    weight = torch.rand(height, width, 3, dtype=dtype, device=device)

    def grad_of(use_tiles):
        for name in PARAM_NAMES:
            getattr(scene, name).grad = None
        proj = project_gaussians(scene, camera, near_plane=near_plane)
        colors = gaussian_colors(scene, camera, sh_degree)
        if use_tiles:
            img, _ = rasterize(proj["mean2d"], proj["inv_cov"], proj["depth"],
                               scene.opacity(), colors, proj["radius"],
                               width, height, tile_size,
                               max_candidates=num_gaussians, tile_chunk=8,
                               near_plane=near_plane, background=background)
        else:
            img, _ = brute_force_rasterize(proj["mean2d"], proj["inv_cov"],
                                           proj["depth"], scene.opacity(),
                                           colors, proj["radius"], width,
                                           height, near_plane, background,
                                           tile_size=tile_size)
        (img * weight).sum().backward()
        return {name: getattr(scene, name).grad.detach().clone()
                for name in PARAM_NAMES}

    tiled_grads = grad_of(True)
    brute_grads = grad_of(False)
    grad_diff = max(float((tiled_grads[n] - brute_grads[n]).abs().max())
                    for n in PARAM_NAMES)
    grad_scale = max(float(brute_grads[n].abs().max()) for n in PARAM_NAMES)

    # The forward pass sums K terms in the same depth order in both paths, so
    # in float64 the agreement is at rounding level; in float32 it is at
    # float32 rounding level. Tolerance is set from the dtype, not guessed.
    tol = 1e-9 if dtype == torch.float64 else 1e-4
    ok = forward_diff < tol and grad_diff < tol * 10

    print(f"Self-check: tile rasterizer vs brute-force reference "
          f"({num_gaussians} Gaussians, {width}x{height}, tile {tile_size}, "
          f"K={num_gaussians} so the top-K bound is inactive, "
          f"{str(dtype).replace('torch.', '')} on {device})")
    print(f"  forward  max |difference| vs culled reference   : "
          f"{forward_diff:.3e}   <- correctness criterion (tol {tol:.0e})")
    print(f"  backward max |gradient difference|              : "
          f"{grad_diff:.3e}   (largest reference gradient {grad_scale:.3e})")
    print(f"  forward  max |difference| vs UNCULLED composite : "
          f"{truncation_diff:.3e}   <- the 3-sigma bounding-box truncation,")
    print(f"      which is part of the algorithm (the CUDA kernel culls the "
          f"same way), not an error; reported, not asserted on")
    print(f"  image value range: [{float(tiled.detach().min()):.6f}, "
          f"{float(tiled.detach().max()):.6f}]")
    print(f"  [{'ok' if ok else 'FAILED'}]")
    return forward_diff, grad_diff


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------

def camera_batches(data, batch_size, rng, shuffle):
    """An endless stream of camera-index batches, one numpy permutation per
    pass - no DataLoader, the same batching the rest of training/ uses.

    A generator rather than a per-step function because the training loop
    consumes exactly *one* batch per gradient step: an earlier version
    iterated the batches of a single call and so trained on all 400 cameras
    inside one step, which made a step 400 renders long and looked like the
    rasterizer being slow. One batch per step is also what the reference
    implementation does (`--batch-size 1`, one random camera per step).
    """
    while True:
        order = (rng.permutation(data.num_frames) if shuffle
                 else np.arange(data.num_frames))
        for start in range(0, len(order), batch_size):
            yield order[start:start + batch_size]


@torch.no_grad()
def evaluate_psnr(scene, data, indices, sh_degree, args, background):
    """Mean PSNR over a fixed set of cameras. Deterministic, and used to pick
    the best checkpoint - the held-out (val) split, never the test split."""
    total = 0.0
    for index in indices:
        image, _ = render_view(scene, data.camera(index), sh_degree,
                               args.tile_size, args.max_candidates,
                               args.tile_chunk, args.near_plane, background)
        total += psnr(image.clamp(min=0.0), data.target(index).permute(1, 2, 0))
    return total / max(len(indices), 1)


def save_checkpoint(path, scene, args, scene_extent, step, val_psnr, extra=None):
    payload = {
        "format": "3dgs-nerf-synthetic/1",
        "state": {name: getattr(scene, name).detach().cpu()
                  for name in PARAM_NAMES},
        "num_gaussians": scene.num_gaussians(),
        "scene": args.scene,
        "downscale": args.downscale,
        "store_downscale": getattr(args, "store_downscale", None),
        "sh_degree": args.sh_degree,
        "active_sh_degree": extra.get("active_sh_degree") if extra else None,
        "scene_extent": scene_extent,
        "step": step,
        "val_psnr": val_psnr,
        "tile_size": args.tile_size,
        "max_candidates": args.max_candidates,
        "near_plane": args.near_plane,
        "background_name": extra.get("background_name") if extra else None,
        "args": vars(args),
    }
    torch.save(payload, path)


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    scene = GaussianScene.__new__(GaussianScene)
    nn.Module.__init__(scene)
    for name in PARAM_NAMES:
        setattr(scene, name, nn.Parameter(
            checkpoint["state"][name].to(device).clone()))
    return scene, checkpoint


def preview_strip(scene, data, indices, sh_degree, args, background):
    """Render a few cameras and stack them over their ground truth."""
    renders, targets = [], []
    for index in indices:
        image, _ = render_view(scene, data.camera(index), sh_degree,
                               args.tile_size, args.max_candidates,
                               args.tile_chunk, args.near_plane, background)
        renders.append(np.clip(image.detach().cpu().numpy() * 255.0, 0, 255)
                       .astype(np.uint8))
        targets.append(np.clip(
            data.target(index).permute(1, 2, 0).cpu().numpy() * 255.0, 0, 255)
            .astype(np.uint8))
    return make_pair_grid(renders, targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--scene", default="lego")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--downscale", type=int, choices=[1, 2, 4], default=2,
                        help="Render resolution: 1 = 800x800, 2 = 400x400 "
                             "(default), 4 = 200x200 (the fast configuration). "
                             "The published 3DGS numbers are at 800x800; this "
                             "is a pure-PyTorch rasterizer, so it defaults "
                             "lower and says so in the README.")
    parser.add_argument("--iters", type=int, default=8000)
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Cameras per gradient step (the reference uses 1).")
    parser.add_argument("--sh-degree", type=int, choices=[0, 1, 2, 3], default=1,
                        help="Maximum spherical-harmonics degree; the active "
                             "degree ramps 0 -> this over training.")
    parser.add_argument("--sh-degree-every", type=int, default=1000,
                        help="Iterations between SH degree increments.")
    parser.add_argument("--num-init-points", type=int, default=5000,
                        help="Random-initialisation point count. The paper's "
                             "COLMAP path starts from 50k-100k points; this "
                             "dataset ships none, and the rasterizer here is "
                             "pure PyTorch, so the start is smaller and "
                             "densification does more of the work.")
    parser.add_argument("--init-radius", type=float, default=0.0,
                        help="Overrides the initialisation box with the cube "
                             "[-r, r]^3. Default 0 means auto: use the object "
                             "bounding box carved from the ground-truth "
                             "silhouettes by build_nerf_dataset.py. The NeRF "
                             "synthetic objects are all inside roughly +/-0.8; "
                             "a cube over the full camera bounding box "
                             "(+/-4.03) would put ~98%% of the initial "
                             "Gaussians in empty space.")
    parser.add_argument("--max-gaussians", type=int, default=200000,
                        help="Hard cap on the Gaussian count. The reference "
                             "runs reach 1-2M because its rasterizer is a CUDA "
                             "kernel; this one is not, so growth is capped and "
                             "the cap is reported in the run log.")
    parser.add_argument("--scene-extent", type=float, default=None,
                        help="Overrides the scene extent (default: the camera "
                             "orbit radius ~4.03, computed from the metadata, "
                             "the same quantity the reference's getNerfppNorm "
                             "produces).")
    parser.add_argument("--tile-size", type=int, default=16)
    parser.add_argument("--max-candidates", type=int, default=64,
                        help="K in the per-tile top-K candidate bound. The "
                             "deliberate approximation - see the README.")
    parser.add_argument("--tile-chunk", type=int, default=24,
                        help="Tiles processed per forward chunk; this is the "
                             "memory/speed knob for the rasterizer.")
    parser.add_argument("--near-plane", type=float, default=0.2,
                        help="Camera-space depth below which a Gaussian is "
                             "culled (the reference kernel uses 0.2).")
    parser.add_argument("--background", choices=["auto", "white", "black"],
                        default="auto",
                        help="What the render composites over. 'auto' takes "
                             "the colour build_nerf_dataset.py recorded, so a "
                             "render and its ground truth can never disagree "
                             "about the background.")
    parser.add_argument("--position-lr", type=float, default=1.6e-4)
    parser.add_argument("--position-lr-final", type=float, default=1.6e-6)
    parser.add_argument("--feature-lr", type=float, default=2.5e-3)
    parser.add_argument("--opacity-lr", type=float, default=5e-2)
    parser.add_argument("--scaling-lr", type=float, default=5e-3)
    parser.add_argument("--rotation-lr", type=float, default=1e-3)
    parser.add_argument("--ssim-weight", type=float, default=0.2)
    parser.add_argument("--densify-from", type=int, default=200)
    parser.add_argument("--densify-until", type=int, default=5000)
    parser.add_argument("--densify-every", type=int, default=100)
    parser.add_argument("--densify-grad-threshold", type=float, default=2e-5,
                        help="Threshold on the accumulated mean screen-space "
                             "position gradient. The paper's value is 2e-4, "
                             "and it is calibrated for 800x800 rendering; "
                             "measured on THIS pipeline (200x200, downscale 4) "
                             "the distribution of that gradient is median "
                             "~5e-7, p99 ~2e-5, max ~7e-5 by step 100, so 2e-4 "
                             "selects nothing inside a ten-minute budget. The "
                             "default here is 2e-5, the measured working value; "
                             "pass 2e-4 for the paper's literal setting. Every "
                             "densification pass prints the full distribution.")
    parser.add_argument("--percent-dense", type=float, default=0.01)
    parser.add_argument("--min-opacity", type=float, default=0.005)
    parser.add_argument("--opacity-reset-value", type=float, default=0.01,
                        help="Opacities are lowered to at most this on every "
                             "opacity reset (the reference's min(opacity, "
                             "0.01)). Must stay strictly above --min-opacity, "
                             "or the reset parks every weak Gaussian on the "
                             "prune line and the next densify pass deletes "
                             "them en masse; the run refuses to start if it "
                             "is not.")
    parser.add_argument("--max-screen-size", type=float, default=20.0,
                        help="Prune Gaussians whose screen radius exceeds this "
                             "many pixels - only applied after the first "
                             "opacity reset, as in the reference.")
    parser.add_argument("--opacity-reset-every", type=int, default=3000)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-cameras", type=int, default=6,
                        help="Val cameras per in-training PSNR check. Full "
                             "evaluation of all 100 val frames is what "
                             "evaluate_3dgs.py is for.")
    parser.add_argument("--sample-every", type=int, default=500,
                        help="Write a render-vs-ground-truth strip this often.")
    parser.add_argument("--max-cache-gb", type=float, default=2.0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--torch-threads", type=int, default=0,
                        help="torch.set_num_threads value; 0 leaves it alone.")
    parser.add_argument("--self-check", action="store_true",
                        help="Run the tile-vs-brute-force comparison and exit "
                             "without touching the dataset.")
    parser.add_argument("--self-check-dtype", choices=["float64", "float32"],
                        default="float64",
                        help="Precision for --self-check. float64 is the "
                             "algorithmic check; float32 shows the same "
                             "comparison at training precision.")
    args = parser.parse_args()

    if args.self_check:
        dtype = torch.float64 if args.self_check_dtype == "float64" else torch.float32
        run_self_check("cpu", dtype=dtype)
        return

    if args.output_dir is None:
        args.output_dir = os.path.join("runs", f"{args.scene}_ds{args.downscale}")

    # The opacity reset and the prune threshold must not be the same number:
    # the reset writes opacities AT that value, so every weak Gaussian lands
    # exactly on the prune line and the next densify pass mass-prunes the
    # model. Refuse to start rather than reproduce that silently.
    if (args.opacity_reset_every > 0
            and args.opacity_reset_value <= args.min_opacity):
        parser.error(
            f"--opacity-reset-value ({args.opacity_reset_value}) must be "
            f"strictly greater than --min-opacity ({args.min_opacity}); equal "
            f"values make the opacity reset park weak Gaussians exactly on the "
            f"prune line and the next densify pass deletes them en masse")

    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  {torch.cuda.get_device_name(0)}")

    data = SceneData(args.data_dir, args.scene, args.downscale,
                     args.max_cache_gb, device)
    args.store_downscale = data.store_downscale
    scene_extent = args.scene_extent or data.scene_extent
    background_name = (data.background_name if args.background == "auto"
                       else args.background)
    bg_value = 1.0 if background_name == "white" else 0.0
    background = torch.full((3,), bg_value, dtype=torch.float32, device=device)

    r = data.camera_report
    print(f"Scene {args.scene}: {data.num_frames} frames "
          f"({len(data.indices_for_split(0))} train / "
          f"{len(data.indices_for_split(1))} val / "
          f"{len(data.indices_for_split(2))} test) at "
          f"{data.height}x{data.width}, stored downscale "
          f"{data.store_downscale}")
    print(f"  camera orbit radius {r['radius_min']:.4f}-{r['radius_max']:.4f} "
          f"(mean {r['radius_mean']:.4f}), scene extent {scene_extent:.4f}, "
          f"focal {data.camera_angle_x:.9f} rad -> "
          f"{0.5 * data.width / math.tan(0.5 * data.camera_angle_x):.2f} px")
    print(f"  render background: {background_name} "
          f"(from metadata: {data.background_name})")

    torch.manual_seed(args.seed)
    if args.init_radius > 0:
        init_min = np.full(3, -args.init_radius, dtype=np.float32)
        init_max = np.full(3, args.init_radius, dtype=np.float32)
        init_origin = f"the explicit cube [-{args.init_radius}, {args.init_radius}]^3"
    else:
        init_min, init_max = data.init_bbox_min, data.init_bbox_max
        init_origin = "the object bounding box carved from the ground-truth silhouettes"
    scene = GaussianScene(args.num_init_points, init_min, init_max,
                          args.seed, device).to(device)
    stats = DensificationStats(scene.num_gaussians(), device)
    optimizer = make_optimizer(scene, args, scene_extent)
    window = _gaussian_window(channels=3).to(device)

    with torch.no_grad():
        initial_scale = float(scene.scaling().mean())
    print(f"Initialised {scene.num_gaussians()} Gaussians from {init_origin}: "
          f"[{', '.join(f'{v:+.3f}' for v in init_min)}] .. "
          f"[{', '.join(f'{v:+.3f}' for v in init_max)}]")
    print(f"  mean initial scale {initial_scale:.4f} -> about "
          f"{initial_scale * 0.5 * data.width / math.tan(0.5 * data.camera_angle_x) / 4.03:.2f} px "
          f"of screen sigma at the orbit distance; no COLMAP points exist for "
          f"this dataset, so this is the paper's random-init fallback")
    print(f"  position lr {args.position_lr * scene_extent:.3e} "
          f"-> {args.position_lr_final * scene_extent:.3e} (exponential), "
          f"sh_dc {args.feature_lr:.3e}, sh_rest "
          f"{args.feature_lr / 20:.3e}, opacity {args.opacity_lr:.3e}, "
          f"scale {args.scaling_lr:.3e}, rotation {args.rotation_lr:.3e}")

    val_indices = data.indices_for_split(1)
    step_eval = max(1, len(val_indices) // max(args.eval_cameras, 1))
    eval_indices = val_indices[::step_eval][:args.eval_cameras]
    preview_indices = eval_indices[:4]

    os.makedirs(args.output_dir, exist_ok=True)
    best_path = os.path.join(args.output_dir, "3dgs_best.pt")
    final_path = os.path.join(args.output_dir, "3dgs_final.pt")
    preview_path = os.path.join(args.output_dir, "train_preview.png")
    log_path = os.path.join(args.output_dir, "train_log.txt")

    history = []
    best_val = -1.0
    start_time = time.time()
    last_val = float("nan")
    active_degree = 0
    num_cloned = num_split = num_pruned = 0
    peak_gaussians = scene.num_gaussians()
    batch_stream = camera_batches(data, args.batch_size, rng, shuffle=True)

    with open(log_path, "w", encoding="utf-8") as log:
        def emit(line):
            print(line)
            log.write(line + "\n")
            log.flush()

        emit(f"# scene={args.scene} downscale={args.downscale} "
             f"iters={args.iters} sh_degree={args.sh_degree} "
             f"batch_size={args.batch_size} seed={args.seed}")
        emit(f"# {'step':>7} {'loss':>9} {'l1':>9} {'1-ssim':>8} "
             f"{'psnr':>7} {'val_psnr':>9} {'gaussians':>10} {'lr_pos':>10} "
             f"{'sh':>3} {'s/iter':>8} {'elapsed':>9}")

        for step in range(1, args.iters + 1):
            active_degree = min(args.sh_degree, (step - 1) // args.sh_degree_every)
            lr_pos = position_lr_at(step, args.position_lr * scene_extent,
                                    args.position_lr_final * scene_extent,
                                    args.iters)
            for group in optimizer.param_groups:
                if group["name"] == "means":
                    group["lr"] = lr_pos

            step_start = time.time()
            batch_loss = 0.0
            batch_l1 = 0.0
            batch_dssim = 0.0
            batch = next(batch_stream)
            optimizer.zero_grad(set_to_none=True)
            for raw_index in batch:
                index = int(raw_index)
                camera = data.camera(index)
                target = data.target(index)
                image, proj = render_view(
                    scene, camera, active_degree, args.tile_size,
                    args.max_candidates, args.tile_chunk, args.near_plane,
                    background,
                )
                l1, dssim = l1_ssim_loss(image.permute(2, 0, 1)[None],
                                         target[None], window,
                                         ssim_weight=args.ssim_weight)
                loss = (l1 + args.ssim_weight * dssim) / len(batch)
                loss.backward()
                with torch.no_grad():
                    visible = ((proj["radius"] > 0)
                               & (proj["depth"] > args.near_plane))
                    stats.add(proj["mean2d"].grad, proj["radius"], visible)
                batch_loss += float(loss.detach())
                batch_l1 += float(l1.detach())
                batch_dssim += float(dssim.detach())
                last_image, last_target = image, target
            optimizer.step()
            loss_value = batch_loss

            # ---- adaptive density control -------------------------------
            if (args.densify_from < step <= args.densify_until
                    and step % args.densify_every == 0):
                if scene.num_gaussians() < args.max_gaussians:
                    size_threshold = (args.max_screen_size
                                      if step > args.opacity_reset_every else None)
                    (num_cloned, num_split, num_pruned, total,
                     stats, dinfo) = densify_and_prune(
                        scene, optimizer, stats, args.densify_grad_threshold,
                        args.min_opacity, scene_extent, args.percent_dense,
                        size_threshold)
                    if total > args.max_gaussians:
                        emit(f"  [warn] densification took the count to {total}, "
                             f"above --max-gaussians {args.max_gaussians}; "
                             f"skipping further growth")
                        args.densify_until = step
                    peak_gaussians = max(peak_gaussians, total)
                    emit(f"  densify at step {step}: +{num_cloned} cloned, "
                         f"+{2 * num_split} split children from {num_split} "
                         f"parents, -{num_pruned} pruned -> {total} Gaussians")
                    emit(f"      mean |grad| max {dinfo['grad_max']:.3e} "
                         f"p99 {dinfo['grad_p99']:.3e} "
                         f"median {dinfo['grad_median']:.3e} "
                         f"(threshold {args.densify_grad_threshold:.1e}); "
                         f"{dinfo['over_threshold']} over it, "
                         f"{dinfo['visible']} ever visible; "
                         f"median scale {dinfo['scale_median']:.4f} vs "
                         f"clone/split cut {dinfo['scale_threshold']:.4f}")
            if (args.opacity_reset_every > 0
                    and step % args.opacity_reset_every == 0
                    and step < args.densify_until):
                reset_opacity(scene, args.opacity_reset_value)
                emit(f"  opacity reset at step {step} "
                     f"(lowered to {args.opacity_reset_value})")

            loss_value = batch_loss
            if step % args.log_every == 0 or step == 1:
                with torch.no_grad():
                    train_psnr = psnr(last_image.clamp(min=0.0),
                                      last_target.permute(1, 2, 0))
                elapsed = time.time() - start_time
                emit(f"  {step:>7} {loss_value:>9.5f} {batch_l1:>9.5f} "
                     f"{batch_dssim:>8.5f} {train_psnr:>7.2f} "
                     f"{last_val:>9.3f} {scene.num_gaussians():>10} "
                     f"{lr_pos:>10.2e} {active_degree:>3} "
                     f"{time.time() - step_start:>8.3f} {elapsed:>8.0f}s")

            if step % args.eval_every == 0 or step == args.iters:
                last_val = evaluate_psnr(scene, data, eval_indices,
                                         active_degree, args, background)
                emit(f"  [eval] step {step}  val PSNR {last_val:.3f} dB on "
                     f"{len(eval_indices)} held-out val cameras  "
                     f"(gaussians {scene.num_gaussians()})")
                history.append((step, loss_value, last_val,
                                scene.num_gaussians()))
                if last_val > best_val:
                    best_val = last_val
                    save_checkpoint(best_path, scene, args, scene_extent, step,
                                    last_val,
                                    {"active_sh_degree": active_degree,
                                     "background_name": background_name})
                    emit(f"  [ckpt] new best val PSNR {best_val:.3f} dB -> "
                         f"{best_path}")

            if args.sample_every and (step % args.sample_every == 0
                                      or step == args.iters):
                with torch.no_grad():
                    strip = preview_strip(scene, data, preview_indices,
                                          active_degree, args, background)
                write_png(preview_path, strip)
                emit(f"  [png] wrote {preview_path} "
                     f"(top = render, bottom = ground truth)")

        total_seconds = time.time() - start_time
        emit("")
        emit(f"Trained {args.iters} steps in {total_seconds:.1f}s "
             f"({total_seconds / max(args.iters, 1) * 1000:.1f} ms/step, "
             f"batch {args.batch_size})")
        emit(f"Gaussians: {args.num_init_points} -> {scene.num_gaussians()} "
             f"(peak {peak_gaussians}; last densify pass cloned {num_cloned}, "
             f"split {num_split}, pruned {num_pruned})")
        emit(f"Best val PSNR {best_val:.3f} dB")
        if history:
            emit("val PSNR trajectory (step, loss, val_psnr, gaussians):")
            for row in history:
                emit(f"  {row[0]:>7} {row[1]:>9.5f} {row[2]:>9.3f} "
                     f"{row[3]:>10}")

    save_checkpoint(final_path, scene, args, scene_extent, args.iters, last_val,
                    {"active_sh_degree": active_degree,
                     "background_name": background_name})
    print(f"Saved best checkpoint to {best_path}")
    print(f"Saved final checkpoint to {final_path}")
    print("Run evaluate_3dgs.py against the held-out test split next.")


if __name__ == "__main__":
    main()
