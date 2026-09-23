# 3dgs-nerf-synthetic

3D Gaussian Splatting
([Kerbl et al., SIGGRAPH 2023](https://arxiv.org/abs/2308.04079)) trained
**from scratch** on the NeRF synthetic scenes, with a hand-written vanilla NeRF
([Mildenhall et al., 2020](https://arxiv.org/abs/2003.08934)) as the
representation-vs-representation baseline.

This is the repo's first 3D / novel-view-synthesis pipeline, and its first task
that is neither a label nor a reconstruction of the *input*: the supervision is
a set of posed photographs, and the model is asked to reproduce the scene from
viewpoints it has never seen.

Hand-written like the rest of `training/`: no `nerfstudio`, no `gsplat`, no
`diff-gaussian-rasterization`, no `tiny-cuda-nn`, no `plyfile`, no `Pillow`,
no `torchvision`, no `scipy`, no `lpips`/`torchmetrics`, no `DataLoader`. An
independently deployable `uv` project with its own pinned CUDA-12.8 torch build
and its own `.python-version`.

## Overview

| stage | script | what it does |
|---|---|---|
| build | `build_nerf_dataset.py` | parses `transforms_*.json`, decodes the PNGs by hand, validates the cameras, writes a memmap store + `metadata.json` |
| train (3DGS) | `train_3dgs.py` | tile-based differentiable rasterizer, densification/pruning, `--self-check` |
| train (NeRF) | `train_nerf.py` | positional-encoding MLP, stratified ray sampling, volume rendering |
| evaluate | `evaluate_3dgs.py` | held-out PSNR/SSIM, train-vs-test gap, Gaussian statistics, render-vs-GT grid |

What is written out rather than imported: the PNG **decoder** (chunk walker,
zlib inflate, all five scanline filters) and the PNG **writer**; the camera
conversion and the invariants that verify it; the covariance projection, the
tile binning, the depth sort, the alpha compositing and the SH view
dependence; SSIM and PSNR; the densification/pruning heuristic including the
Adam-moment surgery; the positional encoding and the volume-rendering integral.

## Why this belongs here

Every earlier `training/` pipeline optimises a *function of data*: a classifier,
a codec, a generator. This one optimises the *scene itself* — thousands of
explicit 3D primitives whose parameters are the model. It is also the repo's
first use of a differentiable renderer: the gradient reaches the Gaussian
parameters through a rasterisation step, not through a loss on a feature vector.

It is the repo's first pipeline that has to get a **camera convention** right,
and the first where getting it wrong still trains — a mirrored, rolled or
transposed transform produces a plausible-looking blur, not a crash. Two of
this folder's guardrails exist specifically because that failure is otherwise
invisible.

The two models in this folder are deliberately different families over the same
data and the same evaluation code — the same sibling pattern as
`mnist-vae`/`flow-matching-mnist` and `cifar10-vqvae`/`rvq-audio-codec`.
`train_nerf.py` imports `SceneData`, `psnr` and `ssim` from `train_3dgs.py`, so
the two are scored by identically implemented metrics rather than by two
pipelines quoting numbers at each other.

## Data

NeRF synthetic (`E:\datasets\nerf_synthetic`), 8 scenes, nested as
`nerf_synthetic/nerf_synthetic/<scene>/` (the builder accepts the nested drop,
like `build_ljspeech_dataset.py` accepts a nested `LJSpeech-1.1/`).

Per scene the shipped JSON lists **100 train / 100 val / 200 test** frames at
800x800, and the builder **refuses to build** a scene whose counts differ. Six
properties of this dataset are load-bearing, and each was verified against the
raw files rather than assumed:

- **The PNGs are 8-bit RGBA (colour type 6), not RGB**, with straight
  (non-premultiplied) alpha, and the transparent background is composited onto
  white — the canonical NeRF-synthetic look. This one is easy to get wrong in
  both directions: a decoder that only accepts colour type 2 fails on *every*
  image, and one that silently drops alpha gets a black background. 76% of
  pixels are fully transparent with RGB≈0, while partially covered edge pixels
  carry the object's own colour, which is what makes the alpha straight rather
  than premultiplied. Verified bit-exact — max difference 0 — against an
  independent decoder written from the PNG spec, on 10 images across 5 scenes,
  exercising all five filter types (`0:2667, 1:390, 2:570, 3:522, 4:3851`).
  The composite colour is recorded in `metadata.json` and `train_3dgs.py`
  renders against the same one, so a render and its ground truth can never
  disagree about it.
- **train, val and test are three different camera orbits that reuse the same
  filenames**, `train/r_0`, `val/r_0`, `test/r_0`. Frames are therefore keyed by
  `(split, file_path)` and never by filename; a filename-keyed join pairs a
  training image with a validation camera, trains happily, and surfaces only as
  a bad reconstruction. Verified at the split boundaries: frame *i* is
  bit-exactly frame *i*'s image and carries the correct world-to-camera.
- **The `test/` folder holds 600 PNGs while `transforms_test.json` lists 200.**
  The other 400 are `r_N_depth_0001.png` and `r_N_normal_0001.png`. The builder
  reads the JSON and never globs the directory — globbing would train on depth
  and normal maps.
- **Every camera sits on a sphere of radius 4.0311 about the origin, looking
  exactly at it.** That gives a free ground truth for the whole camera chain,
  which is asserted rather than eyeballed: `assert_camera_report` requires the
  orbit radius to be in [2, 8], the world origin to project within 2 px of the
  image centre, every camera's depth of the origin to be positive, the rotation
  determinant to be +1, and the rotations to be orthonormal to 1e-4.
- **Roll is checked against the images**, because no geometric invariant can
  catch it: a camera rolled 180° about its own view axis still puts the origin
  in front and centred, still has determinant +1, still orthonormal. The
  coverage masks make it cheap — the builder voxel-carves the visual hull from
  12 spread-out training silhouettes on a 48³ grid over ±2.0 and requires a
  coherent volume. Measured across the 8 scenes: **0.26%–6.13%** of voxels
  survive all 12 views with **94.7%–98.1%** leave-one-out agreement. The two
  wrong variants (rolled, and un-flipped) carve **exactly zero** voxels — a
  hard failure rather than a near miss, which is what makes the thresholds safe.
- **The object bounding box is derived from those same silhouettes** and stored
  in the metadata. The camera cube spans ±4.03 (volume 525); the objects sit
  inside roughly ±1 (lego: `[-0.81, -1.15, -0.72] … [+1.06, +1.15, +0.72]`,
  volume 6.2). This dataset ships **no COLMAP points**, so the paper's
  random-init fallback is what runs — and initialising from the camera cube
  instead would put ~98% of the initial Gaussians in empty space.

### Store layout

400 frames × 800×800×3 is 768 MB per scene, 5.72 GB for all eight, so this does
**not** write an `.npz` of samples the way the MNIST/CIFAR builders do. Each
scene gets one raw little-endian uint8 file (`data/<scene>_rgb.u8`) opened with
`np.memmap`, plus one shared `data/metadata.json` holding the frame order,
split tags, world-to-camera matrices, camera report, silhouette report and
object bounding box. `data/dataset_summary.txt` records everything the builder
measured, and is written to be read on its own.

`--downscale {1,2,4}` writes the store smaller if disk is tight (1.5 GB at 2,
0.4 GB at 4); the default is **1**, full resolution, so `train_3dgs.py`'s own
`--downscale` can pick any multiple of it without a rebuild.

### Decoding is the slow part, and it is parallel

Filters 0 (None), 1 (Sub) and 2 (Up) unfilter as whole-row vector operations
(Sub is a per-byte prefix sum, which `np.cumsum` does exactly because byte
addition mod 256 is associative). Filters 3 (Average) and 4 (Paeth) feed the
*already reconstructed* byte back into the predictor, so they are genuinely
sequential and cost a Python loop per byte — **~1.2 s per 800×800 image**
single-threaded, which is ~70% of this drop's rows. That is why the builder has
`--workers` (default `os.cpu_count()`): the decode is CPU-bound pure Python and
parallelises almost perfectly. Measured: **13.8 img/s across 16 workers** versus
~0.8 single-process, i.e. the full 8-scene build takes **~3.4 min** instead of
~1 h. `--workers 1` gives the plain single-process build. Only the decode is
parallelised; the RNG, the frame order and the store layout are deterministic.

## Commands

One-time environment bootstrap (creates `.venv`, installs the CUDA torch wheel,
verifies `torch.cuda.is_available()`):

```sh
training\3dgs-nerf-synthetic\uv_setup.bat
```

```sh
# 1. build the store (all 8 scenes; use --scenes lego chair for a subset)
uv run --directory training/3dgs-nerf-synthetic python build_nerf_dataset.py \
    --data-dir "E:\datasets\nerf_synthetic" --output-dir data

# 2. the rasterizer's correctness guardrail - no data, no training
uv run --directory training/3dgs-nerf-synthetic python train_3dgs.py --self-check
uv run --directory training/3dgs-nerf-synthetic python train_3dgs.py \
    --self-check --self-check-dtype float32

# 3. train 3DGS
uv run --directory training/3dgs-nerf-synthetic python train_3dgs.py \
    --data-dir data --scene lego --downscale 4 --iters 600 \
    --num-init-points 5000 --sh-degree 1 --sh-degree-every 150 \
    --densify-from 50 --densify-until 600 --densify-every 50 \
    --densify-grad-threshold 2e-5 --opacity-reset-every 400 \
    --eval-every 150 --eval-cameras 8 --sample-every 300 --log-every 150 \
    --seed 0 --output-dir runs/smoke_lego_ds4

# 4. evaluate on the held-out test split
uv run --directory training/3dgs-nerf-synthetic python evaluate_3dgs.py \
    --data-dir data --scene lego \
    --checkpoint-path runs/smoke_lego_ds4/3dgs_best.pt \
    --output-dir runs/smoke_lego_ds4

# 5. the NeRF baseline (same store, same metrics)
uv run --directory training/3dgs-nerf-synthetic python train_nerf.py --self-check
uv run --directory training/3dgs-nerf-synthetic python train_nerf.py \
    --data-dir data --scene lego --downscale 4 --steps 20000 \
    --output-dir runs/nerf_lego
```

`train_3dgs.py` runs a hand-written Adam loop (numpy-permutation batching, no
`torch.utils.data.DataLoader`), one camera per step by default, prints a line
every `--log-every` steps plus a densification diagnostic on every densify
pass, evaluates a fixed set of held-out **val** cameras every `--eval-every`
steps, and saves the **best-checkpoint-by-val-PSNR** to
`runs/<scene>_ds<k>/3dgs_best.pt` alongside a final checkpoint, a
render-vs-ground-truth strip PNG and `train_log.txt`. The **test** split is
never touched during training; `evaluate_3dgs.py` is the only thing that reads
it. `evaluate_3dgs.py` writes `eval_metrics.txt` and `render_vs_gt.png`.

### Configurations and what they actually cost

Step cost is **measured**, and it grows with the Gaussian count:

| setting | render | measured | scope of the measurement |
|---|---|---|---|
| `--downscale 4` | 200×200 | **117.5 ms/step** | 600 steps, 5000 → 3589 Gaussians |
| `--downscale 2` | 400×400 | **279.2 ms/step** | 200 steps, 5000 → 4864 Gaussians |

Wall clocks below are **extrapolated** from those rates at a fixed count; a run
whose densification grows the count much further will cost more.

| config | command | wall clock |
|---|---|---|
| smoke (verified, see below) | `--downscale 4 --iters 600 --sh-degree 1 --sh-degree-every 150 --num-init-points 5000` | **70.5 s** *(measured)* |
| ~10 min | `--downscale 4 --iters 5000 --sh-degree 1 --densify-until 3000` | ≈ 10 min *(extrapolated)* |
| ~30 min | `--downscale 4 --iters 15000 --sh-degree 3 --densify-until 10000` | ≈ 29 min *(extrapolated)* |
| ~30 min, higher res | `--downscale 2 --iters 6500 --sh-degree 3 --densify-until 4000` | ≈ 30 min *(extrapolated)* |

**Three honest notes.** First, an earlier draft of this README (and the brief
this pipeline was built to) suggested "30000 iterations ≈ the 30-minute point";
at the measured rates 30000 iterations is **~59 min** at `--downscale 4` and
**~2 h 20 min** at `--downscale 2`, so the iteration counts above are the ones
that actually fit their envelopes. Second, those rates were measured **under
contention** (other pipelines were resident on the same RTX 3090). Re-measured
on an **idle** GPU, the 5,000-step `--downscale 4` config runs at **49 ms/step**
and `--downscale 2` at **~148 ms/step** — roughly 2.4x faster than the contended
figures, so every wall clock in the table above is **pessimistic**. Third, the
**5,000-step `--downscale 4` config has been run to completion on an idle GPU**
(§4b: 243 s, test 19.449 dB); the higher-resolution `--downscale 2` config was
**attempted and abandoned** — it is what exposed the opacity-reset bug that §4b
records, and it is **not** a completed result. The §3/§4 600-step smoke run is
kept as the short-budget reference, not as the headline.

## Design decisions

### The rasterizer, and the approximation it makes

Per Gaussian the model stores a mean (3), a log-scale (3), a rotation
quaternion (4), an opacity logit (1) and 16 SH coefficients (1 DC + 15
higher-order). The forward pass is:

1. **Covariance** `Σ = R S Sᵀ Rᵀ`, from the log-scale and the normalised
   quaternion.
2. **Projection**, per camera: `Σ' = J W Σ Wᵀ Jᵀ` with the standard perspective
   Jacobian `J = [[f/z, 0, −f x/z²], [0, f/z, −f y/z²]]`; take the upper-left
   2×2 and add the paper's **0.3** to its diagonal — the anti-aliasing term that
   stops a Gaussian collapsing to a sub-pixel spike near the image plane.
3. **Tile rasterization.** Per 16×16 tile, score every Gaussian by its peak
   alpha (= its opacity, since the 2D exponent is 0 at the Gaussian's own
   centre) where its 3σ bounding box overlaps the tile and −∞ elsewhere; take
   `torch.topk` to bound the candidates to **K = 64**; gather the K candidates,
   sort by depth, evaluate `alpha = min(0.99, opacity · exp(−½ dᵀ Σ'⁻¹ d))` at
   every pixel of the tile, composite front-to-back with
   `w_i = alpha_i · Π_{j<i}(1 − alpha_j)`, and scatter the tiles back.

**The top-K bound is a deliberate deviation and it is not hidden.** The paper's
CUDA tile rasterizer keeps *every* Gaussian whose tile it overlaps, sorted
globally, so it is exact to float precision; this one drops candidates beyond
the K-th strongest in each tile, so a faint Gaussian underneath a bright one can
be lost and the dropped transmittance shows up as background bleeding through.
The error grows with Gaussian density. `--max-candidates` is the knob.
`--self-check` measures what is left of the error in the limit where it should
be exactly zero.

Two smaller approximations, both stated rather than buried:

- **The per-Gaussian view direction for the SH evaluation is constant** — from
  the camera centre to the Gaussian's mean — rather than the paper's per-pixel
  direction. At 200–400 px a Gaussian covers few enough pixels that the
  direction barely moves across one, and the reference CUDA kernel likewise
  treats the direction as a constant and only differentiates the SH
  coefficients, so the gradient path is identical. `--sh-degree 0` removes view
  dependence entirely and is the A/B.
- **The projection matrices W and J are detached**, so gradients reach
  scale/rotation through Σ only, matching the reference. Gradients to the mean
  still flow through the full non-linear projection, because the screen-space
  mean is also the densification statistic.

### The rasterizer reduces to the brute-force composite

The tile rasterizer bounds each tile's candidates with a top-K over the
per-tile score, which is an approximation. It is therefore asserted against a
`brute_force_rasterize` reference **whenever the top-K bound is inactive**
(K >= N), where the two must compute the same thing. The reference has two
modes and the distinction matters for reading the number:

- a **culled** reference, applying the identical 3σ bounding-box cull, so the
  only remaining difference is the candidate bound. **This is the correctness
  criterion.**
- an **unculled** reference, compositing everything. Diffing the tile path
  against *this* additionally exposes the 3σ truncation, which is an algorithm
  property.

```
--self-check, 40 Gaussians, 48x48, tile 16, K=40:

  float64                                float32
  forward  vs culled : 0.000e+00         forward  vs culled : 0.000e+00
  backward vs culled : 1.492e-13         backward vs culled : 1.221e-04
  forward  vs unculled: 4.274e-04        forward  vs unculled: 1.783e-04
```

The third line is **reported, not asserted on**: it measures the 3σ
bounding-box truncation, which is part of the algorithm — the reference CUDA
kernel culls by the same radius — so inventing a pass/fail threshold for it
would encode an algorithm property as a correctness criterion. That is the same
reasoning that keeps FID out of `flow-matching-mnist`. At `--downscale 2` and
`--downscale 4` the tile rasterizer is therefore provably the brute-force
composite whenever the top-K bound is inactive; **the top-K bound itself is not
validated by this check** and is documented above as the deliberate
approximation.

This guardrail earned its keep: it caught a wrong tile-scatter reshape
(`reshape(tiles_y, ts, tiles_x, ts, 3)` instead of `(tiles_y, tiles_x, ts, ts,
3)` before the tile and pixel axes are interleaved) that scrambled which pixels
belonged to which tile and produced a factor-scale 0.5 disagreement on an image
whose values only span [0.39, 0.99]. It was not a top-K artefact — with K=40
and 40 Gaussians the bound was inactive — and no loss curve would have shown it.

### Resolution is traded, deliberately

A pure-PyTorch rasterizer has no CUDA kernel, so the default is `--downscale 2`
(400x400) and `--downscale 4` (200x200) is the fast config, with
`--downscale 1` available. The reference runs at **800x800 with ~1–2 M
Gaussians**; the published 3DGS figures are **not** comparable to numbers from
this implementation and are not presented as if they were. `--max-gaussians`
(default 200 000) caps growth for the same reason — the reference's 1–2 M is a
CUDA-kernel budget, not this one's. The trade is stated here rather than hidden.

### The 3-sigma cull is the top-K bound's companion, not a bug

Culling Gaussians whose 2D extent does not cover a tile is what the reference
kernel does. Its effect is the 4.274e-04 fp64 difference above, and it is
reported alongside the self-check result so a reader can see both the exact
agreement (vs culled) and the size of the approximation (vs unculled).

### Adaptive density control, and the one hyperparameter measured rather than copied

Every `--densify-every` steps between `--densify-from` and `--densify-until`:
**clone** Gaussians whose mean-gradient norm exceeds the threshold and whose
largest scale is below `percent_dense × scene_extent` (under-reconstruction),
**split** those with a *large* scale into two children sampled from the parent's
own distribution and scaled by 1/1.6 (over-reconstruction), **prune** opacity
below `--min-opacity`, screen radius over `--max-screen-size` (only after the
first opacity reset, as in the reference) or world scale over
`0.1 × scene_extent`, and floor all opacities at `--min-opacity` every
`--opacity-reset-every` steps.

The parameter surgery carries the **Adam moments** through: kept rows keep
theirs, pruned rows drop theirs, and every freshly created row — clone or split
child — starts from zero, so a split child inherits its parent's position and
colour but *not* its optimizer momentum. Getting this wrong is silent, so the
statistics buffers are index-aligned with the parameters and `stats.add`
**asserts** the alignment rather than assuming it. A densify/prune pass that
resized one and not the other is what produced the first `IndexError` here; the
assertion turns that class of bug into a sentence.

**The gradient threshold is the one number not taken from the paper.** The
paper's value is `2e-4`, calibrated for 800×800 rendering. At this pipeline's
resolutions it selects nothing inside a ten-minute budget: measured on `lego` at
200×200, the accumulated mean screen-space gradient has **median ~5e-7, p99
~2e-5 and max ~7e-5 by step 100**, all below it. The default here is therefore
**2e-5**, the measured working value; `--densify-grad-threshold 2e-4` restores
the paper's literal setting. Every densification pass prints the full
distribution so this is visible rather than hidden:

```
densify at step 150: +0 cloned, +76 split children from 38 parents, -0 pruned -> 5049 Gaussians
    mean |grad| max 1.204e-04 p99 1.813e-05 median 4.537e-07 (threshold 2.0e-05); 38 over it, 5011 ever visible; median scale 0.0713 vs clone/split cut 0.0441
```

### Initialisation: the paper's random fallback, sized from the data

This dataset ships **no COLMAP point cloud**, so the paper's random-init
fallback is what runs, and it is documented as such: uniform points inside the
object box carved from the silhouettes, sized from the **mean squared distance
to the 3 nearest neighbours** (the reference's `distCUDA2`), opacity logit at
0.1, quaternion identity, and **all SH coefficients zero** — which renders as
uniform mid grey until the colours are learned, because there are no per-point
colours to initialise from either. `torch.cdist` returns *distances*, so the
squaring before the `sqrt` is explicit: taking `sqrt(mean distance)` instead
makes the initial Gaussians ~4x too large (0.326 vs 0.087 world units for 2000
points), which is a sixth of the image per Gaussian and a real convergence
problem. With the correct sizing, lego starts at a mean scale of 0.0816 world
units ≈ 5.6 px of screen σ.

`--scene-extent` defaults to the camera orbit radius (4.03 for lego; 4.41 as the
max distance from the mean camera centre), which is the quantity the reference's
`getNerfppNorm` produces, and it also scales the position learning rate.

### Optimisation

Per-parameter Adam at the paper's own rates — means `1.6e-4 × extent` decaying
**exponentially** (a log-space lerp, not a linear one) to `1.6e-6`, SH DC
`2.5e-3`, SH rest `2.5e-3/20`, opacity `5e-2`, scale `5e-3`, rotation `1e-3`,
`eps=1e-15`. The SH degree ramps 0 → `--sh-degree` over training
(`--sh-degree-every`), and the ramp is real: at `--sh-degree-every 1000` a
600-step run never leaves degree 0, which is why the evaluator reports the
degree the checkpoint actually used rather than assuming the configured maximum.

The loss is `L1 + 0.2·(1 − SSIM)` with both terms written by hand (11×11
Gaussian window, `C1 = 0.01²`, `C2 = 0.03²`, per channel then averaged — the
same `1 − SSIM` convention the reference uses). PSNR is `10·log10(1/MSE)` on the
render **clamped at 0 only**: negative radiance is impossible so clamping the
bottom is strictly correct, while the top is left free so an over-bright
Gaussian is penalised rather than silently clipped.

### There is no LPIPS

LPIPS needs a pretrained VGG/AlexNet feature extractor, which contradicts this
folder's from-scratch rule. `ARCHITECTURE.md` stated that LPIPS was out of scope
for the 3DGS branch before the branch existed, and the same rule keeps FID out
of `flow-matching-mnist` and ViSQOL out of `rvq-audio-codec`. Inventing a
substitute perceptual score would be worse than having none. Render quality is
judged by `render_vs_gt.png` and by PSNR/SSIM on the held-out test split.

Also deliberately absent: any `.ply`/`.splat` export (`plyfile` is on the
forbidden list and nothing in this repo consumes one — the checkpoint holds the
raw tensors).

### The NeRF baseline is coarse-sampling only

`train_nerf.py` implements the paper's 8-layer 256-wide MLP with the layer-5
skip and the view-dependent colour head, positional encoding (L=10 position,
L=4 direction), stratified sampling and the volume-rendering integral. It does
**not** implement the two-stage hierarchical sampler — the coarse network's
weights seeding a fine network's importance sampling — which is its biggest
quality gap versus the paper, and a compute choice rather than an oversight.

Its step cost is set by `--batch-rays x --n-samples` and **not** by
`--downscale`: training samples a fixed number of rays per step whatever the
image size, so resolution only changes evaluation cost.

## Verified runs

Measured on the repo owner's RTX 3090. Every 3DGS figure below is from a
**600-step smoke run** unless a row says otherwise; the longer configurations
in **Commands** are extrapolations and are labelled there.

### 1. Data pipeline

```sh
uv run --directory training/3dgs-nerf-synthetic python build_nerf_dataset.py \
    --data-dir E:\datasets\nerf_synthetic --output-dir data
```

All 8 scenes, all asserts passing:

| scene | JSON-listed train/val/test | on disk (frames + depth + normal) | radius | max origin offset | rot det | max ‖RRᵀ−I‖ | carve survives | carve LOO | build |
|---|---|---|---|---|---|---|---|---|---|
| chair | 100/100/200 | 100/100/200 (+200+200) | 4.0311 | 2.41e-3 px | 1.000000 | 2.17e-6 | 1.284% | 96.7% | 21.0 s |
| drums | 100/100/200 | 100/100/200 (+200+200) | 4.0311 | 9.24e-4 | 1.000000 | 7.39e-7 | 0.680% | 96.8% | 26.3 s |
| ficus | 100/100/200 | 100/100/200 (+200+200) | 4.0311 | 2.12e-4 | 1.000000 | 6.14e-7 | 0.358% | 94.7% | 25.9 s |
| hotdog | 100/100/200 | 100/100/200 (+200+200) | 4.0311 | 1.23e-3 | 1.000000 | 1.11e-6 | 2.371% | 97.1% | 15.5 s |
| lego | 100/100/200 | 100/100/200 (+200+200) | 4.0311 | 1.39e-3 | 1.000000 | 1.25e-6 | 2.552% | 98.1% | 27.8 s |
| materials | 100/100/200 | 100/100/200 (+200+200) | 4.0311 | 3.01e-4 | 1.000000 | 4.05e-7 | 0.807% | 98.1% | 18.4 s |
| mic | 100/100/200 | 100/100/200 (+200+200) | 4.0311 | 1.99e-3 | 1.000000 | 1.79e-6 | 0.263% | 98.1% | 18.3 s |
| ship | 100/100/200 | 100/100/200 (+200+200) | 4.0311 | 1.16e-2 | 1.000000 | 1.04e-5 | 6.131% | 97.8% | 27.3 s |

3200 frames, **8 × 732.4 MB = 5.72 GB** of uint8 store, `metadata.json` 0.14 MB,
whole build **~3.4 min** at 16 decode workers. The two wrong camera variants
(rolled, un-flipped) carve **exactly 0** voxels on all eight scenes.

Independently audited as well, with a separate decoder and a separate
recomputation of `world_to_camera` from the raw JSON:

| check | result |
|---|---|
| PNG decode vs a spec-written decoder | max difference **0**, 10 images / 5 scenes, all five filter types |
| store: frame *i* is frame *i*'s image, at indices `0,1,99,100,101,199,200,201,399` | max difference **0** |
| store cameras vs the raw `transforms_*.json` | **0.000e+00** |

That index set deliberately straddles the split boundaries (99→100 train→val,
199→200 val→test) — exactly where a filename-keyed join would collide the three
orbits — so the `(split, file_path)` keying is demonstrated, not merely
asserted.

### 2. Rasterizer self-check

```
uv run --directory training/3dgs-nerf-synthetic python train_3dgs.py --self-check
```

| dtype | forward vs culled | gradient vs culled | forward vs unculled |
|---|---|---|---|
| float64 | **0.000e+00** (bit-identical) | **1.492e-13** (largest reference gradient 4.767e+01) | 4.274e-04 |
| float32 | **0.000e+00** | 1.221e-04 (largest reference gradient 1.001e+02) | 1.783e-04 |

### 3. 3DGS smoke run — `lego`, 600 steps at `--downscale 4`

Command in **Commands** step 3, verbatim.

| | |
|---|---|
| Gaussians | 5000 → peak 5116 → **3589** at step 600 |
| Densification | fired on **every one of the 12 passes** — clones, splits **and** prunes (e.g. step 300: +36 cloned, +252 children from 126 parents, −580 pruned) |
| Opacity reset | fired at step 400 (floor 0.005) |
| SH degree | ramped 0 → 1 at step 150; the active degree is on every log line |
| Train loss | 0.33643 (step 1) → **0.07941** (step 600) |
| Val PSNR | 16.534 (150) → **18.206** (300, best) → 17.367 (450) → 17.363 (600) |
| Wall clock | **70.5 s**, 117.5 ms/step |
| Artifacts | `3dgs_best.pt`, `3dgs_final.pt`, `train_preview.png`, `train_log.txt` |

The val dip after step 400 is the **opacity reset** — the floor is applied and
the model re-learns which Gaussians earn their opacity — which is why the best
checkpoint is the step-300 one rather than the last. The train loss is still
falling at step 600; this is a smoke run, not a converged one.

### 4. Held-out evaluation — the step-300 checkpoint, 4651 Gaussians

```sh
uv run --directory training/3dgs-nerf-synthetic python evaluate_3dgs.py \
    --data-dir data --scene lego \
    --checkpoint-path runs/smoke_lego_ds4/3dgs_best.pt \
    --output-dir runs/smoke_lego_ds4
```

**These numbers belong to that exact checkpoint** (scene `lego`, step 300,
`--downscale 4`, SH degree 1, 4651 Gaussians).

| split | frames | PSNR | SSIM |
|---|---|---|---|
| train | all 100 JSON-listed | 18.106 dB | 0.7287 |
| val | all 100 JSON-listed | 18.113 dB | 0.7284 |
| **test (headline)** | **all 200 JSON-listed** | **18.098 dB** | **0.7307** |

Train-vs-test gap: **+0.008 dB** PSNR, −0.0020 SSIM. With 100 training views and
thousands of Gaussians, a large positive gap would mean the model is fitting the
training views rather than the scene; this one is essentially zero, so the test
views are genuinely covered.

These are **smoke-length** numbers and they move with the checkpoint: an earlier
run at 4236 Gaussians / step 400 / SH degree 0 reported test 18.089 dB / SSIM
0.7425, so quote the step, the Gaussian count and the SH degree with the figure.
`eval_metrics.txt` records the configuration that produced each set.

Supporting measurements from the same run: worst test frame 17.107 dB
(`test/test/r_125`); whole evaluation 19.2 s (35–80 ms/frame); 4651 Gaussians
with opacity median 0.0113 and a sharply bimodal distribution — **83.9% below
0.1 and 8.0% above 0.9**, which is what the prune pass is for; max world scale
median 0.0661, range 0.0217–0.261; 44.5% below the 0.01 prune line and 0 above
the `0.1 × scene_extent` split line. Densification demonstrably changed the
model: 5000 initial → 5116 peak → 4651 survived. `render_vs_gt.png` (430 KB)
holds 6 held-out test cameras, render on top and ground truth beneath.

### 4b. The 5,000-step config, run to completion — and the opacity-reset bug it found

**Measured 2026-09-23 on an idle RTX 3090.** This is the first completed
(non-smoke) 3DGS run in this pipeline, and it is the number to quote for the
scene.

```sh
uv run --directory training/3dgs-nerf-synthetic python train_3dgs.py \
    --data-dir data --scene lego --downscale 4 --iters 5000 \
    --num-init-points 5000 --sh-degree 1 --sh-degree-every 500 \
    --densify-from 100 --densify-until 3000 --densify-every 100 \
    --opacity-reset-every 1500 --eval-every 500 --eval-cameras 8 \
    --sample-every 1000 --log-every 500 --seed 0 --output-dir runs/3dgs_lego_ds4_5k_fixed
```

| | |
|---|---|
| Wall clock | **242.9 s (4.0 min)**, **48.6 ms/step** (the same rate the 600-step smoke measured at 117.5 ms/step under contention — idle is ~2.4x faster) |
| Gaussians | 5000 -> peak 5830 -> **5544** at step 5000 |
| Best val PSNR | **19.748 dB** (step 5000 — the last eval, still rising) |
| Train loss | 0.33643 (step 1) -> **0.07593** |
| Val PSNR trajectory | 18.616 (500) / 18.272 (1000) / 10.040 (1500, reset) / 18.344 (2000) / 16.571 (2500) / 15.421 (3000) / 18.903 (3500) / 19.538 (4000) / 19.683 (4500) / **19.748** (5000) |
| Artifacts | `3dgs_best.pt`, `3dgs_final.pt`, `train_preview.png`, `render_vs_gt.png`, `train_log.txt`, `eval_metrics.txt` |

Held-out evaluation of that checkpoint (`evaluate_3dgs.py`, 200x200):

| split | frames | PSNR | SSIM |
|---|---|---|---|
| train | all 100 JSON-listed | 19.192 dB | 0.7871 |
| val | all 100 JSON-listed | 19.430 dB | 0.7894 |
| **test (headline)** | **all 200 JSON-listed** | **19.449 dB** | **0.7941** |

Train-vs-test gap **-0.256 dB** PSNR / -0.0071 SSIM: the test views are covered
rather than memorized, the same direction the 600-step smoke showed. Worst test
frame 18.231 dB (`test/test/r_114`). The two val dips are the opacity resets at
steps 1500 and 3000 (the model is briefly blinded while it re-earns opacity) —
that is what a reset is *for*, and it recovers both times.

#### The bug this run found, and the fix

The first version of `reset_opacity()` clamped opacities **up** to
`--min-opacity` (0.005) — the same constant the prune pass tests
(`opacity < min_opacity`). A reset therefore parked every weak Gaussian exactly
*on* the prune line, with only floating-point noise deciding whether it
survived. The reference implementation lowers opacities instead:
`min(opacity, 0.01)`.

It was caught at `--downscale 2`, where the step-3,000 reset was followed by a
densify pass that deleted **2,628 of 2,992 Gaussians (87.8%)** — leaving 416,
and the run never recovered its density (383-406 Gaussians for the remaining
9,000 steps, val PSNR falling 20.408 -> 15.51 and climbing back only to ~20.2).
The first pre-fix `--downscale 4` run shows the same mechanism at smaller scale:
the step-1600 pass pruned **1,023** Gaussians of 5,830 (17.5%).

The fix is a lowering reset at a value that must stay strictly above the prune
threshold (`--opacity-reset-value`, default 0.01, plus a `parser.error` that
refuses to start when it does not). On the **identical** 5,000-step config the
fix is worth **+0.67 dB test PSNR and +0.014 SSIM**:

| run | Gaussians | best val PSNR | test PSNR | test SSIM |
|---|---|---|---|---|
| pre-fix (`runs/3dgs_lego_ds4_5k`) | 6388 | 19.306 dB | 18.779 dB | 0.7802 |
| **post-fix** (`runs/3dgs_lego_ds4_5k_fixed`) | 5544 | **19.748 dB** | **19.449 dB** | **0.7941** |

Both pre-fix and post-fix runs were kept, because the second is only meaningful
against the first. The `--downscale 2` run that exposed the bug was abandoned
once the mechanism was understood (it is not a result), and the 20,000-step NeRF
run started afterwards was stopped unfinished.

### 5. NeRF baseline

530,052 params, 300 steps in 0.5 min at `--downscale 4`, `--n-samples 32`,
`--batch-rays 512`: loss **0.180 → 0.022**, val PSNR **12.37 → 16.04 dB**.
Measured step cost **~30 ms/step** (and ~50 ms/step at `--n-samples 64`), so
20000 steps is about the 10-minute point and 60000 about the 30-minute one.

16.04 dB only means something against a trivial predictor, because 69.8% of
these pixels are pure white background. Measured on the same held-out frames:

| predictor | PSNR |
|---|---|
| constant **white** image | 9.27 dB |
| constant per-pixel **train-mean** image (strongest deployable) | 13.55 dB |
| constant per-batch val mean (oracle, not deployable) | 14.14 dB |
| **3DGS, 600-step smoke** | **18.10 dB** |
| **NeRF, 300 steps** | **16.04 dB** |

So the NeRF beats the strongest constant predictor by 2.5 dB after thirty
seconds, and sits 2.1 dB below the 3DGS smoke run. As expected, it remains far
below the 3DGS number: a NeRF has to learn the scene into MLP weights by
stochastic ray sampling, and 3DGS is an optimisation over an explicit point set
that fits 100 training views very fast. **The gap is the result, not a
defect** — do not read the NeRF figure as a target to close. The comparisons
that would be worth having are the ones neither run supports yet: a NeRF at a
much larger step budget, and both models at `--downscale 1`.

### What is *not* verified

- **No run at the paper's budget or resolution.** The one completed run is
  5,000 steps at `--downscale 4` (200x200); the published 3DGS figures are
  30,000 iterations at 800x800, and **no run at `--downscale 1` exists**. The
  `--downscale 2` attempt described in §4b was abandoned, so the
  higher-resolution config is **not** a verified result.
- **The top-K candidate bound is unvalidated.** `--self-check` proves the
  rasterizer exact when the bound is inactive; it cannot say how much error
  `K=64` costs at a real training density. That needs an ablation against K = N
  at a trained density, which has not been run.
- **Only `lego` has been trained.** The other seven scenes have a verified store
  (counts, cameras, carve) but no trained model.
- **The NeRF baseline is a 300-step smoke run**, not a tuned one — a
  20,000-step run was started and stopped before it finished, so §5's 16.04 dB
  remains the only NeRF number here.

## Files

- `build_nerf_dataset.py` — hand-written PNG decoder, camera conversion and its invariants, silhouette carve, memmap store + `metadata.json` + `dataset_summary.txt`
- `png_utils.py` — hand-written zlib PNG writer and the render/ground-truth grid renderer
- `train_3dgs.py` — camera model, covariance projection, tile rasterizer, SH, SSIM, densification, `--self-check`
- `train_nerf.py` — positional-encoding NeRF baseline (coarse sampling only), reusing `SceneData`/`psnr`/`ssim`
- `evaluate_3dgs.py` — held-out test PSNR/SSIM, train-vs-test gap, Gaussian statistics, render-vs-ground-truth grid
