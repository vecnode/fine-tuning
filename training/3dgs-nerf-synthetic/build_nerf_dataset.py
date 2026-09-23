"""
Turn the NeRF synthetic (Blender) scenes into a memory-mappable uint8 image
store plus a JSON camera index, ready for 3D Gaussian Splatting training.

Two things are done by hand here that a library would normally hide:

  1. The PNG decoder. Every frame is decoded with the stdlib `zlib`/`struct`
     modules - no Pillow, no imageio, no torchvision. That means the PNG
     chunk walker (IHDR/IDAT/IEND, length + CRC32), the zlib inflate, and
     the five scanline unfilter modes (None/Sub/Up/Average/Paeth) are all
     written out in `decode_png` / `_unfilter_rows` below. This is entirely
     feasible - it is a few dozen lines - and it is the same "write out what
     the library hides" rule the rest of `training/` follows.

  2. The camera convention. The shipped `transform_matrix` is
     camera-to-world in Blender/OpenGL axes (x right, y up, z **back**),
     which is not the convention a rasterizer wants. `world_to_camera`
     below does the conversion explicitly and `camera_report` asserts it,
     because a transposed or un-flipped matrix still trains - just badly -
     and a mirrored scene is the classic silent failure of this dataset.

Facts about this drop, all measured rather than assumed (the README's
"Verified runs" records the numbers):

  * 8 scenes, each with `transforms_train.json` (100 frames),
    `transforms_val.json` (100) and `transforms_test.json` (200). The
    listed counts are asserted per scene; a scene that does not match
    refuses to build.
  * The `test/` **folder** holds 600 PNGs, but only 200 of them are frames:
    the other 400 are `r_N_depth_0001.png` and `r_N_normal_0001.png`. So the
    frame list is read from the JSON and the directory is never globbed.
  * train, val and test are three *different camera orbits* that reuse the
    same filenames (`./train/r_0`, `./val/r_0`, `./test/r_0` are three
    different cameras). Every frame is therefore keyed by the pair
    `(split, file_path)`, and the splits are never merged into one
    filename-keyed dict.
  * The PNGs are 8-bit **RGBA** (colour type 6), not RGB, with straight
    (non-premultiplied) alpha: 76% of pixels are fully transparent with
    RGB = 0, and partially-covered edge pixels carry the object's own
    colour. `--background` composites them (default white, which reproduces
    the canonical white-background NeRF synthetic look); the choice is
    recorded in `metadata.json` and the trainer renders against the same one.
  * `.DS_Store` files are present and are simply never opened, because paths
    come from the JSON.

Storage layout (the same reasoning as `rvq-audio-codec`'s memmap): 400
frames x 800x800x3 is 768 MB per scene, 6.1 GB for all eight, so this does
*not* write an `.npz` of samples the way the MNIST/CIFAR builders do. Each
scene gets one raw little-endian uint8 file that `train_3dgs.py` opens with
`np.memmap`, next to a single shared `metadata.json` holding the frame order,
split tags and world-to-camera matrices.

Usage:
    uv run --directory training/3dgs-nerf-synthetic python build_nerf_dataset.py \
        --data-dir "E:\\datasets\\nerf_synthetic" \
        --output-dir data
"""

import argparse
import json
import math
import os
import struct
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

# The canonical scene list and per-split frame counts of the NeRF synthetic
# drop. These are asserted, not trusted - see the module docstring.
DEFAULT_SCENES = ["chair", "drums", "ficus", "hotdog", "lego", "materials", "mic", "ship"]
EXPECTED_FRAMES = {"train": 100, "val": 100, "test": 200}
SPLIT_ORDER = ["train", "val", "test"]
SPLIT_IDS = {"train": 0, "val": 1, "test": 2}

# Camera-sphere sanity bounds. The synthetic scenes are rendered by orbiting
# a camera on a sphere of radius ~4.03 about the origin, which is what makes a
# radius check a useful guard: a wrong world-to-camera conversion usually
# moves the implied camera centres (or the sign of the depth) far outside it.
RADIUS_MIN = 2.0
RADIUS_MAX = 8.0
MAX_CENTER_OFFSET_PX = 2.0

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_COLOR_TYPE_CHANNELS = {2: 3, 6: 4}   # 8-bit RGB, 8-bit RGBA


# --------------------------------------------------------------------------
# PNG decoding, by hand
# --------------------------------------------------------------------------

def peek_png_ihdr(path):
    """Read just the IHDR of a PNG (width, height, bit_depth, color_type,
    interlace) without decoding it - enough for the camera checks and for
    validating the input before any expensive work."""
    with open(path, "rb") as f:
        head = f.read(8 + 25)
    if head[:8] != PNG_SIGNATURE:
        raise ValueError(f"{path}: not a PNG (bad signature)")
    (length,) = struct.unpack(">I", head[8:12])
    if head[12:16] != b"IHDR" or length != 13:
        raise ValueError(f"{path}: first chunk is not a 13-byte IHDR")
    width, height, depth, color_type, _comp, _filt, interlace = struct.unpack(
        ">IIBBBBB", head[16:29]
    )
    return {
        "width": width, "height": height, "bit_depth": depth,
        "color_type": color_type, "interlace": interlace,
    }


def read_png_chunks(path):
    """Walk a PNG chunk by chunk and return (ihdr_dict, tRNS_seen, idat_bytes).

    Layout: the 8-byte signature, then repeated
    `uint32 length | 4-byte type | data | uint32 crc` chunks. Every chunk's
    CRC32 is verified, so a truncated or corrupted file fails here rather
    than decoding to noise.
    """
    with open(path, "rb") as f:
        blob = f.read()

    if blob[:8] != PNG_SIGNATURE:
        raise ValueError(f"{path}: not a PNG (bad signature)")

    pos = 8
    header = None
    idat = bytearray()
    saw_trns = False
    saw_iend = False
    while pos + 8 <= len(blob):
        (length,) = struct.unpack(">I", blob[pos:pos + 4])
        ctype = blob[pos + 4:pos + 8]
        data = blob[pos + 8:pos + 8 + length]
        if len(data) < length:
            raise ValueError(f"{path}: chunk {ctype!r} claims {length} bytes, "
                             f"file ends early - truncated PNG")
        end = pos + 8 + length
        (crc,) = struct.unpack(">I", blob[end:end + 4])
        if crc != (zlib.crc32(ctype + data) & 0xFFFFFFFF):
            raise ValueError(f"{path}: CRC mismatch in chunk {ctype!r}")
        pos = end + 4

        if ctype == b"IHDR":
            width, height, depth, color_type, comp, filt, interlace = struct.unpack(
                ">IIBBBBB", data
            )
            header = {
                "width": width, "height": height, "bit_depth": depth,
                "color_type": color_type, "compression": comp, "filter": filt,
                "interlace": interlace,
            }
        elif ctype == b"IDAT":
            idat += data
        elif ctype == b"tRNS":
            saw_trns = True
        elif ctype == b"IEND":
            saw_iend = True
            break

    if header is None:
        raise ValueError(f"{path}: no IHDR chunk")
    if not saw_iend:
        raise ValueError(f"{path}: no IEND chunk - truncated PNG")
    return header, saw_trns, bytes(idat)


def _unfilter_rows(raw, height, stride, bpp):
    """Undo the five PNG scanline filters and return an (height, stride)
    uint8 array of reconstructed bytes.

    Filters 0 (None), 1 (Sub) and 2 (Up) are whole-row vector operations:
    Sub is a per-byte prefix sum within each of the `bpp` interleaved chains,
    which `np.cumsum` computes exactly because byte addition mod 256 is
    associative.

    Filters 3 (Average) and 4 (Paeth) feed the *already reconstructed* byte
    `bpp` positions to the left back into the predictor, so they are
    genuinely sequential along the row - no scan vectorizes them - and they
    are the only part of this decoder that costs a Python loop per byte.
    Measured on this machine: ~1.2 s for one 800x800 RGBA image, ~70% of
    whose rows use one of those two. That is why the builder has a
    `--workers` flag and fans the decode across processes; single-process,
    the full 8-scene build takes about an hour.
    """
    out = np.zeros((height, stride), dtype=np.uint8)
    prev_bytes = bytearray(stride)                       # for the byte loops
    prev_np = np.frombuffer(bytes(prev_bytes), dtype=np.uint8)
    pos = 0
    for y in range(height):
        ftype = raw[pos]
        pos += 1
        base = pos
        pos += stride
        if pos > len(raw):
            raise ValueError("PNG IDAT data ends before the last scanline")

        if ftype == 0:                                   # None
            cur = raw[base:base + stride]
        elif ftype == 1:                                 # Sub
            acc = np.frombuffer(raw, dtype=np.uint8, count=stride, offset=base)
            acc = acc.astype(np.int64).reshape(-1, bpp)
            np.cumsum(acc, axis=0, out=acc)
            cur = (acc & 255).astype(np.uint8).tobytes()
        elif ftype == 2:                                 # Up
            row = np.frombuffer(raw, dtype=np.uint8, count=stride, offset=base)
            cur = ((row.astype(np.int32) + prev_np.astype(np.int32)) & 255
                   ).astype(np.uint8).tobytes()
        elif ftype == 3:                                 # Average
            buf = bytearray(stride)
            left = [0] * bpp
            for i in range(stride):
                chain = i % bpp
                a = left[chain]
                v = (raw[base + i] + ((a + prev_bytes[i]) >> 1)) & 255
                buf[i] = v
                left[chain] = v
            cur = bytes(buf)
        elif ftype == 4:                                 # Paeth
            buf = bytearray(stride)
            left = [0] * bpp
            for i in range(stride):
                chain = i % bpp
                a = left[chain]
                b = prev_bytes[i]
                c = prev_bytes[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa = p - a
                pb = p - b
                pc = p - c
                if pa < 0:
                    pa = -pa
                if pb < 0:
                    pb = -pb
                if pc < 0:
                    pc = -pc
                pred = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                v = (raw[base + i] + pred) & 255
                buf[i] = v
                left[chain] = v
            cur = bytes(buf)
        else:
            raise ValueError(f"unknown PNG filter type {ftype} on scanline {y}")

        out[y] = np.frombuffer(cur, dtype=np.uint8)
        prev_bytes = bytearray(cur)
        prev_np = out[y]
    return out


def downsample_mask(mask, size):
    """Nearest-neighbour reduction of a boolean (H, W) mask to (size, size),
    sampling at output pixel centres. 800 is not a multiple of 64, so this
    samples rather than block-averages - a box filter would need ragged
    blocks and would blur the silhouette edge the carve depends on."""
    h, w = mask.shape
    ys = ((np.arange(size) + 0.5) * h / size).astype(np.int64)
    xs = ((np.arange(size) + 0.5) * w / size).astype(np.int64)
    return mask[ys[:, None], xs[None, :]]


def decode_png(path, background="white", silhouette_size=0):
    """Decode an 8-bit RGB (colour type 2) or RGBA (colour type 6) PNG to an
    (H, W, 3) uint8 array. Returns (rgb, info_dict).

    Anything else - 16-bit, palette, grayscale, Adam7-interlaced, or a tRNS
    colour key on an RGB image - raises a clear error rather than being
    silently mis-decoded. That is deliberate: this decoder is only ever
    pointed at the NeRF synthetic frames (verified: all of them are 8-bit
    colour type 6, non-interlaced), so an unexpected variant means the input
    is not what we think it is.

    `silhouette_size` > 0 also returns that many square pixels of the
    coverage mask (alpha > 0) in `info["silhouette"]`, which is what
    `silhouette_report` carves the visual hull from.
    """
    header, saw_trns, idat = read_png_chunks(path)
    if header["bit_depth"] != 8:
        raise ValueError(f"{path}: {header['bit_depth']}-bit PNG; this decoder "
                         f"only handles 8-bit")
    color_type = header["color_type"]
    if color_type not in _COLOR_TYPE_CHANNELS:
        raise ValueError(
            f"{path}: PNG colour type {color_type}; only 2 (RGB) and 6 (RGBA) "
            f"are supported. Colour type 3 needs a PLTE palette, and 0/4 are "
            f"grayscale - none of which the NeRF synthetic drop uses."
        )
    if header["interlace"] != 0:
        raise ValueError(f"{path}: Adam7-interlaced PNG; this decoder handles "
                         f"only non-interlaced images")
    if saw_trns and color_type == 2:
        raise ValueError(f"{path}: RGB PNG with a tRNS colour key; refusing to "
                         f"drop the transparency silently")
    if header["compression"] != 0 or header["filter"] != 0:
        raise ValueError(f"{path}: unsupported compression/filter method "
                         f"({header['compression']}/{header['filter']})")

    width, height = header["width"], header["height"]
    bpp = _COLOR_TYPE_CHANNELS[color_type]
    stride = width * bpp
    raw = zlib.decompress(idat)
    expected = height * (stride + 1)
    if len(raw) != expected:
        raise ValueError(
            f"{path}: inflated {len(raw)} bytes, expected {expected} "
            f"({height} scanlines of {stride} data + 1 filter byte)"
        )

    pixels = _unfilter_rows(raw, height, stride, bpp).reshape(height, width, bpp)

    info = {
        "color_type": color_type,
        "bit_depth": header["bit_depth"],
        "width": width,
        "height": height,
        "alpha_zero_fraction": 0.0,
        "alpha_opaque_fraction": 1.0,
        "rgb_where_alpha_zero_max": 0,
    }
    if silhouette_size:
        info["silhouette"] = downsample_mask(
            np.ones((height, width), dtype=bool) if color_type == 2
            else pixels[:, :, 3] > 0, silhouette_size)

    if color_type == 2:
        return pixels, info

    # Colour type 6 with straight (non-premultiplied) alpha: RGB carries the
    # object's own colour even where coverage is low, so the composite is
    # rgb*alpha + background*(1-alpha), in exact integer arithmetic.
    alpha = pixels[:, :, 3]
    info["alpha_zero_fraction"] = float((alpha == 0).mean())
    info["alpha_opaque_fraction"] = float((alpha == 255).mean())
    if (alpha == 0).any():
        info["rgb_where_alpha_zero_max"] = int(pixels[:, :, :3][alpha == 0].max())
    if background == "white":
        bg = 255
    elif background == "black":
        bg = 0
    else:
        raise ValueError(f"unknown background {background!r} - use white or black")
    rgb = pixels[:, :, :3].astype(np.uint16)
    a = alpha.astype(np.uint16)[:, :, None]
    composited = (rgb * a + bg * (255 - a) + 127) // 255
    return composited.astype(np.uint8), info


def _decode_task(args):
    """ProcessPoolExecutor entry point - module level so the Windows spawn
    start method can re-import it."""
    path, background, silhouette_size = args
    return decode_png(path, background, silhouette_size)


def box_downsample(img, factor):
    """Box (mean) downsample an (H, W, 3) uint8 image by an integer factor,
    cropping any remainder. Hand-written numpy, no resize library. This is
    the same box filter `png_utils.downsample` uses, so a grid PNG and a
    training target at the same --downscale are the same picture."""
    if factor == 1:
        return img
    h, w = img.shape[0] // factor, img.shape[1] // factor
    block = img[:h * factor, :w * factor].astype(np.uint32)
    block = block.reshape(h, factor, w, factor, img.shape[2]).mean(axis=(1, 3))
    return np.clip(np.round(block), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# Cameras
# --------------------------------------------------------------------------

def world_to_camera(transform_matrix):
    """Blender/OpenGL camera-to-world -> world-to-camera.

    The shipped matrix is camera-to-world with the OpenGL axis convention
    (x right, y up, z **back**, so the camera looks down -z). Negating the y
    and z *columns* gives the convention a rasterizer wants: x right,
    y down, z forward - the camera looks down +z, and a point's z is its
    depth. Forgetting that flip leaves the scene behind the camera (negative
    depth); transposing instead of inverting leaves it mirrored. Both still
    "train", which is why `camera_report` checks the result.

    Returns (world_to_camera 4x4, the flipped camera_to_world 4x4).
    """
    c2w = np.asarray(transform_matrix, dtype=np.float64)
    if c2w.shape != (4, 4):
        raise ValueError(f"transform_matrix is {c2w.shape}, expected 4x4")
    c2w_cv = c2w.copy()
    c2w_cv[:, 1:3] *= -1.0

    rot = c2w_cv[:3, :3]
    trans = c2w_cv[:3, 3]
    # The rotation is orthonormal, so the inverse is the transpose; write the
    # rigid-body inverse out explicitly and *check* it against np.linalg.inv
    # rather than assuming the shipped matrices really are rigid. The
    # tolerance is 1e-4 rather than machine epsilon on purpose: Blender's
    # exported matrices are orthonormal only to max |R R^T - I| = 1.25e-6
    # (measured over all 8 scenes), so R^T and np.linalg.inv legitimately
    # differ by ~5e-6. Using R^T is still the right inverse - it is the exact
    # inverse of the nearest true rotation.
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = rot.T
    w2c[:3, 3] = -rot.T @ trans
    reference = np.linalg.inv(c2w_cv)
    if not np.allclose(w2c, reference, atol=1e-4):
        raise ValueError(
            "world_to_camera: the rigid-body inverse disagrees with "
            "np.linalg.inv - the transform_matrix rotation is not orthonormal"
        )
    return w2c, c2w_cv


def focal_from_angle(camera_angle_x, width):
    """`camera_angle_x` is the horizontal field of view in radians - the only
    intrinsic the NeRF synthetic JSONs ship (no camera_angle_y, no principal
    point, no distortion). Square pixels with a centred principal point give
    the focal length in pixels, at whatever width the caller renders."""
    return 0.5 * width / math.tan(0.5 * camera_angle_x)


def camera_report(w2c_list, camera_angle_x, width, height):
    """Sanity-check a scene's cameras and return the measured statistics.

    Three checks a wrong world-to-camera conversion fails, all of which are
    pure geometry:

      * radius  - the orbit radius |C|, which must sit inside
                  [RADIUS_MIN, RADIUS_MAX]. A transpose moves it wildly.
      * origin  - the world origin must project to the image centre (the
                  cameras look at the origin), within MAX_CENTER_OFFSET_PX.
                  This is the strongest of the three: it fails for a
                  transpose, for an un-flipped matrix, and for a sign error
                  in the rotation.
      * depth   - every camera's z must be positive in camera space, i.e. the
                  origin is in front of the camera, not behind it.
      * hand    - the rotation's determinant must be +1. A single negated
                  column leaves the origin in front and centred but turns the
                  frame into a reflection, which is a genuinely different
                  camera.

    These four pin down everything except a 180-degree roll, which no purely
    geometric invariant can distinguish - that one needs the images, and
    `silhouette_report` is what checks it.
    """
    focal = focal_from_angle(camera_angle_x, width)
    cx, cy = width / 2.0, height / 2.0

    radii = np.zeros(len(w2c_list))
    offsets = np.zeros(len(w2c_list))
    depths = np.zeros(len(w2c_list))
    dets = np.zeros(len(w2c_list))
    centers = np.zeros((len(w2c_list), 3))
    max_ortho_err = 0.0
    for i, w2c in enumerate(w2c_list):
        rot, trans = w2c[:3, :3], w2c[:3, 3]
        centers[i] = -rot.T @ trans
        radii[i] = float(np.linalg.norm(centers[i]))
        dets[i] = float(np.linalg.det(rot))
        z = trans[2]
        depths[i] = z
        if z != 0.0:
            u = focal * trans[0] / z + cx
            v = focal * trans[1] / z + cy
            offsets[i] = max(abs(u - cx), abs(v - cy))
        max_ortho_err = max(max_ortho_err,
                            float(np.abs(rot @ rot.T - np.eye(3)).max()))

    return {
        "num_frames": len(w2c_list),
        "focal_px": focal,
        "radius_min": float(radii.min()),
        "radius_max": float(radii.max()),
        "radius_mean": float(radii.mean()),
        "max_center_offset_px": float(offsets.max()),
        "min_camera_depth": float(depths.min()),
        "rotation_determinant_min": float(dets.min()),
        "rotation_determinant_max": float(dets.max()),
        "max_rotation_orthonormality_error": max_ortho_err,
        "camera_bbox_min": centers.min(axis=0).tolist(),
        "camera_bbox_max": centers.max(axis=0).tolist(),
    }


def assert_camera_report(scene, report):
    """Refuse to build a scene whose cameras fail the geometric checks. The
    repo's rule is to assert rather than assume, and this is what catches a
    mirrored or transposed scene before it trains into a plausible-looking
    blur."""
    if not (RADIUS_MIN <= report["radius_min"] and report["radius_max"] <= RADIUS_MAX):
        raise RuntimeError(
            f"{scene}: camera orbit radius spans "
            f"[{report['radius_min']:.4f}, {report['radius_max']:.4f}], outside "
            f"the sane range [{RADIUS_MIN}, {RADIUS_MAX}] - the world-to-camera "
            f"conversion is wrong"
        )
    if report["max_center_offset_px"] > MAX_CENTER_OFFSET_PX:
        raise RuntimeError(
            f"{scene}: the world origin projects up to "
            f"{report['max_center_offset_px']:.3f} px off the image centre "
            f"(limit {MAX_CENTER_OFFSET_PX}). These cameras look straight at "
            f"the origin, so the transform is transposed, mirrored or "
            f"sign-flipped"
        )
    if report["min_camera_depth"] <= 0.0:
        raise RuntimeError(
            f"{scene}: the camera-space depth of the origin is "
            f"{report['min_camera_depth']:.4f} for some frame; it must be in "
            f"front of every camera (+z). A missing OpenGL->forward flip "
            f"produces exactly this"
        )
    det_err = max(abs(report["rotation_determinant_min"] - 1.0),
                  abs(report["rotation_determinant_max"] - 1.0))
    if det_err > 1e-4:
        raise RuntimeError(
            f"{scene}: the world->camera rotation has determinant in "
            f"[{report['rotation_determinant_min']:.6f}, "
            f"{report['rotation_determinant_max']:.6f}], not +1. An odd number "
            f"of negated columns leaves a reflection, not a rotation"
        )
    if report["max_rotation_orthonormality_error"] > 1e-4:
        raise RuntimeError(
            f"{scene}: rotation blocks are not orthonormal (max |R R^T - I| = "
            f"{report['max_rotation_orthonormality_error']:.2e})"
        )


# --------------------------------------------------------------------------
# The check that actually pins the convention down: carve the visual hull
# from the ground-truth alpha silhouettes
# --------------------------------------------------------------------------

CARVE_MASK_SIZE = 64
CARVE_GRID = 48
CARVE_BOUND = 2.0
CARVE_PROBES = 12
MIN_SURVIVING_FRACTION = 5e-4
MIN_LEAVE_ONE_OUT = 0.75


def silhouette_report(w2c_list, masks, camera_angle_x, width, height,
                      grid=CARVE_GRID, bound=CARVE_BOUND):
    """Voxel-carve the visual hull from the ground-truth coverage masks and
    report how consistent it is.

    No purely geometric check can tell a correct camera frame from one rolled
    180 degrees about its own view axis: both put the origin in front and
    centred, both have determinant +1 and both are orthonormal. The images
    are the only source of truth for the roll, and the coverage mask makes
    that cheap to use. Under the correct convention every voxel of the object
    projects inside the silhouette in *every* view, so a coherent volume
    survives the carve. Under a rolled convention the silhouettes no longer
    agree and the intersection collapses.

    This is measured, not asserted from the geometry: over the eight scenes
    the correct convention survives with 0.18-6.7% of a 48^3 grid and a
    leave-one-out agreement of 0.95-0.98, while the rolled variant and the
    un-flipped variant both carve **exactly zero** voxels. Both degenerate
    cases are hard failures rather than near misses, which is what makes the
    thresholds safe.
    """
    focal = focal_from_angle(camera_angle_x, width)
    mask_size = masks[0].shape[0]
    lin = np.linspace(-bound, bound, grid)
    gz, gy, gx = np.meshgrid(lin, lin, lin, indexing="ij")
    points = np.stack([gx.ravel(), gy.ravel(), gz.ravel(),
                       np.ones(gx.size)], axis=1)

    def project_hits(index):
        cam = points @ w2c_list[index].T
        z = cam[:, 2]
        front = z > 0.2
        safe_z = np.where(front, z, 1.0)
        u = focal * cam[:, 0] / safe_z + width / 2.0
        v = focal * cam[:, 1] / safe_z + height / 2.0
        ui = np.clip((u / (width / mask_size)).astype(np.int64),
                     0, mask_size - 1)
        vi = np.clip((v / (height / mask_size)).astype(np.int64),
                     0, mask_size - 1)
        return front & masks[index][vi, ui]

    def carve(indices):
        inside = np.ones(points.shape[0], dtype=bool)
        for index in indices:
            inside &= project_hits(index)
        return inside

    full = carve(range(len(masks)))
    agreements = []
    for held in range(len(masks)):
        rest = [k for k in range(len(masks)) if k != held]
        volume = carve(rest)
        if not volume.any():
            agreements.append(0.0)
            continue
        agreements.append(float((volume & project_hits(held)).sum()
                                / volume.sum()))

    # The bounding box of the surviving voxels is the object's extent as the
    # images actually constrain it, which is what train_3dgs.py draws its
    # random initialisation from. This dataset ships no COLMAP point cloud, so
    # this is the only data-derived extent available - and it is a far better
    # box than the camera bounding box, which is three times larger and would
    # put most of the initial Gaussians in empty space. Padded by one voxel
    # width because a voxel-centre bound is half a voxel short on each side.
    voxel = 2.0 * bound / (grid - 1)
    if full.any():
        occupied = np.argwhere(full.reshape(grid, grid, grid))
        lin = np.linspace(-bound, bound, grid)
        bbox_min = (lin[occupied.min(axis=0)] - voxel).tolist()
        bbox_max = (lin[occupied.max(axis=0)] + voxel).tolist()
    else:                                   # unreachable: asserted before
        bbox_min, bbox_max = [-bound] * 3, [bound] * 3

    return {
        "num_probe_frames": len(masks),
        "mask_size": mask_size,
        "carve_grid": grid,
        "carve_bound": bound,
        "surviving_fraction": float(full.mean()),
        "surviving_voxels": int(full.sum()),
        "leave_one_out_agreement": float(np.mean(agreements)),
        "leave_one_out_min": float(np.min(agreements)),
        "object_bbox_min": bbox_min,
        "object_bbox_max": bbox_max,
    }


def assert_silhouette_report(scene, report):
    """Refuse to build unless the carved visual hull is coherent - the guard
    against a rolled camera frame, which every geometric check passes."""
    if report["surviving_fraction"] < MIN_SURVIVING_FRACTION:
        raise RuntimeError(
            f"{scene}: only {report['surviving_fraction']:.6f} of the "
            f"{report['carve_grid']}^3 carve grid survives all "
            f"{report['num_probe_frames']} silhouettes (floor "
            f"{MIN_SURVIVING_FRACTION}). The ground-truth coverage masks do "
            f"not agree with these cameras, which is what a flipped or rolled "
            f"world-to-camera conversion looks like - the scene would train "
            f"into a blur that still 'works'."
        )
    if report["leave_one_out_agreement"] < MIN_LEAVE_ONE_OUT:
        raise RuntimeError(
            f"{scene}: the visual hull carved from 11 views explains only "
            f"{report['leave_one_out_agreement'] * 100:.1f}% of the 12th "
            f"silhouette (floor {MIN_LEAVE_ONE_OUT * 100:.0f}%). The cameras "
            f"are not mutually consistent with the images."
        )


# --------------------------------------------------------------------------
# Dataset assembly
# --------------------------------------------------------------------------

def resolve_scene_dir(data_dir, scene):
    """Accept either `<data_dir>/<scene>` or the nested
    `<data_dir>/nerf_synthetic/<scene>` layout this drop actually ships - the
    same tolerance build_ljspeech_dataset.py has for a nested LJSpeech-1.1/."""
    direct = os.path.join(data_dir, scene)
    if os.path.isdir(direct):
        return direct
    nested = os.path.join(data_dir, "nerf_synthetic", scene)
    if os.path.isdir(nested):
        return nested
    raise FileNotFoundError(
        f"Could not find scene {scene!r} under {data_dir} (looked directly "
        f"and under a nested nerf_synthetic/ subfolder)"
    )


def load_transforms(scene_dir, scene, split):
    """Read one transforms_<split>.json and assert its frame count."""
    path = os.path.join(scene_dir, f"transforms_{split}.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{scene}: missing {path}")
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    frames = payload.get("frames")
    if frames is None:
        raise ValueError(f"{path}: no 'frames' key")
    expected = EXPECTED_FRAMES[split]
    if len(frames) != expected:
        raise RuntimeError(
            f"{scene}/{split}: transforms_{split}.json lists {len(frames)} "
            f"frames but the NeRF synthetic drop has exactly {expected}. "
            f"Refusing to build. Note that the test/ *folder* holds 600 PNGs "
            f"while the JSON lists 200 frames, because the extra 400 are "
            f"r_*_depth_0001.png / r_*_normal_0001.png - the JSON is the "
            f"authority, never the directory listing."
        )
    if "camera_angle_x" not in payload:
        raise ValueError(f"{path}: no camera_angle_x")
    return frames, float(payload["camera_angle_x"])


def count_disk_pngs(scene_dir):
    """Count PNGs on disk by kind. Reported only so dataset_summary.txt can
    show why the JSON, and not the folder listing, is the authority."""
    counts = {}
    for split in SPLIT_ORDER:
        folder = os.path.join(scene_dir, split)
        frames = depth = normal = other = 0
        if os.path.isdir(folder):
            for name in os.listdir(folder):
                low = name.lower()
                if not low.endswith(".png"):
                    continue
                if "depth" in low:
                    depth += 1
                elif "normal" in low:
                    normal += 1
                elif low.startswith("r_"):
                    frames += 1
                else:
                    other += 1
        counts[split] = {"frames": frames, "depth": depth, "normal": normal}
    return counts


def _decode_many(tasks, workers, chunksize):
    """Decode a *small* list of frames, in parallel if asked, returning them
    all. Used for the silhouette probe (12 frames, a few MB); the main pass
    streams instead so a whole scene never sits in memory at once."""
    if workers > 1:
        try:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                return list(pool.map(_decode_task, tasks, chunksize=chunksize))
        except Exception as exc:                    # noqa: BLE001 - reported
            print(f"    parallel decode failed ({exc!r}); falling back to "
                  f"single-process (pass --workers 1 to skip the pool)")
    return [_decode_task(task) for task in tasks]


def build_scene(data_dir, scene, output_dir, downscale, background, workers, chunksize):
    """Decode one scene and write its raw image store. Returns (metadata
    block for that scene, camera report)."""
    scene_dir = resolve_scene_dir(data_dir, scene)
    print(f"\n=== {scene} ===")
    print(f"  scene dir: {scene_dir}")

    # Read every split's JSON and assert the counts *first*, so a bad scene
    # fails before any decoding work happens.
    per_split = {}
    camera_angle_x = None
    for split in SPLIT_ORDER:
        frames, angle = load_transforms(scene_dir, scene, split)
        if camera_angle_x is None:
            camera_angle_x = angle
        elif abs(angle - camera_angle_x) > 1e-12:
            raise RuntimeError(
                f"{scene}: camera_angle_x differs between splits "
                f"({angle} vs {camera_angle_x}) - unexpected"
            )
        per_split[split] = frames
        print(f"  transforms_{split}.json: {len(frames)} frames listed")

    disk = count_disk_pngs(scene_dir)
    print("  PNGs on disk: " + "   ".join(
        f"{s}: {d['frames']} frames + {d['depth']} depth + {d['normal']} normal"
        for s, d in disk.items()
    ))

    # Frame order is train, then val, then test, each in JSON order. The
    # (split, file_path) pair is the key - the splits share filenames.
    frame_entries = []
    tasks = []
    for split in SPLIT_ORDER:
        for frame in per_split[split]:
            rel = frame["file_path"]
            if rel.endswith(".png"):
                rel = rel[:-4]
            if os.path.isabs(rel):
                raise RuntimeError(
                    f"{scene}/{split}: file_path {frame['file_path']!r} is "
                    f"absolute; refusing to read outside the scene directory"
                )
            png_path = os.path.normpath(os.path.join(scene_dir, rel + ".png"))
            if not png_path.startswith(os.path.normpath(scene_dir) + os.sep):
                raise RuntimeError(
                    f"{scene}/{split}: file_path {frame['file_path']!r} escapes "
                    f"the scene directory"
                )
            if not os.path.isfile(png_path):
                raise FileNotFoundError(
                    f"{scene}: split={split!r} file_path={rel!r} -> {png_path} "
                    f"does not exist (frames are keyed by (split, file_path), "
                    f"never by filename alone)"
                )
            w2c, _c2w = world_to_camera(frame["transform_matrix"])
            frame_entries.append({
                "split": SPLIT_IDS[split],
                "split_name": split,
                "file_path": rel,
                "world_to_camera": [float(v) for v in w2c.reshape(-1)],
            })
            tasks.append((png_path, background, 0))

    num_frames = len(frame_entries)
    expected_total = sum(EXPECTED_FRAMES[s] for s in SPLIT_ORDER)
    if num_frames != expected_total:
        raise RuntimeError(f"{scene}: assembled {num_frames} frames, expected "
                           f"{expected_total}")

    # The camera checks need the image size, which the IHDR gives without a
    # decode. All frames of a scene are the same size; that is asserted
    # during the decode loop below.
    ihdr = peek_png_ihdr(tasks[0][0])
    width, height = ihdr["width"], ihdr["height"]
    w2c_list = [np.asarray(e["world_to_camera"], dtype=np.float64).reshape(4, 4)
                for e in frame_entries]
    report = camera_report(w2c_list, camera_angle_x, width, height)
    assert_camera_report(scene, report)
    print(f"  camera orbit radius: min {report['radius_min']:.4f}  "
          f"max {report['radius_max']:.4f}  mean {report['radius_mean']:.4f}")
    print(f"  origin -> image centre: max {report['max_center_offset_px']:.2e} px"
          f"   min camera depth {report['min_camera_depth']:.4f}")
    print(f"  world->camera rotation det "
          f"{report['rotation_determinant_min']:.6f}.."
          f"{report['rotation_determinant_max']:.6f}, "
          f"max |R R^T - I| = "
          f"{report['max_rotation_orthonormality_error']:.2e}")

    # Roll is the one thing geometry cannot check, so check it against the
    # images: decode a spread of training frames and carve the visual hull
    # from their coverage masks. This fails loudly (zero voxels survive) if
    # the camera frame is rolled or reflected relative to the ground truth.
    probe_positions = np.linspace(0, EXPECTED_FRAMES["train"] - 1,
                                  CARVE_PROBES).astype(np.int64)
    probe_tasks = [(tasks[i][0], background, CARVE_MASK_SIZE)
                   for i in probe_positions]
    probe_results = _decode_many(probe_tasks, workers, chunksize=1)
    masks = [info["silhouette"] for _rgb, info in probe_results]
    probe_w2c = [w2c_list[i] for i in probe_positions]
    silhouette = silhouette_report(probe_w2c, masks, camera_angle_x,
                                  width, height)
    assert_silhouette_report(scene, silhouette)
    print(f"  silhouette carve ({silhouette['num_probe_frames']} frames, "
          f"{silhouette['mask_size']}x{silhouette['mask_size']} masks, "
          f"{silhouette['carve_grid']}^3 grid over "
          f"+/-{silhouette['carve_bound']}): "
          f"{silhouette['surviving_fraction'] * 100:.3f}% of voxels survive "
          f"all views, leave-one-out agreement "
          f"{silhouette['leave_one_out_agreement'] * 100:.1f}%")
    print(f"  object bounding box from the carve: "
          f"[{', '.join(f'{v:+.3f}' for v in silhouette['object_bbox_min'])}] .. "
          f"[{', '.join(f'{v:+.3f}' for v in silhouette['object_bbox_max'])}] "
          f"(what train_3dgs.py initialises Gaussians inside)")
    del probe_results, masks

    if width % downscale or height % downscale:
        raise ValueError(f"{scene}: {width}x{height} does not divide by "
                         f"downscale {downscale}")
    out_h, out_w = height // downscale, width // downscale

    store_path = os.path.join(output_dir, f"{scene}_rgb.u8")
    store = np.memmap(store_path, dtype=np.uint8, mode="w+",
                      shape=(num_frames, out_h, out_w, 3))

    alpha_zero = []
    color_types = set()
    done = 0
    t0 = time.time()

    def consume(index, rgb, info):
        nonlocal done
        if (info["height"], info["width"]) != (height, width):
            raise RuntimeError(
                f"{scene}: frame {index} ({frame_entries[index]['split_name']}/"
                f"{frame_entries[index]['file_path']}) is "
                f"{info['width']}x{info['height']}, but the first frame is "
                f"{width}x{height}"
            )
        if box_downsample(rgb, downscale).shape != (out_h, out_w, 3):
            raise RuntimeError(f"{scene}: frame {index} downsampled to the "
                               f"wrong shape")
        color_types.add(info["color_type"])
        alpha_zero.append(info["alpha_zero_fraction"])
        store[index] = box_downsample(rgb, downscale)
        done += 1
        if done % 50 == 0 or done == num_frames:
            rate = done / max(time.time() - t0, 1e-9)
            print(f"    decoded {done}/{num_frames}  ({rate:.1f} img/s, "
                  f"{time.time() - t0:.0f}s)")

    def decode_all_inline():
        for index, task in enumerate(tasks):
            consume(index, *_decode_task(task))

    if workers > 1:
        try:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for index, result in enumerate(
                        pool.map(_decode_task, tasks, chunksize=chunksize)):
                    consume(index, *result)
        except Exception as exc:                    # noqa: BLE001 - reported below
            # A partial pool run has already written some frames but its
            # counters are inconsistent, so redo the whole scene inline with
            # reset state. The store is preallocated, so rewriting is safe.
            print(f"    parallel decode failed ({exc!r}); falling back to "
                  f"single-process (pass --workers 1 to skip the pool)")
            done = 0
            alpha_zero.clear()
            decode_all_inline()
    else:
        decode_all_inline()

    store.flush()
    del store

    file_bytes = os.path.getsize(store_path)
    split_counts = {name: sum(1 for e in frame_entries if e["split"] == SPLIT_IDS[name])
                    for name in SPLIT_ORDER}
    metadata = {
        "file": os.path.basename(store_path),
        "num_frames": num_frames,
        "stored_image_shape": [out_h, out_w, 3],
        "source_image_shape": [height, width, 3],
        "store_downscale": downscale,
        "camera_angle_x": camera_angle_x,
        "splits": split_counts,
        "frames": frame_entries,
        "camera_report": report,
        "silhouette_report": silhouette,
        "disk_png_counts": disk,
        "png_color_types": sorted(color_types),
        "mean_alpha_zero_fraction": float(np.mean(alpha_zero)),
        "file_bytes": file_bytes,
    }
    print(f"  wrote {store_path} ({file_bytes / 1e9:.3f} GB) "
          f"[{out_h}x{out_w}x3 x {num_frames} frames]")
    return metadata, report, time.time() - t0


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def format_summary(metadata, seconds, args):
    lines = []
    lines.append("3dgs-nerf-synthetic dataset summary")
    lines.append("=" * 78)
    lines.append(f"source data dir      : {os.path.abspath(args.data_dir)}")
    lines.append(f"store downscale      : {args.downscale}"
                 f"{'  (full 800x800, the trainer downsamples on the fly)' if args.downscale == 1 else ''}")
    lines.append(f"background composite : {args.background}  "
                 f"(the shipped PNGs are RGBA with straight alpha; this is the "
                 f"colour the transparent background becomes, and the trainer "
                 f"renders against the same one)")
    lines.append(f"scenes               : {len(metadata['scene_order'])}")
    lines.append(f"build wall clock     : {seconds:.1f} s")
    lines.append("")

    lines.append("Per-scene frame counts. These are the counts transforms_<split>.json")
    lines.append("lists and the builder asserts - NOT what the directory contains.")
    lines.append("")
    header = (f"{'scene':<11}{'train':>6}{'val':>6}{'test':>6}{'total':>7}   "
              f"{'on disk train/val/test (r_*.png)':<34}{'stored':>14}")
    lines.append(header)
    lines.append("-" * len(header))
    total_bytes = 0
    for scene in metadata["scene_order"]:
        s = metadata["scenes"][scene]
        disk = s["disk_png_counts"]
        total_bytes += s["file_bytes"]
        lines.append(
            f"{scene:<11}{s['splits']['train']:>6}{s['splits']['val']:>6}"
            f"{s['splits']['test']:>6}{s['num_frames']:>7}   "
            f"{disk['train']['frames']:>9}/{disk['val']['frames']:>3}/"
            f"{disk['test']['frames']:<3}"
            f" (+{disk['test']['depth']} depth +{disk['test']['normal']} normal)"
            f"   {s['file_bytes'] / 1e6:>8.1f} MB"
        )
    lines.append("")
    lines.append(f"total raw store size : {total_bytes / 1e9:.2f} GB "
                 f"(uint8, one file per scene, opened with np.memmap)")
    shape = metadata["scenes"][metadata["scene_order"][0]]["stored_image_shape"]
    lines.append(f"stored image shape   : {shape[0]}x{shape[1]}x{shape[2]} uint8 "
                 f"(source 800x800x3)")
    ct = metadata["scenes"][metadata["scene_order"][0]]["png_color_types"]
    lines.append(f"PNG colour type      : {ct}  (6 = 8-bit RGBA; only the alpha=0 "
                 f"background is discarded)")
    lines.append("")

    lines.append("Camera sanity check - the NeRF synthetic cameras orbit on a sphere of")
    lines.append("radius ~4.0311 about the origin, looking straight at it. A transposed,")
    lines.append("mirrored or un-flipped transform_matrix fails at least one column.")
    lines.append("")
    header = (f"{'scene':<11}{'radius min':>11}{'radius max':>11}{'radius mean':>12}"
              f"{'max off-centre px':>18}{'min depth':>10}{'rot det':>10}"
              f"{'max|RR^T-I|':>13}")
    lines.append(header)
    lines.append("-" * len(header))
    for scene in metadata["scene_order"]:
        r = metadata["scenes"][scene]["camera_report"]
        lines.append(
            f"{scene:<11}{r['radius_min']:>11.4f}{r['radius_max']:>11.4f}"
            f"{r['radius_mean']:>12.4f}{r['max_center_offset_px']:>18.3e}"
            f"{r['min_camera_depth']:>10.4f}"
            f"{r['rotation_determinant_min']:>10.6f}"
            f"{r['max_rotation_orthonormality_error']:>13.2e}"
        )
    lines.append("")
    lines.append("[ok] every scene passed the radius / origin-projection / depth /")
    lines.append("     determinant=+1 / orthonormality asserts in assert_camera_report().")
    lines.append("")
    lines.append("Silhouette carve - the check that pins down the ROLL, which no")
    lines.append("geometric invariant can. The shipped PNGs carry a coverage mask (alpha),")
    lines.append("so the visual hull can be carved from the ground truth and compared")
    lines.append("with each camera. Under the correct world-to-camera conversion a")
    lines.append("coherent object volume survives every silhouette; under a rolled or")
    lines.append("un-flipped frame the intersection collapses to exactly zero voxels")
    lines.append("(measured on all eight scenes, both wrong variants).")
    lines.append("")
    header = (f"{'scene':<11}{'probes':>7}{'masks':>7}{'grid':>6}{'bound':>7}"
              f"{'voxels survive':>16}{'fraction':>10}{'LOO agreement':>15}")
    lines.append(header)
    lines.append("-" * len(header))
    for scene in metadata["scene_order"]:
        s = metadata["scenes"][scene]["silhouette_report"]
        lines.append(
            f"{scene:<11}{s['num_probe_frames']:>7}{s['mask_size']:>7}"
            f"{s['carve_grid']:>6}{s['carve_bound']:>7.1f}"
            f"{s['surviving_voxels']:>16}{s['surviving_fraction']:>10.5f}"
            f"{s['leave_one_out_agreement'] * 100:>14.1f}%"
        )
    lines.append("")
    lines.append(f"[ok] every scene passed the >{MIN_SURVIVING_FRACTION} surviving-fraction")
    lines.append(f"     and >{MIN_LEAVE_ONE_OUT} leave-one-out asserts in "
                 f"assert_silhouette_report().")
    lines.append("")
    lines.append("Frame keys are (split, file_path): train/val/test reuse the same")
    lines.append("filenames for three different camera orbits, so filenames alone are")
    lines.append("never used to join an image to a camera. The test split uses only")
    lines.append("the 200 frames transforms_test.json lists.")
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--data-dir", default=r"E:\datasets\nerf_synthetic",
        help="Directory holding the NeRF synthetic scenes. Either the folder "
             "with the eight scene folders directly, or one wrapping a nested "
             "nerf_synthetic/ (the layout this drop ships).",
    )
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--scenes", nargs="*", default=DEFAULT_SCENES,
                        help=f"Scenes to build (default: {' '.join(DEFAULT_SCENES)}).")
    parser.add_argument("--downscale", type=int, choices=[1, 2, 4], default=1,
                        help="Store the frames at 1/full, 1/2 or 1/4 resolution "
                             "(box filter, by hand). Default 1 keeps the full "
                             "800x800 so the trainer can pick its resolution "
                             "with its own --downscale; the whole store is "
                             "6.1 GB at 1, 1.5 GB at 2, 0.4 GB at 4.")
    parser.add_argument("--background", choices=["white", "black"], default="white",
                        help="What to composite the shipped RGBA alpha channel "
                             "over. Default white reproduces the canonical "
                             "NeRF synthetic look; the trainer renders against "
                             "the same colour, which it reads from the metadata.")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                        help="Processes used to decode PNGs. The Average/Paeth "
                             "unfilter loops are pure Python and cost ~1.2 s per "
                             "800x800 image single-threaded, so the 8-scene build "
                             "is ~1 h at 1 worker and a few minutes at 8-16. "
                             "Pass 1 for a plain single-process build.")
    parser.add_argument("--chunksize", type=int, default=4,
                        help="Images per dispatch to a decode worker.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    scenes = []
    for scene in args.scenes:
        for name in scene.replace(",", " ").split():
            scenes.append(name)
    if not scenes:
        raise SystemExit("no scenes requested")

    start = time.time()
    metadata = {
        "format": "3dgs-nerf-synthetic/1",
        "source_data_dir": os.path.abspath(args.data_dir),
        "store_downscale": args.downscale,
        "background": args.background,
        "scene_order": scenes,
        "splits": SPLIT_ORDER,
        "split_ids": SPLIT_IDS,
        "scenes": {},
    }
    per_scene_seconds = {}
    for scene in scenes:
        block, _report, secs = build_scene(
            args.data_dir, scene, args.output_dir, args.downscale,
            args.background, args.workers, args.chunksize,
        )
        metadata["scenes"][scene] = block
        per_scene_seconds[scene] = secs

    metadata_path = os.path.join(args.output_dir, "metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f)
    print(f"\nSaved {metadata_path} ({os.path.getsize(metadata_path) / 1e6:.2f} MB)")

    seconds = time.time() - start
    summary = format_summary(metadata, seconds, args)
    summary += "per-scene build time (decode + checks, wall clock)\n"
    summary += "".join(f"  {s:<11}{per_scene_seconds[s]:>8.1f} s\n" for s in scenes)
    summary_path = os.path.join(args.output_dir, "dataset_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary + "\n")
    print(summary)
    print(f"Saved {summary_path}")
    print("Run train_3dgs.py next.")


if __name__ == "__main__":
    main()
