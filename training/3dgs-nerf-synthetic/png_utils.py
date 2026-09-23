"""
Hand-written 8-bit RGB PNG output (stdlib zlib/struct), shared by
train_3dgs.py (the render/ground-truth strip written during training) and
evaluate_3dgs.py (the rendered-vs-ground-truth grid). No imaging library -
the same writer training/dit-cifar100, training/mae-cifar100 and
training/vit-cifar10 use, copied in by hand (the pipelines here never import
each other's code) so this project doesn't depend on one of them existing.

Note the asymmetry this pipeline has that the CIFAR/MNIST siblings do not:
they only ever *write* PNGs, while this one must also *read* 800x800 PNGs
off disk. The reader lives in build_nerf_dataset.py (and is written out for
the same reason this writer is - no Pillow); this module stays write-only.
"""

import struct
import zlib

import numpy as np


def write_png(path, rgb):
    """Write an (H, W, 3) uint8 array as a PNG: one filter byte 0 per
    scanline, IHDR/IDAT/IEND chunks. No imaging library."""
    H, W, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(H))

    def chunk(typ, data):
        c = struct.pack(">I", len(data)) + typ + data
        return c + struct.pack(">I", zlib.crc32(typ + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw))
    png += chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def upscale(img, scale):
    """Nearest-neighbour upscale of an (H, W, 3) image by an integer
    factor."""
    return np.repeat(np.repeat(img, scale, axis=0), scale, axis=1)


def downsample(img, scale):
    """Box downsample of an (H, W, 3) uint8 image by an integer factor,
    cropping any remainder - the same box filter build_nerf_dataset.py /
    train_3dgs.py use on the radiance frames, so a grid PNG and a training
    render at the same --downscale are the same picture."""
    H, W = img.shape[0], img.shape[1]
    h, w = H // scale, W // scale
    out = img[:h * scale, :w * scale].astype(np.uint32)
    out = out.reshape(h, scale, w, scale, img.shape[2]).mean(axis=(1, 3))
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def tensor_to_uint8(x):
    """(3, H, W) float [0,1] -> (H, W, 3) uint8."""
    img = np.clip(x.cpu().numpy().transpose(1, 2, 0) * 255.0, 0, 255)
    return img.astype(np.uint8)


def make_rgb_grid(images, grid_cols, upscale_factor=4, border=2, pad_color=(32, 32, 32)):
    """Tile a list of (3, H, W) float arrays in [0,1] into one uint8 RGB
    image grid, each cell upscaled and framed with a `border`-pixel padding
    of `pad_color`."""
    n = len(images)
    image_h, image_w = images[0].shape[1], images[0].shape[2]
    grid_rows = (n + grid_cols - 1) // grid_cols
    cell_h = upscale_factor * image_h + 2 * border
    cell_w = upscale_factor * image_w + 2 * border

    canvas = np.zeros((grid_rows * cell_h, grid_cols * cell_w, 3), dtype=np.uint8)
    frame = np.full((cell_h, cell_w, 3), pad_color, dtype=np.uint8)
    for i, img in enumerate(images):
        r, c = divmod(i, grid_cols)
        tile = frame.copy()
        tile[border:border + upscale_factor * image_h,
             border:border + upscale_factor * image_w] = upscale(
            tensor_to_uint8(img), upscale_factor
        )
        y0, x0 = r * cell_h, c * cell_w
        canvas[y0:y0 + cell_h, x0:x0 + cell_w] = tile
    return canvas


def make_pair_grid(renders, targets, border=3, pad_color=(32, 32, 32),
                   separator=(200, 60, 60)):
    """Stack two equal-length lists of (H, W, 3) uint8 images into one
    comparison figure: every render in the top group, the matching ground
    truth directly beneath it in the bottom group, with a `separator`-coloured
    rule between the two groups.

    This is the file to actually look at when judging a reconstruction - the
    two groups are the same cameras in the same order, so a column is one
    (render, reference) pair. A grid of renders alone cannot show a
    hallucination; a grid of renders over their references can.
    """
    n = len(renders)
    H, W = renders[0].shape[0], renders[0].shape[1]
    cell_h, cell_w = H + 2 * border, W + 2 * border
    canvas = np.zeros((2 * cell_h + border, n * cell_w, 3), dtype=np.uint8)
    canvas[:] = pad_color
    canvas[cell_h:cell_h + border, :] = separator
    for i in range(n):
        x0 = i * cell_w
        canvas[border:border + H, x0 + border:x0 + border + W] = renders[i]
        y1 = cell_h + border
        canvas[y1 + border:y1 + border + H, x0 + border:x0 + border + W] = targets[i]
    return canvas
