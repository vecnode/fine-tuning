"""
Evaluate a trained speaker-embedding checkpoint. Two questions, two
held-out sets, two numbers - and they are not the same question:

  1. **Closed-set identification** (`val` split: held-out utterances of the
     251 speakers the head trained on). "Can it tell these people apart?"
     Reported as top-1 accuracy over the classifier head, plus the most
     confused speaker pairs. Honest caveat: this split was also used to pick
     the best checkpoint during training, so it is mildly optimistic - the
     trainer's log line is the trustworthy version of this number.

  2. **Open-set verification** (`unseen` split: speakers removed from
     training entirely, never in the head). "Does the embedding generalise
     to someone it has never seen?" Reported as EER and minDCF over
     same/different trials built only from those unseen speakers. **This is
     the headline number** - it is the only one measured on data that had no
     influence on the model at any point, including checkpoint selection.

Plus a leave-one-out 1-nearest-neighbour accuracy over the unseen
utterances, which is closed-set-flavoured identification without any
classifier head at all - it says how much of the result is the embedding
rather than the linear layer on top of it.

Outputs into --output-dir:
  - eval_metrics.txt           every number below, in a form you can diff
  - score_histogram.png        same- vs different-speaker cosine score
                               distributions with the EER threshold marked
  - embedding_pca.png          2-D PCA of the embeddings, one colour per
                               held-out speaker
Both PNGs are written with a hand-written stdlib zlib encoder - no Pillow,
no matplotlib, no sklearn (the PCA is a numpy SVD).

Usage:
    uv run --directory training/librispeech-speaker-id python -u evaluate_speaker.py \
        --data-dir data \
        --checkpoint-path runs/speaker_ecapa/speaker_best.pt \
        --output-dir runs/speaker_ecapa
"""

import argparse
import os
import struct
import zlib

import numpy as np
import torch

from train_speaker import (
    AAMSoftmax,
    LibriSpeechCorpus,
    build_model,
    compute_eer,
    compute_min_dcf,
    embed_rows,
)

PALETTE = [
    (220, 20, 60), (30, 100, 220), (20, 150, 60), (240, 140, 0),
    (140, 40, 180), (0, 160, 170), (170, 90, 40), (210, 40, 130),
    (90, 90, 90), (60, 190, 90),
]


# ---------------------------------------------------------------------------
# Hand-written PNG writer and a minimal renderer (no imaging library)
# ---------------------------------------------------------------------------

def write_png(path, rgb):
    """Hand-written 8-bit RGB PNG (stdlib zlib/struct): one filter byte 0
    per scanline, IHDR/IDAT/IEND chunks."""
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


def fill_rect(canvas, y0, y1, x0, x1, color):
    H, W, _ = canvas.shape
    y0, y1 = max(int(y0), 0), min(int(y1), H)
    x0, x1 = max(int(x0), 0), min(int(x1), W)
    if y1 > y0 and x1 > x0:
        canvas[y0:y1, x0:x1] = color


def draw_point(canvas, y, x, color, radius=2):
    fill_rect(canvas, y - radius, y + radius + 1, x - radius, x + radius + 1, color)


def render_histogram_png(path, same_scores, diff_scores, threshold):
    """Two stacked panels sharing an x-axis: the different-speaker score
    distribution on top, same-speaker underneath, both on the same vertical
    scale so the overlap is directly readable. The EER threshold is the
    vertical line - everything right of it is accepted as "same speaker"."""
    H, W = 460, 720
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)
    left, right = 60, W - 20
    panel_h = 160
    top_y0, top_y1 = 40, 40 + panel_h
    bot_y0, bot_y1 = 240, 240 + panel_h

    bins = np.linspace(-1.0, 1.0, 81)
    h_diff, _ = np.histogram(diff_scores, bins=bins)
    h_same, _ = np.histogram(same_scores, bins=bins)
    peak = max(h_diff.max(), h_same.max(), 1)

    def x_of(score):
        return left + (score + 1.0) / 2.0 * (right - left)

    for y0, y1, hist, color in ((top_y0, top_y1, h_diff, (30, 100, 220)),
                                (bot_y0, bot_y1, h_same, (220, 110, 20))):
        fill_rect(canvas, y0, y1, left, right + 1, (245, 245, 245))
        for b, count in enumerate(hist):
            if count == 0:
                continue
            x0 = int(x_of(bins[b]))
            x1 = max(x0 + 1, int(x_of(bins[b + 1])))
            bar = int(count / peak * (y1 - y0 - 4))
            fill_rect(canvas, y1 - bar, y1, x0, x1, color)
        # frame + x axis
        fill_rect(canvas, y1, y1 + 2, left, right + 1, (60, 60, 60))
        fill_rect(canvas, y0, y1 + 1, left - 2, left, (60, 60, 60))

    for y0, y1 in ((top_y0, top_y1), (bot_y0, bot_y1)):
        x = int(x_of(threshold))
        fill_rect(canvas, y0, y1, x, x + 2, (200, 0, 0))

    # crude 5x7 digit labels are overkill here; the README states the axes.
    print(f"    histogram x-axis: cosine {-1.0:.1f} (left) to {1.0:.1f} "
          f"(right); top panel = different speaker, bottom = same speaker; "
          f"red line = EER threshold {threshold:.4f}")
    write_png(path, canvas)


def render_pca_png(path, embeddings, speaker_ids, palette_speakers):
    """2-D PCA of the embeddings, one colour per speaker.

    PCA is a numpy SVD of the mean-centred embedding matrix and nothing
    else - no sklearn. Embeddings are L2-normalised first, so the picture
    shows angular structure, which is the structure AAM-softmax optimises.
    """
    normalized = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)
    centered = normalized - normalized.mean(axis=0, keepdims=True)
    # (n, d) = U S V^T ; the first two right-singular vectors are the plane
    # the data varies in most.
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    projected = centered @ vt[:2].T
    variance = singular ** 2
    explained = float(variance[:2].sum() / max(variance.sum(), 1e-12))

    lo = projected.min(axis=0)
    hi = projected.max(axis=0)
    span = np.where((hi - lo) > 1e-9, hi - lo, 1.0)
    unit = (projected - lo) / span

    H, W = 620, 620
    margin = 40
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)
    fill_rect(canvas, margin, H - margin, margin, W - margin, (248, 248, 248))

    color_of = {sid: PALETTE[i % len(PALETTE)]
                for i, sid in enumerate(palette_speakers)}
    for (u, v), sid in zip(unit, speaker_ids):
        if int(sid) not in color_of:
            continue
        x = margin + u * (W - 2 * margin)
        y = margin + (1.0 - v) * (H - 2 * margin)
        draw_point(canvas, int(y), int(x), color_of[int(sid)], radius=3)

    explained_pct = explained * 100.0
    print(f"    PCA scatter: {len(palette_speakers)} speakers, "
          f"{len(speaker_ids)} utterances; the 2-D plane holds "
          f"{explained_pct:.1f}% of the embedding variance")
    write_png(path, canvas)
    return projected, explained_pct


# ---------------------------------------------------------------------------

def build_trials_from(labels, n_same, n_diff, rng):
    by_speaker = {}
    for idx, label in enumerate(labels):
        by_speaker.setdefault(int(label), []).append(idx)
    speakers = sorted(s for s, m in by_speaker.items() if len(m) >= 2)

    same_i, same_j = [], []
    if speakers:
        for _ in range(n_same):
            members = by_speaker[speakers[rng.integers(len(speakers))]]
            a, b = rng.choice(len(members), size=2, replace=False)
            same_i.append(members[a])
            same_j.append(members[b])

    all_same = len(speakers) >= 2
    diff_i, diff_j = [], []
    if all_same:
        for _ in range(n_diff):
            a, b = rng.choice(len(labels), size=2, replace=False)
            while int(labels[a]) == int(labels[b]):
                a, b = rng.choice(len(labels), size=2, replace=False)
            diff_i.append(a)
            diff_j.append(b)

    i = np.array(same_i + diff_i, dtype=np.int64)
    j = np.array(same_j + diff_j, dtype=np.int64)
    is_same = np.array([True] * len(same_i) + [False] * len(diff_i))
    return i, j, is_same


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--checkpoint-path",
                        default="runs/speaker_ecapa/speaker_best.pt")
    parser.add_argument("--output-dir", default="runs/speaker_ecapa")
    parser.add_argument("--crop-seconds", type=float, default=2.0,
                        help="Must match the trainer's crop: the embedding is "
                             "computed from one window, so evaluating at a "
                             "different length measures a different input.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--n-same-trials", type=int, default=20000)
    parser.add_argument("--n-diff-trials", type=int, default=20000)
    parser.add_argument("--pca-speakers", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-confusions", type=int, default=10)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    ckpt = torch.load(args.checkpoint_path, map_location=device)
    if "arch" not in ckpt:
        raise SystemExit(f"{args.checkpoint_path} is not a speaker checkpoint")

    class _Args:
        pass

    model_args = _Args()
    for key in ("arch", "channels", "emb_dim", "dilations", "scale",
                "se_channels", "attention_channels", "mfa_dim", "dropout",
                "n_mels", "sample_rate", "n_fft", "hop_length", "f_min",
                "f_max"):
        setattr(model_args, key, ckpt[key])
    model_args.dilations = list(model_args.dilations)

    model = build_model(model_args).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    speaker_ids = np.asarray(ckpt["speaker_ids"], dtype=np.int64)
    print(f"Loaded {args.checkpoint_path} (arch={ckpt['arch']}, "
          f"epoch {ckpt['epoch']}, val_eer {ckpt['val_eer']:.4f}, "
          f"{len(speaker_ids)} speakers in the head)")

    corpus = LibriSpeechCorpus(args.data_dir)
    crop_samples = int(round(args.crop_seconds * ckpt["sample_rate"]))
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}  "
          f"crop={args.crop_seconds} s")

    speaker_to_index = {int(s): i for i, s in enumerate(speaker_ids)}
    results = {}

    # --- 1. closed-set identification on held-out utterances of seen speakers
    val_rows = corpus.rows(1)
    val_labels = np.array([speaker_to_index.get(int(s), -1)
                           for s in corpus.speaker_ids[val_rows]], dtype=np.int64)
    keep = val_labels >= 0
    val_rows, val_labels = val_rows[keep], val_labels[keep]

    val_emb = embed_rows(model, corpus, val_rows, args.batch_size,
                         crop_samples, device)
    head = AAMSoftmax(ckpt["emb_dim"], len(speaker_ids), margin=ckpt["margin"],
                      scale=ckpt["aam_scale"]).to(device)
    head.load_state_dict(ckpt["head_state"])
    head.eval()
    with torch.no_grad():
        logits = head(torch.from_numpy(val_emb).to(device), margin=False)
        preds = logits.argmax(1).cpu().numpy()

    if val_labels.size:
        closed_acc = float((preds == val_labels).mean())
        per_speaker = {}
        for t, p in zip(val_labels, preds):
            total, correct = per_speaker.get(int(t), (0, 0))
            per_speaker[int(t)] = (total + 1, correct + int(t == p))
        confusion = {}
        for t, p in zip(val_labels, preds):
            if t != p:
                key = (int(speaker_ids[t]), int(speaker_ids[p]))
                confusion[key] = confusion.get(key, 0) + 1
    else:
        closed_acc = float("nan")
        per_speaker, confusion = {}, {}

    print()
    print("=== closed-set identification (val: held-out utterances of seen "
          "speakers) ===")
    print(f"  top-1 accuracy: {closed_acc:.4f}  "
          f"({int(round(closed_acc * val_labels.size))}/{val_labels.size})")
    print(f"  NOTE: this split also selected the best checkpoint during "
          f"training, so it is mildly optimistic.")

    # --- 2. open-set verification on held-out speakers ---
    unseen_rows = corpus.rows(2)
    print()
    print("=== open-set verification (unseen: speakers absent from training) ===")
    unseen_emb = None
    if unseen_rows.size == 0:
        print("  No unseen-speaker rows in this index (built with "
              "--held-out-speakers 0). Rebuild to get the headline number.")
        eer = mindcf = float("nan")
        threshold = float("nan")
        nn1_acc = float("nan")
        same_scores = diff_scores = np.zeros(0)
    else:
        unseen_speakers = corpus.speaker_ids[unseen_rows]
        unseen_emb = embed_rows(model, corpus, unseen_rows, args.batch_size,
                                crop_samples, device)
        # Re-index the unseen speakers to 0..K-1 for trial building only.
        unique_unseen = {int(s): i for i, s in enumerate(np.unique(unseen_speakers))}
        unseen_labels = np.array([unique_unseen[int(s)] for s in unseen_speakers],
                                 dtype=np.int64)

        trial_i, trial_j, trial_same = build_trials_from(
            unseen_labels, args.n_same_trials, args.n_diff_trials, rng
        )
        unit = unseen_emb / (np.linalg.norm(unseen_emb, axis=1, keepdims=True) + 1e-8)
        scores = np.sum(unit[trial_i] * unit[trial_j], axis=1)
        same_scores = scores[trial_same]
        diff_scores = scores[~trial_same]
        eer, threshold = compute_eer(same_scores, diff_scores)
        mindcf = compute_min_dcf(same_scores, diff_scores)

        # Leave-one-out 1-NN over the unseen utterances: no head, no training
        # on these speakers, so it isolates the embedding from the softmax.
        similarity = unit @ unit.T
        np.fill_diagonal(similarity, -np.inf)
        nearest = similarity.argmax(axis=1)
        nn1_acc = float((unseen_labels[nearest] == unseen_labels).mean())

        print(f"  speakers: {len(unique_unseen)}   utterances: "
              f"{unseen_rows.size:,}")
        print(f"  trials: {int(trial_same.sum()):,} same / "
              f"{int((~trial_same).sum()):,} different")
        print(f"  EER: {eer:.4f}  at threshold {threshold:.4f}")
        print(f"  minDCF (p_target=0.01): {mindcf:.4f}")
        print(f"  1-NN accuracy (leave-one-out, no head): {nn1_acc:.4f}")
        print(f"  mean cosine: same {same_scores.mean():.4f}  "
              f"different {diff_scores.mean():.4f}")

    if val_labels.size:
        ranked = sorted(per_speaker.items(),
                        key=lambda kv: kv[1][1] / kv[1][0])
        print()
        print("  worst speakers (closed-set):")
        for sid, (total, correct) in ranked[:5]:
            print(f"    speaker {sid:>6}: {correct}/{total} "
                  f"({correct / total:.3f})")
        print("  best speakers (closed-set):")
        for sid, (total, correct) in ranked[-5:]:
            print(f"    speaker {sid:>6}: {correct}/{total} "
                  f"({correct / total:.3f})")
        if confusion:
            print("  most confused pairs (true -> predicted):")
            for (true_sid, pred_sid), count in sorted(
                    confusion.items(), key=lambda kv: -kv[1]
            )[:args.num_confusions]:
                print(f"    {true_sid:>6} -> {pred_sid:>6}  {count}x")

    # --- outputs ---
    os.makedirs(args.output_dir, exist_ok=True)
    metrics_path = os.path.join(args.output_dir, "eval_metrics.txt")
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write(f"checkpoint: {args.checkpoint_path}\n")
        f.write(f"arch: {ckpt['arch']}\n")
        f.write(f"parameters: {sum(p.numel() for p in model.parameters())}\n")
        f.write(f"train_epoch: {ckpt['epoch']}\n")
        f.write(f"crop_seconds: {args.crop_seconds}\n")
        f.write(f"head_speakers: {len(speaker_ids)}\n")
        f.write("\n[closed_set_identification  val = held-out utterances of "
                "seen speakers]\n")
        f.write(f"val_utterances: {val_labels.size}\n")
        f.write(f"top1_accuracy: {closed_acc:.4f}\n")
        f.write("note: this split also selected the best checkpoint during "
                "training (mildly optimistic)\n")
        f.write("\n[open_set_verification  unseen = speakers absent from "
                "training]\n")
        f.write(f"unseen_utterances: {unseen_rows.size}\n")
        if unseen_rows.size:
            f.write(f"unseen_speakers: {len(unique_unseen)}\n")
            f.write(f"same_trials: {int(trial_same.sum())}\n")
            f.write(f"different_trials: {int((~trial_same).sum())}\n")
        f.write(f"eer: {eer:.4f}\n")
        f.write(f"eer_threshold: {threshold:.4f}\n")
        f.write(f"min_dcf_p_target_0.01: {mindcf:.4f}\n")
        f.write(f"nearest_neighbour_top1_accuracy: {nn1_acc:.4f}\n")
        if unseen_rows.size:
            f.write(f"mean_cosine_same: {same_scores.mean():.4f}\n")
            f.write(f"mean_cosine_different: {diff_scores.mean():.4f}\n")
        if per_speaker:
            accs = [c / t for t, c in per_speaker.values()]
            f.write("\n[per_speaker_accuracy_distribution  closed-set]\n")
            f.write(f"mean: {np.mean(accs):.4f}\n")
            f.write(f"median: {np.median(accs):.4f}\n")
            f.write(f"min: {np.min(accs):.4f}\n")
            f.write(f"max: {np.max(accs):.4f}\n")
    print(f"\nWrote {metrics_path}")

    if unseen_rows.size:
        hist_path = os.path.join(args.output_dir, "score_histogram.png")
        print("  writing score_histogram.png")
        render_histogram_png(hist_path, same_scores, diff_scores, threshold)
        print(f"Wrote {hist_path}")

        # PCA over the held-out speakers, capped at --pca-speakers for legibility
        counts = {}
        for sid in unseen_speakers:
            counts[int(sid)] = counts.get(int(sid), 0) + 1
        chosen = [s for s, _ in sorted(counts.items(), key=lambda kv: -kv[1])
                  [:args.pca_speakers]]
        chosen_set = set(chosen)
        mask = np.array([int(s) in chosen_set for s in unseen_speakers])
        pca_path = os.path.join(args.output_dir, "embedding_pca.png")
        print("  writing embedding_pca.png")
        render_pca_png(pca_path, unseen_emb[mask], unseen_speakers[mask], chosen)
        print(f"Wrote {pca_path}")

    if val_labels.size:
        print(f"\nThe number to quote is the open-set EER ({eer:.4f}), not the "
              f"closed-set accuracy ({closed_acc:.4f}).")


if __name__ == "__main__":
    main()
