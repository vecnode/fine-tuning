"""
Speaker embeddings trained **from scratch** on LibriSpeech: an
**ECAPA-TDNN** ([Desplanques et al., Odyssey 2020](https://arxiv.org/abs/2005.07143))
by default, with the older **x-vector / TDNN** backbone
([Snyder et al., ICASSP 2018](https://arxiv.org/abs/1705.02364);
[Peddinti et al., Interspeech 2015](https://arxiv.org/abs/1508.04395))
available as `--arch xvector` for a controlled A/B.

No speaker-recognition library (no speechbrain, no kaldi, no sidekit, no
pyannote) and no audio/DSP library either (no torchaudio, no librosa, no
soundfile, no scipy). The log-mel filterbank is copied in by hand from
training/rvq-audio-codec - the pipelines in this repo never import each
other's code, they copy it - and the dilated conv blocks, the
squeeze-excitation channel attention, the Res2Net multi-scale split, the
attentive statistics pooling, the AAM-softmax head, the speed-perturbation
resampler and the EER/minDCF metrics are all written out here as plain
torch. No DataLoader: batching is a numpy permutation over utterance
indices, sliced, with one random crop each - the same shape as every other
trainer in training/.

The model (ECAPA-TDNN, in -> one embedding per utterance out):
    log-mel front-end     80 bands, 25 ms window / 10 ms hop, 16 kHz
    conv1                 Conv1d(80 -> 256, k=5), BN, ReLU
    3 x SE-Res2Block      dilations 2, 3, 4 - each one
                            Conv1d(C -> C, k=1) + BN + ReLU
                            Res2Net: split into 8 chunks of 32 channels,
                              chunk i is convolved and added to chunk i+1
                              (so one block sees 8 resolutions at once)
                            Conv1d(C -> C, k=1) + BN
                            SE: global-mean squeeze -> 128 -> C -> sigmoid,
                              reweighting the channels
                            residual add + ReLU
    multi-layer feature aggregation
                          concat the 3 block outputs (3C) -> Conv1d(3C -> 1536, k=1)
    attentive statistics pooling
                          attention over time -> weighted mean and std, 3072
    embedding             BN -> Linear(3072 -> 192)
    AAM-softmax head      Linear(192 -> n_speakers), additive angular margin

**Why ECAPA over the plain x-vector.** Both are convolutional, so cost is
linear in the number of frames rather than quadratic - which is the entire
reason a speaker encoder trains in minutes where a Conformer-CTC needs
6-19 h per epoch on the same data. ECAPA adds two things that make it
converge faster at the same parameter count: squeeze-excitation reweighting
(which channels matter for *this* utterance) and multi-layer aggregation
(every block's output reaches the pooling layer, instead of only the last).
`--arch xvector` swaps in the 2015 TDNN backbone with plain mean+std
pooling so the difference is measurable rather than assumed.

**Why AAM-softmax.** This is the one objective in this repo that is neither
cross-entropy classification nor MSE reconstruction. A plain softmax head
classifies correctly but leaves the embedding geometry unconstrained, so
cosine distance between two embeddings does not mean anything usable. The
additive angular margin turns the head into a metric-learning objective by
penalising the *angle* between an embedding and its class centre:
`cos(theta_y + m)` instead of `cos(theta_y)`. That is what makes the 192-d
vector usable for verification, retrieval and diarization, and it is the
same trick behind ArcFace.

**Why speed perturbation.** 251 speakers x ~114 utterances is a small-data
regime and a 3M-parameter model will memorise it. Resampling each training
crop by 0.9x / 1.0x / 1.1x is the standard, cheap fix. It is implemented
here by taking `round(crop * factor)` source samples and interpolating them
back to exactly `crop` samples - which is what "speak 10% faster" means -
so every item in a batch still has identical length. `--no-speed-perturb`
turns it off for the A/B.

Usage:
    uv run --directory training/librispeech-speaker-id python -u train_speaker.py \
        --data-dir data \
        --arch ecapa \
        --num-epochs 30 \
        --batch-size 128 \
        --output-dir runs/speaker_ecapa
"""

import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SPEED_FACTORS = (0.9, 1.0, 1.1)


# ---------------------------------------------------------------------------
# Hand-written log-mel front-end (filterbank copied from rvq-audio-codec)
# ---------------------------------------------------------------------------

def hz_to_mel(hz):
    """HTK mel scale. Written out rather than imported - it is one line, and
    importing librosa for it would pull a whole DSP stack in."""
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(n_mels, n_fft, sample_rate, f_min=0.0, f_max=None):
    """Triangular mel filterbank, (n_mels, n_fft//2 + 1).

    Each filter rises linearly from its lower neighbour's centre to its own
    and falls to its upper neighbour's, with the centres placed evenly on
    the mel scale - which is why low frequencies get narrow filters and
    high ones get wide.

    Note this takes `sample_rate` as an argument and derives every band edge
    from it, so it works at LibriSpeech's 16 kHz unchanged. The 22,050 in
    rvq-audio-codec lives in that pipeline's caller, not in this function -
    do not copy the LJSpeech band edges across with it.
    """
    f_max = sample_rate / 2.0 if f_max is None else f_max
    n_freqs = n_fft // 2 + 1
    freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs)

    mel_points = np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2)
    hz_points = np.array([mel_to_hz(m) for m in mel_points])

    filters = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for i in range(n_mels):
        lower, centre, upper = hz_points[i], hz_points[i + 1], hz_points[i + 2]
        if centre > lower:
            rising = (freqs - lower) / (centre - lower)
            filters[i] += np.clip(rising, 0.0, None) * (freqs <= centre)
        if upper > centre:
            falling = (upper - freqs) / (upper - centre)
            filters[i] += np.clip(falling, 0.0, None) * (freqs > centre)
    return torch.from_numpy(np.clip(filters, 0.0, None))


class LogMelFrontend(nn.Module):
    """(B, samples) waveform -> (B, n_mels, frames) utterance-normalized
    log-mel. Computed on the GPU from the raw memmap crops, so the only
    thing that ever crosses the PCIe bus is the waveform.

    Per-utterance mean/variance normalization is standard for speaker
    embeddings and is not cosmetic: it removes the channel and loudness
    variation that would otherwise dominate the embedding.
    """

    def __init__(self, sample_rate, n_fft, hop_length, n_mels, f_min, f_max):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.register_buffer(
            "filterbank",
            mel_filterbank(n_mels, n_fft, sample_rate, f_min, f_max),
            persistent=False,
        )
        self.register_buffer("window", torch.hann_window(n_fft),
                             persistent=False)

    def forward(self, wav):
        spec = torch.stft(
            wav,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        # (B, n_mels, n_freqs) @ (B, n_freqs, frames) -> (B, n_mels, frames)
        mel = self.filterbank @ spec.abs()
        log_mel = mel.clamp_min(1e-6).log()
        mean = log_mel.mean(dim=2, keepdim=True)
        std = log_mel.std(dim=2, keepdim=True)
        return (log_mel - mean) / (std + 1e-5)


# ---------------------------------------------------------------------------
# ECAPA-TDNN
# ---------------------------------------------------------------------------

class SEBlock(nn.Module):
    """Squeeze-excitation over the channel axis.

    Squeeze: average each channel over time, so a 256xCxT map becomes a
    256-vector describing which channels fired for this utterance.
    Excite: a two-layer bottleneck produces a per-channel gate, and the map
    is rescaled. This is cheap (2 x C x se_channels parameters) and is the
    "which channels matter here" half of what makes ECAPA converge faster
    than a plain TDNN at the same width.
    """

    def __init__(self, channels, se_channels):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, se_channels, kernel_size=1)
        self.conv2 = nn.Conv1d(se_channels, channels, kernel_size=1)

    def forward(self, x):
        scale = x.mean(dim=2, keepdim=True)
        scale = torch.relu(self.conv1(scale))
        scale = torch.sigmoid(self.conv2(scale))
        return x * scale


class Res2NetBlock(nn.Module):
    """The multi-scale half of a Res2Net/ECAPA block.

    The channel axis is split into `scale` chunks. Chunk 0 passes through
    untouched; every later chunk is convolved and added to the *next* chunk
    before that one is convolved. A single block therefore computes a
    cascade of effective receptive fields (1, 3, 5, ... convolutions deep)
    inside one dilation setting - more resolutions per parameter than
    stacking independent convolutions.
    """

    def __init__(self, channels, scale, kernel_size, dilation):
        super().__init__()
        if channels % scale != 0:
            raise ValueError(
                f"channels ({channels}) must be divisible by scale ({scale})"
            )
        self.width = channels // scale
        self.scale = scale
        padding = dilation * (kernel_size - 1) // 2
        self.convs = nn.ModuleList([
            nn.Conv1d(self.width, self.width, kernel_size,
                      dilation=dilation, padding=padding)
            for _ in range(scale - 1)
        ])

    def forward(self, x):
        chunks = torch.split(x, self.width, dim=1)
        outputs = []
        for i, conv in enumerate(self.convs):
            inp = chunks[i + 1] if i == 0 else chunks[i + 1] + outputs[-1]
            outputs.append(conv(inp))
        return torch.cat([chunks[0]] + outputs, dim=1)


class SERes2Block(nn.Module):
    """One ECAPA block: bottleneck -> Res2Net -> bottleneck -> SE -> residual."""

    def __init__(self, channels, kernel_size, dilation, scale, se_channels):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(channels)
        self.res2net = Res2NetBlock(channels, scale, kernel_size, dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=1)
        self.bn2 = nn.BatchNorm1d(channels)
        self.se = SEBlock(channels, se_channels)

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.res2net(out)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return torch.relu(out + x)


class AttentiveStatisticsPooling(nn.Module):
    """Turns a variable-length frame sequence into one fixed vector.

    Plain statistics pooling is mean+std over time. This weights each frame
    first: a small attention network scores every frame from its own
    features and softmaxes the scores over time, so frames that carry
    speaker information count more than silence or noise. The attention is
    computed from the *same* features it pools, which is why it needs no
    extra labels and trains end to end.

    Mean and std are both kept because they say different things - the mean
    is where the vocal tract sits, the std is how much it moves.
    """

    def __init__(self, channels, attention_channels):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, attention_channels, kernel_size=1)
        self.conv2 = nn.Conv1d(attention_channels, channels, kernel_size=1)

    def forward(self, x):
        attn = torch.tanh(self.conv1(x))
        attn = torch.softmax(self.conv2(attn), dim=2)
        mean = (x * attn).sum(dim=2)
        mean_square = (x * x * attn).sum(dim=2)
        std = (mean_square - mean * mean).clamp_min(1e-6).sqrt()
        return torch.cat([mean, std], dim=1)


class ECAPATDNN(nn.Module):
    def __init__(self, n_mels, channels=256, emb_dim=192, dilations=(2, 3, 4),
                 scale=8, se_channels=128, attention_channels=128,
                 mfa_dim=1536, dropout=0.1, frontend=None):
        super().__init__()
        self.frontend = frontend
        self.conv1 = nn.Conv1d(n_mels, channels, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(channels)
        self.blocks = nn.ModuleList([
            SERes2Block(channels, kernel_size=3, dilation=d, scale=scale,
                        se_channels=se_channels)
            for d in dilations
        ])
        self.mfa = nn.Conv1d(channels * len(dilations), mfa_dim, kernel_size=1)
        self.bn_mfa = nn.BatchNorm1d(mfa_dim)
        self.pool = AttentiveStatisticsPooling(mfa_dim, attention_channels)
        self.bn_pool = nn.BatchNorm1d(2 * mfa_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * mfa_dim, emb_dim)
        self.bn_emb = nn.BatchNorm1d(emb_dim)

    def embed(self, wav):
        """(B, samples) waveform -> (B, emb_dim) speaker embedding."""
        x = self.frontend(wav)
        x = torch.relu(self.bn1(self.conv1(x)))
        # The paper's residual chain: each block's input is the conv1 output
        # plus the *previous* block's output (x1, x+x1, x+x2), and all three
        # block outputs are concatenated before the aggregation conv - that
        # concatenation is the multi-layer feature aggregation.
        previous = None
        outputs = []
        for block in self.blocks:
            previous = block(x if previous is None else x + previous)
            outputs.append(previous)
        h = torch.cat(outputs, dim=1)
        h = torch.relu(self.bn_mfa(self.mfa(h)))
        h = self.pool(h)
        h = self.bn_pool(h)
        h = self.dropout(h)
        return self.bn_emb(self.fc(h))


class XVector(nn.Module):
    """The 2015 TDNN backbone with the 2018 x-vector head, for the A/B.

    Five 1-D convolutions whose dilations give a widening temporal context
    (frame {t-2..t+2}, then {t-2,t,t+2}, then {t-3,t,t+3}, then {t}), plain
    mean+std pooling, and a 512-wide frame-to-vector layer. Deliberately
    shares `--emb-dim` with ECAPA's default so the comparison isolates the
    architecture instead of the embedding width (the paper's canonical
    x-vector uses a 512-d embedding).

    `channels` (the class default here) is the canonical 512-wide TDNN, but
    `build_model` passes `--channels` through to both architectures - so at
    the pipeline default `--channels 256` this runs at 256 and is 2,589,140
    params, matching ECAPA's width for a controlled comparison. `--channels
    512` restores the literal 512-wide TDNN (4,454,868 params) at 4x the
    compute, and is no longer a like-for-like A/B.
    """

    def __init__(self, n_mels, channels=512, emb_dim=192, dropout=0.1,
                 frontend=None):
        super().__init__()
        self.frontend = frontend
        config = [
            (n_mels, channels, 5, 1),
            (channels, channels, 3, 2),
            (channels, channels, 3, 3),
            (channels, channels, 1, 1),
            (channels, 1500, 1, 1),
        ]
        layers = []
        for in_ch, out_ch, kernel, dilation in config:
            padding = dilation * (kernel - 1) // 2
            layers += [
                nn.Conv1d(in_ch, out_ch, kernel, dilation=dilation,
                          padding=padding),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(),
            ]
        self.tdnn = nn.Sequential(*layers)
        pooled_dim = 1500 * 2
        self.fc1 = nn.Linear(pooled_dim, 512)
        self.bn_fc1 = nn.BatchNorm1d(512)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(512, emb_dim)
        self.bn_fc2 = nn.BatchNorm1d(emb_dim)

    def embed(self, wav):
        h = self.tdnn(self.frontend(wav))
        h = torch.cat([h.mean(dim=2), h.std(dim=2)], dim=1)
        h = torch.relu(self.bn_fc1(self.fc1(h)))
        h = self.dropout(h)
        return self.bn_fc2(self.fc2(h))


class AAMSoftmax(nn.Module):
    """Additive angular margin softmax (Deng et al., 2019).

    Plain softmax maximises `cos(theta_y)`. This maximises
    `cos(theta_y + m)` - it asks the embedding to sit at least `margin`
    radians *past* its own class centre, which is a strictly harder target
    and forces the classes into tight, well-separated cones. `scale` is the
    logit temperature; without it the angular loss is too weak to train.

    The `phi = cosine - mm` fallback below is the standard guard for the
    region where the margin pushes the target past pi, where the cosine
    would otherwise start increasing again instead of decreasing.
    """

    def __init__(self, emb_dim, n_speakers, margin=0.2, scale=30.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_speakers, emb_dim))
        nn.init.xavier_normal_(self.weight)
        self.margin = margin
        self.scale = scale
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(self, emb, labels=None, margin=True):
        cosine = F.linear(F.normalize(emb), F.normalize(self.weight))
        if labels is None or not margin:
            return cosine * self.scale
        sine = torch.sqrt((1.0 - cosine.pow(2)).clamp(0.0, 1.0))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)
        return (one_hot * phi + (1.0 - one_hot) * cosine) * self.scale


def build_model(args):
    frontend = LogMelFrontend(
        sample_rate=args.sample_rate,
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        n_mels=args.n_mels,
        f_min=args.f_min,
        f_max=args.f_max,
    )
    if args.arch == "ecapa":
        return ECAPATDNN(
            n_mels=args.n_mels,
            channels=args.channels,
            emb_dim=args.emb_dim,
            dilations=tuple(args.dilations),
            scale=args.scale,
            se_channels=args.se_channels,
            attention_channels=args.attention_channels,
            mfa_dim=args.mfa_dim,
            dropout=args.dropout,
            frontend=frontend,
        )
    if args.arch == "xvector":
        return XVector(
            n_mels=args.n_mels,
            channels=args.channels,
            emb_dim=args.emb_dim,
            dropout=args.dropout,
            frontend=frontend,
        )
    raise ValueError(f"unknown --arch {args.arch!r}")


# ---------------------------------------------------------------------------
# Metrics - shared with evaluate_speaker.py
# ---------------------------------------------------------------------------

def compute_eer(same_scores, diff_scores):
    """Equal error rate and the threshold at which it occurs.

    The EER is the operating point where the false-accept rate equals the
    false-reject rate, i.e. where a system is equally wrong in both
    directions. Computed by sweeping every observed score as a threshold
    (accept when score >= t), which is exact for this trial set - no
    binning, no interpolation of a curve that was never smooth.

    Returns (eer, threshold).
    """
    scores = np.concatenate([same_scores, diff_scores])
    is_same = np.concatenate([
        np.ones(same_scores.size, dtype=bool),
        np.zeros(diff_scores.size, dtype=bool),
    ])
    order = np.argsort(-scores, kind="mergesort")   # descending
    is_same = is_same[order]

    n_same = int(same_scores.size)
    n_diff = int(diff_scores.size)
    if n_same == 0 or n_diff == 0:
        return 1.0, 0.0

    accepted = np.arange(1, scores.size + 1)
    tpr = np.cumsum(is_same) / n_same                # same-speaker accepted
    fpr = (accepted - np.cumsum(is_same)) / n_diff   # different-speaker accepted
    tpr = np.concatenate([[0.0], tpr])
    fpr = np.concatenate([[0.0], fpr])
    fnr = 1.0 - tpr

    gap = fpr - fnr
    crossings = np.where(np.diff(np.sign(gap)) != 0)[0]
    if crossings.size == 0:
        eer = float(min(max(fpr[-1], fnr[-1]), 1.0)) if gap[-1] > 0 else 1.0
        return eer, float(scores[order][0])

    i = int(crossings[0])
    x0, x1 = fpr[i], fpr[i + 1]
    y0, y1 = fnr[i], fnr[i + 1]
    denominator = (x1 - x0) - (y1 - y0)
    weight = (y0 - x0) / denominator if denominator != 0 else 0.5
    weight = float(min(max(weight, 0.0), 1.0))
    eer = float(x0 + weight * (x1 - x0))
    threshold = float(scores[order][i]) if i < scores.size else float(scores[order][-1])
    return eer, threshold


def compute_min_dcf(same_scores, diff_scores, p_target=0.01):
    """NIST minDCF at a 1% target prior, C_miss = C_fa = 1.

    Reported alongside the EER because the EER weights both error types
    equally while a real deployment does not. minDCF asks "at the *best*
    threshold, what does the weighted cost come to" - so it stays meaningful
    even when a model is good at one operating point and bad at another.
    """
    scores = np.concatenate([same_scores, diff_scores])
    is_same = np.concatenate([
        np.ones(same_scores.size, dtype=bool),
        np.zeros(diff_scores.size, dtype=bool),
    ])
    order = np.argsort(-scores, kind="mergesort")
    is_same = is_same[order]
    n_same = int(same_scores.size)
    n_diff = int(diff_scores.size)
    if n_same == 0 or n_diff == 0:
        return 1.0

    accepted = np.arange(1, scores.size + 1)
    fnr = 1.0 - np.cumsum(is_same) / n_same
    fpr = (accepted - np.cumsum(is_same)) / n_diff
    fnr = np.concatenate([[1.0], fnr])
    fpr = np.concatenate([[1.0], fpr])
    cost = p_target * fnr + (1.0 - p_target) * fpr
    return float(cost.min() / min(p_target, 1.0 - p_target))


def build_trials(labels, n_same, n_diff, rng):
    """Sample same/different-speaker verification trials from a set of
    utterance labels. Returns (i, j, is_same) index arrays.

    The trial list is built once and reused for every validation pass, so
    the val EER is comparable across epochs instead of moving because the
    pairs were resampled.
    """
    by_speaker = {}
    for idx, label in enumerate(labels):
        by_speaker.setdefault(int(label), []).append(idx)
    speakers = sorted(s for s, members in by_speaker.items() if len(members) >= 2)

    same_i, same_j = [], []
    if speakers:
        for _ in range(n_same):
            speaker = speakers[rng.integers(len(speakers))]
            members = by_speaker[speaker]
            a, b = rng.choice(len(members), size=2, replace=False)
            same_i.append(members[a])
            same_j.append(members[b])

    n = len(labels)
    diff_i, diff_j = [], []
    for _ in range(n_diff):
        a, b = rng.choice(n, size=2, replace=False)
        while int(labels[a]) == int(labels[b]):
            a, b = rng.choice(n, size=2, replace=False)
        diff_i.append(a)
        diff_j.append(b)

    i = np.array(same_i + diff_i, dtype=np.int64)
    j = np.array(same_j + diff_j, dtype=np.int64)
    is_same = np.array([True] * len(same_i) + [False] * len(diff_i))
    return i, j, is_same


# ---------------------------------------------------------------------------
# Corpus / batching (numpy permutation, no DataLoader)
# ---------------------------------------------------------------------------

class LibriSpeechCorpus:
    """The memmapped int16 corpus plus its index, built by
    build_librispeech_dataset.py."""

    def __init__(self, data_dir):
        # allow_pickle=False is deliberate and checked: build_librispeech_dataset.py
        # coerces every string column to plain str, so the index is a set of
        # regular numpy arrays and never needs pickle. If a future edit makes
        # one column an object array this raises instead of silently loading.
        self.index = np.load(
            os.path.join(data_dir, "librispeech_index.npz"), allow_pickle=False
        )
        self.audio = np.memmap(
            os.path.join(data_dir, "librispeech_pcm16.i16"),
            dtype="<i2", mode="r",
        )
        self.offsets = self.index["offsets"]
        self.lengths = self.index["lengths"]
        self.split = self.index["split"]
        self.speaker_ids = self.index["speaker_ids"]
        self.sample_rate = int(self.index["sample_rate"])

    def rows(self, split_value):
        return np.where(self.split == split_value)[0]


def sample_batch(corpus, rows, crop_samples, rng, speed_perturb):
    """One crop per utterance -> (len(rows), crop_samples) float32.

    `rng=None` means deterministic evaluation: no speed perturbation and a
    *centred* crop rather than a random one, so validation numbers are
    comparable between epochs and between checkpoints. A random crop at eval
    time would make the val EER jitter by more than the training signal.

    Everything comes out at exactly `crop_samples`, including the
    speed-perturbed items: the factor is applied by taking
    `round(crop * factor)` source samples and interpolating them back down
    to `crop_samples`, so a batch is always a rectangular tensor and no
    masking is needed downstream.

    Utterances shorter than the requested span are tiled rather than
    zero-padded - padding would teach the pooling layer that silence is
    speaker-discriminative.
    """
    out = np.empty((len(rows), crop_samples), dtype=np.float32)
    for row, index in enumerate(rows):
        offset = int(corpus.offsets[index])
        length = int(corpus.lengths[index])

        factor = float(rng.choice(SPEED_FACTORS)) if speed_perturb else 1.0
        need = int(round(crop_samples * factor))

        if length >= need:
            if rng is None:
                start = offset + (length - need) // 2
            else:
                start = offset + int(rng.integers(0, length - need + 1))
            segment = np.asarray(corpus.audio[start:start + need], dtype=np.float32)
        else:
            segment = np.asarray(corpus.audio[offset:offset + length],
                                 dtype=np.float32)
            repeats = int(np.ceil(need / max(length, 1)))
            segment = np.tile(segment, repeats)[:need]

        if need != crop_samples:
            source = np.linspace(0.0, need - 1, crop_samples)
            segment = np.interp(source, np.arange(need), segment)

        out[row] = segment / 32768.0
    return out


def embed_rows(model, corpus, rows, batch_size, crop_samples, device,
               rng=None, speed_perturb=False):
    """Embeddings for a set of rows. With rng=None this is deterministic:
    no shuffling, no augmentation, the whole utterance tiled/padded into
    one window - so validation numbers are comparable between epochs."""
    augmented = rng is not None and speed_perturb
    embeddings = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            chunk = rows[start:start + batch_size]
            wav = sample_batch(corpus, chunk, crop_samples, rng, augmented)
            wav = torch.from_numpy(wav).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=torch.cuda.is_available()):
                emb = model.embed(wav)
            embeddings.append(emb.float().cpu())
    return torch.cat(embeddings).numpy()


def make_lr_lambda(warmup_epochs, total_epochs, eta_min_ratio=0.01):
    """Linear warmup then cosine anneal - the hand-written schedule the ViT
    sibling uses. Warmup matters here too: the SE gates and the AAM margin
    both saturate if the first steps are taken at full LR."""

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / max(1, warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return eta_min_ratio + (1.0 - eta_min_ratio) * 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

    return lr_lambda


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="runs/speaker_ecapa")
    parser.add_argument("--arch", choices=["ecapa", "xvector"], default="ecapa",
                        help="ecapa (default, the 2020 architecture) or "
                             "xvector (the 2015/2018 TDNN baseline) - the "
                             "documented A/B.")

    # front-end
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--n-fft", type=int, default=400,
                        help="25 ms window at 16 kHz.")
    parser.add_argument("--hop-length", type=int, default=160,
                        help="10 ms hop at 16 kHz -> 100 frames/s.")
    parser.add_argument("--n-mels", type=int, default=80)
    parser.add_argument("--f-min", type=float, default=20.0)
    parser.add_argument("--f-max", type=float, default=None)

    # model
    parser.add_argument("--channels", type=int, default=256,
                        help="ECAPA width. 256 gives ~3.0M params; 512 is the "
                             "published configuration and is ~4x the compute.")
    parser.add_argument("--emb-dim", type=int, default=192,
                        help="Speaker embedding width (the paper's ECAPA "
                             "default). Shared by both architectures so the "
                             "A/B isolates the architecture.")
    parser.add_argument("--dilations", type=int, nargs="+", default=[2, 3, 4],
                        help="One SE-Res2Block per dilation.")
    parser.add_argument("--scale", type=int, default=8,
                        help="Res2Net channel split factor.")
    parser.add_argument("--se-channels", type=int, default=128)
    parser.add_argument("--attention-channels", type=int, default=128)
    parser.add_argument("--mfa-dim", type=int, default=1536,
                        help="Width of the multi-layer aggregation conv.")
    parser.add_argument("--dropout", type=float, default=0.1)

    # AAM-softmax
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--aam-scale", type=float, default=30.0)

    # optimisation
    parser.add_argument("--num-epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=2e-5)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--crop-seconds", type=float, default=2.0)
    parser.add_argument("--no-speed-perturb", action="store_true",
                        help="Disable the 0.9/1.0/1.1x speed perturbation "
                             "(the A/B for what augmentation is worth).")
    parser.add_argument("--no-bf16", action="store_true",
                        help="Train in fp32 instead of bf16 autocast.")

    # evaluation/selection
    parser.add_argument("--val-batch-size", type=int, default=128)
    parser.add_argument("--n-same-trials", type=int, default=4000)
    parser.add_argument("--n-diff-trials", type=int, default=4000)
    parser.add_argument("--max-train-utterances", type=int, default=0,
                        help="Cap the training set (0 = all). For smoke runs.")
    parser.add_argument("--limit-steps-per-epoch", type=int, default=0,
                        help="Stop each epoch after this many steps (0 = "
                             "all). For smoke runs.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=1)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    corpus = LibriSpeechCorpus(args.data_dir)
    if corpus.sample_rate != args.sample_rate:
        raise SystemExit(
            f"Corpus is {corpus.sample_rate} Hz but --sample-rate is "
            f"{args.sample_rate}. This pipeline writes no resampler."
        )

    train_rows = corpus.rows(0)
    val_rows = corpus.rows(1)
    if train_rows.size == 0 or val_rows.size == 0:
        raise SystemExit(
            "The index has no train or no val rows. Rebuild it with "
            "build_librispeech_dataset.py (split 0 = train, 1 = val, "
            "2 = held-out speakers)."
        )
    if args.max_train_utterances:
        train_rows = train_rows[:args.max_train_utterances]

    seen_speakers = np.unique(corpus.speaker_ids[np.concatenate(
        [train_rows, val_rows])])
    speaker_ids = np.sort(seen_speakers)
    n_speakers = int(speaker_ids.size)
    speaker_to_index = {int(s): i for i, s in enumerate(speaker_ids)}

    train_labels = np.array([speaker_to_index[int(s)] for s in
                             corpus.speaker_ids[train_rows]], dtype=np.int64)
    val_labels = np.array([speaker_to_index[int(s)] for s in
                           corpus.speaker_ids[val_rows]], dtype=np.int64)
    held_out = corpus.index["held_out_speakers"]
    n_unseen_speakers = int(np.asarray(held_out).size)

    crop_samples = int(round(args.crop_seconds * args.sample_rate))
    print(f"Train utterances: {train_rows.size:,}  Val utterances: "
          f"{val_rows.size:,}  Speakers: {n_speakers:,} "
          f"({n_unseen_speakers} held out entirely, split 2)")
    print(f"Crop: {args.crop_seconds} s = {crop_samples:,} samples  "
          f"speed_perturb={not args.no_speed_perturb}  "
          f"bf16={not args.no_bf16}")

    model = build_model(args).to(device)
    head = AAMSoftmax(args.emb_dim, n_speakers, margin=args.margin,
                      scale=args.aam_scale).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    head_params = sum(p.numel() for p in head.parameters())
    print(f"Model parameters: {num_params:,} (plus {head_params:,} in the "
          f"AAM-softmax head, discarded at inference)")

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(head.parameters()),
        lr=args.learning_rate, weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=make_lr_lambda(args.warmup_epochs, args.num_epochs)
    )

    # Validation trials are fixed once so val EER is comparable across epochs.
    trial_rng = np.random.default_rng(args.seed + 1)
    trial_i, trial_j, trial_same = build_trials(
        val_labels, args.n_same_trials, args.n_diff_trials, trial_rng
    )

    os.makedirs(args.output_dir, exist_ok=True)
    best_path = os.path.join(args.output_dir, "speaker_best.pt")
    final_path = os.path.join(args.output_dir, "speaker_final.pt")
    ckpt_meta = {
        "arch": args.arch,
        "channels": args.channels,
        "emb_dim": args.emb_dim,
        "dilations": list(args.dilations),
        "scale": args.scale,
        "se_channels": args.se_channels,
        "attention_channels": args.attention_channels,
        "mfa_dim": args.mfa_dim,
        "dropout": args.dropout,
        "n_mels": args.n_mels,
        "sample_rate": args.sample_rate,
        "n_fft": args.n_fft,
        "hop_length": args.hop_length,
        "f_min": args.f_min,
        "f_max": args.f_max,
        "margin": args.margin,
        "aam_scale": args.aam_scale,
        # Plain ints, not a numpy array: torch.load defaults to
        # weights_only=True and would refuse a numpy object.
        "speaker_ids": [int(s) for s in speaker_ids],
    }

    best_eer = 1.0
    start_time = time.time()

    for epoch in range(1, args.num_epochs + 1):
        model.train()
        order = rng.permutation(train_rows.size)
        total_loss = 0.0
        total_correct = 0
        n_seen = 0
        n_batches = 0
        epoch_start = time.time()

        for start in range(0, order.size, args.batch_size):
            if args.limit_steps_per_epoch and n_batches >= args.limit_steps_per_epoch:
                break
            batch_rows = train_rows[order[start:start + args.batch_size]]
            labels = train_labels[order[start:start + args.batch_size]]
            wav = torch.from_numpy(
                sample_batch(corpus, batch_rows, crop_samples, rng,
                             speed_perturb=not args.no_speed_perturb)
            ).to(device)
            target = torch.from_numpy(labels).to(device)

            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=not args.no_bf16 and device.type == "cuda"):
                emb = model.embed(wav)
            # The head runs in fp32: its sqrt/where/one_hot path is not
            # autocast-safe, and at 48k parameters it costs nothing.
            with torch.autocast("cuda", enabled=False):
                logits = head(emb.float(), target)
                loss = F.cross_entropy(logits, target)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_correct += (logits.detach().argmax(1) == target).sum().item()
            n_seen += target.numel()
            n_batches += 1

        scheduler.step()
        train_loss = total_loss / max(n_batches, 1)
        train_acc = total_correct / max(n_seen, 1)
        epoch_seconds = time.time() - epoch_start

        # --- validation: closed-set accuracy + open-set EER ---
        val_emb = embed_rows(model, corpus, val_rows, args.val_batch_size,
                             crop_samples, device)
        with torch.no_grad():
            val_logits = head(torch.from_numpy(val_emb).to(device), margin=False)
            val_acc = float(
                (val_logits.argmax(1).cpu().numpy() == val_labels).mean()
            )
        normalized = val_emb / (np.linalg.norm(val_emb, axis=1, keepdims=True) + 1e-8)
        scores = np.sum(normalized[trial_i] * normalized[trial_j], axis=1)
        val_eer, val_threshold = compute_eer(scores[trial_same],
                                             scores[~trial_same])
        val_mindcf = compute_min_dcf(scores[trial_same], scores[~trial_same])

        if epoch % args.log_every == 0 or epoch == args.num_epochs:
            elapsed = time.time() - start_time
            print(
                f"epoch {epoch:3d}/{args.num_epochs}  "
                f"train: loss={train_loss:.4f} acc={train_acc:.4f}  "
                f"val: acc={val_acc:.4f} eer={val_eer:.4f} "
                f"minDCF={val_mindcf:.4f}  "
                f"lr={optimizer.param_groups[0]['lr']:.2e}  "
                f"({epoch_seconds:.1f} s/epoch, {elapsed:.0f}s elapsed)"
            )

        if val_eer < best_eer:
            best_eer = val_eer
            torch.save(
                {"model_state": model.state_dict(),
                 "head_state": head.state_dict(),
                 "epoch": epoch, "val_eer": val_eer, "val_acc": val_acc,
                 "val_mindcf": val_mindcf, "val_threshold": val_threshold,
                 **ckpt_meta},
                best_path,
            )

    torch.save(
        {"model_state": model.state_dict(),
         "head_state": head.state_dict(),
         "epoch": args.num_epochs, "val_eer": val_eer, "val_acc": val_acc,
         "val_mindcf": val_mindcf, "val_threshold": val_threshold,
         **ckpt_meta},
        final_path,
    )
    total_seconds = time.time() - start_time
    print()
    print(f"Saved best checkpoint (val_eer={best_eer:.4f}) to {best_path}")
    print(f"Saved final checkpoint to {final_path}")
    print(f"Total training time: {total_seconds / 60.0:.1f} min")
    print("Run evaluate_speaker.py for the held-out-speaker EER next.")


if __name__ == "__main__":
    main()
