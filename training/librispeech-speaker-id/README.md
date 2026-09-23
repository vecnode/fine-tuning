# librispeech-speaker-id

Speaker embeddings — an **ECAPA-TDNN**
([Desplanques et al., Odyssey 2020](https://arxiv.org/abs/2005.07143)) and,
for comparison, the **x-vector / TDNN** it replaced
([Snyder et al., ICASSP 2018](https://arxiv.org/abs/1705.02364);
[Peddinti et al., Interspeech 2015](https://arxiv.org/abs/1508.04395)) —
trained **from scratch** on LibriSpeech, with no speaker-recognition library
(no `speechbrain`, no `kaldi`, no `sidekit`, no `pyannote`) and no audio/DSP
library either (no `torchaudio`, no `librosa`, no `soundfile`, no `scipy`).
The log-mel filterbank, the dilated conv blocks, the squeeze-excitation
attention, the Res2Net multi-scale split, the attentive statistics pooling,
the AAM-softmax head, the speed-perturbation resampler, the EER/minDCF
metrics and both PNG writers are all written out by hand in
`build_librispeech_dataset.py` / `train_speaker.py` / `evaluate_speaker.py`;
torch supplies tensor ops, autograd, conv/STFT primitives and GPU execution
— the same role it plays in every other pipeline in this repo.

This is a `training/` pipeline (from-scratch, non-LoRA), an independent `uv`
project like every other pipeline folder here — own `pyproject.toml` (pinned
to the CUDA 12.8 torch build), own `.python-version`, no shared root
environment.

## Why this pipeline belongs here

**It is the repo's first discriminative audio model.** `rvq-audio-codec`
*reconstructs* audio — it maps a waveform back to a waveform and has no
opinion about what the audio is. Nothing in this repo previously mapped
audio to a *label*. This does.

**It is also the repo's first metric-learning objective.** Every other
trainer here is either cross-entropy classification or MSE reconstruction.
AAM-softmax is neither: it learns a *space* in which cosine distance between
two 192-d vectors is the quantity of interest, which is a different training
paradigm, not just a different architecture — the same objective family
behind ArcFace, FaceNet, and modern retrieval/embedding models.

**It produces a deployable artifact.** A speaker encoder is useful outside
this repo in a way a CIFAR classifier is not: deduplicating or auditing a
speech corpus, diarization (who spoke when), dataset-leakage checks across
`cnn_dailymail` / `librispeech`, and — most relevant here — **speaker
conditioning for `rvq-audio-codec`**, which is the fix for that pipeline's
documented single-speaker limitation.

**It de-risks the planned CTC-ASR pipeline.** Both need the same
FLAC → memmap corpus builder and the same log-mel front-end. Retiring that
data risk in seven minutes of GPU time, rather than discovering it three
weeks into an ASR run, is most of the reason this pipeline exists.

## Method

### What the model is for

A speaker encoder maps a variable-length recording to one fixed vector, such
that two recordings of the same person land close together and two
recordings of different people land far apart. Everything downstream —
verification, identification, diarization, conditioning — is a cosine
comparison on that vector.

That framing hides two genuinely different questions, and this pipeline
answers both separately because conflating them is the standard way to
report a flattering number:

| question | split | metric | what it measures |
|---|---|---|---|
| **Closed-set identification** | `val` — held-out utterances of speakers the head trained on | top-1 accuracy | "can it tell these 251 people apart?" |
| **Open-set verification** | `unseen` — speakers removed from training entirely | **EER**, minDCF | "does the embedding generalise to someone it has never seen?" |

The second is the real one. A 251-way classifier can score 95% on the first
and still produce embeddings that are useless for anyone outside those 251
people, because nothing forced the embedding to be a *metric* — the linear
head can absorb the whole task. That is exactly what AAM-softmax prevents,
and why the headline number below is the EER.

### Architecture

```
log-mel front-end     80 bands, 25 ms window / 10 ms hop, 16 kHz
conv1                 Conv1d(80 -> 256, k=5), BN, ReLU
3 x SE-Res2Block      dilations 2, 3, 4; each one
                        Conv1d(C -> C, k=1) + BN + ReLU
                        Res2Net: split into 8 chunks of 32 channels;
                          chunk i is convolved and added into chunk i+1,
                          so one block sees 8 effective receptive fields
                        Conv1d(C -> C, k=1) + BN
                        SE: global-mean squeeze -> 128 -> C -> sigmoid,
                          reweighting the channels
                        residual add + ReLU
multi-layer feature aggregation
                      concat the 3 block outputs (3C) -> Conv1d(3C -> 1536, k=1)
attentive statistics pooling
                      attention over time -> weighted mean + std, 3072
embedding             BN -> Linear(3072 -> 192)
AAM-softmax head      Linear(192 -> n_speakers), additive angular margin
```

**Cost is linear in the number of frames, not quadratic.** There is no
attention over time and nothing recurrent, so a 2 s crop is 200 frames of
1-D convolution. This is the entire reason a speaker encoder trains in
minutes on a 3090 where a Conformer-CTC needs 6–19 h per epoch on the same
data — and it is why this is the right first pipeline to build on
LibriSpeech.

**Why ECAPA over the plain x-vector.** Both are TDNN-family convolution
stacks. ECAPA adds two things that make it converge faster at a *smaller*
parameter count: squeeze-excitation (which channels matter for *this*
utterance) and multi-layer feature aggregation (every block's output
reaches the pooling layer, instead of only the last). `--arch xvector`
swaps in the 2015 backbone with plain mean+std pooling, so the difference
is measured rather than assumed.

**Why attentive statistics pooling.** Plain pooling is mean+std over time.
This scores each frame with a small attention network and softmaxes those
scores over time, so frames carrying speaker information count more than
silence or noise — and because the attention is computed from the same
features it pools, it needs no extra labels. Mean and std are both kept
because they say different things: the mean is where the vocal tract sits,
the std is how much it moves.

**Why AAM-softmax.** Plain softmax maximises `cos(theta_y)`. AAM-softmax
maximises `cos(theta_y + m)` with `m = 0.2` and temperature `s = 30` — it
asks the embedding to sit at least `m` radians *past* its own class centre.
That is a strictly harder target, and the effect is to force each speaker
into a tight cone and push the cones apart, which is what makes the vector
usable as a distance. The head is discarded at inference; only the 192-d
embedding is kept.

**Why speed perturbation.** 251 speakers x ~114 utterances is small data,
and a ~3M-parameter model will memorise it. Resampling each training crop by
0.9x / 1.0x / 1.1x is the standard cheap fix. It is implemented by taking
`round(crop * factor)` source samples and interpolating them back to exactly
`crop` samples — which is what "speak 10% faster" means — so every item in a
batch keeps an identical length and no masking is needed. `--no-speed-perturb`
turns it off for the A/B.

## Model

Defaults (`--arch ecapa --channels 256 --mfa-dim 1536 --emb-dim 192`) are
**2,939,616 parameters**; `--arch xvector` is **4,454,868** (its pooled
1500x2 = 3000-wide first linear dominates). Both fit a 24 GB RTX 3090 with
enormous headroom — the constraint here is data and time, not memory.

Knobs worth knowing:

| flag | default | effect |
|---|---|---|
| `--arch` | `ecapa` | `ecapa` (2020) vs `xvector` (2015/2018) — the documented A/B. Measured: x-vector wins the val EER and loses the held-out-speaker EER — see "Verified runs" |
| `--channels` | `256` | Hidden width, **shared by both architectures** so the A/B is controlled. 512 is ECAPA's published config and ~4x the compute; for `xvector` 512 is the canonical TDNN width |
| `--emb-dim` | `192` | embedding width, shared by both archs so the A/B is controlled |
| `--no-speed-perturb` | off | the augmentation A/B |
| `--crop-seconds` | `2.0` | must match between trainer and evaluator |

## Data

[LibriSpeech](https://www.openslr.org/12) — 292,367 utterances of 16 kHz
read English speech from LibriVox audiobooks. The default build is
`train.clean.100`: **28,539 utterances / 251 speakers / 100.59 h**, the scope
a single 3090 trains a speaker encoder on in minutes. `--splits all`
builds the full ~965 h (~110 GB of int16) for the ASR pipeline's corpus.

`build_librispeech_dataset.py` verifies each split against its **canonical
LibriSpeech size** and refuses to build on a partial extraction — the same
guardrail as `build_ljspeech_dataset.py`'s 13,100-wav check.

### The split protocol, and the trap it avoids

The index carries a **three-way** `split` array, not a boolean:

```
0 = train    utterances of speakers the classifier head sees
1 = val      held-out *utterances* of those same speakers   (closed-set)
2 = unseen   held-out *speakers*, absent from the head      (open-set)
```

This is three-way for a specific reason. **LibriSpeech is partitioned by
speaker: `train.clean.100`'s 251 speakers have zero overlap with
`test.clean` and `dev.clean`** (40 speakers each, themselves disjoint). So a
251-way classifier *cannot* be evaluated on test-clean at all — the held-out
set has to come from inside the training split. Getting this wrong is easy
and quiet: you would report accuracy on speakers the head has no output for.

### Why ffmpeg

The parquet `audio` column holds raw **FLAC**. This repo hand-writes its
container parsers — `rvq-audio-codec` walks RIFF/WAVE chunk by chunk with
the stdlib `struct` module — but a pure-Python FLAC decoder is not viable at
this scale: FLAC's residual coding is Rice-coded and bit-serial, so decoding
57 GB through a Python loop is not slow, it is impossible. The precedent for
declining to hand-write a format is already here: `pre-training/exec_1.bat`
shells out to `poppler` for PDF → PNG. So this builder shells out to
`ffmpeg` for the one-time FLAC → PCM conversion and keeps every downstream
step hand-written.

`pyarrow` is the other dependency, for reading the parquet container itself
— the same category as the stdlib `pickle` the CIFAR pipelines parse, and
`fine-tuning/qwen25-3b-lora` already depends on it for CNN/DailyMail.

**The decode is batched.** One ffmpeg process per utterance would be ~28,500
spawns. Instead up to `--decode-batch` utterances go to a scratch folder,
are concatenated through ffmpeg's concat demuxer, and are decoded by a
*single* process into one continuous PCM stream. That stream is then sliced
by the per-utterance sample counts read out of each FLAC's own STREAMINFO
header — so the split is not guessed, and the decoded byte count is checked
against the sum of those headers before anything reaches the index.

Storage is a memmapped `data/librispeech_pcm16.i16` plus a small
`data/librispeech_index.npz`, not an `.npz` of samples: one split is 11.59 GB
as int16 and the full corpus is ~110 GB. Same contract as
`rvq-audio-codec`'s `ljspeech_audio.i16`.

## Commands

```sh
uv run --directory training/librispeech-speaker-id python build_librispeech_dataset.py --data-dir "C:\path\to\librispeech_asr" --splits train.clean.100 --output-dir data
uv run --directory training/librispeech-speaker-id python -u train_speaker.py --data-dir data --arch ecapa --num-epochs 30 --batch-size 128 --output-dir runs/speaker_ecapa
uv run --directory training/librispeech-speaker-id python -u evaluate_speaker.py --data-dir data --checkpoint-path runs/speaker_ecapa/speaker_best.pt --output-dir runs/speaker_ecapa
```

`python -u` is worth keeping: without it Python block-buffers stdout when
redirected and a long run shows nothing until it finishes.

One-time environment bootstrap (creates `.venv`, installs the CUDA torch
wheel, checks `torch.cuda.is_available()`, and checks that `ffmpeg` is on
`PATH`):

```sh
training\librispeech-speaker-id\uv_setup.bat
```

Useful variations:

```sh
# the documented A/B: the 2015 TDNN backbone instead of the 2020 ECAPA blocks
... python -u train_speaker.py --arch xvector --output-dir runs/speaker_xvector

# what the speed perturbation is worth
... python -u train_speaker.py --no-speed-perturb --output-dir runs/no_speed_perturb

# the published ECAPA width (~4x the compute of the default)
... python -u train_speaker.py --channels 512 --output-dir runs/speaker_ecapa512
```

## How this is judged

**By the open-set EER on speakers the model never saw**, with the score
histogram and the embedding PCA next to it. `evaluate_speaker.py` writes:

| number | meaning |
|---|---|
| closed-set top-1 accuracy | 251-way identification on held-out utterances of *seen* speakers. Mildly optimistic — this split also selected the best checkpoint |
| **EER** | equal-error rate on **unseen** speakers: the threshold where false-accept = false-reject. The headline |
| minDCF (p=0.01) | NIST detection cost at the *best* threshold, target prior 1%. Reported because the EER weights both error directions equally and a deployment does not |
| 1-NN accuracy | leave-one-out nearest-neighbour over unseen utterances — identification with **no classifier head at all**, so it isolates the embedding from the linear layer |
| mean cosine, same vs different | the raw separation the EER is derived from |

Plus `score_histogram.png` (the two cosine distributions with the EER
threshold marked) and `embedding_pca.png` (2-D PCA of the embeddings, one
colour per held-out speaker) — both from a hand-written stdlib `zlib` PNG
encoder, and the PCA is a numpy SVD, so there is no matplotlib and no
sklearn.

There is deliberately **no pretrained speaker-verification score** — no
`pyannote` embedding, no VoxCeleb-trained ResNet to compare EER against.
Same rule that keeps FID out of `training/flow-matching-mnist`, LPIPS out of
the 3DGS pipeline on the `gaussian-splatting` branch and ViSQOL out of
`training/rvq-audio-codec`.

**The honest caveat on the closed-set number** is written into
`eval_metrics.txt` itself: that split selects the checkpoint, so the number
is optimistic. The clean fix is a fourth held-out *utterance* split that the
trainer never sees at all — the builder does not currently write one, so
treat the closed-set accuracy as a sanity check and the open-set EER as the
result. (Rebuilding at a different `--seed` is not a substitute: a different
seed changes which utterances land in val, but not which speakers, so it
does not make the number independent of checkpoint selection.)

## Verified runs

<!-- filled in from real runs on the repo owner's RTX 3090; no invented numbers -->

**Build** — `--splits train.clean.100` decoded all **28,539 utterances,
5,794,034,668 samples, 100.59 h** at 16 kHz through the batched ffmpeg path,
with every shard's utterance count checked against the canonical 28,539 and
every batch's decoded byte count checked against the sum of its FLAC
STREAMINFO headers. **11.59 GB** int16 memmap + a 47.8 MB index. Shortest
utterance 1.41 s, longest 24.52 s, mean 12.69 s — nothing is dropped or
padded away by the 2 s crop. Speakers: **251 total, 231 seen by the head, 20
held out entirely**. Split **24,955 train / 1,313 val / 2,271 unseen**.

**Models** — **2,939,616** params for `--arch ecapa`; **2,589,140** for
`--arch xvector` at the same `--channels 256` width (plus 44,352 in the AAM
head either way, discarded at inference). `--channels 512` restores the
literal 512-wide TDNN at **4,454,868**.

**Both 30-epoch runs**, same data, same crop, same augmentation, same seed —
identical command except `--arch`:

| | `--arch ecapa` | `--arch xvector` |
|---|---|---|
| parameters | 2,939,616 | 2,589,140 |
| s/epoch (batch 128, bf16) | 13.7 | **10.4** |
| 30-epoch wall time | **7.0 min** (423 s) | **5.3 min** (319 s) |
| best val EER (seen speakers) | 0.0162 | **0.0095** |
| closed-set top-1 (val) | **0.9962** | 0.9939 |
| **open-set EER (unseen speakers)** | **0.0725** | 0.0989 |
| minDCF (p_target = 0.01) | **0.5292** | 0.7933 |
| 1-NN accuracy (no head) | **0.9930** | 0.9687 |
| mean cosine, same / different | 0.4330 / 0.0007 | 0.4100 / 0.0058 |

**Two findings worth keeping, both of which went against the expectation.**

**1. The 2015 backbone beat the 2020 one on the metric that was used to pick
the checkpoint — and lost on the one that matters.** x-vector posted a
better val EER (0.0095 against 0.0162) *and* trained faster, so a pipeline
that selected and reported on val alone would have concluded that ECAPA is
not worth its extra cost. The unseen-speaker numbers reverse it: ECAPA's
open-set EER is **0.0725 against x-vector's 0.0989**, and its 1-NN accuracy
without any classifier head is 0.9930 against 0.9687. x-vector is fitting
the 231 training speakers more tightly (better on seen, worse on unseen);
squeeze-excitation and multi-layer aggregation are buying a more
*transferable* embedding rather than a better-fitting one. This is the
entire argument for the three-way split, measured rather than asserted — and
it is exactly the kind of finding the `--arch` flag exists to produce. It
also means the best-checkpoint criterion (`val` EER) is the wrong selection
signal here; on this evidence the checkpoint should be chosen on held-out
*speakers*, which is what a follow-up rung should implement.

**2. The in-training number is roughly 4.5x better than the real one.** On
the epoch-25 ECAPA checkpoint, val EER was 0.0162 and open-set EER was
0.0725; the same gap holds for x-vector (0.0095 -> 0.0989, ~10x). A pipeline
that reported the in-training number — or that evaluated a 251-way
classifier on `test.clean`, where the speakers are not in the head at all —
would have quoted a figure five to ten times better than what the embedding
actually delivers to a new person. The embeddings are cleanly separated
(same-speaker mean cosine ~0.42 against ~0.00 for different speakers,
essentially orthogonal), but the tails overlap and the tails are what EER
measures. The high minDCF at a 1% target prior says the same from the
deployment side: at a realistic operating point this is a useful encoder,
not a security-grade one.

**Timing.** Both runs finished in single-digit minutes, well inside this
file's earlier 30–90 min estimate: the model is small and convolution is
linear in frames. The cosine schedule had flattened but not fully converged
at epoch 30 (`val_eer` was still drifting in the last five epochs for both
architectures), so these are "a working encoder in one sitting" numbers, not
budget-exhausted ones.

## Relation to the rest of the repo

The sibling of `training/rvq-audio-codec`, from the opposite direction: that
one reconstructs a waveform and knows nothing about who is speaking; this
one discards the waveform and keeps only a 192-d identity. Together they are
the two halves of the audio stack — tokens and identity — and the natural
join is speaker-conditioned codec training, which is what would make
`rvq-audio-codec` multi-speaker.

It is also the warm-up rung for the planned CTC-ASR pipeline: same corpus
builder, same memmap contract, same log-mel front-end, same variable-length
batching. If this works, the ASR pipeline's data path is already proven; if
it does not, it failed in an hour rather than three weeks.
