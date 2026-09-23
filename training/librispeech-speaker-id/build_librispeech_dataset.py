"""
Turn LibriSpeech's parquet shards into a memory-mappable int16 corpus plus
an index, ready for speaker-embedding training.

LibriSpeech is 292,367 utterances of 16 kHz read English speech (the
canonical split counts, verified against the actual files), derived from
LibriVox audiobooks. This builder defaults to `train.clean.100` - 28,539
utterances / 251 speakers / ~97 h - which is the scope a single RTX 3090 can
train a speaker encoder on in about an hour. `--splits all` builds every
split (~965 h, ~110 GB of int16) if you want the ASR pipeline's corpus too.

Three things are done by hand here that a library would normally hide:

  1. The storage layout. 97 h of int16 is 11.2 GB and the full corpus is
     ~110 GB, so this does *not* write an .npz the way the MNIST/CIFAR/IMDB
     builders in the sibling pipelines do. Every utterance is concatenated
     into one raw little-endian int16 file that train_speaker.py opens with
     np.memmap, next to a small .npz index of offsets/lengths/speaker ids.
     Crops are converted to float on the fly, one batch at a time - the same
     contract as training/rvq-audio-codec's ljspeech_audio.i16.

  2. The split protocol. Speaker ID has two different questions and they
     need two different held-out sets, so the index carries a three-way
     `split` array rather than a boolean:
         0 = train        utterances of speakers the classifier head sees
         1 = val          held-out *utterances* of those same speakers
         2 = unseen       held-out *speakers*, absent from the head entirely
     Split 1 answers "can it tell these 251 people apart" (closed-set
     identification, accuracy). Split 2 answers "does the embedding
     generalise to someone it never trained on" (open-set verification,
     EER) - the harder and more meaningful question, and the reason
     evaluate_speaker.py reports both.

     This matters more than it looks. LibriSpeech is partitioned by speaker:
     train.clean.100's 251 speakers have **zero** overlap with test.clean
     and dev.clean (40 speakers each), so a 251-way classifier *cannot* be
     evaluated on test-clean at all. The held-out set has to come from
     inside train.clean.100.

  3. The utterance count is verified against the canonical LibriSpeech split
     sizes, so a partial or re-sharded download fails loudly here instead of
     silently training on half a corpus - the same guardrail as
     build_ljspeech_dataset.py's 13,100-wav check and build_imdb_dataset.py's
     12,500-file check.

Why ffmpeg
----------
The parquet `audio` column holds raw **FLAC**. This repo hand-writes its
container parsers (rvq-audio-codec walks RIFF/WAVE chunk by chunk with the
stdlib struct module), but a pure-Python FLAC decoder is not viable at this
scale: FLAC's residual coding is Rice-coded and bit-serial, so decoding
57 GB through a Python loop is not a slow thing, it is an impossible thing.
The precedent for declining to hand-write a format is already in this repo -
pre-training/exec_1.bat shells out to `poppler` for PDF -> PNG. So this
builder shells out to `ffmpeg` for the one-time FLAC -> PCM conversion and
keeps everything downstream (the training front-end, the DSP, the metrics)
hand-written.

The decode is batched deliberately. One ffmpeg process per utterance would
be ~28,500 process spawns for train.clean.100 alone; instead up to
--decode-batch utterances are written to a scratch folder, concatenated
through ffmpeg's concat demuxer, and decoded by a *single* process into one
continuous PCM stream. That stream is then sliced deterministically by the
per-utterance sample counts read out of each FLAC's own STREAMINFO header -
so the split is not guessed, and the decoded byte count is checked against
the sum of those headers before anything is written to the index.

Usage:
    uv run --directory training/librispeech-speaker-id python build_librispeech_dataset.py \
        --data-dir "C:\\path\\to\\librispeech_asr" \
        --splits train.clean.100 \
        --output-dir data
"""

import argparse
import os
import shutil
import subprocess
import tempfile

import numpy as np
import pyarrow.parquet as pq

# The canonical LibriSpeech split sizes. Verified against this drop: every
# count matched exactly. A mismatch means a partial extraction, a re-shard,
# or the wrong split name - all of which would train on a different corpus
# than the README claims.
SPLIT_UTTERANCE_COUNTS = {
    "train.clean.100": 28539,
    "train.clean.360": 104014,
    "train.other.500": 148688,
    "validation.clean": 2703,
    "validation.other": 2864,
    "test.clean": 2620,
    "test.other": 2939,
}

# Every LibriSpeech utterance in this drop is 16 kHz mono, confirmed by
# reading the FLAC STREAMINFO headers rather than assumed. The builder
# refuses anything else: it writes no resampler, the same stance
# training/rvq-audio-codec takes with LJSpeech's native 22,050 Hz.
EXPECTED_SAMPLE_RATE = 16000

# Columns carried into the index. `text` is unused by the speaker pipeline
# but is kept so the same index can feed a future CTC-ASR pipeline without a
# rebuild - nothing here reads it, so it costs one npz field.
INDEX_COLUMNS = ["audio", "speaker_id", "chapter_id", "id", "text", "file"]


def resolve_corpus_dir(data_dir):
    """Find the folder that holds the per-split subfolders.

    The HuggingFace drop nests them under an `all/` folder
    (<data-dir>/all/train.clean.100/*.parquet). Accept either that or a
    folder whose children are the splits directly - the same tolerance
    build_ljspeech_dataset.py has for a nested LJSpeech-1.1/."""
    candidates = [
        data_dir,
        os.path.join(data_dir, "all"),
        os.path.join(data_dir, "librispeech_asr"),
        os.path.join(data_dir, "librispeech_asr", "all"),
    ]
    for candidate in candidates:
        if not os.path.isdir(candidate):
            continue
        if any(os.path.isdir(os.path.join(candidate, s))
               for s in SPLIT_UTTERANCE_COUNTS):
            return candidate
    raise FileNotFoundError(
        f"Could not find LibriSpeech splits under {data_dir} (looked "
        f"directly and under all/, librispeech_asr/, librispeech_asr/all/). "
        f"Expected subfolders named e.g. train.clean.100/ holding *.parquet."
    )


def read_flac_stream_info(blob):
    """Return (sample_rate, total_samples) from a FLAC blob's STREAMINFO.

    FLAC layout: b"fLaC" then a chain of metadata blocks, each a 1-byte
    header (top bit = last-block flag, low 7 bits = type) + 3-byte big-endian
    length. STREAMINFO is type 0 and is mandatory and first. Its 34-byte
    payload packs, after 16 bits of block size and 16 of frame size:
        20 bits sample rate | 3 bits channels-1 | 5 bits bps-1 | 36 bits total samples

    Reading two integers out of a header is not a FLAC decoder, and it is
    what makes the batched ffmpeg decode safe: the per-utterance sample
    counts are asserted against ffmpeg's output rather than trusted.
    """
    if blob[:4] != b"fLaC":
        raise ValueError(f"not a FLAC stream (magic {blob[:4]!r})")
    offset = 4
    while True:
        if offset + 4 > len(blob):
            raise ValueError("ran out of metadata blocks before STREAMINFO")
        header = blob[offset]
        is_last = header >> 7
        block_type = header & 0x7F
        length = int.from_bytes(blob[offset + 1:offset + 4], "big")
        offset += 4
        if block_type == 0:
            payload = blob[offset:offset + length]
            sample_rate = (int.from_bytes(payload[10:13], "big") >> 4) & 0xFFFFF
            total_samples = int.from_bytes(payload[13:18], "big") & 0xFFFFFFFFF
            return sample_rate, total_samples
        offset += length
        if is_last:
            raise ValueError("no STREAMINFO block in FLAC stream")


def decode_flac_batch(blobs, ffmpeg_bin, scratch_dir, expected_rate,
                      output_handle):
    """Decode a batch of FLAC blobs to raw little-endian int16 PCM, appending
    to output_handle. Returns the list of per-utterance sample counts.

    One ffmpeg process for the whole batch: the blobs are written to a
    scratch folder, a concat-demuxer list points at them in order, and
    ffmpeg's decoded output is split by the STREAMINFO sample counts. The
    concat demuxer concatenates at the container level, so the result is the
    same PCM stream as decoding each file separately.
    """
    rates, sample_counts = [], []
    for i, blob in enumerate(blobs):
        rate, total = read_flac_stream_info(blob)
        if rate != expected_rate:
            raise ValueError(
                f"utterance {i} in this batch is {rate} Hz, expected "
                f"{expected_rate} Hz. This builder writes no resampler - see "
                f"the module docstring."
            )
        rates.append(rate)
        sample_counts.append(total)
        with open(os.path.join(scratch_dir, f"u{i:06d}.flac"), "wb") as f:
            f.write(blob)

    list_path = os.path.join(scratch_dir, "concat.txt")
    with open(list_path, "w", encoding="utf-8") as f:
        for i in range(len(blobs)):
            # Forward slashes keep ffmpeg's concat parser happy on Windows;
            # -safe 0 below allows the absolute paths.
            path = os.path.join(scratch_dir, f"u{i:06d}.flac").replace("\\", "/")
            f.write(f"file '{path}'\n")

    expected_samples = sum(sample_counts)
    expected_bytes = expected_samples * 2

    before = output_handle.tell()
    process = subprocess.run(
        [ffmpeg_bin, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
         "-i", list_path, "-f", "s16le", "-ac", "1", "-"],
        stdout=output_handle, stderr=subprocess.PIPE,
    )
    if process.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed (exit {process.returncode}) decoding a batch of "
            f"{len(blobs)} utterances: "
            f"{process.stderr.decode('utf-8', 'replace')[:500]}"
        )
    written = output_handle.tell() - before
    if written != expected_bytes:
        raise RuntimeError(
            f"ffmpeg decoded {written // 2:,} samples but the FLAC STREAMINFO "
            f"headers in this batch declare {expected_samples:,} "
            f"({len(blobs)} utterances). The per-utterance split would be "
            f"wrong from here on - refusing to write an index."
        )
    return sample_counts


def parse_splits(splits_arg, corpus_dir):
    if splits_arg.strip().lower() == "all":
        return [s for s in SPLIT_UTTERANCE_COUNTS
                if os.path.isdir(os.path.join(corpus_dir, s))]
    names = [s.strip() for s in splits_arg.split(",") if s.strip()]
    for name in names:
        if not os.path.isdir(os.path.join(corpus_dir, name)):
            raise FileNotFoundError(
                f"Split {name!r} not found under {corpus_dir}. Available: "
                f"{sorted(os.listdir(corpus_dir))}"
            )
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=r"C:\path\to\librispeech_asr",
                        help="Directory containing the LibriSpeech splits (an "
                             "all/ subfolder is also accepted).")
    parser.add_argument("--splits", default="train.clean.100",
                        help="Comma-separated split names, or 'all'. Defaults "
                             "to train.clean.100 (28,539 utterances / 251 "
                             "speakers / ~97 h), the scope this pipeline is "
                             "sized for.")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--ffmpeg-bin", default="ffmpeg",
                        help="The ffmpeg executable used for the one-time "
                             "FLAC -> PCM conversion (see the module "
                             "docstring's 'Why ffmpeg').")
    parser.add_argument("--decode-batch", type=int, default=2000,
                        help="Utterances per ffmpeg process. Bounds the "
                             "scratch disk (about 0.25 GB of FLAC per 1,000 "
                             "utterances) and the temp-file churn.")
    parser.add_argument("--scratch-dir", default=None,
                        help="Where the temporary FLAC files go. Defaults to "
                             "a subfolder of --output-dir, so the scratch "
                             "files land on the same drive as the corpus "
                             "being written.")
    parser.add_argument("--expected-utts", type=int, default=None,
                        help="Override the canonical utterance-count check "
                             "with this total. 0 disables it. By default each "
                             "known split is checked against its real size.")
    parser.add_argument("--max-utterances", type=int, default=0,
                        help="Stop after this many utterances (0 = all). For "
                             "smoke-testing the pipeline end to end without "
                             "decoding a whole split; it also disables the "
                             "canonical-count check, since the build is "
                             "deliberately partial.")
    parser.add_argument("--val-utterance-fraction", type=float, default=0.05,
                        help="Fraction of *seen-speaker* utterances held out "
                             "for validation (split 1). These belong to "
                             "speakers the classifier head still trains on, "
                             "so they measure closed-set identification.")
    parser.add_argument("--held-out-speakers", type=int, default=20,
                        help="Number of speakers removed from training "
                             "entirely (split 2), used for open-set "
                             "verification EER. 0 disables the unseen-speaker "
                             "split.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    corpus_dir = resolve_corpus_dir(args.data_dir)
    splits = parse_splits(args.splits, corpus_dir)
    print(f"Corpus at {corpus_dir}")
    print(f"Splits: {', '.join(splits)}")

    shards = []
    for split in splits:
        split_dir = os.path.join(corpus_dir, split)
        files = sorted(f for f in os.listdir(split_dir)
                       if f.endswith(".parquet"))
        if not files:
            raise FileNotFoundError(f"No *.parquet files under {split_dir}")
        shards.append((split, split_dir, files))

    for split, split_dir, files in shards:
        rows = sum(pq.ParquetFile(os.path.join(split_dir, f)).metadata.num_rows
                   for f in files)
        expected = SPLIT_UTTERANCE_COUNTS.get(split)
        print(f"  {split:<18} {len(files):3d} shards  {rows:8,} utterances"
              + (f"  (canonical: {expected:,})" if expected else ""))
        if (expected is not None and rows != expected
                and args.expected_utts is None
                and not args.max_utterances):
            raise RuntimeError(
                f"Split {split} holds {rows:,} utterances but the canonical "
                f"LibriSpeech size is {expected:,}. A partial extraction or a "
                f"re-shard would train on a different corpus than the README "
                f"describes - refusing to build. Pass --expected-utts 0 to "
                f"skip this check deliberately."
            )

    os.makedirs(args.output_dir, exist_ok=True)
    audio_path = os.path.join(args.output_dir, "librispeech_pcm16.i16")
    index_path = os.path.join(args.output_dir, "librispeech_index.npz")
    scratch_root = args.scratch_dir or os.path.join(args.output_dir, "_scratch_flac")
    os.makedirs(scratch_root, exist_ok=True)

    offsets, lengths, speaker_ids, chapter_ids = [], [], [], []
    utterance_ids, texts, corpus_splits = [], [], []
    cursor = 0
    total_rows = 0

    print()
    stop_early = False
    with open(audio_path, "wb") as out:
        for split, split_dir, files in shards:
            split_start = total_rows
            for shard in files:
                parquet = pq.ParquetFile(os.path.join(split_dir, shard))
                for batch in parquet.iter_batches(batch_size=args.decode_batch,
                                                  columns=INDEX_COLUMNS):
                    rows = batch.to_pylist()
                    if not rows:
                        continue
                    if args.max_utterances:
                        remaining = args.max_utterances - total_rows
                        if remaining <= 0:
                            stop_early = True
                            break
                        rows = rows[:remaining]
                    scratch_dir = tempfile.mkdtemp(prefix="batch_",
                                                   dir=scratch_root)
                    try:
                        sample_counts = decode_flac_batch(
                            [r["audio"]["bytes"] for r in rows],
                            args.ffmpeg_bin, scratch_dir, EXPECTED_SAMPLE_RATE,
                            out,
                        )
                    finally:
                        shutil.rmtree(scratch_dir, ignore_errors=True)

                    for row, count in zip(rows, sample_counts):
                        offsets.append(cursor)
                        lengths.append(count)
                        cursor += count
                        speaker_ids.append(row["speaker_id"])
                        chapter_ids.append(row["chapter_id"])
                        utterance_ids.append(row["id"])
                        texts.append(row["text"])
                        corpus_splits.append(split)
                    total_rows += len(rows)

                    print(f"  {split}: {total_rows - split_start:,} utterances "
                          f"({cursor / EXPECTED_SAMPLE_RATE / 3600.0:.2f} h), "
                          f"last shard {shard}")
                if stop_early:
                    break
            if stop_early:
                break

    if total_rows == 0:
        raise RuntimeError("No utterances decoded - nothing to write.")

    if stop_early:
        print(f"\n--max-utterances {args.max_utterances:,} reached after "
              f"{total_rows:,} utterances (deliberately partial build).")

    if args.expected_utts is not None and args.expected_utts > 0:
        if total_rows != args.expected_utts:
            raise RuntimeError(
                f"Decoded {total_rows:,} utterances, expected "
                f"{args.expected_utts:,}."
            )

    offsets = np.asarray(offsets, dtype=np.int64)
    lengths = np.asarray(lengths, dtype=np.int64)
    speaker_ids = np.asarray(speaker_ids, dtype=np.int64)
    chapter_ids = np.asarray(chapter_ids, dtype=np.int64)

    # --- three-way split: train / held-out utterances / held-out speakers ---
    rng = np.random.default_rng(args.seed)
    unique_speakers = np.unique(speaker_ids)
    if args.held_out_speakers >= unique_speakers.size:
        raise ValueError(
            f"--held-out-speakers {args.held_out_speakers} would leave no "
            f"speakers for the classifier head ({unique_speakers.size} total)."
        )
    shuffled = rng.permutation(unique_speakers)
    if args.held_out_speakers > 0:
        unseen = np.sort(shuffled[:args.held_out_speakers])
    else:
        unseen = np.zeros(0, dtype=np.int64)
    unseen_set = set(int(s) for s in unseen)

    split = np.zeros(total_rows, dtype=np.int64)          # 0 = train
    seen_mask = np.array([int(s) not in unseen_set for s in speaker_ids])
    seen_idx = np.where(seen_mask)[0]
    n_val = int(seen_idx.size * args.val_utterance_fraction)
    split[seen_idx[rng.permutation(seen_idx.size)[:n_val]]] = 1
    split[~seen_mask] = 2

    n_train = int((split == 0).sum())
    n_val = int((split == 1).sum())
    n_unseen = int((split == 2).sum())
    if args.held_out_speakers > 0 and n_unseen < 2:
        raise RuntimeError(
            f"Only {n_unseen} utterances belong to the held-out speakers; at "
            f"least 2 are needed to build verification trials."
        )

    np.savez(
        index_path,
        offsets=offsets,
        lengths=lengths,
        split=split,
        speaker_ids=speaker_ids,
        chapter_ids=chapter_ids,
        # Coerced to plain str: a None anywhere in these columns would make
        # numpy fall back to an object array, which np.load then refuses
        # without allow_pickle - and the index should never need pickle.
        utterance_ids=np.array([str(u) for u in utterance_ids]),
        texts=np.array([str(t) for t in texts]),
        corpus_splits=np.array([str(c) for c in corpus_splits]),
        sample_rate=np.int64(EXPECTED_SAMPLE_RATE),
        held_out_speakers=unseen,
    )

    total_hours = cursor / EXPECTED_SAMPLE_RATE / 3600.0
    seen_speakers = unique_speakers.size - int(unseen.size)
    print()
    print(f"{total_rows:,} utterances, {cursor:,} samples, "
          f"{total_hours:.2f} h at {EXPECTED_SAMPLE_RATE} Hz")
    print(f"Speakers: {unique_speakers.size} total, {seen_speakers} seen by the "
          f"classifier head, {int(unseen.size)} held out entirely")
    print(f"Split: {n_train:,} train / {n_val:,} val (held-out utterances of "
          f"seen speakers) / {n_unseen:,} unseen (held-out speakers)")
    print(f"Shortest utterance: {lengths.min() / EXPECTED_SAMPLE_RATE:.2f} s  "
          f"Longest: {lengths.max() / EXPECTED_SAMPLE_RATE:.2f} s  "
          f"Mean: {lengths.mean() / EXPECTED_SAMPLE_RATE:.2f} s")
    print(f"Saved {audio_path} ({cursor * 2 / 1e9:.2f} GB int16)")
    print(f"Saved {index_path}")


if __name__ == "__main__":
    main()
