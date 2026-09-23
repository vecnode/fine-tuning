"""
Turn the raw TinyStories text files into a memory-mappable token corpus plus
an index, ready for from-scratch language-model training.

TinyStories (Ronen Eldan / Yuanzhi Li,
https://huggingface.co/datasets/roneneldan/TinyStories) is a synthetic corpus
of very short English stories written with a restricted vocabulary, built so a
small model can learn grammatical, coherent English at all. Four files ship in
the drop: a v1 and a v2 ("GPT-4 only") variant, each with a train and a valid
split. Stories are separated by the literal 13-byte token `<|endoftext|>`,
which sits on its own line.

Three things are done by hand here that a library would normally hide:

  1. The tokenizer. There is deliberately no pretrained tokenizer anywhere in
     this pipeline - no `tokenizers`, no `transformers`, no SentencePiece, no
     `tiktoken` BPE file. The tokenizer here is the **byte-level identity**:
     token id == byte value, vocabulary exactly the 256 possible byte values.
     That is the simplest defensible choice and it has one property worth
     stating out loud: one token is one byte, so the model's cross-entropy in
     nats/token *is* its cross-entropy in nats/byte, and bits-per-byte is
     exactly `loss / ln(2)` - no averaging correction, no fertility factor, no
     "tokens per word" fudge. A BPE would compress better per token but would
     make the bits-per-byte conversion depend on a learned merge table this
     repo would then also have to hand-write and justify.

     The `<|endoftext|>` separators are left in the stream as their literal 13
     bytes rather than folded into a 257th "document boundary" id, precisely so
     the vocabulary really is 256 and the bits-per-byte identity above holds
     without an exception. They cost ~1.4% of tokens (13 bytes out of a ~900
     byte mean story) and they are what teaches the model to end a story.

  2. The storage layout. v1's train file is 1.92 GB of text; as uint16 token
     ids that is 3.89 GB, and v2's is ~4.5 GB. So this does *not* write an
     `.npz` of the token stream the way the MNIST/CIFAR/IMDB builders in the
     sibling pipelines write their (small) arrays. Every byte is expanded into
     one little-endian uint16 and written to a single raw
     `data/tinystories_train.u16` that the trainer opens with `np.memmap`,
     next to a small `data/tinystories_index.npz` of per-story
     offsets/lengths/split plus the vocabulary. Windows are gathered one batch
     at a time. Same contract as `training/rvq-audio-codec`'s
     `ljspeech_audio.i16` + `ljspeech_index.npz` and
     `training/librispeech-speaker-id`'s `librispeech_audio.i16`.

     Train and valid stories live in the *same* memmap (the valid region
     follows the train region, separated by one real `<|endoftext|>` so the
     last train story and the first valid story do not run together); `split`
     in the index says which is which. One mmap to open, one index to read.

  3. The story count is verified against the canonical TinyStories counts
     *before* anything is written, and the build refuses to run on a mismatch
     - the same guardrail as `build_ljspeech_dataset.py`'s 13,100-wav check,
     `build_imdb_dataset.py`'s 12,500-file check and
     `build_librispeech_dataset.py`'s per-split counts. A truncated download
     would otherwise silently produce a smaller corpus with a plausible-looking
     index. The byte size of each file is asserted too.

What exactly is being checked, and why it is a separator count
-------------------------------------------------------------
The published counts for this corpus (2,119,718 / 21,989 for v1,
2,717,699 / 27,630 for v2) are **`<|endoftext|>` counts**, and this builder was
written the wrong way round first and the guardrail caught it: assuming
`stories = separators + 1` (separators cleanly between stories, none leading or
trailing) predicted 2,119,719 for v1 train against the canonical 2,119,718, and
the build refused to run. That is the guardrail doing its job - the fix is to
assert the quantity that is actually verifiable and matches, not to relax the
tolerance until the number agrees.

Measured on this drop (reproduce it with `--expected-separators 0`, which skips
only the count/size assertions):

    file                                 bytes        separators   spans
    TinyStories-train.txt                1,924,281,556   2,119,718  2,119,719
    TinyStories-valid.txt                   19,447,282      21,989     21,990
    TinyStoriesV2-GPT4-train.txt         2,227,753,162   (not scanned this pass)
    TinyStoriesV2-GPT4-valid.txt            22,502,601   (not scanned this pass)

The v1 rows are measured; the v2 counts are the canonical numbers the builder
asserts against and have **not** been verified here, so treat a v2 build as
untested until it is run.

Both canonical numbers are the separator counts exactly. The span count is one
higher because neither file opens nor closes with a separator - the first story
starts at byte 0 and the last one ends at EOF - and that structural fact is
asserted during the scan rather than assumed, so a file that gained a leading or
trailing separator would fail the *structure* check instead of quietly shifting
every offset.

Not every span is a story. A run of consecutive separators produces an empty
span; v1 train has **230** of them and v1 valid has none, so the usable story
counts are 2,119,489 and 21,990. Empty spans are dropped from the index rather
than left in as degenerate zero-length samples.

The byte sizes are asserted too - a truncated download is the failure this whole
section exists to catch, and a size check catches it even before the count does.

Usage:
    uv run --directory training/mamba2-tinystories python build_tinystories_dataset.py \
        --data-dir "E:\\datasets\\TinyStories" \
        --version v1 \
        --output-dir data
"""

import argparse
import array
import os

import numpy as np

# The literal document separator, on its own line in the source files.
SEPARATOR = b"<|endoftext|>"

# The canonical `<|endoftext|>` counts, from
# https://huggingface.co/datasets/roneneldan/TinyStories. These are separator
# counts, not non-empty-story counts - see the module docstring's "What exactly
# is being checked" section, which records how the two were told apart (by the
# guardrail firing on this drop). Verified exactly for v1 here; v2 is asserted
# but was not scanned in this pass.
CANONICAL_SEPARATOR_COUNTS = {
    "v1": {"train": 2_119_718, "valid": 21_989},
    "v2": {"train": 2_717_699, "valid": 27_630},
}

# Exact byte sizes of the canonical files, as an independent check on the same
# download. Also from this drop.
CANONICAL_BYTE_SIZES = {
    "v1": {"train": 1_924_281_556, "valid": 19_447_282},
    "v2": {"train": 2_227_753_162, "valid": 22_502_601},
}

SPLIT_FILES = {
    "v1": {
        "train": "TinyStories-train.txt",
        "valid": "TinyStories-valid.txt",
    },
    "v2": {
        "train": "TinyStoriesV2-GPT4-train.txt",
        "valid": "TinyStoriesV2-GPT4-valid.txt",
    },
}

# Vocabulary: exactly the 256 byte values, id == byte. See the module docstring.
VOCAB_SIZE = 256

# Streaming read size for the scan pass. 64 MiB keeps the carry-over logic
# cheap and the resident footprint small.
CHUNK_BYTES = 1 << 26


def scan_stories(path, chunk_bytes=CHUNK_BYTES):
    """One streaming pass over `path`, returning everything the index needs.

    Returns a dict with:
        n_bytes          total file size
        sep_positions    byte offset of each `<|endoftext|>` occurrence
        story_starts     byte offset of the first byte after each separator's
                         trailing newline(s)
        starts_with_sep  whether the file opens with a separator
        ends_with_sep    whether only whitespace follows the last separator

    The file is never held in memory: it is read in `chunk_bytes` chunks and a
    12-byte carry from the previous chunk is prepended so a separator straddling
    a chunk boundary is still found, and found exactly once (the carry is
    shorter than the separator, so an occurrence wholly inside it is
    impossible).
    """
    sep_positions = array.array("q")
    story_starts = array.array("q")
    n_bytes = 0
    tail = b""
    skip_ws = False  # a separator's trailing newline ran past the chunk end

    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            n_bytes += len(chunk)
            buf = tail + chunk
            base = n_bytes - len(buf)  # absolute offset of buf[0]

            if skip_ws:
                k = 0
                while k < len(buf) and buf[k] in (10, 13):  # \n, \r
                    k += 1
                if k < len(buf):
                    story_starts.append(base + k)
                    skip_ws = False
                # else: this whole buffer is still the newline run; keep skipping

            pos = 0
            while True:
                i = buf.find(SEPARATOR, pos)
                if i < 0:
                    break
                sep_positions.append(base + i)
                j = i + len(SEPARATOR)
                while j < len(buf) and buf[j] in (10, 13):
                    j += 1
                if j < len(buf):
                    story_starts.append(base + j)
                else:
                    skip_ws = True
                pos = i + len(SEPARATOR)

            tail = buf[-(len(SEPARATOR) - 1):]

    with open(path, "rb") as f:
        head = f.read(len(SEPARATOR))
        starts_with_sep = head == SEPARATOR
        if n_bytes > len(SEPARATOR):
            f.seek(n_bytes - len(SEPARATOR))
            ends_with_sep = f.read(len(SEPARATOR)) == SEPARATOR
        else:
            ends_with_sep = False

    return {
        "n_bytes": n_bytes,
        "sep_positions": sep_positions,
        "story_starts": story_starts,
        "starts_with_sep": starts_with_sep,
        "ends_with_sep": ends_with_sep,
    }


def story_spans(scan):
    """Turn a scan into (starts, ends) int64 arrays, one entry per story.

    `starts[i]` is the offset of the story's first byte; `ends[i]` is the offset
    of the separator that terminates it (or EOF for a final unterminated
    story). The separator's own trailing newline is left as the story's last
    byte - it is the story's line terminator, and dropping it would cost a
    second pass over the file.

    The two lists are built independently and then checked against each other,
    so a file with an unexpected leading/trailing separator fails here instead
    of silently shifting every offset.
    """
    starts = [] if scan["starts_with_sep"] else [0]
    starts.extend(scan["story_starts"])
    ends = list(scan["sep_positions"])
    if not scan["ends_with_sep"]:
        ends.append(scan["n_bytes"])
    if len(starts) != len(ends):
        raise RuntimeError(
            f"Story boundary mismatch: {len(starts)} starts vs {len(ends)} ends. "
            f"The file does not have the expected shape (leading separator: "
            f"{scan['starts_with_sep']}, trailing separator: "
            f"{scan['ends_with_sep']}, {len(scan['sep_positions'])} separators)."
        )
    starts = np.asarray(starts, dtype=np.int64)
    ends = np.asarray(ends, dtype=np.int64)
    if np.any(ends < starts):
        raise RuntimeError("Found a story with a negative length - corrupt file?")
    return starts, ends


def check_canonical_split(version, split, scan, starts, expected_separators,
                          expected_bytes):
    """Refuse to build on a count/size mismatch. This is the guardrail: it runs
    on the *whole* file even when --max-stories truncates the output, so a
    smoke build cannot mask a bad download.

    Two independent facts are asserted, so a download has to be wrong twice to
    slip through: the exact byte size, and the exact `<|endoftext|>` count. The
    structural assumption the span count rests on (no leading separator, no
    trailing separator) is asserted too, because if it were violated the spans
    would silently shift rather than fail."""
    n_seps = len(scan["sep_positions"])
    n_spans = int(starts.shape[0])
    print(f"  {scan['n_bytes']:,} bytes, {n_seps:,} "
          f"'{SEPARATOR.decode()}' separators, {n_spans:,} spans "
          f"(starts_with_sep={scan['starts_with_sep']}, "
          f"ends_with_sep={scan['ends_with_sep']})")
    if expected_bytes and scan["n_bytes"] != expected_bytes:
        raise RuntimeError(
            f"{version}/{split}: expected {expected_bytes:,} bytes but found "
            f"{scan['n_bytes']:,}. A partial or truncated download would train "
            f"on a different corpus than the README claims - re-download "
            f"TinyStories (or pass --expected-separators 0 to skip this check "
            f"if you are deliberately pointing this at another corpus)."
        )
    if expected_separators and n_seps != expected_separators:
        raise RuntimeError(
            f"{version}/{split}: expected {expected_separators:,} "
            f"'{SEPARATOR.decode()}' separators but counted {n_seps:,}. Refusing "
            f"to build - a truncated download would silently produce a smaller "
            f"corpus with a plausible-looking index (pass --expected-separators "
            f"0 to skip this check if this is deliberately a different corpus)."
        )
    if expected_separators:
        print(f"  verified against the canonical count: {n_seps:,} separators "
              f"({n_spans:,} spans = separators + 1)")
    if not expected_separators or expected_separators == n_seps:
        if scan["starts_with_sep"] or scan["ends_with_sep"]:
            raise RuntimeError(
                f"{version}/{split}: the file opens and/or closes with a "
                f"separator (starts_with_sep={scan['starts_with_sep']}, "
                f"ends_with_sep={scan['ends_with_sep']}), so the span count is "
                f"not separators + 1 and every story offset past that point "
                f"would be wrong. This builder's span logic assumes neither."
            )
    return n_seps, n_spans


def write_text_as_u16(mm, cursor, path, n_bytes_to_copy, chunk_bytes=CHUNK_BYTES):
    """Stream `n_bytes_to_copy` bytes of `path` into the uint16 memmap at
    `cursor`, one chunk at a time. Byte value -> token id, so this is a
    widening cast and nothing else. Returns the new cursor."""
    remaining = n_bytes_to_copy
    with open(path, "rb") as f:
        while remaining > 0:
            take = min(remaining, chunk_bytes)
            raw = f.read(take)
            if len(raw) != take:
                raise RuntimeError(
                    f"{path}: wanted {take} bytes at offset "
                    f"{n_bytes_to_copy - remaining}, got {len(raw)} - the file "
                    f"changed underneath the build?"
                )
            ids = np.frombuffer(raw, dtype=np.uint8).astype("<u2")
            mm[cursor:cursor + ids.shape[0]] = ids
            cursor += ids.shape[0]
            remaining -= take
    return cursor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", default=r"E:\datasets\TinyStories",
        help="Directory holding the extracted TinyStories .txt files.",
    )
    parser.add_argument(
        "--version", choices=["v1", "v2"], default="v1",
        help="v1 = TinyStories-train.txt / -valid.txt, v2 = the "
             "TinyStoriesV2-GPT4-* variant.",
    )
    parser.add_argument("--output-dir", default="data")
    parser.add_argument(
        "--max-stories", type=int, default=0,
        help="Write only the first N train stories (0 = all). For smoke "
             "builds: the canonical count check still runs over the WHOLE "
             "file, only the output is truncated.",
    )
    parser.add_argument(
        "--max-val-stories", type=int, default=0,
        help="Write only the first N valid stories (0 = all).",
    )
    parser.add_argument(
        "--expected-separators", type=int, default=-1,
        help="Override the canonical '<|endoftext|>' count for both splits "
             "(-1 = use the built-in canonical count for --version). 0 disables "
             "the count, structure and byte-size checks, for pointing this at "
             "another corpus.",
    )
    args = parser.parse_args()

    files = SPLIT_FILES[args.version]
    counts = CANONICAL_SEPARATOR_COUNTS[args.version]
    sizes = CANONICAL_BYTE_SIZES[args.version]

    if args.expected_separators >= 0:
        counts = {"train": args.expected_separators,
                  "valid": args.expected_separators}
    if args.expected_separators == 0:
        sizes = {"train": 0, "valid": 0}

    os.makedirs(args.output_dir, exist_ok=True)
    corpus_path = os.path.join(args.output_dir, "tinystories_train.u16")
    index_path = os.path.join(args.output_dir, "tinystories_index.npz")

    # ---- pass 1: scan both splits, verify counts -------------------------
    scanned = {}
    for split in ("train", "valid"):
        path = os.path.join(args.data_dir, files[split])
        if not os.path.isfile(path):
            raise FileNotFoundError(f"missing {path}")
        print(f"Scanning {split}: {path}")
        scan = scan_stories(path)
        starts, ends = story_spans(scan)
        n_seps, n_spans = check_canonical_split(
            args.version, split, scan, starts, counts[split], sizes[split])
        n_empty = int((ends == starts).sum())
        print(f"  {n_spans - n_empty:,} non-empty stories "
              f"({n_empty:,} empty spans between consecutive separators)")
        scanned[split] = {"scan": scan, "starts": starts, "ends": ends}

    # ---- choose how much of each split to write ---------------------------
    # The cut is the offset of the separator that terminates the last kept
    # story, so the kept region is a prefix that ends exactly on a document
    # boundary and the boundary separator can be re-emitted verbatim.
    cuts = {}
    for split, cap in (("train", args.max_stories), ("valid", args.max_val_stories)):
        n_avail = int(scanned[split]["starts"].shape[0])
        n_keep = n_avail if cap <= 0 else min(cap, n_avail)
        if n_keep == n_avail and not scanned[split]["scan"]["ends_with_sep"]:
            cut = scanned[split]["scan"]["n_bytes"]     # whole file
        else:
            cut = int(scanned[split]["ends"][n_keep - 1])
        cuts[split] = (n_keep, cut)

    boundary = SEPARATOR + b"\n"
    total_tokens = (cuts["train"][1] + len(boundary) + cuts["valid"][1])
    print(f"\nKeeping the first {cuts['train'][0]:,} train + "
          f"{cuts['valid'][0]:,} valid spans "
          f"(empty spans are dropped from the index below)")
    print(f"Writing {total_tokens:,} tokens "
          f"({total_tokens * 2 / 1e9:.2f} GB as uint16) to {corpus_path}")

    # ---- pass 2: stream the tokens into the memmap ------------------------
    mm = np.memmap(corpus_path, dtype="<u2", mode="w+", shape=(total_tokens,))
    cursor = 0
    for split in ("train", "valid"):
        n_keep, cut = cuts[split]
        path = os.path.join(args.data_dir, files[split])
        before = cursor
        cursor = write_text_as_u16(mm, cursor, path, cut)
        print(f"  wrote {cursor - before:,} tokens for {split}")
        if split == "train":
            # A real separator between the two regions, so the last train story
            # and the first valid story cannot run together into one story.
            # Written exactly once, between them - not after each region.
            ids = np.frombuffer(boundary, dtype=np.uint8).astype("<u2")
            mm[cursor:cursor + ids.shape[0]] = ids
            cursor += ids.shape[0]
    assert cursor == total_tokens, f"{cursor} != {total_tokens}"
    mm.flush()
    del mm

    # ---- build the index --------------------------------------------------
    offsets = []
    lengths = []
    split_flags = []
    for split_name, flag in (("train", 0), ("valid", 1)):
        n_keep, _cut = cuts[split_name]
        starts = scanned[split_name]["starts"]
        ends = scanned[split_name]["ends"]
        base = 0 if split_name == "train" else cuts["train"][1] + len(boundary)
        seg_starts = starts[:n_keep] + base
        seg_lengths = ends[:n_keep] - starts[:n_keep]
        offsets.append(seg_starts)
        lengths.append(seg_lengths)
        split_flags.append(np.full(n_keep, flag, dtype=np.int64))

    offsets = np.concatenate(offsets).astype(np.int64)
    lengths = np.concatenate(lengths).astype(np.int64)
    split = np.concatenate(split_flags).astype(np.int64)

    # Any story the truncation produced with zero length is dropped rather than
    # left as a degenerate sample.
    keep = lengths > 0
    dropped = int((~keep).sum())
    offsets, lengths, split = offsets[keep], lengths[keep], split[keep]

    n_train = int((split == 0).sum())
    n_val = int((split == 1).sum())
    n_sep = {s: len(scanned[s]["scan"]["sep_positions"]) for s in ("train", "valid")}
    n_spans = {s: int(scanned[s]["starts"].shape[0]) for s in ("train", "valid")}
    n_empty = {s: int((scanned[s]["ends"] == scanned[s]["starts"]).sum())
               for s in ("train", "valid")}

    np.savez(
        index_path,
        offsets=offsets,
        lengths=lengths,
        split=split,
        vocab_size=np.int64(VOCAB_SIZE),
        vocab_bytes=np.arange(VOCAB_SIZE, dtype=np.uint8),
        separator_bytes=np.frombuffer(SEPARATOR, dtype=np.uint8),
        tokenizer=np.array("byte"),
        version=np.array(args.version),
        train_file=np.array(files["train"]),
        valid_file=np.array(files["valid"]),
        total_tokens=np.int64(total_tokens),
        # The count contract, stored so it can be audited from the index alone
        # without re-scanning a 2 GB text file. See the module docstring: the
        # canonical published counts are SEPARATOR counts, spans = separators+1
        # (neither file opens or closes with a separator), and story entries =
        # spans minus the empty spans produced by runs of consecutive
        # separators. Nothing else is dropped - there is no minimum-length
        # filter; the shortest entry here is a genuine 24-byte story.
        train_separators=np.int64(n_sep["train"]),
        valid_separators=np.int64(n_sep["valid"]),
        train_spans=np.int64(n_spans["train"]),
        valid_spans=np.int64(n_spans["valid"]),
        train_empty_spans=np.int64(n_empty["train"]),
        valid_empty_spans=np.int64(n_empty["valid"]),
        train_stories=np.int64(n_train),
        valid_stories=np.int64(n_val),
        empty_spans_dropped=np.int64(dropped),
    )

    print("\nCount accounting (the reproducibility contract)")
    print(f"  {files['train']:<28} {n_sep['train']:>11,} separators -> "
          f"{n_spans['train']:>11,} spans -> {n_empty['train']:>4,} empty "
          f"dropped -> {n_train:>11,} train stories")
    print(f"  {files['valid']:<28} {n_sep['valid']:>11,} separators -> "
          f"{n_spans['valid']:>11,} spans -> {n_empty['valid']:>4,} empty "
          f"dropped -> {n_val:>11,} valid stories")
    print(f"  index entries: {offsets.shape[0]:,} "
          f"({n_train:,} + {n_val:,})")
    if args.max_stories or args.max_val_stories:
        print(f"  NOTE: truncated by --max-stories/--max-val-stories, so fewer "
              f"stories were written than scanned; the canonical count checks "
              f"above always ran over the whole files.")

    print(f"\nTrain tokens: {int(lengths[split == 0].sum()):,}  "
          f"Val tokens: {int(lengths[split == 1].sum()):,}")
    print(f"Story length in bytes: mean {lengths.mean():.0f}  "
          f"min {lengths.min()}  max {lengths.max()}")
    print(f"Saved {corpus_path} ({total_tokens * 2 / 1e9:.2f} GB, "
          f"{total_tokens:,} uint16 tokens)")
    print(f"Saved {index_path}")
    print(f"Vocabulary: {VOCAB_SIZE} byte-level ids (id == byte value); "
          f"bits-per-byte is exactly loss/ln(2), and one token is one byte, so "
          f"bits-per-token and bits-per-byte are the same number.")


if __name__ == "__main__":
    main()
