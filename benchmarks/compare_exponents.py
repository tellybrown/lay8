"""Estimate archive payload sizes from a uniform sample of full BF16 frames."""

import argparse
import json
import struct
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np


BLOCK = 2**20


def sample_frames(model, stack, qwen_text):
    frames = []
    for shard in sorted(model.glob("*.safetensors")):
        source = stack.enter_context(shard.open("rb"))
        header_size, = struct.unpack("<Q", source.read(8))
        header = json.loads(source.read(header_size))
        tensors = sorted(((name, entry) for name, entry in header.items() if name != "__metadata__"),
                         key=lambda item: item[1]["data_offsets"])
        for name, entry in tensors:
            if entry["dtype"] != "BF16":
                continue
            if qwen_text and name != "lm_head.weight" and not name.startswith("model.language_model."):
                continue
            begin, end = entry["data_offsets"]
            frames.extend((source, header_size + 8 + offset) for offset in range(begin, end - BLOCK + 1, BLOCK))
    return frames


def common_shift(values):
    varying_bits = int(np.bitwise_or.reduce(values - values.min()))
    return (varying_bits & -varying_bits).bit_length() - 1 if varying_bits else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--samples", type=int, default=192)
    parser.add_argument("--qwen-text", action="store_true")
    args = parser.parse_args()
    totals = Counter()
    exponent_widths = Counter()
    bases = Counter()
    histogram_sum = np.zeros(256, dtype=np.int64)
    window = np.ones(7, dtype=np.int64)

    with ExitStack() as stack:
        frames = sample_frames(args.model, stack, args.qwen_text)
        count = min(args.samples, len(frames))
        if count < 1:
            parser.error("No full BF16 frames or a nonpositive sample count")
        for i in range(count):
            source, offset = frames[(2 * i + 1) * len(frames) // (2 * count)]
            source.seek(offset)
            data = source.read(BLOCK)
            if len(data) != BLOCK:
                raise EOFError(source.name)
            weights = np.frombuffer(data, dtype="<u2")
            histogram = np.bincount((weights >> 7) & 255, minlength=256)
            histogram_sum += histogram
            occupied = np.flatnonzero(histogram)
            shift = common_shift(occupied)
            width = (int(occupied[-1] - occupied[0]) >> shift).bit_length()
            exponent_widths[width] += 1
            totals["exponent_frames_with_shift"] += shift > 0
            totals["word_frames_with_shift"] += common_shift(weights) > 0

            popular = int(np.partition(histogram, -7)[-7:].sum())
            contiguous = np.convolve(histogram, window, mode="valid")
            base = int(contiguous.argmax())
            bases[base] += 1
            enclosed = int(contiguous[base])
            size = weights.size
            id_bytes = (size * 3 + 7) // 8
            totals["raw"] += BLOCK
            totals["lay8"] += min(BLOCK, 7 + id_bytes + 2 * size - popular)
            totals["all_exponent_delta"] += min(BLOCK, 3 + size + (size * width + 7) // 8)
            totals["contiguous_with_escape"] += min(BLOCK, 2 + id_bytes + 2 * size - enclosed)
            totals["contiguous_matches"] += enclosed == popular
            totals["lay8_exceptions"] += size - popular

    shared_window = np.convolve(histogram_sum, window, mode="valid")
    base = int(shared_window.argmax())
    print(json.dumps({
        "samples": count,
        "total_full_frames": len(frames),
        "exponent_width_histogram": exponent_widths,
        "local_exponent_base_histogram": bases,
        "global_exponent_base": base,
        "global_escape_percent": 100 * (1 - int(shared_window[base]) / int(histogram_sum.sum())),
        "lay8_escape_percent": 100 * totals["lay8_exceptions"] / (totals["raw"] // 2),
        "payload_savings_percent": {name: 100 * (1 - totals[name] / totals["raw"])
                                    for name in ("lay8", "all_exponent_delta", "contiguous_with_escape")},
        "totals": totals,
    }, indent=2))


if __name__ == "__main__":
    main()
