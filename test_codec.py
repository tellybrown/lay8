import hashlib
import json
import struct
import tempfile
from pathlib import Path

from eight import FRAME, compress, decode, encode, restore


def test_frames():
    for width in (1, 2):
        exhaustive = b"".join(value.to_bytes(width, "little") for value in range(256**width))
        for tail in range(8):
            original = exhaustive + bytes((150_000 + tail) * width)
            frame = encode(original, width)
            size, _, stored_width = FRAME.unpack_from(frame)
            assert stored_width == width
            assert decode(frame[FRAME.size:], size, stored_width) == original


def test_archive():
    weights = struct.pack("<H", 0x3F80) * 4096
    header = json.dumps({"weight": {"dtype": "BF16", "shape": [64, 64], "data_offsets": [0, len(weights)]}}).encode()
    header += b" " * (-len(header) % 8)
    data = struct.pack("<Q", len(header)) + header + weights
    digest = hashlib.sha256(data).hexdigest()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        original = root / "model.safetensors"
        archive = root / "model.safetensors.lay8"
        output = root / "restored.safetensors"
        original.write_bytes(data)
        compress(original, archive)
        assert restore(archive, original, verify=True) == digest
        assert restore(archive, output, verify=False) == digest
        assert output.read_bytes() == data
        archive.write_bytes(archive.read_bytes()[:-1])
        try:
            restore(archive, original, verify=True)
        except ValueError:
            pass
        else:
            raise AssertionError("A checksum truncated by one byte was accepted")


if __name__ == "__main__":
    test_frames()
    test_archive()
    print("PASS exhaustive FP8 E4M3 and BF16 values, archive round trip, and checksum rejection")
