"""Read and write the lossless LAY8 safetensors archive format."""

import argparse
import ctypes as ct
import hashlib
import json
import struct
from pathlib import Path
from threading import local


BLOCK = 2**20
MAGIC = b"LAY8"
FRAME = struct.Struct("<IIB")  # Raw bytes, stored bytes, and element width (0 is raw).
WIDTH = {"BF16": 2, "F8_E4M3": 1, "F8_E4M3FN": 1}
MAX_HEADER_BYTES = 100_000_000

lib = ct.CDLL(str(Path(__file__).with_name("libeight.so").resolve()))
lib.pack8.argtypes = (ct.c_char_p, ct.c_int, ct.c_void_p, ct.c_int)
lib.pack8.restype = ct.c_int
lib.unpack8.argtypes = (ct.c_char_p, ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int)
lib.unpack8.restype = ct.c_int
scratch = local()


def buffers():
    if not hasattr(scratch, "buffers"):
        scratch.buffers = (ct.create_string_buffer(BLOCK + 16), ct.create_string_buffer(BLOCK))
    return scratch.buffers


def encode(data, width):
    size = len(data)
    if not 0 < size <= BLOCK:
        raise ValueError("A LAY8 frame must contain between 1 byte and 1 MiB")
    if width in (1, 2) and size >= 128 and size % width == 0:
        output, _ = buffers()
        packed_size = lib.pack8(data, size // width, output, width)
        if packed_size:
            return FRAME.pack(size, packed_size, width) + output[:packed_size]
    return FRAME.pack(size, size, 0) + data


def decode(data, size, width):
    if not 0 < len(data) <= size <= BLOCK or width not in (0, 1, 2):
        raise ValueError("Invalid LAY8 frame")
    if width == 0:
        if len(data) != size:
            raise ValueError("Truncated raw LAY8 frame")
        return data
    output, ids = buffers()
    if size % width or not lib.unpack8(data, len(data), output, size // width, ids, width):
        raise ValueError("Invalid packed LAY8 frame")
    return output[:size]


def read_exact(file, size):
    data = file.read(size)
    if len(data) != size:
        raise EOFError(f"Truncated input: {file.name}")
    return data


def regions(file):
    header_size, = struct.unpack("<Q", read_exact(file, 8))
    if not 0 < header_size <= MAX_HEADER_BYTES:
        raise ValueError("Invalid safetensors header size")
    tensors = json.loads(read_exact(file, header_size))
    file.seek(0)
    yield header_size + 8, 0

    end = 0
    ordered = sorted((tensor["data_offsets"], tensor["dtype"])
                     for name, tensor in tensors.items() if name != "__metadata__")
    for (start, stop), dtype in ordered:
        if start != end or stop < start:
            raise ValueError("Invalid or non-contiguous safetensors data offsets")
        yield stop - start, WIDTH.get(dtype, 0)
        end = stop
    if file.read(1):
        raise ValueError("Trailing bytes after safetensors tensors")


def compress(source, archive):
    digest = hashlib.sha256()
    with open(source, "rb") as raw, open(archive, "xb") as out:
        out.write(MAGIC)
        for length, width in regions(raw):
            while length:
                data = read_exact(raw, min(length, BLOCK))
                digest.update(data)
                out.write(encode(data, width))
                length -= len(data)
        out.write(bytes(FRAME.size) + digest.digest())


def restore(archive, other, verify):
    digest = hashlib.sha256()
    with open(archive, "rb") as source, open(other, "rb" if verify else "xb") as target:
        if read_exact(source, len(MAGIC)) != MAGIC:
            raise ValueError("Invalid LAY8 magic")
        while True:
            size, stored, width = FRAME.unpack(read_exact(source, FRAME.size))
            if size == 0:
                if stored or width:
                    raise ValueError("Invalid LAY8 end frame")
                break
            if not 0 < stored <= size <= BLOCK or width not in (0, 1, 2):
                raise ValueError("Invalid LAY8 frame header")
            data = decode(read_exact(source, stored), size, width)
            digest.update(data)
            if verify:
                if read_exact(target, size) != data:
                    raise ValueError(f"Reconstructed bytes differ at block ending at byte {target.tell()}")
            else:
                target.write(data)
        if (verify and target.read(1)) or source.read(33) != digest.digest():
            raise ValueError("LAY8 checksum or length mismatch")
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("compress", "verify", "restore"))
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    if args.mode == "compress":
        compress(args.source, args.target)
        digest = restore(args.target, args.source, verify=True)
    else:
        digest = restore(args.source, args.target, verify=args.mode == "verify")
    print(f"PASS sha256={digest}")


if __name__ == "__main__":
    main()
