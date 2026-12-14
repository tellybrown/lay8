import argparse
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np
import torch
import triton

from eight import BLOCK, FRAME, encode
from lay8_archive import frames_for, load_dense, load_packed, read_header, tensor_frames
from lay8_cuda import decode_for_test, embedding, linear


def device_copy(packed):
    return tuple(tensor.cuda() for tensor in packed)


def check_mixed_frames():
    random = np.random.default_rng(29)
    raw = random.integers(0, 65536, BLOCK // 2, dtype=np.uint16).tobytes()
    tail = (np.arange(513, dtype=np.uint16) % 128 + 0x3F00).tobytes()
    first = encode(raw, 2)
    second = encode(tail, 2)
    assert FRAME.unpack_from(first)[2] == 0 and FRAME.unpack_from(second)[2] == 2
    with TemporaryFile() as file:
        file.write(first + second)
        file.seek(0)
        packed = device_copy(load_packed(file, frames_for(file, len(raw) + len(tail))))
    expected = torch.frombuffer(bytearray(raw + tail), dtype=torch.uint16).cuda()
    assert torch.equal(decode_for_test(packed, expected.numel()), expected)
    print("PASS raw frame, packed frame, and partial 256-weight group")


def check_matrix(packed, reference, label):
    decoded = decode_for_test(packed, reference.numel())
    assert torch.equal(decoded, reference.flatten().view(torch.uint16)), "GPU reconstruction changed BF16 bits"
    rows, columns = reference.shape
    ids = torch.tensor([[0, rows // 2, rows - 1]], device="cuda")
    assert torch.equal(embedding(ids, packed, columns), reference[ids]), "GPU embedding changed BF16 bits"
    activations = torch.randn((1, 3, columns), device="cuda", dtype=torch.bfloat16)
    expected = torch.nn.functional.linear(activations, reference)
    result = linear(activations, packed, rows, columns)
    torch.testing.assert_close(result, expected, atol=0.015, rtol=0.02)
    print(f"PASS {label}: {reference.numel():,} bit-exact weights, embedding, and linear output")
    return activations[:, :1].contiguous()


def check_synthetic_matrix():
    reference = torch.randn((256, 512), dtype=torch.bfloat16)
    data = reference.view(torch.uint8).numpy().tobytes()
    with TemporaryFile() as file:
        file.write(encode(data, 2))
        file.seek(0)
        packed = device_copy(load_packed(file, frames_for(file, len(data))))
    check_matrix(packed, reference.cuda(), "synthetic BF16 matrix")


def check_archive_matrix(archive, tensor):
    with archive.open("rb") as file:
        for key, shape, frames in tensor_frames(file, read_header(file)):
            if key == tensor:
                packed = device_copy(load_packed(file, frames))
                reference = load_dense(file, frames, shape).cuda()
                break
        else:
            raise ValueError(f"Tensor not found: {tensor}")

    activations = check_matrix(packed, reference, key)
    rows, columns = reference.shape
    compressed_ms = triton.testing.do_bench(lambda: linear(activations, packed, rows, columns))
    dense_ms = triton.testing.do_bench(lambda: torch.nn.functional.linear(activations, reference))
    packed_bytes = sum(tensor.numel() * tensor.element_size() for tensor in packed)
    dense_bytes = reference.numel() * reference.element_size()
    print(f"Packed {packed_bytes:,} bytes including indexes vs BF16 {dense_bytes:,} bytes")
    print(f"Single-vector CUDA latency: packed {compressed_ms:.3f} ms, dense {dense_ms:.3f} ms")


def main():
    parser = argparse.ArgumentParser(description="Run standalone LAY8 GPU correctness checks.")
    parser.add_argument("archive", type=Path, nargs="?")
    parser.add_argument("tensor", nargs="?")
    args = parser.parse_args()
    if (args.archive is None) != (args.tensor is None):
        parser.error("Provide both an archive and a two-dimensional tensor name, or neither")
    torch.manual_seed(29)
    check_mixed_frames()
    check_synthetic_matrix()
    if args.archive is not None:
        check_archive_matrix(args.archive, args.tensor)


if __name__ == "__main__":
    main()
