import ctypes as ct
import json
import struct
from pathlib import Path

import numpy as np
import torch

from eight import BLOCK, FRAME, MAGIC, decode
from lay8_cuda import GROUP_SIZE


rank_library = ct.CDLL(str(Path(__file__).with_name("librank8.so")))
rank_library.index_bf16.argtypes = (ct.c_void_p, ct.c_int, ct.c_int, ct.c_uint32, ct.c_void_p)
rank_library.index_bf16.restype = ct.c_int
FRAME_WEIGHTS = BLOCK // 2


def read_exact(file, count):
    data = file.read(count)
    if len(data) != count:
        raise EOFError(file.name)
    return data


def read_header(file):
    if read_exact(file, len(MAGIC)) != MAGIC:
        raise ValueError(f"Invalid LAY8 archive {file.name}")

    def read_frame():
        raw, stored, width = FRAME.unpack(read_exact(file, FRAME.size))
        if raw != stored or width or not 0 < raw <= BLOCK:
            raise ValueError(f"Invalid LAY8 header in {file.name}")
        return read_exact(file, stored)

    header = bytearray(read_frame())
    length, = struct.unpack_from("<Q", header)
    while len(header) < length + 8:
        header.extend(read_frame())
    if len(header) != length + 8:
        raise ValueError(f"Invalid safetensors header in {file.name}")
    tensors = json.loads(header[8:])
    return sorted(((key, value) for key, value in tensors.items() if key != "__metadata__"),
                  key=lambda item: item[1]["data_offsets"])


def frames_for(file, length):
    frames = []
    while length:
        raw, stored, width = FRAME.unpack(read_exact(file, FRAME.size))
        if raw != min(length, BLOCK) or not 0 < stored <= raw or width not in (0, 2):
            raise ValueError(f"Invalid BF16 frame in {file.name}")
        if raw % 2 or (width == 0 and stored != raw):
            raise ValueError(f"Invalid BF16 frame size in {file.name}")
        frames.append((file.tell(), raw, stored, width))
        file.seek(stored, 1)
        length -= raw
    return frames


def load_dense(file, frames, shape):
    data = bytearray(sum(raw for _, raw, _, _ in frames))
    position = 0
    for offset, raw, stored, width in frames:
        file.seek(offset)
        block = decode(read_exact(file, stored), raw, width)
        if len(block) != raw:
            raise ValueError(f"Invalid BF16 frame payload in {file.name}")
        data[position:position + raw] = block
        position += raw
    return torch.frombuffer(data, dtype=torch.bfloat16).view(shape)


def load_packed(file, frames):
    stored_bytes = sum(stored for _, _, stored, _ in frames)
    weights = sum(raw for _, raw, _, _ in frames) // 2
    data = bytearray(stored_bytes)
    target = memoryview(data)
    offsets = np.empty(len(frames), dtype=np.uint32)
    widths = np.empty(len(frames), dtype=np.uint8)
    anchors = np.empty((weights + GROUP_SIZE - 1) // GROUP_SIZE * 8, dtype=np.uint32)
    data_pointer = ct.addressof(ct.c_char.from_buffer(data))
    position = 0
    for number, (offset, raw, stored, width) in enumerate(frames):
        file.seek(offset)
        if file.readinto(target[position:position + stored]) != stored:
            raise EOFError(file.name)
        offsets[number] = position
        widths[number] = width
        if width and not rank_library.index_bf16(
            data_pointer + position, stored, raw // 2, position,
            anchors.ctypes.data + number * (FRAME_WEIGHTS // GROUP_SIZE) * 8 * anchors.itemsize,
        ):
            raise ValueError(f"Invalid packed BF16 length in {file.name}")
        position += stored
    return torch.frombuffer(data, dtype=torch.uint8), torch.from_numpy(offsets), torch.from_numpy(widths), torch.from_numpy(anchors)


def tensor_frames(file, tensors):
    for key, info in tensors:
        if info["dtype"] != "BF16":
            raise ValueError(f"Expected BF16 checkpoint tensor {key}")
        start, end = info["data_offsets"]
        yield key, info["shape"], frames_for(file, end - start)
