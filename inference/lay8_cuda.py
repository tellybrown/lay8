import torch
import triton
import triton.language as tl


GROUP_SIZE = 256
FRAME_WEIGHTS = 1 << 19


@triton.jit
def _add_counts(left0, left1, left2, right0, right1, right2):
    return left0 + right0, left1 + right1, left2 + right2


@triton.jit
def _decode_weight(Data, Frames, Widths, Anchors, index, valid):
    frame = index // 524288
    frame_index = index % 524288
    frame_offset = tl.load(Frames + frame, valid, 0).to(tl.int64)
    width = tl.load(Widths + frame, valid, 0)
    packed = valid & (width == 2)
    raw = valid & (width == 0)
    bit = frame_index * 3
    code_position = frame_offset + 7 + (bit >> 3)
    code = (tl.load(Data + code_position, packed, 0).to(tl.int32)
            | (tl.load(Data + code_position + 1, packed, 0).to(tl.int32) << 8))
    code = (code >> (bit & 7)) & 7

    # The three counters in each word have 9 bits each, enough for a 256-weight group.
    indicator = 1 << ((code % 3) * 9)
    count0, count1, count2 = tl.associative_scan((
        tl.where(packed & (code < 3), indicator, 0),
        tl.where(packed & (code >= 3) & (code < 6), indicator, 0),
        tl.where(packed & (code >= 6), indicator, 0),
    ), 1, _add_counts)
    count = tl.where(code < 3, count0, tl.where(code < 6, count1, count2))
    rank = (((count >> ((code % 3) * 9)) & 511) - 1).to(tl.int64)
    start = tl.load(Anchors + (index // 256) * 8 + code, packed, 0).to(tl.int64)
    residual_offset = start + tl.where(code == 7, rank * 2, rank)
    low_pointer = tl.where(packed, residual_offset, frame_offset + frame_index * 2)
    low = tl.load(Data + low_pointer, valid, 0).to(tl.int32)
    high = tl.load(Data + low_pointer + 1, raw | (packed & (code == 7)), 0).to(tl.int32)
    exponent = tl.load(Data + frame_offset + code, packed & (code < 7), 0).to(tl.int32)
    layered_bits = ((low & 128) << 8) | (exponent << 7) | (low & 127)
    return tl.where(packed & (code < 7), layered_bits, (high << 8) | low).to(tl.uint16)


@triton.jit
def _matvec(Data, Frames, Widths, Anchors, X, Y, K: tl.constexpr, N: tl.constexpr,
            SPLITS: tl.constexpr, TILES: tl.constexpr):
    row = tl.program_id(0)
    split = tl.program_id(1)
    vector = tl.program_id(2)
    column = (split * TILES + tl.arange(0, TILES)[:, None]) * 256 + tl.arange(0, 256)[None, :]
    valid = column < K
    bits = _decode_weight(Data, Frames, Widths, Anchors, row * K + column, valid)
    weights = bits.to(tl.bfloat16, bitcast=True).to(tl.float32)
    activation = tl.load(X + vector * K + column, valid, 0).to(tl.float32)
    value = tl.sum(tl.sum(weights * activation, 1), 0)
    tl.store(Y + (vector * N + row) * SPLITS + split, value)


@triton.jit
def _check_bits(Data, Frames, Widths, Anchors, Out, COUNT: tl.constexpr,
                TILES: tl.constexpr):
    index = (tl.program_id(0) * TILES + tl.arange(0, TILES)[:, None]) * 256 + tl.arange(0, 256)[None, :]
    valid = index < COUNT
    bits = _decode_weight(Data, Frames, Widths, Anchors, index, valid)
    tl.store(Out + index, bits, valid)


def decode_for_test(packed, count):
    output = torch.empty(count, dtype=torch.uint16, device=packed[0].device)
    _check_bits[(triton.cdiv(count, 1024),)](*packed, output, count, 4, num_warps=4)
    return output


@triton.jit
def _embedding(Data, Frames, Widths, Anchors, Ids, Out, K: tl.constexpr,
               TILES: tl.constexpr):
    token = tl.program_id(0)
    split = tl.program_id(1)
    row = tl.load(Ids + token).to(tl.int32)
    column = (split * TILES + tl.arange(0, TILES)[:, None]) * 256 + tl.arange(0, 256)[None, :]
    valid = column < K
    bits = _decode_weight(Data, Frames, Widths, Anchors, row * K + column, valid)
    tl.store(Out + token * K + column, bits.to(tl.bfloat16, bitcast=True), valid)


def embedding(ids, packed, columns):
    ids = ids.contiguous()
    output = torch.empty((*ids.shape, columns), dtype=torch.bfloat16, device=ids.device)
    _embedding[(ids.numel(), triton.cdiv(columns, 1024))](*packed, ids, output, columns, 4, num_warps=4)
    return output


def linear(activations, packed, rows, columns, bias=None):
    if columns % GROUP_SIZE:
        raise ValueError("A packed linear layer requires columns aligned to 256 weights")
    if activations.shape[-1] != columns or activations.dtype != torch.bfloat16:
        raise ValueError("Packed linear input must match the layer width and use BF16")
    vectors = activations.contiguous().view(-1, columns)
    tiles = 4
    splits = triton.cdiv(columns, GROUP_SIZE * tiles)
    partial = torch.empty((len(vectors), rows, splits), dtype=torch.float32, device=activations.device)
    _matvec[(rows, splits, len(vectors))](
        *packed, vectors, partial, columns, rows, splits, tiles, num_warps=4,
    )
    output = partial.sum(dim=-1)
    if bias is not None:
        output = output + bias
    return output.to(activations.dtype).view(*activations.shape[:-1], rows)
