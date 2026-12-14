import json
import shutil
import struct
import tempfile
import time
from contextlib import ExitStack
from dataclasses import dataclass

import torch
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from transformers import Qwen3_5Config, Qwen3_5ForCausalLM

from infer_lay8 import GIB, GPU, available_host_memory, model_key


@dataclass
class Weight:
    name: str
    shape: tuple
    source: object
    offset: int
    size: int
    linear: bool


def read_weight(tracker, source, offset, size, shape):
    data = bytearray(size)
    tracker.file_read(source, offset, data)
    return torch.frombuffer(data, dtype=torch.bfloat16).view(shape)


class DenseLinear(torch.nn.Module):
    def __init__(self, module, value, source, tracker):
        super().__init__()
        self.bias = module.bias
        self.value = value
        self.source = source
        self.tracker = tracker

    def forward(self, x):
        if self.source is None:
            weight = self.value
        else:
            source, offset, size, shape = self.source
            weight = read_weight(self.tracker, source, offset, size, shape)
        weight, = self.tracker.on_device((weight,), x.device)
        return self.tracker.timed("linear_events", lambda: torch.nn.functional.linear(x, weight, self.bias))


def checkpoint_weights(model, model_path, stack):
    parameters = {model_key(name): (name, param) for name, param in model.named_parameters()}
    index = json.loads((model_path / "model.safetensors.index.json").read_text())["weight_map"]
    weights = []
    for filename in sorted({index[name] for name in parameters}):
        source = stack.enter_context((model_path / filename).open("rb"))
        header_size, = struct.unpack("<Q", source.read(8))
        header = json.loads(source.read(header_size))
        for key in sorted(header.keys() & parameters.keys(), key=lambda key: header[key]["data_offsets"]):
            entry = header[key]
            name, parameter = parameters[key]
            start, end = entry["data_offsets"]
            if entry["dtype"] != "BF16" or tuple(entry["shape"]) != tuple(parameter.shape):
                raise ValueError(f"Unexpected BF16 checkpoint type or shape for {key}")
            module_name, _, attribute = name.rpartition(".")
            linear = attribute == "weight" and isinstance(model.get_submodule(module_name), torch.nn.Linear)
            weights.append(Weight(name, tuple(parameter.shape), source, 8 + header_size + start, end - start, linear))
    if len(weights) != len(parameters) or len({weight.name for weight in weights}) != len(parameters):
        raise ValueError("The original shards do not contain the expected text model")
    return weights


def assign_weights(weights, gpu_limit, host_limit):
    gpu = {entry.name for entry in weights if not entry.linear}
    gpu_bytes = sum(entry.size for entry in weights if not entry.linear)
    if gpu_bytes > gpu_limit:
        raise RuntimeError("The non-linear weights exceed the GPU budget")
    ordered = sorted((entry for entry in weights if entry.linear), key=lambda entry: entry.name != "lm_head.weight")
    host = set()
    host_bytes = file_bytes = 0
    for entry in ordered:
        if gpu_bytes + entry.size <= gpu_limit:
            gpu.add(entry.name)
            gpu_bytes += entry.size
        elif host_bytes + entry.size <= host_limit:
            host.add(entry.name)
            host_bytes += entry.size
        else:
            file_bytes += entry.size
    return gpu, host, gpu_bytes, host_bytes, file_bytes


def stage_to_file(entry, target, buffer):
    start = target.tell()
    entry.source.seek(entry.offset)
    view = memoryview(buffer)
    remaining = entry.size
    while remaining:
        block = view[:min(len(view), remaining)]
        if entry.source.readinto(block) != len(block):
            raise EOFError(entry.source.name)
        target.write(block)
        remaining -= len(block)
    return start


def load_dense_model(model_path, gpu_limit, host_limit, tracker):
    config = Qwen3_5Config.from_pretrained(model_path).text_config
    prior = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with init_empty_weights(include_buffers=False):
            model = Qwen3_5ForCausalLM(config).eval()
    finally:
        torch.set_default_dtype(prior)

    torch.empty(1, device=GPU)
    if torch.cuda.mem_get_info()[0] < gpu_limit + GIB:
        raise RuntimeError("Available GPU memory must exceed the weight budget by at least 1 GiB")
    host_limit = min(host_limit, max(0, available_host_memory() - 3 * GIB))
    stored = {}
    file_prep_s = 0.0

    with ExitStack() as stack:
        weights = checkpoint_weights(model, model_path, stack)
        gpu, host, gpu_bytes, host_bytes, file_bytes = assign_weights(weights, gpu_limit, host_limit)
        print(f"Planned BF16 weights: {host_bytes / GIB:.2f} GiB RAM, {gpu_bytes / GIB:.2f} GiB VRAM, "
              f"{file_bytes / GIB:.2f} GiB temporary file-backed", flush=True)
        scratch = None
        if file_bytes:
            if shutil.disk_usage("/tmp").free < file_bytes + 2 * GIB:
                raise RuntimeError("Insufficient space for the temporary BF16 benchmark spill")
            # The container owns this anonymous file. It is removed on close or exit.
            scratch = tempfile.TemporaryFile(dir="/tmp")
            spill_buffer = bytearray(16 * 2**20)

        last_source = None
        for entry in weights:
            if entry.source != last_source:
                print(f"Loading {entry.source.name}", flush=True)
                last_source = entry.source
            if entry.name not in gpu and entry.name not in host:
                start = time.perf_counter()
                scratch_offset = stage_to_file(entry, scratch, spill_buffer)
                file_prep_s += time.perf_counter() - start
                stored[entry.name] = (None, (scratch, scratch_offset, entry.size, entry.shape))
                continue
            value = read_weight(tracker, entry.source, entry.offset, entry.size, entry.shape)
            if entry.linear:
                stored[entry.name] = (value.to(GPU) if entry.name in gpu else value, None)
            else:
                set_module_tensor_to_device(model, entry.name, GPU, value=value, dtype=torch.bfloat16)
            del value

    if scratch is not None:
        start = time.perf_counter()
        scratch.flush()
        file_prep_s += time.perf_counter() - start
    for name, (value, source) in stored.items():
        module_name, _, _ = name.rpartition(".")
        model.set_submodule(module_name, DenseLinear(model.get_submodule(module_name), value, source, tracker))
    for name, value in model.named_buffers():
        set_module_tensor_to_device(model, name, GPU, value=value)
    if any(parameter.device.type == "meta" for parameter in model.parameters()):
        raise RuntimeError("The loaded BF16 model contains unresolved parameters")

    return model, {
        "host_weight_gib": host_bytes / GIB,
        "gpu_weight_gib": gpu_bytes / GIB,
        "dense_weight_gib": (host_bytes + gpu_bytes + file_bytes) / GIB,
        "file_weight_gib": file_bytes / GIB,
        "file_staging_s": file_prep_s,
    }
