import argparse
import json
import math
import os
import sys
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import torch
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from transformers import AutoTokenizer, Qwen3_5Config, Qwen3_5ForCausalLM

from lay8_archive import load_dense, load_packed, read_header, tensor_frames
from lay8_cuda import GROUP_SIZE, embedding, linear


GPU = torch.device("cuda:0")
GIB = 2**30


def on_device(packed, device):
    return tuple(tensor.to(device) for tensor in packed)


class PackedLinear(torch.nn.Module):
    def __init__(self, module, packed):
        super().__init__()
        self.in_features = module.in_features
        self.out_features = module.out_features
        self.bias = module.bias
        self.packed = packed

    def forward(self, inputs):
        return linear(inputs, on_device(self.packed, inputs.device), self.out_features, self.in_features, self.bias)


class PackedEmbedding(torch.nn.Module):
    def __init__(self, module, packed):
        super().__init__()
        self.embedding_dim = module.embedding_dim
        self.packed = packed

    def forward(self, ids):
        return embedding(ids, on_device(self.packed, ids.device), self.embedding_dim)


@dataclass
class CheckpointTensor:
    name: str
    shape: tuple
    file: object
    frames: list
    packed: bool
    dense_bytes: int
    resident_bytes: int


def model_key(name):
    if name == "lm_head.weight":
        return name
    return name.replace("model.", "model.language_model.", 1)


def plan_placements(entries, gpu_limit):
    on_gpu = {entry.name for entry in entries if not entry.packed}
    resident = sum(entry.resident_bytes for entry in entries if not entry.packed)
    if resident > gpu_limit:
        raise RuntimeError("The dense tensors exceed the GPU weight budget")
    priority = {"lm_head.weight": 0, "model.embed_tokens.weight": 1}
    candidates = sorted((entry for entry in entries if entry.packed), key=lambda entry: priority.get(entry.name, 2))
    for entry in candidates:
        if resident + entry.resident_bytes <= gpu_limit:
            on_gpu.add(entry.name)
            resident += entry.resident_bytes
    return on_gpu, resident


def available_host_memory():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("Linux did not report available host memory")


def load_model(model_path, archives, gpu_limit):
    config = Qwen3_5Config.from_pretrained(model_path).text_config
    prior_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with init_empty_weights(include_buffers=False):
            model = Qwen3_5ForCausalLM(config).eval()
    finally:
        torch.set_default_dtype(prior_dtype)

    params = {model_key(name): (name, param) for name, param in model.named_parameters()}
    index = json.loads((model_path / "model.safetensors.index.json").read_text())["weight_map"]
    missing = params.keys() - index.keys()
    if missing:
        raise ValueError(f"Missing Qwen checkpoint tensors: {sorted(missing)[:8]}")
    torch.empty(1, device=GPU)
    if torch.cuda.mem_get_info(GPU)[0] < gpu_limit + GIB:
        raise RuntimeError("Available GPU memory must exceed the weight budget by at least 1 GiB")

    with ExitStack() as stack:
        entries = []
        for filename in sorted({index[key] for key in params}):
            archive = stack.enter_context((archives / (filename + ".lay8")).open("rb"))
            print(f"Indexing {filename}", flush=True)
            for key, shape, frames in tensor_frames(archive, read_header(archive)):
                if key not in params:
                    continue
                name, param = params[key]
                if tuple(shape) != tuple(param.shape):
                    raise ValueError(f"Checkpoint shape mismatch for {key}")
                module_name, _, attr = name.rpartition(".")
                module = model.get_submodule(module_name)
                count = math.prod(shape)
                dense_bytes = count * 2
                packed_bytes = sum(stored for _, _, stored, _ in frames) + 5 * len(frames) + ((count + 255) // 256) * 32
                use_packed = (attr == "weight" and isinstance(module, (torch.nn.Linear, torch.nn.Embedding))
                              and shape[-1] % GROUP_SIZE == 0 and packed_bytes < dense_bytes)
                resident_bytes = packed_bytes if use_packed else dense_bytes
                entries.append(CheckpointTensor(name, tuple(shape), archive, frames, use_packed, dense_bytes, resident_bytes))

        if len(entries) != len(params) or len({entry.name for entry in entries}) != len(params):
            raise ValueError("The archive tensors do not match the text model")
        on_gpu, gpu_bytes = plan_placements(entries, gpu_limit)
        total_bytes = sum(entry.resident_bytes for entry in entries)
        dense_bytes = sum(entry.dense_bytes for entry in entries)
        host_bytes = total_bytes - gpu_bytes
        available = available_host_memory()
        print(f"Planned weights: {host_bytes / GIB:.2f} GiB RAM, {gpu_bytes / GIB:.2f} GiB VRAM, "
              f"{dense_bytes / GIB:.2f} GiB dense equivalent, {available / GIB:.2f} GiB host available", flush=True)
        if host_bytes + 3 * GIB > available:
            raise RuntimeError("Available host memory is insufficient for packed weights plus 3 GiB of workspace")

        loaded = {}
        last_archive = None
        for entry in entries:
            if entry.file != last_archive:
                print(f"Loading {Path(entry.file.name).name}", flush=True)
                last_archive = entry.file
            if entry.packed:
                weights = load_packed(entry.file, entry.frames)
                if entry.name in on_gpu:
                    weights = on_device(weights, GPU)
                loaded[entry.name] = weights
                del weights
            else:
                weights = load_dense(entry.file, entry.frames, entry.shape)
                set_module_tensor_to_device(model, entry.name, GPU, value=weights, dtype=torch.bfloat16)
                del weights

    for name, weights in loaded.items():
        module_name, _, _ = name.rpartition(".")
        module = model.get_submodule(module_name)
        replacement = PackedLinear if isinstance(module, torch.nn.Linear) else PackedEmbedding
        model.set_submodule(module_name, replacement(module, weights))
    for name, value in model.named_buffers():
        set_module_tensor_to_device(model, name, GPU, value=value)
    if any(parameter.device.type == "meta" for parameter in model.parameters()):
        raise RuntimeError("The loaded text model contains unresolved parameters")
    return model, {
        "host_weight_gib": host_bytes / GIB,
        "gpu_weight_gib": gpu_bytes / GIB,
        "dense_weight_gib": dense_bytes / GIB,
        "packed_matrices": len(loaded),
    }


def forbid_weight_reads(event, arguments):
    if event == "open" and isinstance(arguments[0], (str, bytes)):
        if os.fsdecode(arguments[0]).endswith((".lay8", ".safetensors")):
            raise RuntimeError("Weight file opened after the model was loaded into memory")


def main():
    parser = argparse.ArgumentParser(description="Run Qwen text inference from RAM/VRAM-resident BF16 LAY8 weights.")
    parser.add_argument("--model", type=Path, default=Path("/model"))
    parser.add_argument("--archives", type=Path, default=Path("/archives"))
    parser.add_argument("--gpu-gib", type=float, default=10)
    parser.add_argument("--tokens", type=int, default=3)
    parser.add_argument("--prompt", default="Complete the sentence in a few words: The capital of France is")
    args = parser.parse_args()
    if not math.isfinite(args.gpu_gib) or args.gpu_gib <= 0 or args.tokens <= 0:
        parser.error("GPU budget and token count must be positive")

    with torch.inference_mode():
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}], tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=False, return_tensors="pt",
        ).to(GPU)
        start = time.perf_counter()
        model, stats = load_model(args.model, args.archives, int(args.gpu_gib * GIB))
        torch.cuda.synchronize()
        startup = time.perf_counter() - start
        sys.addaudithook(forbid_weight_reads)
        print(f"Ready after {startup:.2f}s; all archive handles closed", flush=True)
        torch.cuda.reset_peak_memory_stats()
        tokens = []
        timing = []
        cache = None
        for _ in range(args.tokens):
            start = time.perf_counter()
            result = model(input_ids=ids, cache=cache, use_cache=True, logits_to_keep=1)
            cache = result.cache
            ids = result.logits[:, -1:].argmax(dim=-1)
            token = ids.item()
            elapsed = time.perf_counter() - start
            tokens.append(token)
            timing.append(elapsed)
            text = tokenizer.decode(tokens, skip_special_tokens=True)
            print(f"Token {len(tokens)}={token} in {elapsed:.3f}s: {text!r}", flush=True)
            if token == tokenizer.eos_token_id:
                break
        stats.update({"startup_s": startup, "token_s": timing, "token_ids": tokens,
                      "text": text, "cuda_peak_gib": torch.cuda.max_memory_allocated() / GIB})
        print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
