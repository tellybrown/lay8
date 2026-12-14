import argparse
import json
import resource
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

import infer_lay8 as packed_runtime


WARMUP = "Remember this locker code for my next message: ORBIT-47. Reply only with OK."
FOLLOWUP = "What locker code did I give you? Reply with the exact code only."
GPU = torch.device("cuda:0")
GIB = 2**30


class Timings:
    def __init__(self):
        self.active = False

    def begin(self):
        torch.cuda.synchronize()
        self.copy_events = []
        self.linear_events = []
        self.host_copy_bytes = 0
        self.file_bytes = 0
        self.file_seconds = 0.0
        self.major_faults = resource.getrusage(resource.RUSAGE_SELF).ru_majflt
        self.start = time.perf_counter()
        self.active = True

    def end(self):
        torch.cuda.synchronize()
        wall = time.perf_counter() - self.start
        self.active = False
        return {
            "wall_s": wall,
            "weight_file_read_s": self.file_seconds,
            "weight_file_bytes": self.file_bytes,
            "host_to_gpu_s": sum(start.elapsed_time(end) for start, end in self.copy_events) / 1000,
            "host_to_gpu_bytes": self.host_copy_bytes,
            "linear_cuda_s": sum(start.elapsed_time(end) for start, end in self.linear_events) / 1000,
            "major_page_faults": resource.getrusage(resource.RUSAGE_SELF).ru_majflt - self.major_faults,
        }

    def on_device(self, weights, device):
        if not self.active or weights[0].device == device:
            return tuple(tensor.to(device) for tensor in weights)
        self.host_copy_bytes += sum(tensor.numel() * tensor.element_size() for tensor in weights)
        return self.timed("copy_events", lambda: tuple(tensor.to(device) for tensor in weights))

    def timed(self, field, function):
        if not self.active:
            return function()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = function()
        end.record()
        getattr(self, field).append((start, end))
        return result

    def file_read(self, file, offset, data):
        started = time.perf_counter()
        file.seek(offset)
        size = file.readinto(data)
        if self.active:
            self.file_seconds += time.perf_counter() - started
            self.file_bytes += size
        if size != len(data):
            raise EOFError(file.name)


def input_tokens(tokenizer, prompt):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True,
        enable_thinking=False, return_dict=False,
    )


def chat_turn(label, model, tokenizer, input_ids, cache, limit, tracker, reused=0):
    generated = []
    segments = []
    for number in range(limit):
        step = "prefill" if number == 0 else "decode"
        tracker.begin()
        result = model(input_ids=input_ids, cache=cache, use_cache=True, logits_to_keep=1)
        cache = result.cache
        next_token = result.logits[:, -1:].argmax(dim=-1)
        token_id = next_token.item()
        stats = tracker.end()
        stats.update({"step": step, "input_tokens": input_ids.numel(), "token_id": token_id,
                      "token": tokenizer.decode([token_id])})
        segments.append(stats)
        generated.append(token_id)
        print(json.dumps({"turn": label, "number": number + 1, **stats}), flush=True)
        if token_id == tokenizer.eos_token_id:
            break
        input_ids = next_token
    output = tokenizer.decode(generated, skip_special_tokens=True)
    print(f"{label} reply: {output!r}; reused {reused} prior tokens", flush=True)
    return {
        "reply": output,
        "prior_cache_tokens": reused,
        "first_token_s": segments[0]["wall_s"],
        "decode_s": sum(segment["wall_s"] for segment in segments[1:]),
        "steps": segments,
        "token_ids": generated,
    }, cache


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("format", choices=("packed", "bf16"))
    parser.add_argument("--gpu-gib", type=float, default=10)
    parser.add_argument("--host-gib", type=float, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model_path = Path("/model")
    tracker = Timings()
    packed_runtime.on_device = tracker.on_device
    packed_linear = packed_runtime.linear
    packed_runtime.linear = lambda *values: tracker.timed("linear_events", lambda: packed_linear(*values))

    with torch.inference_mode():
        start = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        tokenizer_load = time.perf_counter() - start
        start = time.perf_counter()
        if args.format == "packed":
            model, memory = packed_runtime.load_model(model_path, Path("/archives"), int(args.gpu_gib * GIB))
            memory["file_weight_gib"] = 0.0
            sys.addaudithook(packed_runtime.forbid_weight_reads)
        else:
            from dense_chat_baseline import load_dense_model
            model, memory = load_dense_model(model_path, int(args.gpu_gib * GIB), int(args.host_gib * GIB), tracker)
        torch.cuda.synchronize()
        load_s = time.perf_counter() - start
        print(f"{args.format} ready after {load_s:.2f}s with {json.dumps(memory)}", flush=True)
        torch.cuda.reset_peak_memory_stats()

        start = time.perf_counter()
        warm_input = input_tokens(tokenizer, WARMUP)
        warm_tensor = torch.tensor([warm_input], dtype=torch.long, device=GPU)
        torch.cuda.synchronize()
        warm_tokenize_s = time.perf_counter() - start
        warm, cache = chat_turn("warmup", model, tokenizer, warm_tensor, None, 3, tracker)

        start = time.perf_counter()
        processed = len(warm_input) + len(warm["token_ids"]) - 1
        if cache.get_seq_length() != processed:
            raise RuntimeError(f"Expected {processed} cached tokens, got {cache.get_seq_length()}")
        history = warm_input + warm["token_ids"]
        if history[-1] != tokenizer.eos_token_id:
            history.append(tokenizer.eos_token_id)
        full_prompt = history + tokenizer.encode("\n", add_special_tokens=False) + input_tokens(tokenizer, FOLLOWUP)
        follow_tensor = torch.tensor([full_prompt[processed:]], dtype=torch.long, device=GPU)
        torch.cuda.synchronize()
        follow_tokenize_s = time.perf_counter() - start
        follow, _ = chat_turn("followup", model, tokenizer, follow_tensor, cache, 8, tracker, reused=processed)

    report = {
        "format": args.format,
        "gpu": torch.cuda.get_device_name(),
        "model_load_s": load_s,
        "tokenizer_load_s": tokenizer_load,
        "configured_gpu_budget_gib": args.gpu_gib,
        "configured_host_budget_gib": args.host_gib,
        "peak_pytorch_cuda_gib": torch.cuda.max_memory_allocated() / GIB,
        **memory,
        "warmup": {"prompt": WARMUP, "tokenize_s": warm_tokenize_s, **warm},
        "followup": {"prompt": FOLLOWUP, "tokenize_s": follow_tokenize_s, **follow},
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
