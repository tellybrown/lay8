import argparse
import json
from pathlib import Path


GIB = 2**30


def summarize_turn(turn):
    steps = turn["steps"]
    return {
        "prompt_tokens_processed": steps[0]["input_tokens"],
        "prior_cache_tokens": turn["prior_cache_tokens"],
        "prompt_preparation_s": turn["tokenize_s"],
        "prefill_to_first_token_s": steps[0]["wall_s"],
        "decode_steps": len(steps) - 1,
        "decode_s": sum(step["wall_s"] for step in steps[1:]),
        "decode_seconds_per_step": (sum(step["wall_s"] for step in steps[1:]) / (len(steps) - 1)
                                    if len(steps) > 1 else None),
        "generation_s": sum(step["wall_s"] for step in steps),
        "file_weight_read_gib": sum(step["weight_file_bytes"] for step in steps) / GIB,
        "file_weight_read_s": sum(step["weight_file_read_s"] for step in steps),
        "host_to_gpu_gib": sum(step["host_to_gpu_bytes"] for step in steps) / GIB,
        "host_to_gpu_s": sum(step["host_to_gpu_s"] for step in steps),
        "linear_cuda_s": sum(step["linear_cuda_s"] for step in steps),
        "reply": turn["reply"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("packed", type=Path)
    parser.add_argument("bf16", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bf16-observed-swap-kib", type=int)
    args = parser.parse_args()

    runs = [json.loads(path.read_text(encoding="utf-8")) for path in (args.packed, args.bf16)]
    assert [run["format"] for run in runs] == ["packed", "bf16"]
    assert runs[0]["gpu"] == runs[1]["gpu"]
    assert runs[0]["warmup"]["prompt"] == runs[1]["warmup"]["prompt"]
    assert runs[0]["followup"]["prompt"] == runs[1]["followup"]["prompt"]
    for run in runs:
        warm = run["warmup"]
        processed = warm["steps"][0]["input_tokens"] + len(warm["token_ids"]) - 1
        assert run["followup"]["prior_cache_tokens"] == processed
    assert all(step["weight_file_bytes"] == 0 for name in ("warmup", "followup") for step in runs[0][name]["steps"])

    summary = {}
    for run in runs:
        summary[run["format"]] = {
            "model_load_s": run["model_load_s"],
            "tokenizer_load_s": run["tokenizer_load_s"],
            "host_weight_gib": run["host_weight_gib"],
            "gpu_weight_gib": run["gpu_weight_gib"],
            "file_backed_weight_gib": run["file_weight_gib"],
            "peak_pytorch_cuda_gib": run["peak_pytorch_cuda_gib"],
            "warmup": summarize_turn(run["warmup"]),
            "followup": summarize_turn(run["followup"]),
        }

    report = {
        "model": "Qwen3.8-27B text inference",
        "gpu": runs[0]["gpu"],
        "settings": {
            "batch_size": 1,
            "sampling": "greedy",
            "thinking": False,
            "warmup_token_limit": 3,
            "followup_token_limit": 8,
            "context_reuse": "The follow-up reuses the actual attention and recurrent cache from warm-up.",
            "gpu_weight_budget_gib": runs[0]["configured_gpu_budget_gib"],
            "host_weight_budget_gib": runs[0]["configured_host_budget_gib"],
        },
        "timing_notes": {
            "prefill": "Forward pass over new prompt tokens, ending at first generated token.",
            "decode": "One forward pass per subsequent generated token, including the stop token if emitted.",
            "file_weight_read": "File bytes requested and application read time. The operating system may cache reads.",
            "host_to_gpu_and_linear": "CUDA-event timing windows on the inference stream. These are diagnostic windows and should not be added to wall time.",
            "load": "Model and weights loaded before generation, including packed index construction or preparation of the dense temporary file.",
        },
        "environment_observations": {
            "bf16_process_swap_kib_observed_during_followup": args.bf16_observed_swap_kib,
            "trial_order": ["packed", "bf16"],
            "trials_per_format": 1,
        },
        "summary": summary,
        "runs": runs,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
