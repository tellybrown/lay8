# LAY8

LAY8 is a lossless weight codec for safetensors and a prototype runtime that consumes packed BF16 weights in a fused Triton multiply. The codec works on tensor data independently of the model architecture. The end-to-end GPU integration in this repository runs the text portion of Qwen3.8-27B.

## Findings

On an RTX 5080, the packed text model used **38.22 GiB of weight memory**, including lookup indexes, versus **50.10 GiB** for dense BF16. That is **23.7% less weight memory**. The packed run kept its full weight set in RAM and VRAM and recorded zero weight-file reads during generation.

| Measurement | Dense BF16 | LAY8 |
|---|---:|---:|
| All 18 checkpoint shards on disk | 55.56 GB | 38.92 GB |
| Text model weights at runtime, including indexes | 50.10 GiB | 38.22 GiB |
| Text weights in host RAM | 30.00 GiB | 28.22 GiB |
| Text weights in GPU VRAM | 10.00 GiB | 10.00 GiB |
| File-backed text weights during generation | 10.10 GiB | 0 GiB |

All 18 archived shards reconstructed byte-for-byte against their originals. On the GPU, a Qwen projection with **89,128,960 weights** reconstructed bit-for-bit. Weight equality and generated-token equality are separate measurements. A separate short-prompt check differed on punctuation before stopping.

### Two-turn benchmark

Both runs used Docker on the same RTX 5080 with **10 GiB VRAM and 30 GiB host RAM weight budgets**, batch size 1, and greedy decoding. The initial prompt asked the model to remember `ORBIT-47`. Both models replied `OK`, then produced identical tokens for `ORBIT-47` on the follow-up. The follow-up reused 33 cached tokens and processed 29 new tokens.

| Segment | Dense BF16 | LAY8 |
|---|---:|---:|
| Model load | 679.0 s | 474.5 s |
| Warm-up prompt to first token | 49.9 s | 35.7 s |
| Warm-up stop token | 61.5 s | 6.3 s |
| Follow-up prompt to first token | 208.6 s | 14.8 s |
| Follow-up decode, five steps including stop | 619.3 s | 38.8 s |
| Follow-up total | 827.9 s | 53.6 s |
| Follow-up decode rate | 0.0081 tokens/s | 0.129 tokens/s |

The dense run used a temporary file-backed weight tier and showed about 1.7 GiB of process swap during the follow-up. Its GPU linear-operation timing windows totaled 4.6 s, compared with 9.8 s for LAY8. Host-to-GPU timing windows totaled 682.4 s for dense and 41.3 s for packed. These windows can include transfer stalls and are separate diagnostics within the measured wall time. LAY8 still transferred 28.2 GiB of packed host weights per forward pass. The comparison reflects one run per format under these memory limits.

[Full benchmark data, prompts, per-token timings, and timing definitions](benchmarks/results/qwen-context-benchmark.json)

### Fixed-shift experiment

On 192 full 1 MiB BF16 frames sampled across the Qwen text weights, no frame had removable common low bits in the exponent deltas or whole words. An encoding that stored every exponent as a base-relative delta saved **18.75%** of sampled payload bytes. LAY8 saved **29.96%**. Seven consecutive exponents plus an escape code matched LAY8's coverage on every sampled frame and also saved **29.96%**. A global exponent base had a 3.22% escape rate, compared with 2.58% for LAY8. This suggests that a per-block base and addition could replace the seven-entry exponent lookup on this sample. The experiment estimates payload bytes and leaves GPU performance and other model families to separate measurements.

## How LAY8 works

1. The encoder finds the seven most frequent exponents in each block. It stores a 3-bit layer ID for each weight. ID 7 is the escape code and carries the original weight bits.
2. For BF16 weights with IDs 0–6, a byte holds the sign and fraction. The layer table supplies the exponent. The codec stores a block raw if packing would increase its size.
3. At GPU startup, the loader builds byte offsets for groups of 256 weights. The Triton kernel uses those offsets and a prefix count within each group to locate the payload. It assembles BF16 values inside the multiply. For GPU-resident embeddings, it decodes only the requested rows.

The archive starts with `LAY8`. Each frame holds a little-endian 32-bit original length, a 32-bit payload length, and a width byte. Width 0 holds raw bytes, width 1 encodes FP8 E4M3, and width 2 encodes BF16. A zero frame and a SHA-256 of the original safetensors bytes end the stream. The CPU codec preserves all other safetensors regions as raw bytes. The GPU path in this release implements BF16.

## Quick start

The CPU codec runs in Docker without a GPU. The inference image uses CUDA 13.0 and needs an NVIDIA GPU accessible to Docker. The commands below use a Bash shell, including on Windows with Docker Desktop and WSL 2.

### Run the checks without model files

```bash
docker build --target codec -t lay8:codec .
docker run --rm --network none --entrypoint python lay8:codec /app/test_codec.py

docker build --target inference -t lay8:gpu .
docker run --rm --gpus all --network none --entrypoint python \
  lay8:gpu /runtime/test_lay8_runtime.py
```

### Pack a model and run inference

Place the [Qwen3.8-27B checkpoint](https://huggingface.co/Qwen/Qwen3.8-27B) files in `models/Qwen3.8-27B`. The codec also accepts other directories of safetensors shards. Qwen inference reads the tokenizer and configuration from `MODEL_DIR` and the weights from `ARCHIVE_DIR`.

```bash
MODEL_DIR="$(cd models/Qwen3.8-27B && pwd)"
mkdir -p archives benchmark-results
ARCHIVE_DIR="$(cd archives && pwd)"
BENCHMARK_DIR="$(cd benchmark-results && pwd)"

docker run --rm --network none \
  --mount "type=bind,source=$MODEL_DIR,target=/model,readonly" \
  --mount "type=bind,source=$ARCHIVE_DIR,target=/archives" \
  lay8:codec

docker run --rm --gpus all --network none \
  --mount "type=bind,source=$MODEL_DIR,target=/model,readonly" \
  --mount "type=bind,source=$ARCHIVE_DIR,target=/archives,readonly" \
  lay8:gpu --gpu-gib 10 --prompt "Complete the sentence: The capital of France is"
```

The codec verifies each shard before it places the finished archive in the output directory. A repeated run verifies existing archives and processes any remaining shards. For a single file, the codec image also includes `/app/eight.py` with `compress`, `verify`, and `restore` commands.

### Reproduce the comparisons

Run the two formats sequentially so the containers can each use the configured memory budget. Dense BF16 may create a temporary file inside the container to hold weights that exceed the budget.

```bash
for format in packed bf16; do
  docker run --rm --gpus all --network none --entrypoint python \
    --mount "type=bind,source=$MODEL_DIR,target=/model,readonly" \
    --mount "type=bind,source=$ARCHIVE_DIR,target=/archives,readonly" \
    --mount "type=bind,source=$BENCHMARK_DIR,target=/results" \
    lay8:gpu /runtime/benchmark_chat.py "$format" --gpu-gib 10 --host-gib 30 \
    --output "/results/$format.json"
done

docker run --rm --network none --entrypoint python \
  --mount "type=bind,source=$MODEL_DIR,target=/model,readonly" \
  lay8:gpu /runtime/compare_exponents.py /model --samples 192 --qwen-text
```

`benchmarks/collect_results.py` combines the two-run JSON logs and checks that both runs used the same prompts and hardware, reused their prior context, and that the packed run recorded zero application-level weight-file reads.

## Related work

[DFloat11](https://proceedings.neurips.cc/paper_files/paper/2025/hash/8e8b4449c80879215ff2ee47b6dd01a6-Abstract-Conference.html) uses dynamic-length float encodings and an online GPU decoder. [ZipServ](https://arxiv.org/abs/2603.17435) uses a bitmap-based encoding and fuses decompression with Tensor Core computation. LAY8 uses fixed-width per-weight layer IDs, per-block exponent tables, and a Triton implementation that can stage packed weights from host memory.
