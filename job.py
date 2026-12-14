"""Archive and verify the safetensors shards in a model directory."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from eight import compress, restore


def shard_names(model):
    index = model / "model.safetensors.index.json"
    if index.is_file():
        names = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
    else:
        names = sorted(path.name for path in model.glob("*.safetensors") if path.is_file())
    if not names or any(Path(name).name != name or not name.endswith(".safetensors") for name in names):
        raise ValueError("Expected safetensors file names in the model directory")
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("/model"))
    parser.add_argument("--output", type=Path, default=Path("/archives"))
    args = parser.parse_args()
    names = shard_names(args.model)
    args.output.mkdir(parents=True, exist_ok=True)
    original_total = packed_total = 0
    for name in names:
        source = args.model / name
        archive = args.output / (name + ".lay8")
        if archive.exists():
            digest = restore(archive, source, verify=True)
        else:
            with TemporaryDirectory(prefix=".lay8-", dir=args.output) as staging:
                pending = Path(staging) / archive.name
                compress(source, pending)
                digest = restore(pending, source, verify=True)
                pending.replace(archive)
        original_bytes = source.stat().st_size
        packed_bytes = archive.stat().st_size
        original_total += original_bytes
        packed_total += packed_bytes
        print(f"PASS {name} {original_bytes} -> {packed_bytes} bytes sha256={digest}", flush=True)
    print(f"PASS {len(names)} shards, {original_total} -> {packed_total} bytes, "
          f"{100 * (1 - packed_total / original_total):.3f}% saved", flush=True)


if __name__ == "__main__":
    main()
