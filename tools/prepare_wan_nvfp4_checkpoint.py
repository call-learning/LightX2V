"""Prepare a Wan NVFP4 safetensors checkpoint for block-wise loading."""

from __future__ import annotations

import argparse
import gc
import json
import resource
import time
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

from lightx2v.common.offload.prepared_checkpoint import (
    FORMAT_VERSION,
    source_identity,
    validate_manifest,
    write_manifest,
)


def _memory_snapshot():
    values = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            values[key] = int(value.split()[0])
    except (FileNotFoundError, ValueError):
        pass
    return {
        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "mem_available_kib": values.get("MemAvailable"),
        "swap_used_kib": None if "SwapTotal" not in values or "SwapFree" not in values else values["SwapTotal"] - values["SwapFree"],
    }


def _guard(memory, max_rss_mib, max_swap_mib):
    if max_rss_mib is not None and memory["max_rss_kib"] > max_rss_mib * 1024:
        raise MemoryError(f"Preparation RSS limit exceeded: {memory['max_rss_kib']} KiB > {max_rss_mib} MiB")
    if max_swap_mib is not None and memory["swap_used_kib"] is not None and memory["swap_used_kib"] > max_swap_mib * 1024:
        raise MemoryError(f"Preparation swap limit exceeded: {memory['swap_used_kib']} KiB > {max_swap_mib} MiB")


def prepare(source_path, destination, *, force=False, max_rss_mib=None, max_swap_mib=None):
    source = Path(source_path).resolve()
    destination = Path(destination).resolve()
    identity = source_identity(source)
    destination.mkdir(parents=True, exist_ok=True)

    manifest_path = destination / "manifest.json"
    if manifest_path.exists() and not force:
        try:
            return validate_manifest(destination, source)
        except (FileNotFoundError, ValueError):
            pass

    started = time.monotonic()
    names_by_block = {}
    startup_names = []
    with safe_open(source, framework="pt", device="cpu") as checkpoint:
        for name in checkpoint.keys():
            parts = name.split(".")
            if len(parts) > 1 and parts[0] == "blocks" and parts[1].isdigit():
                names_by_block.setdefault(parts[1], []).append(name)
            else:
                startup_names.append(name)

    tensor_entries = {}
    with safe_open(source, framework="pt", device="cpu") as checkpoint:
        if startup_names:
            startup = {name: checkpoint.get_tensor(name) for name in startup_names}
            save_file(startup, destination / "non_block.safetensors")
            for name, tensor in startup.items():
                tensor_entries[name] = {
                    "file": "non_block.safetensors",
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype).replace("torch.", ""),
                }
            del startup
        for block_index in sorted(names_by_block, key=int):
            block_file = f"block_{block_index}.safetensors"
            block = {name: checkpoint.get_tensor(name) for name in names_by_block[block_index]}
            save_file(block, destination / block_file)
            for name, tensor in block.items():
                tensor_entries[name] = {
                    "file": block_file,
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype).replace("torch.", ""),
                }
            del block
            gc.collect()
            _guard(_memory_snapshot(), max_rss_mib, max_swap_mib)

    manifest = {
        "format_version": FORMAT_VERSION,
        "model": "wan-nvfp4",
        "source": identity,
        "tensors": tensor_entries,
        "block_files": {index: f"block_{index}.safetensors" for index in names_by_block},
        "created_at": time.time(),
        "metrics": {
            "duration_seconds": time.monotonic() - started,
            "memory": _memory_snapshot(),
        },
    }
    write_manifest(destination, manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max-rss-mib", type=int)
    parser.add_argument("--max-swap-mib", type=int)
    args = parser.parse_args()
    manifest = prepare(
        args.source,
        args.destination,
        force=args.force,
        max_rss_mib=args.max_rss_mib,
        max_swap_mib=args.max_swap_mib,
    )
    print(json.dumps({"status": "prepared", "blocks": len(manifest["block_files"]), "destination": str(args.destination.resolve())}))


if __name__ == "__main__":
    main()
