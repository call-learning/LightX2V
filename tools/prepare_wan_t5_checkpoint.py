"""Prepare a Wan T5 checkpoint for block-wise CPU offload.

This command is intentionally offline. It never replaces the source checkpoint
and does not initialize CUDA.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from lightx2v.common.offload.prepared_checkpoint import (
    FORMAT_VERSION,
    source_identity,
    validate_manifest,
    write_manifest,
)


def _memory_snapshot():
    available = swap_used = None
    try:
        values = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            values[key] = int(value.split()[0])
        available = values.get("MemAvailable")
        swap_used = values.get("SwapTotal", 0) - values.get("SwapFree", 0)
    except (FileNotFoundError, ValueError):
        pass
    return {
        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "mem_available_kib": available,
        "swap_used_kib": swap_used,
    }


def _tensor_metadata(tensor):
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype).replace("torch.", "")}


def _current_limits(max_rss_mib, max_swap_mib):
    memory = _memory_snapshot()
    if max_rss_mib is not None and memory["max_rss_kib"] > max_rss_mib * 1024:
        raise MemoryError(f"Preparation RSS limit exceeded: {memory['max_rss_kib']} KiB > {max_rss_mib} MiB")
    if max_swap_mib is not None and memory["swap_used_kib"] is not None and memory["swap_used_kib"] > max_swap_mib * 1024:
        raise MemoryError(f"Preparation swap limit exceeded: {memory['swap_used_kib']} KiB > {max_swap_mib} MiB")


def prepare(source_path, destination, *, force=False, max_rss_mib=None, max_swap_mib=None):
    source = Path(source_path).resolve()
    destination = Path(destination).resolve()
    identity = source_identity(source)
    destination.mkdir(parents=True, exist_ok=True)

    existing = destination / "manifest.json"
    if existing.exists() and not force:
        try:
            manifest = validate_manifest(destination, source)
            print(json.dumps({"status": "already_prepared", "manifest": str(existing), "blocks": len(manifest.get("block_files", {}))}))
            return manifest
        except (FileNotFoundError, ValueError):
            pass

    progress_path = destination / "progress.json"
    progress = {"source": identity, "tensors": {}, "block_files": {}}
    if progress_path.exists() and not force:
        try:
            candidate = json.loads(progress_path.read_text())
            if candidate.get("source") == identity:
                progress = candidate
        except (OSError, json.JSONDecodeError):
            pass

    started = time.monotonic()
    checkpoint = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    _current_limits(max_rss_mib, max_swap_mib)
    if isinstance(checkpoint, dict) and isinstance(checkpoint.get("model_state"), dict):
        checkpoint = checkpoint["model_state"]
    if not isinstance(checkpoint, dict) or not all(isinstance(key, str) for key in checkpoint):
        raise TypeError("Wan T5 checkpoint must contain a tensor state dictionary")

    tensor_entries = {}
    block_files = {}
    startup = {}
    block_tensors = {}
    for name, tensor in checkpoint.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Checkpoint entry {name!r} is not a tensor")
        tensor = tensor.detach().cpu().contiguous()
        if name.startswith("blocks."):
            block_index = name.split(".", 2)[1]
            block_tensors.setdefault(block_index, {})[name] = tensor
        else:
            startup[name] = tensor

    if startup:
        startup_file = "startup.safetensors"
        if not (destination / startup_file).is_file() or not all(
            name in progress["tensors"] for name in startup
        ):
            save_file(startup, str(destination / startup_file))
        for name, tensor in startup.items():
            tensor_entries[name] = {"file": startup_file, **_tensor_metadata(tensor)}

    for block_index in sorted(block_tensors, key=int):
        filename = f"block_{block_index}.safetensors"
        if not (destination / filename).is_file() or block_index not in progress["block_files"]:
            save_file(block_tensors[block_index], str(destination / filename))
        block_files[block_index] = filename
        for name, tensor in block_tensors[block_index].items():
            tensor_entries[name] = {"file": filename, **_tensor_metadata(tensor)}
        progress.update({"tensors": tensor_entries, "block_files": block_files})
        progress_path.write_text(json.dumps(progress, indent=2, sort_keys=True) + "\n")
        _current_limits(max_rss_mib, max_swap_mib)

    manifest = {
        "format_version": FORMAT_VERSION,
        "model": "wan-t5",
        "source": identity,
        "tensors": tensor_entries,
        "block_files": block_files,
        "created_at": time.time(),
        "metrics": {
            "duration_seconds": time.monotonic() - started,
            "memory": _memory_snapshot(),
        },
    }
    write_manifest(destination, manifest)
    progress_path.unlink(missing_ok=True)
    del checkpoint, startup, block_tensors
    gc.collect()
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
    print(json.dumps({"status": "prepared", "blocks": len(manifest.get("block_files", {})), "destination": str(args.destination.resolve())}))


if __name__ == "__main__":
    main()
