"""Manifests and bounded-memory access for prepared checkpoints."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from safetensors import safe_open

MANIFEST_NAME = "manifest.json"
FORMAT_VERSION = 1


def source_identity(path: str | os.PathLike) -> dict:
    """Return a cheap identity suitable for invalidating prepared artifacts."""
    source = Path(path).resolve()
    stat = source.stat()
    return {
        "path": str(source),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def manifest_digest(manifest: dict) -> str:
    payload = dict(manifest)
    payload.pop("manifest_digest", None)
    return hashlib.sha256(_canonical_json(payload)).hexdigest()


def write_manifest(destination: str | os.PathLike, manifest: dict) -> Path:
    path = Path(destination)
    path.mkdir(parents=True, exist_ok=True)
    output = dict(manifest)
    output["format_version"] = FORMAT_VERSION
    output["manifest_digest"] = manifest_digest(output)
    manifest_path = path / MANIFEST_NAME
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    temporary.replace(manifest_path)
    return manifest_path


def read_manifest(directory: str | os.PathLike) -> dict:
    path = Path(directory) / MANIFEST_NAME
    try:
        manifest = json.loads(path.read_text())
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Prepared checkpoint manifest not found: {path}") from error
    if manifest.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"Unsupported prepared checkpoint format: {manifest.get('format_version')!r}")
    if manifest.get("manifest_digest") != manifest_digest(manifest):
        raise ValueError(f"Prepared checkpoint manifest digest mismatch: {path}")
    return manifest


def validate_manifest(directory: str | os.PathLike, source: str | os.PathLike | None = None) -> dict:
    root = Path(directory)
    manifest = read_manifest(root)
    if source is not None and manifest.get("source") != source_identity(source):
        raise ValueError("Prepared checkpoint source identity does not match the requested source")

    files = {entry["file"] for entry in manifest.get("tensors", {}).values()}
    files.update(manifest.get("block_files", {}).values())
    missing = sorted(str(root / name) for name in files if not (root / name).is_file())
    if missing:
        raise FileNotFoundError(f"Prepared checkpoint artifacts are missing: {missing[:5]}")
    return manifest


class PreparedCheckpoint:
    """Read prepared checkpoint metadata and load selected safetensors tensors."""

    def __init__(self, directory: str | os.PathLike, source: str | os.PathLike | None = None):
        self.directory = Path(directory)
        self.manifest = validate_manifest(self.directory, source)

    @property
    def tensor_names(self):
        return tuple(self.manifest.get("tensors", {}))

    @property
    def block_indices(self):
        return tuple(sorted(int(index) for index in self.manifest.get("block_files", {})))

    def tensor_file(self, name: str) -> Path:
        try:
            return self.directory / self.manifest["tensors"][name]["file"]
        except KeyError as error:
            raise KeyError(f"Prepared checkpoint is missing tensor: {name}") from error

    def block_file(self, block_index: int) -> Path:
        try:
            return self.directory / self.manifest["block_files"][str(block_index)]
        except KeyError as error:
            raise KeyError(f"Prepared checkpoint is missing block: {block_index}") from error

    def load_tensors(self, names: list[str] | tuple[str, ...]):
        """Load only the requested tensors, grouped by prepared artifact."""
        grouped = {}
        for name in names:
            grouped.setdefault(self.tensor_file(name), []).append(name)
        tensors = {}
        for path, path_names in grouped.items():
            with safe_open(path, framework="pt", device="cpu") as source:
                for name in path_names:
                    tensors[name] = source.get_tensor(name)
        return tensors

    def load_block(self, block_index: int):
        """Load one block and release its file handle before returning."""
        path = self.block_file(block_index)
        names = [
            name
            for name, metadata in self.manifest["tensors"].items()
            if metadata["file"] == path.name
        ]
        return self.load_tensors(names)
