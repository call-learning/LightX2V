"""Invalidation metadata for precomputed model inputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

MANIFEST_NAME = "manifest.json"
FORMAT_VERSION = 1


def file_identity(path: str | Path) -> dict:
    source = Path(path).resolve()
    stat = source.stat()
    return {"path": str(source), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_cache_manifest(directory, *, kind, sources, parameters, artifacts):
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format_version": FORMAT_VERSION,
        "kind": kind,
        "sources": {name: file_identity(path) for name, path in sources.items()},
        "parameters": parameters,
        "artifacts": artifacts,
    }
    manifest["manifest_digest"] = _digest(manifest)
    path = root / MANIFEST_NAME
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)
    return path


def validate_cache_manifest(directory, *, kind, sources, parameters):
    root = Path(directory)
    path = root / MANIFEST_NAME
    try:
        manifest = json.loads(path.read_text())
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Cache manifest not found: {path}") from error
    digest = manifest.get("manifest_digest")
    payload = dict(manifest)
    payload.pop("manifest_digest", None)
    if manifest.get("format_version") != FORMAT_VERSION or digest != _digest(payload):
        raise ValueError(f"Cache manifest is invalid: {path}")
    expected_sources = {name: file_identity(source) for name, source in sources.items()}
    if manifest.get("kind") != kind or manifest.get("sources") != expected_sources or manifest.get("parameters") != parameters:
        raise ValueError(f"Cache inputs do not match manifest: {path}")
    missing = [str(root / artifact) for artifact in manifest.get("artifacts", []) if not (root / artifact).is_file()]
    if missing:
        raise FileNotFoundError(f"Cache artifacts are missing: {missing[:5]}")
    return manifest
