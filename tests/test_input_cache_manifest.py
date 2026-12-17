import pytest


from lightx2v.common.offload.input_cache_manifest import (
    validate_cache_manifest,
    write_cache_manifest,
)


def test_input_cache_manifest_reuses_matching_inputs(tmp_path):
    source = tmp_path / "audio.wav"
    source.write_bytes(b"audio")
    cache = tmp_path / "cache"
    (cache / "audio_embeddings.pt").write_bytes(b"cache")
    write_cache_manifest(
        cache,
        kind="longcat-audio",
        sources={"audio": source},
        parameters={"fps": 24, "segments": 5},
        artifacts=["audio_embeddings.pt"],
    )

    manifest = validate_cache_manifest(
        cache,
        kind="longcat-audio",
        sources={"audio": source},
        parameters={"fps": 24, "segments": 5},
    )

    assert manifest["kind"] == "longcat-audio"


def test_input_cache_manifest_invalidates_parameters_and_sources(tmp_path):
    source = tmp_path / "prompt.txt"
    source.write_text("prompt")
    cache = tmp_path / "cache"
    (cache / "prompt_cache.pt").write_bytes(b"cache")
    write_cache_manifest(
        cache,
        kind="longcat-prompt",
        sources={"prompt": source},
        parameters={"resolution": "480p"},
        artifacts=["prompt_cache.pt"],
    )

    with pytest.raises(ValueError, match="inputs"):
        validate_cache_manifest(
            cache,
            kind="longcat-prompt",
            sources={"prompt": source},
            parameters={"resolution": "720p"},
        )

    source.write_text("changed")
    with pytest.raises(ValueError, match="inputs"):
        validate_cache_manifest(
            cache,
            kind="longcat-prompt",
            sources={"prompt": source},
            parameters={"resolution": "480p"},
        )
