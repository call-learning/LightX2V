# Streaming checkpoint preparation

Large checkpoints can be prepared offline for bounded-memory loading. The
preparation command never replaces the source checkpoint:

```bash
uv run --no-sync python tools/prepare_wan_t5_checkpoint.py \
  --source models/Wan2.2-T2V-A14B/models_t5_umt5-xxl-enc-bf16.pth \
  --destination models/prepared/wan_t5_bf16
```

The destination contains a manifest, startup tensors, and block-level
safetensors files. The manifest records source size and modification time,
tensor shapes and dtypes, and the block-to-file mapping. A rerun with the same
source reuses a valid preparation; use `--force` only when intentionally
regenerating it.

Prepared artifacts are opt-in and must be validated against the source before
model allocation. The original `.pth` checkpoint remains the rollback path.
Do not run preparation during inference startup. The conversion can itself
require substantial CPU memory, so run it with host-memory and swap monitoring.

For Wan T5, select the prepared directory explicitly:

```json
{
    "t5_lazy_load": true,
    "t5_prepared_checkpoint": "/absolute/path/to/models/prepared/wan_t5_bf16"
}
```

`t5_lazy_load` without `t5_prepared_checkpoint` is rejected for `.pth`
checkpoints instead of attempting an incompatible safetensors read.

LongCat Video Avatar has a separate opt-in DiT path:

```json
{
    "streaming_dit_load": true
}
```

When the configured DiT checkpoint is a safetensors file or directory, this
loads weight leaves selectively instead of first constructing a complete CPU
state dictionary. The default eager path remains unchanged. This option does
not yet enable context parallelism, auxiliary-input caches, or automatic
quantization conversion.

LongCat auxiliary caches should be accompanied by a cache manifest containing
source identities and generation parameters. Changes to audio, prompt,
reference-image, resolution, frame, or segment inputs invalidate the cache
instead of silently reusing stale conditioning.
