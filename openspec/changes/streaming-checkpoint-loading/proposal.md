# Proposal

## Why

Large LightX2V checkpoints are currently materialized as full CPU state
dictionaries before model buffers are populated. On a 64 GiB host, the Wan2.2
T2V NVFP4 weights plus the 11 GiB BF16 T5 checkpoint create transient copies
large enough to exhaust RAM and drive the workstation into swap before GPU
inference begins. Prepared T5 loading fixes the single-GPU startup path, but a
guarded dual-rank test confirmed that both ranks still duplicate native NVFP4
DiT loading and enter swap. LongCat-Video demonstrates a safer pattern—meta
construction, indexed safetensors shards, one-shard-at-a-time assignment, and
precomputed auxiliary inputs—that should become reusable LightX2V capability.

## What Changes

- Add a reusable streaming checkpoint-loading contract for indexed safetensors
  and block-level weight sources.
- Add a Wan T5 preparation and loading path that avoids full `.pth` state-dict
  materialization during startup.
- Add a Wan native NVFP4 DiT loading path that bounds transient per-rank
  checkpoint residency during distributed startup.
- Support offline conversion of the current Wan T5 checkpoint into a format
  suitable for block-wise lazy loading.
- Preserve existing eager loading and launch configurations as backward-
  compatible defaults.
- Add bounded-memory startup diagnostics and benchmark records for RSS, swap,
  checkpoint phases, and per-rank loading.
- Align the LongCat loader adapter with the reference project's meta/shard
  loading pattern without copying its standalone service.
- Keep the existing FFN chunking optimization independent from checkpoint
  loading so activation-memory and host-loading changes can be measured
  separately.

## Capabilities

### New Capabilities

- `streaming-checkpoint-loading`: Bounded-memory, indexed, block-wise model
  checkpoint preparation and loading with safe eager-loading fallbacks.

### Modified Capabilities

None.

## Impact

- Affected areas include common checkpoint/offload utilities, Wan T5 loading,
  model initialization, benchmark tooling, and optional model configuration.
- The initial production adapters target Wan2.2 T2V and the existing LongCat
  Video Avatar runner because both expose the relevant loading contracts.
- No new runtime dependency or checkpoint replacement is required by default.
- The change does not alter model quality, denoising schedules, attention
  backends, or existing eager-loading behavior.
- Non-goals are implementing the complete LongCat feature/cache integration,
  changing dual-GPU sequence-parallel semantics, or automatically enabling
  CPU weight sharing.
