# Tasks

## 1. Checkpoint inventory and preparation

- [x] 1.1 Define the prepared-checkpoint manifest schema, source identity fields, tensor inventory, and block mapping; verify malformed and stale manifests are rejected by CPU-only tests.
- [x] 1.2 Implement a non-destructive Wan T5 `.pth` preparation command that emits startup tensors and per-block safetensors artifacts; verify source bytes and tensor names remain unchanged.
- [x] 1.3 Make preparation resumable and resource-guarded; verify interrupted preparation can resume and records peak RSS, swap, duration, and exit status.
- [x] 1.4 Add CPU-only inventory tests for shapes, dtypes, required T5 blocks, and missing-artifact diagnostics; verify no CUDA device is initialized.
- [x] 1.5 Document the preparation command, output directory contract, invalidation conditions, and rollback to the original checkpoint; verify commands are reproducible without modifying model files.

## 2. Common streaming loader

- [x] 2.1 Add format-neutral metadata and shard/block iteration utilities using existing LightX2V weight abstractions; verify one-at-a-time release with synthetic multi-shard fixtures.
- [x] 2.2 Add source identity and manifest compatibility validation before model allocation; verify mismatched checkpoint, dtype, architecture, and format versions fail early.
- [x] 2.3 Add bounded cleanup and loading-mode/progress diagnostics for single-process and rank-aware startup; verify logs identify phase, rank, RSS, swap, and selected eager/streaming mode.
- [x] 2.4 Preserve the default eager path and add regression tests for eager loading behavior; verify existing configuration without streaming options is unchanged.

## 3. Wan T5 integration

- [x] 3.1 Add an opt-in Wan T5 streaming configuration that loads startup tensors without materializing the complete `.pth` state dictionary; verify model construction succeeds against a synthetic prepared checkpoint.
- [x] 3.2 Reuse block-wise lazy loading for prepared T5 block artifacts and preserve CPU offload lifecycle semantics; verify blocks are loaded and released in the expected order.
- [x] 3.3 Add explicit format handling so `.pth` streaming requests select the prepared path or produce an actionable error rather than a safetensors header failure; verify both fallback branches.
- [ ] 3.4 Add Wan text-encoder numerical comparison tests between eager and prepared loading using fixed tokens and documented tolerances; verify output shapes, dtype contracts, and finite values.
- [x] 3.5 Run a guarded single-GPU initialization comparison after implementation; verify lower peak RSS/swap than the current eager baseline before allowing denoising.
- [x] 3.6 Run fixed 832×480, 49-frame Wan generation with identical prompt and seed in eager and streaming modes; verify video validity, denoising latency, VAE/encoding timing, peak GPU memory, and output review status.
- [x] 3.7 Inventory Wan high/low NVFP4 checkpoint tensor shards and native weight-leaf assignment contracts; verify the inventory is complete without loading model weights.
- [x] 3.8 Implement opt-in Wan NVFP4 indexed shard loading with lightweight custom-container construction and one-shard-at-a-time assignment; verify eager loading remains the default.
- [x] 3.9 Add CPU synthetic multi-shard tests for Wan NVFP4 tensor names, scales, biases, and leaf assignment; verify temporary shard objects are released between assignments.
- [x] 3.10 Run a guarded single-GPU Wan NVFP4 initialization comparison; verify loading RSS and swap peaks are recorded separately from steady-state model residency.

## 4. LongCat reuse preparation

- [x] 4.1 Map LongCat meta construction, indexed quantized safetensors loading, CPU auxiliary offload, and precomputed input caches onto the common loader interfaces; verify the mapping does not copy standalone service code.
- [x] 4.2 Add a LongCat model-specific shard-assignment adapter that preserves quantization metadata and sensitive-layer contracts; verify synthetic shard loading and tensor assignment per rank.
- [x] 4.3 Add LongCat cache manifest/invalidation handling for prompt, audio, and image-latent inputs; verify cache reuse and regeneration when source inputs or resolution change.
- [ ] 4.4 Add LongCat correctness, memory, latency, and segmented-continuation benchmark records; verify short and long continuation outputs are valid and per-rank memory traces are retained.

## 5. Distributed safety and integration

- [x] 5.1 Add guarded startup controls for host-RAM, swap, timeout, and child-process cleanup; verify threshold crossing aborts before inference and leaves GPUs/processes released.
- [x] 5.2 Validate optional rank-0-only T5 loading with prepared artifacts without changing default sequence-parallel behavior; verify text contexts are identical within tolerance on all ranks.
- [x] 5.3 Measure single-rank and two-rank RSS, swap, GPU memory, initialization time, denoising latency, and numerical results; verify no dual-GPU run proceeds when preflight thresholds fail.
- [ ] 5.4 Run the complete regression suite and review all benchmark artifacts; verify eager configurations, FFN chunking, Wan streaming, and LongCat adapters remain independently selectable.
- [x] 5.5 Run guarded dual-rank initialization with the Wan NVFP4 streaming path; verify both ranks complete loading without sustained swap before allowing text encoding.
