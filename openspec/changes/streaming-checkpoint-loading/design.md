# Design

## Context

The current Wan T5 path calls `load_weights()` for the 11 GiB `.pth`
checkpoint, which uses `torch.load()` and returns a complete CPU state
dictionary. CPU-offload then creates model/offload buffers from that
dictionary. The current `t5_lazy_load` option assumes safetensors block files
and is not compatible with the installed `.pth` checkpoint; it also loads the
full dictionary before entering lazy block mode.

LongCat-Video provides two relevant patterns: meta-device construction followed
by one-shard-at-a-time indexed safetensors loading, and precomputed auxiliary
inputs. LightX2V already has custom `WeightModule` containers, lazy block
lookup for safetensors directories, CPU offload managers, and benchmark
profiling that should be reused rather than replaced.

## Goals / Non-Goals

**Goals:**

- Prevent full T5 checkpoint dictionaries from overlapping with complete model
  buffers during supported startup paths.
- Provide a reusable indexed/block checkpoint contract for Wan first and
  LongCat later.
- Keep eager loading as the default and preserve existing checkpoint names and
  outputs.
- Make startup memory and swap behavior measurable and abortable.

**Non-Goals:**

- Automatically enabling streaming for existing deployments.
- Changing Wan denoising, attention, quantization, or FFN behavior.
- Implementing the complete LongCat feature/cache integration in this change.
- Introducing shared CPU weight arenas or changing sequence-parallel semantics.
- Copying the standalone LongCat service or dependency environment.

## Decisions

### Use a prepared block directory plus manifest

The preparation tool will emit an immutable manifest containing source
identity, tensor names, shapes, dtypes, format version, and block-to-file
mapping. Block files will use safetensors so existing `get_source_tensor`
directory lookup can be reused. Non-block tensors will be stored in a small
startup artifact or a separately indexed shard.

**Alternative considered:** keep the `.pth` file and use `torch.load(...,
mmap=True)`. This can reduce physical residency but does not provide the
existing block lookup contract and still leaves format-dependent serialization
behavior. It remains a possible optimization, not the primary format.

### Load non-block tensors separately in Wan T5 lazy mode

The T5 loader will avoid calling the full-dictionary loader when a valid
prepared directory is selected. It will load only startup tensors, construct
the model/offload slots, and let block modules read their matching block file
on demand. The eager path will continue using the existing `.pth` loader.

**Alternative considered:** convert `.pth` to one large safetensors file and
reuse the current flag. This fixes the header-format error but not the full
state-dictionary peak, so it is insufficient by itself.

### Keep the common interface format-neutral

Common utilities will expose checkpoint metadata, shard iteration, source
identity validation, and bounded cleanup. Model integrations will decide which
tensors are startup-required and how blocks map to modules. This prevents
Wan-specific T5 naming assumptions from leaking into LongCat.

### Use LongCat's meta/shard pattern for future DiT integrations

LongCat's meta-device construction and indexed one-shard-at-a-time assignment
will be documented as the next consumer of the common interface. It will not
be copied wholesale into Wan, whose native NVFP4 weight modules have different
buffer and quantization contracts.

### Add a Wan native NVFP4 DiT adapter

The Wan adapter will preserve the existing custom `WeightModule` and native
NVFP4 assignment contracts, but replace full-checkpoint CPU materialization
with an indexed shard iterator. Model containers will be constructed without
materializing checkpoint tensors, each shard will be loaded and assigned to the
required leaves, and the temporary shard will be released before continuing.
The default eager path remains unchanged.

This reduces transient startup residency; it does not make sequence
parallelism shard the model weights or eliminate steady-state per-rank model
residency. Those remain separate measured concerns.

**Alternative considered:** only load T5 on rank 0. The guarded experiment
showed this is insufficient because both ranks still duplicate the native NVFP4
DiT checkpoint load.

### Coordinate distributed startup guards

The launcher and benchmark harness will treat startup memory thresholds as a
coordinated rank-wide condition. A rank that crosses a threshold must signal
abort and terminate peer ranks before later pipeline phases begin. Logging will
separate checkpoint-load peaks from text encoder, denoising, and VAE phases.

### Treat cache generation as a separate capability

Prompt, audio, and image-latent caches from LongCat reduce preprocessing and
runtime auxiliary-model residency. They will remain separate optional
artifacts, with their own invalidation keys, rather than being coupled to
checkpoint preparation.

## Risks / Trade-offs

- [Risk] A prepared directory can be stale or incomplete. → Store source
  identity and validate every required artifact before model allocation.
- [Risk] Lazy disk reads can increase first-use latency. → Record block-load
  timing and retain eager mode as the default fallback.
- [Risk] A safetensors conversion may require substantial RAM once. → Run it as
  an explicit offline preparation command with its own resource guard; never
  perform conversion during inference startup.
- [Risk] T5 tensor naming or block layout may differ between checkpoints. →
  Validate tensor inventory and fail before execution when the manifest does
  not match the selected model.
- [Risk] LongCat quantization metadata may not match Wan's native operators. →
  Keep model-specific adapters and validate dtype, scale, and assignment
  contracts independently.
- [Risk] Distributed ranks may still duplicate non-streamed DiT weights. →
  Measure per-rank RSS separately and defer shared-weight changes to a later
  change.

## Migration Plan

1. Add the preparation command and generate a candidate Wan T5 artifact in a
   separate directory; never overwrite the original `.pth`.
2. Add opt-in configuration and validate the manifest without loading the
   model.
3. Run CPU-only inventory and manifest checks.
4. Run a guarded single-GPU initialization comparison: eager versus prepared
   loading, recording RSS, swap, and startup phase.
5. Only after successful single-GPU startup, test text encoding and then full
   inference.
6. Roll back by removing the streaming option; the original eager path and
   source checkpoint remain available.
7. Add and CPU-test the Wan NVFP4 indexed loader before any new dual-rank run.
8. Run guarded single-rank and dual-rank initialization tests; stop on swap
   growth before allowing text encoding or denoising.
9. Port the common loader refinements to LongCat's native quantized shard path
   and validate its model-specific metadata contracts.
