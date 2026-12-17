# Spec Delta

## Purpose

Provide a bounded-memory checkpoint path that prevents large model
initialization from materializing multiple full CPU copies, while preserving
the existing eager-loading path for compatible deployments.

## ADDED Requirements

### Requirement: Checkpoint preparation is resumable and non-destructive
The system SHALL provide an offline preparation process that converts a supported checkpoint into indexed, block-addressable artifacts without modifying the source checkpoint.

#### Scenario: Prepare a supported checkpoint
- **WHEN** a user supplies a valid source checkpoint and destination directory
- **THEN** the process writes a manifest describing every tensor and its destination artifact, and leaves the source checkpoint unchanged

#### Scenario: Resume preparation
- **WHEN** preparation is rerun with an unchanged source checkpoint and existing valid artifacts
- **THEN** completed artifacts are reused and only missing or invalid artifacts are regenerated

### Requirement: Streaming loading SHALL bound checkpoint residency
The streaming loader SHALL construct supported models without retaining a complete checkpoint state dictionary alongside the fully materialized model.

#### Scenario: Load indexed shards
- **WHEN** a supported indexed checkpoint is loaded
- **THEN** the loader materializes one shard or block at a time, releases the temporary shard before continuing, and reports loading progress

#### Scenario: Lazy block loading
- **WHEN** a model is configured for block offload with a prepared block-addressable checkpoint
- **THEN** only startup-required tensors are loaded during initialization and block tensors are loaded when their block becomes active

### Requirement: Legacy checkpoints remain supported through explicit fallback
The system SHALL retain the existing eager-loading behavior for checkpoints and model paths that do not support streaming preparation, and SHALL identify the selected loading mode in logs.

#### Scenario: Unsupported checkpoint format
- **WHEN** streaming mode is requested for a checkpoint format without a supported reader
- **THEN** the system either selects the documented eager fallback or fails before model execution with an actionable format error

#### Scenario: Default configuration
- **WHEN** no streaming option is configured
- **THEN** the existing eager-loading path is selected with no change to model outputs or launch behavior

### Requirement: Configuration SHALL validate streaming options
Streaming configuration values SHALL be validated before checkpoint materialization, including source format, preparation directory, and incompatible combinations.

#### Scenario: Invalid preparation configuration
- **WHEN** a streaming option has an invalid path, missing manifest, or incompatible checkpoint format
- **THEN** startup fails with a configuration error before allocating the model weights

#### Scenario: Valid prepared configuration
- **WHEN** the manifest, source identity, and required artifacts match the requested model
- **THEN** startup accepts the configuration and uses the streaming path

### Requirement: Startup memory behavior SHALL be observable
The system SHALL record checkpoint phase, process identity or rank, resident memory, swap usage, and selected loading mode during prepared and eager startup benchmarks.

#### Scenario: Memory-safe startup benchmark
- **WHEN** a benchmark runs model initialization
- **THEN** it records enough samples to identify peak host memory, swap growth, per-rank loading, and the phase preceding any failure

#### Scenario: Abort threshold
- **WHEN** a configured host-memory or swap threshold is crossed during a guarded benchmark
- **THEN** the benchmark stops the child process, records the reason, and does not continue to inference

### Requirement: Model integrations SHALL preserve output contracts
Wan and future LongCat integrations SHALL preserve checkpoint tensor names, dtype/quantization contracts, model outputs, and existing eager-loading defaults when streaming is disabled.

#### Scenario: Wan T5 prepared loading
- **WHEN** a prepared Wan T5 checkpoint is loaded with streaming enabled
- **THEN** text encoder outputs use the same tensor shapes and supported dtype semantics as the eager path within the documented numerical tolerance

#### Scenario: LongCat reuse
- **WHEN** LongCat uses the common streaming loader with its indexed quantized shards
- **THEN** its model-specific quantization metadata and shard assignment remain intact without requiring Wan-specific checkpoint assumptions

### Requirement: Distributed startup SHALL bound per-rank checkpoint residency
Distributed model startup SHALL avoid retaining a complete CPU checkpoint copy in every rank when a supported indexed or prepared loading path is selected.

#### Scenario: Native Wan NVFP4 distributed loading
- **WHEN** two or more ranks load a supported Wan NVFP4 DiT checkpoint
- **THEN** each rank assigns one indexed shard at a time, releases temporary shard data before the next shard, and reports rank-specific loading progress

#### Scenario: Distributed memory guard
- **WHEN** host RAM or swap crosses a configured startup threshold on any rank
- **THEN** the coordinated launch stops all ranks before text encoding or denoising and records the abort reason

### Requirement: Steady-state distributed residency SHALL be distinguished from load peaks
The benchmark and loading contract SHALL report transient checkpoint-loading memory separately from steady-state per-rank model residency.

#### Scenario: Successful distributed initialization
- **WHEN** all ranks finish loading without crossing startup thresholds
- **THEN** the record includes per-rank peak RSS, swap growth, GPU memory, initialization duration, and the selected loading mode

#### Scenario: Loading peak exceeds capacity
- **WHEN** transient loading memory exceeds the host budget even though the final model could fit
- **THEN** the run is classified as a loading-capacity failure rather than an inference OOM
