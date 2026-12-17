# Wan NVFP4 dual-GPU streaming result

Configuration:

`configs/wan22/extreme/wan_moe_t2v_nvfp4_5060_dual_streaming.json`

The high and low NVFP4 checkpoints were prepared into 40 block files each.
The run used two sequence-parallel ranks, prepared T5 rank-0 loading, and
Wan's existing block offload contract.

- Both ranks completed high/low DiT block loading.
- Full four-step denoising completed.
- VAE decoding completed.
- Output: `save_results/dual_streaming_should_not_reach.mp4`
- Output format: H.264, 832x480, 49 frames.
- Peak sampled GPU 0 memory: 5,572 MiB.
- Peak sampled GPU 1 memory: 5,428 MiB.
- Minimum available host memory: approximately 48.5 GiB.
- Swap remained at the pre-existing approximately 292 MiB baseline.
- Both ranks exited cleanly and GPUs returned to idle.

This is the first successful dual-rank Wan startup and generation after
replacing monolithic NVFP4 checkpoint loading with prepared block directories.

## Observed rerun

The repeat run was executed with the repository `gpu_watch.py` capture/check
workflow using both GPU UUIDs and a dedicated host task root.

- Task exit status: 0.
- `gpu_watch check`: `resources_clear=true`, `no_conflict_observed`.
- The output was byte-identical to the prior dual streaming output.
- No foreign GPU process was observed during the measured interval.
