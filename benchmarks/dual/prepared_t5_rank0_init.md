# Dual-GPU prepared-T5 initialization result

Configuration:

`configs/wan22/extreme/wan_moe_t2v_nvfp4_5060_dual_prepared_t5_rank0.json`

The run used two ranks, prepared T5 artifacts, `t5_rank0_only=true`, and the
existing Wan sequence-parallel configuration. It was guarded and stopped before
T5 loading or denoising.

- Both ranks loaded the high NVFP4 checkpoint.
- Both ranks loaded the low NVFP4 checkpoint.
- Available RAM fell from approximately 53 GiB to 22 GiB.
- Swap rose from approximately 9 MiB to 1.08 GiB.
- The memory guard terminated the process.
- Both GPUs returned to idle and no output video was created.

Conclusion: rank-0-only prepared T5 removes the T5 duplication risk, but
sequence-parallel startup still duplicates enough DiT checkpoint/model state to
enter swap. Do not retry dual-GPU initialization until DiT loading uses a
LongCat-style meta/shard or shared-weight path.
