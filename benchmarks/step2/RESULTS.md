# Step 2 result: prepared T5 and FFN chunking

Workload: Wan2.2 T2V, seed 42, 832x480, 49 frames, four denoising steps,
single RTX 5060 Ti, CUDA device 0.

## Prepared T5 baseline

- Config: `wan_moe_t2v_nvfp4_5060_t5_prepared.json`
- Model loading: 35.12 s
- Text encoder: 1.82 s
- Denoising: 7.95, 6.16, 7.38, 6.18 s
- VAE: 8.05 s
- Total: 76.84 s
- Peak GPU memory: 15,050 MiB
- Minimum available host memory: approximately 30.7 GiB
- Peak swap used: 9 MiB
- Output: `save_results/step2_prepared_baseline.mp4`

## Prepared T5 + FFN chunking

- Config: `wan_moe_t2v_nvfp4_5060_t5_prepared_ffn_chunked.json`
- `ffn_chunk_size`: 8192
- Model loading: 26.02 s
- Text encoder: 2.01 s
- Denoising: 6.80, 5.71, 6.93, 5.72 s
- VAE: 7.99 s
- Total: 64.35 s
- Peak GPU memory: 15,050 MiB
- Minimum available host memory: approximately 30.2 GiB
- Peak swap used: 9 MiB
- Output: `save_results/step2_prepared_ffn_chunked.mp4`

The two output MP4 files are byte-identical. Both pass H.264/832x480/49-frame
inspection. No dual-GPU workload was launched.

The previously generated eager-path baseline
`save_results/wan22_a14b_nvfp4_5060.mp4` has the same SHA-256 as the prepared
baseline, providing an output-contract comparison without repeating the
unsafe eager startup.
