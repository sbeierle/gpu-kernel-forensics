# Static Triage: `vllm#72991` — Token Corruption under `enable_adaptive_verification=true`

- **Upstream Issue:** https://github.com/vllm-project/vllm/issues/72991
- **Upstream Comment:** https://github.com/vllm-project/vllm/issues/72991#issuecomment-7564579875
- **Target Runtime & Tag:** `vllm` `v0.34.0` (regression baseline `v0.33.0`)
- **Hardware & Workload:** `4x NVIDIA GB200` (`SM100`, `TP=4` + EP), `RadixArk/GLM-5.3-NVFP4 @ 11af4cba` (`NVFP4` weights, `fp8_e4m3` KV cache), `FLASHINFER_MLA_SPARSE`
- **Verification Scope:** `static_audit`

## Symptom & Control Baseline

Enabling `enable_adaptive_verification: true` under `FLASHINFER_MLA_SPARSE` produces silent single-token corruption (duplicated lines, dropped delimiters, stray neighbor tokens) across both `method="mtp"` (15 broken `ast.parse` LiveCodeBench outputs vs. **0** with `adaptive=false`) and `method="dflash"` (9–12 broken outputs on `v0.34.0` vs. 1 on `v0.33.0`). Control arms in the report already rule out `OffloadingConnector` CPU KV offload, `NVFP4` quantization, sampling temperature, and the individual drafters when adaptive verification is disabled.

## Statically Eliminated Subsystems (`v0.34.0`)

| Subsystem | Inspected Location (`v0.34.0`) | Audit Result |
| :--- | :--- | :--- |
| **`BatchSharder` logit count reconstruction** | `vllm/v1/worker/gpu/sample/batch_shard.py:262-274`, `adaptive_verification.py:499-507` | Consistent: when `0 < budget < scheduled`, `compact_batch()` keeps `cu_num_logits_np` at scheduled counts, yielding `diff - scheduled + admitted == bonus + admitted`. |
| **Chunked rejection sampling** | `vllm/v1/worker/gpu/spec_decode/adaptive_verification.py:432`, `rejection_sampler.py:333-341` | Draft budget is hard-capped to `max_total_logits` in `get_num_tokens`, and `_verify_in_chunks` asserts against multi-chunk execution. |
| **Sampler output & logprob gathers** | `vllm/v1/worker/gpu/sample/batch_shard.py`, `model_runner.py:750` | Gathers index directly via device `cu_num_logits`; admitted counts are always copied to host when batch sharding is active. |
| **`SM100` DSA indexer decode bounds** | `vllm/v1/attention/backends/mla/indexer` (`metadata.py:89`) | Varlen decode path derives per-token causal lengths from device `query_start_loc`. |
| **Draft placement & scheduler rollback** | `vllm/v1/worker/gpu/input_batch.py`, `vllm/v1/core/sched/scheduler.py` | `combine_sampled_and_draft_tokens` uses device offsets; trimmed drafts count as rejected (`1 + accepted` net progress). |

## Remaining Isolation Targets (`4x GB200`)

1. **`ShardQ` × `enable_adaptive_verification`:** `sparse_mla_shard_q` became enabled by default in `v0.34.0`, matching the `v0.33.0 → v0.34.0` regression window. The `adaptive=false` control run clears `ShardQ` in isolation, but not the combined path (`--attention-config '{"sparse_mla_shard_q": false}'` with adaptive verification on).
2. **Target decode varlen FULL CUDA graphs (`varlen_decode=True`):** Adaptive verification switches target decode steps (`model_runner.py:787-809`) from request-keyed uniform graphs to token-keyed varlen FULL graphs replayed across varying request splits. Because `resolve_adaptive_cudagraph_mode` asserts full graphs, restricting capture sizes (rather than `--enforce-eager`) isolates this path.
3. **Indexer path confirmation:** Startup log line `DSA indexer decode path: use_flattening=... supports_varlen=...` to confirm the active `SM100` branch.
