# CASE-024: `flashinfer-ai/flashinfer#10731` - B200 In-Process Autotuner Silent Fallback to `tactic=-1`

- **Upstream Issue:** https://github.com/flashinfer-ai/flashinfer/issues/10731
- **Hardware / Target:** NVIDIA B200 (`SM100`), `flashinfer-python` without `flashinfer-jit-cache`
- **Cross-Layer Boundary:** Layer 4 (`nvcc` / JIT compilation lifecycle) x Layer 6 (`AutoTuner.choose_best_kernel` dispatch)
- **Standalone Harness:** [`harnesses/flashinfer_10731_autotune_tactic_audit.py`](../harnesses/flashinfer_10731_autotune_tactic_audit.py)

---

## 1. Root Cause

During in-process autotuning (`AutoTuner.choose_best_kernel` in `flashinfer/autotuner.py`), FlashInfer appends a `tactic=-1` default fallback candidate per tunable runner and profiles candidate tactics across tuning buckets (e.g. `M in (1, 2)` for `mm_fp4` / `trtllm_fp4_block_scale_moe`).

Without the `flashinfer-jit-cache` wheel on B200 (`SM100`), `nvcc` must compile JIT utility modules on the fly - specifically `delayStream.cu` via `get_trtllm_utils_module()` inside `_profile_single_kernel`, before warmup/timing begins. If that pre-warmup compilation aborts, `_profile_single_kernel` exits before benchmarking any candidate and silently falls back to `tactic=-1` for all buckets (log signature: `4` default tactics built, `0` profiled winners).

---

## 2. Why This Matters at `M = 1, 2`

Small-batch decode (`M = 1, 2`) has low arithmetic intensity (roughly 2 FLOPs/byte) and sits in the memory-bound regime. Falling back to `tactic=-1` keeps results numerically correct but gives up tile and split-K selection tuned for HBM3e bandwidth. The performance cost is not measured here.

*(Static analysis; the harness models the fallback contract, it does not execute FlashInfer code.)*