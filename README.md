# GPU Kernel Forensics

Root-cause investigations and standalone reproduction harnesses for LLM inference runtimes (**vLLM**, **SGLang**, **TensorRT-LLM**, **FlashInfer**) on **NVIDIA CUDA** and **AMD ROCm**.

## Scope

This repository documents isolated runtime and kernel bugs with minimal, zero-dependency Python reproducers (`harnesses/`) so maintainers and hardware owners can verify root causes quickly without digging through full serving stacks.

## Investigations & Active Triage

| Case | Target | Hardware / Stack | Failure Signature | Scope | Report & Upstream |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`CASE-020`** | **`vllm#72991`** (`v0.34.0`) | `4x NVIDIA GB200` (`SM100`, `TP=4`), `GLM-5.3-NVFP4`, `FLASHINFER_MLA_SPARSE` | Silent token duplication/truncation under `enable_adaptive_verification=true` (`MTP` & `DFlash`) | `static_audit` | [Triage Report](audits/triage-notes/vllm_72991_adaptive_verification.md) · [Upstream Comment](https://github.com/vllm-project/vllm/issues/72991#issuecomment-7564579875) |
| **`CASE-021`** | **`flashinfer#10695`** (`fef5cf793`) | `4x NVIDIA GB200` / `GB300` / `Rubin` (`SM100`/`103`/`107`, `EP=4`), `moe_ep` (`nvlink_one_sided` + `prims_ts`) | Post-autotune `CUDAGraph` capture invalidation amplified by asymmetric `barrier` vs. `all_gather_object` into 300s dispatch traps, `SIGSEGV`, or 256 TiB OOM | `static_audit` | [Audit Report](audits/distributed-sync/flashinfer_10695_moe_ep_prims_ts_hang.md) · [Upstream](https://github.com/flashinfer-ai/flashinfer/issues/10695#issuecomment-HIER_ID_EINSETZEN) |
| `CASE-022` | [flashinfer#10768](https://github.com/flashinfer-ai/flashinfer/issues/10768) (`22e2fef3a`) | NVIDIA SM100 / SM103 / SM107, `cutedsl_low_latency` `mm_fp4` / `mm_mxfp8` / block-scaled `tgv_gemm_sm100` | Block scales off a 16-byte boundary pass requirement gates (incl. `backend="auto"`); raw TMA scale pointers (`assumed_align=32/16`) risk rounded-down misreads | `static_audit`, `cpu_mirror` | [Audit Report](audits/memory-alignment/flashinfer_10768_cutedsl_low_latency_descale_align.md) · [CPU Harness](harnesses/flashinfer_10768_descale_align_audit.py) · [SM100 Probe](harnesses/flashinfer_10768_sm100_probe.py) · [Upstream Comment](https://github.com/flashinfer-ai/flashinfer/issues/10768#issuecomment-7658016935) |

## Repository Layout

| Directory | Contents |
| :--- | :--- |
| [`audits/cuda-graphs/`](audits/cuda-graphs/) | Graph capture/replay failures, module lifecycle issues, and static graph workspace limits. |
| [`audits/workspaces-and-tiles/`](audits/workspaces-and-tiles/) | Split-K scratch sizing, shared-memory bounds, register pressure, and tile alignment bugs. |
| [`audits/state-and-strides/`](audits/state-and-strides/) | Non-contiguous tensor reads, dropped in-place updates, and uninitialized reduction buffers. |
| [`audits/distributed-sync/`](audits/distributed-sync/) | Cross-rank collective mismatches, barrier epoch collisions, and multi-worker startup hangs. |
| [`audits/triage-notes/`](audits/triage-notes/) | Phase-marker traces and eliminated hypotheses from multi-node / multi-backend triage. |
| [`harnesses/`](harnesses/) | Self-contained, single-file reproduction scripts (`templates/standalone_repro_template.py`). |

## Verification Standards

1. **Exact versioning:** Every report pins the target commit SHA/tag, driver, CUDA/ROCm, and PyTorch versions.
2. **Caller fidelity:** Reproducers mirror actual launcher tile sizes, padded shapes, and graph-capture constraints.
3. **Positive control first:** Harnesses intentionally trigger a known failure mode before validating a passing path.
4. **Explicit tolerances:** Numerical checks report `max_abs_diff` and `atol`/`rtol` against an `FP32` reference.
5. **Clear scope labels:** Measurements are explicitly tagged as `static_audit`, `cpu_mirror`, `local_gpu`, or `target_hw`.

## Archive (Volume 1)

Earlier chronological case logs (`CASE-001` through `CASE-019`) and initial upstream patches are preserved in [`sbeierle/inference-fail-lab`](https://github.com/sbeierle/inference-fail-lab).

## Maintainer

**Stefan Beierle** — Independent AI Systems & GPU Runtime Analyst
