# GPU Kernel Forensics

Cross-layer root-cause analysis, hypothesis verification, and standalone diagnostic harnesses for LLM inference runtimes (**vLLM**, **SGLang**, **TensorRT-LLM**, **FlashInfer**) across **NVIDIA CUDA** (Blackwell / Hopper) and **AMD ROCm** (CDNA / RDNA).

## Focus

Modern GPU serving failures rarely originate inside pure math routines. Most severe incidents occur at **abstraction boundaries** — where Python schedulers, tensor layouts, FFI guards, or CUDA/HIP graph capture make implicit assumptions about physical hardware buffers, occupancy, or cross-rank synchronization.

This repository focuses on:
1. **Hypothesis-Driven Root-Cause Audits:** Tracing symptoms from serving logs down to exact C++/CUDA/HIP/PTX dispatch contracts.
2. **Standalone Diagnostic Harnesses:** Self-contained, zero-framework-dependency Python scripts (`harnesses/`) with mandatory positive controls and explicit numerical tolerances so maintainers and hardware owners can verify claims in seconds.

## Failure Taxonomy

| Directory | Failure Class | Typical Boundary Collision |
| :--- | :--- | :--- |
| [`audits/01-cuda-graph-and-lifetime/`](audits/01-cuda-graph-and-lifetime/) | **CUDA/HIP Graph & Lifetime** | Program eviction (`cuModuleUnload`), fixed graph workspaces, or stale addresses during `cuGraphLaunch` replay. |
| [`audits/02-tile-grid-and-workspace-bounds/`](audits/02-tile-grid-and-workspace-bounds/) | **Tile, Grid & Workspace Bounds** | VGPR register spills on odd batch sizes, shared-memory caps (`< 128 KiB`), or unaligned tile dimensions. |
| [`audits/03-silent-state-and-stride-drift/`](audits/03-silent-state-and-stride-drift/) | **Silent State & Stride Drift** | Uninitialized split-K reductions, stale epoch barriers, dropped in-place mutations, or non-contiguous byte reads. |
| [`audits/04-ownership-and-cross-rank-sync/`](audits/04-ownership-and-cross-rank-sync/) | **Ownership & Cross-Rank Sync** | Asymmetric TP/EP collective counts, pure-NCCL CPU tensor broadcasts, or multi-PID driver context multipliers. |
| [`audits/05-harness-artifacts-and-triage/`](audits/05-harness-artifacts-and-triage/) | **Harness Artifacts & Triage** | Eager CUPTI launch-skew illusions, padding-masked benchmarks, and disproved hypotheses kept for forensic discipline. |

## Forensic Ground Rules

1. **Pin exact state:** Record repo commit SHA / tag, driver, CUDA/ROCm, PyTorch, and compiler/DSL versions.
2. **Mirror the real caller:** Match launcher tile sizes, padded dimensions, grid shapes, and graph-capture semantics.
3. **Mandatory positive control:** Every harness must first fail on a known-broken condition or deliberately corrupted input before trusting a passing result.
4. **Explicit FP32 tolerances:** Report `max_abs_diff` and `rtol`/`atol` against an `FP32` reference; reserve "bitwise identical" strictly for exact matches.
5. **Label verification scope:** Explicitly separate `static_audit`, `cpu_mirror`, `local_gpu`, and `target_hw` measurements.

## Archive (Volume 1)

Earlier chronological investigations (`CASE-001` through `CASE-019`) and initial upstream PRs are preserved in [`sbeierle/inference-fail-lab`](https://github.com/sbeierle/inference-fail-lab).

## Author

**Stefan Beierle** — Independent AI Systems & Runtime Failure Analyst  
Focus: Cross-layer GPU runtime forensics, mechanistic LLM activation steering, air-gapped serving infrastructure.
