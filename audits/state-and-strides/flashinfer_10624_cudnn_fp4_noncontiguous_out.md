# CASE-027: `flashinfer-ai/flashinfer#10624` — `mm_fp4(backend="cudnn")` Non-Contiguous `out` Corruption without Override-Shape (`PR #10784`, Merged)

- **Upstream Issue:** https://github.com/flashinfer-ai/flashinfer/issues/10624
- **Upstream Fix PR:** https://github.com/flashinfer-ai/flashinfer/pull/10784 (**Merged**, 2026-12-15)
- **Related:** https://github.com/flashinfer-ai/flashinfer/pull/8083
- **Hardware / Target:** NVIDIA Blackwell (`SM100` / `SM103`), `flashinfer.gemm.mm_fp4` cuDNN backend (`cuDNN < 9.23.1` and `tactic=-1` fallback path on `cuDNN >= 9.23.1`)
- **Cross-Layer Boundary:** Layer 6 (Python backend requirement & `backend="auto"` dispatch) × Layer 7 (`CudnnFp4GemmRunner` graph cache & `tactic=-1` fallback) × Layer 8 (cuDNN inferred packed row-major output layout vs. strided view pointer)
- **Scope:** `static_audit`, `cpu_mirror`, `upstream_merged`
- **Standalone Harness:** [`harnesses/flashinfer_10624_cudnn_stride_audit.py`](../../harnesses/flashinfer_10624_cudnn_stride_audit.py)

---

## 1. Root Cause

When `_is_cudnn_override_shape_available()` is `False` (`cuDNN < 9.23.1`, `backend_version() < 92301`), `mm_fp4` routes through `_cudnn_gemm_fp4` $\rightarrow$ `build_cudnn_gemm_fp4_graph`. That cached graph:

1. Does not pass output strides to cuDNN (cuDNN infers a packed row-major `(m, n)` layout).
2. Caches graphs by shape only.
3. Executes via `execute_cudnn_gemm_fp4_graph` passing only `out`'s raw base pointer.

If a caller passes a non-contiguous output view such as `buf[:, :n]` (row stride `ld > n`), cuDNN writes `m * n` elements densely starting at `buf.data_ptr()`, silently writing into the slice tail (`buf[:, n:]`) and leaving later logical rows corrupted without raising an error.

The same hazard also existed on `cuDNN >= 9.23.1` whenever `CudnnFp4GemmRunner.forward` hit a tactic failure and fell back to `_cudnn_gemm_fp4(..., tactic=-1)`, which uses the non-override graph.

---

## 2. Upstream Fix (`flashinfer#10784`, Merged 2026-12-15)

Implemented in `flashinfer/gemm/gemm_base.py` with CPU unit tests in `tests/cpu/gemm/test_mm_fp4_cudnn_noncontiguous_out.py`:

- **`_cudnn_gemm_fp4_requirement`:** When `out is not None and not out.is_contiguous()` and `_is_cudnn_override_shape_available()` is `False`:
  - Raises `ValueError` for explicit `backend="cudnn"`.
  - Returns `False` for `backend="auto"` so auto-selection skips cuDNN rather than silently writing a packed layout into a strided view.
- **`_cudnn_gemm_fp4`:** Unconditionally refuses non-contiguous `out` with `ValueError`, also sealing the `CudnnFp4GemmRunner.forward` `tactic=-1` fallback path on `cuDNN >= 9.23.1`.
- **`mm_fp4` docstring:** Documents the contiguous `out` constraint when override-shape is unavailable.
- **Override-shape path unchanged:** On `cuDNN >= 9.23.1` without fallback, real strides continue to be passed via `override_strides`.

---

## 3. Verification Boundaries

- **Verified locally (CPU):** Standalone contract & memory-layout mirror (`harnesses/flashinfer_10624_cudnn_stride_audit.py`) plus upstream unit suite `tests/cpu/gemm/test_mm_fp4_cudnn_noncontiguous_out.py` (with cuDNN availability mocked) covering explicit `cudnn` refusal, `auto` skip, override-shape acceptance, and `tactic=-1` fallback refusal.
- **Upstream CI & Merge:** Accepted and merged into `flashinfer-ai/flashinfer` `main` on 2026-12-15 (`PR #10784`).
- **Out of scope:** Arbitrary non-contiguous layouts (e.g., non-unit column stride `buf[:, ::2]`) on the override-shape path itself were outside `#10784`.