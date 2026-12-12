# CASE-022 - flashinfer#10768: `cutedsl_low_latency` block scales off a 16-byte boundary

| Field | Value |
|---|---|
| Target | flashinfer `origin/main` @ `22e2fef3a` |
| Upstream issue | [flashinfer#10768](https://github.com/flashinfer-ai/flashinfer/issues/10768) |
| Upstream comment | [#issuecomment-7658016935](https://github.com/flashinfer-ai/flashinfer/issues/10768#issuecomment-7658016935) |
| Related fix | [flashinfer#10724](https://github.com/flashinfer-ai/flashinfer/pull/10724) (same pattern, `backend="cute-dsl"`) |
| Hardware in scope | NVIDIA SM100 / SM103 / SM107 (requirement gates: `@supported_compute_capability([100, 103, 107])`) |
| APIs in scope | `mm_mxfp8`, `mm_fp4` (`backend="cutedsl_low_latency"` and `"auto"`), block-scaled `tgv_gemm_sm100` |
| Scope labels | `static_audit`, `cpu_mirror` |
| Driver / CUDA / PyTorch | n/a - no GPU execution in this case |
| Harness | [`harnesses/flashinfer_10768_descale_align_audit.py`](../../harnesses/flashinfer_10768_descale_align_audit.py) |

## 1. Question

Issue #10768 (opened by a FlashInfer contributor) asks whether the low-latency
CuTe-DSL block-scaled GEMM can read block scales from the wrong address when
`a_descale` / `b_descale` do not start on a 16-byte boundary - the same failure
#10724 fixed for `backend="cute-dsl"`, where maintainers observed that a
misaligned scale was read from the address rounded down to 16 bytes and gave a
wrong result without an error. The issue states the low-latency case was not
reproduced.

## 2. Findings (static trace)

### 2.1 Raw scale pointers with fixed alignment assumptions

`_cutedsl_low_latency_blockscaled_gemm_runner`:

| Location | Code |
|---|---|
| `gemm_base.py:10663` | `sfa_ptr = gmem_ptr(sf_cutlass_dtype, a_descale.data_ptr(), 32)` |
| `gemm_base.py:10664` | `sfb_ptr = gmem_ptr(sf_cutlass_dtype, b_descale.data_ptr(), 16)` |
| `gemm_base.py:10707-10708` | compile-time fake pointers with the same 32 / 16 assumptions |
| `low_latency_blockscaled_gemm.py:2122-2123` | `to_cute_tensors`: `SFA` 32, `SFB` 16 |

### 2.2 Scales are wrapped into TMA atoms

`LowLatencyBlockscaledGemmKernel.__call__` (`low_latency_blockscaled_gemm.py`):

| Line | Use |
|---|---|
| 506 | `sfa_ptr` -> tensor via `tile_atom_to_shape_SF` |
| 510 / 522 | `sfb_ptr` -> tensor (`sfb_tmem_store` / default path) |
| 575 | `tma_atom_sfa = cute.nvgpu.make_tiled_tma_atom_A(...)` |
| 588 | `tma_atom_sfb = cpasync.make_tiled_tma_atom(...)` when `sfb_tmem_store=True` |
| 601 | `tma_atom_sfb = cute.nvgpu.make_tiled_tma_atom_B(...)` otherwise |

The search covered the pointer names and TMA atom constructors; it does not
exhaustively prove that no other global read of the scale tensors exists.

### 2.3 A/B operand swap - `assumed_align=32` lands on the caller's `b_descale`

`prepare_inputs` reorders operands to `[b.T, a, b_descale, a_descale, ...]`
(`gemm_base.py:10484-10494` for `mm_mxfp8`, `10503-10513` for `mm_fp4`);
`tgv_gemm_sm100` passes them pre-swapped (`4757-4761`). In every entry point
the kernel's `sfa_ptr` (32) is the caller's **`b_descale`** and `sfb_ptr` (16)
is the caller's `a_descale`.

### 2.4 Requirement gates do not check alignment

| Gate | Location | Alignment check |
|---|---|---|
| `_cutedsl_low_latency_gemm_mxfp8_requirement` | `gemm_base.py:8093-8121` | none |
| `_cutedsl_low_latency_gemm_fp4_requirement` | `gemm_base.py:10378-10412` | none |
| `_cutedsl_low_latency_blockscaled_tgv_requirement` | `gemm_base.py:4556-4642` | contiguity + element count only |

### 2.5 `backend="auto"` can route here

`_heuristic_func_mm_mxfp8` (`gemm_base.py:9454`) and `_heuristic_func_mm_fp4`
(`11765`) append `"cutedsl_low_latency"` as the last auto candidate when its
requirement passes. With no alignment check, misaligned scales stay eligible.

### 2.6 Checked and not affected

`mm_fp8(..., backend="cutedsl_low_latency")` (`gemm_base.py:7721-7753`) uses the
same runner but builds neutral scales internally from a stream cache buffer at
offsets that are multiples of 512 bytes. Callers cannot pass a scale pointer.

## 3. cpu_mirror harness

`harnesses/flashinfer_10768_descale_align_audit.py` (pure Python, no torch, no GPU):

| Step | What is mirrored | Result |
|---|---|---|
| 1 | Gates: `origin/main` vs. proposed `% 16` refusal | origin/main accepts offsets 4/8; proposed gate raises (explicit) / returns `False` (auto) |
| 2 | Auto candidate set | misaligned scales keep `cutedsl_low_latency` in the set on origin/main, drop it with the fix |
| 3 | **Model** of the #10724-reported read (`addr & ~0xF`) on a toy block-scaled dot | offsets 4/8: `max_abs_diff` 302.0 / 7525.1 vs. FP32 reference; offsets 0/16: exact (`atol = 0`) |
| 4 | Operand swap vs. `% 16` gate | only `b_descale` at offset 16 passes `% 16` but violates `assumed_align=32` |
| 5 | `mm_fp8` internal scale offsets | all multiples of 512 |

Step 3 models the behaviour observed for the sibling backend; it is not
evidence that the low-latency kernel misreads on hardware.

## 4. Proposed fix (as suggested in the issue)

In both requirement functions, mirroring #10724's `_cute_dsl_gemm_fp4_requirement`:

```python
if a_descale.data_ptr() % 16 or b_descale.data_ptr() % 16:
    if backend != "cutedsl_low_latency":
        return False
    raise ValueError(
        "cutedsl_low_latency requires 16-byte aligned a_descale and b_descale, "
        f"got data_ptr() % 16 = {a_descale.data_ptr() % 16} and "
        f"{b_descale.data_ptr() % 16}."
    )
```

In `_cutedsl_low_latency_blockscaled_tgv_requirement` the same check raises
`ValueError` unconditionally (that gate never returns `False`).

## 5. Open - requires `target_hw` (SM100/SM103/SM107)

1. Does the low-latency kernel actually misread at offsets 4 / 8? Test: #10724's
   `_at_byte_offset` helper on `mm_fp4`, `mm_mxfp8` and block-scaled
   `tgv_gemm_sm100`, compared against the aligned call.
2. Is `% 16` sufficient for the caller's `b_descale` (kernel `sfa_ptr`,
   `assumed_align=32`)? Test: `b_descale` at offset 16. If it misreads or
   faults, either require `% 32` for `b_descale` or lower `sfa_ptr` to
   `assumed_align=16`.

## 6. Status

| Date | Event |
|---|---|
| 2026-12-11 | Issue #10768 opened (needs-triage) |
| 2026-12-12 | Static trace + upstream comment posted; CASE-022 filed with cpu_mirror harness |