#!/usr/bin/env python3
"""
Standalone memory-layout and dispatch contract mirror for flashinfer#10624 / PR #10784 (merged):
`mm_fp4(backend="cudnn")` silent out-of-view corruption on non-contiguous `out` when the
cuDNN override-shape path is unavailable or during `tactic=-1` fallback.

Verifies:
1. Positive control (unpatched packed write): writing an (m, n) result densely from
   `out.data_ptr()` into a strided view `buf[:, :n]` (leading dim `ld > n`) corrupts
   canary elements in `buf[:, n:]` and shifts row 1..m-1 offsets.
2. Requirement contract (`_cudnn_gemm_fp4_requirement`):
   - `override_shape=False`, strided `out`, `backend="cudnn"` -> raises ValueError.
   - `override_shape=False`, strided `out`, `backend="auto"`  -> returns False (skip cuDNN).
   - `override_shape=True`,  strided `out`, `backend="cudnn"` -> accepted (uses override_strides).
3. Fallback contract (`_cudnn_gemm_fp4` / `tactic=-1` fallback on cuDNN >= 9.23.1):
   - Even when `override_shape=True`, falling back to `_cudnn_gemm_fp4` refuses strided `out`.

Exit codes:
  0: All invariants verified.
  1: Verification failure.
"""

from __future__ import annotations

from dataclasses import dataclass

CANARY = -999.0


@dataclass
class TensorView2D:
    storage: list[float]
    rows: int
    cols: int
    row_stride: int
    col_stride: int = 1
    offset: int = 0

    @property
    def is_contiguous(self) -> bool:
        return self.col_stride == 1 and (self.rows <= 1 or self.row_stride == self.cols)

    def read(self, r: int, c: int) -> float:
        return self.storage[self.offset + r * self.row_stride + c * self.col_stride]

    def write_strided(self, values: list[list[float]]) -> None:
        for r in range(self.rows):
            for c in range(self.cols):
                self.storage[self.offset + r * self.row_stride + c * self.col_stride] = values[r][c]

    def write_packed_from_base_ptr(self, values: list[list[float]]) -> None:
        """Simulates build_cudnn_gemm_fp4_graph without output strides (packed row-major)."""
        idx = self.offset
        for r in range(self.rows):
            for c in range(self.cols):
                self.storage[idx] = values[r][c]
                idx += 1


def cudnn_gemm_fp4_requirement(
    out: TensorView2D | None,
    backend: str,
    override_shape_available: bool,
) -> bool:
    if out is not None and not out.is_contiguous and not override_shape_available:
        if backend == "cudnn":
            raise ValueError(
                "mm_fp4 with backend='cudnn' requires contiguous out when override-shape is unavailable."
            )
        return False
    return True


def cudnn_gemm_fp4_non_override(out: TensorView2D, values: list[list[float]]) -> None:
    if not out.is_contiguous:
        raise ValueError("Non-override _cudnn_gemm_fp4 graph requires contiguous out.")
    out.write_packed_from_base_ptr(values)


def simulate_runner_forward(
    out: TensorView2D,
    values: list[list[float]],
    override_shape_available: bool,
    force_tactic_fallback: bool = False,
) -> None:
    if override_shape_available and not force_tactic_fallback:
        out.write_strided(values)
        return
    # Both cuDNN < 9.23.1 and runtime tactic=-1 fallback land in _cudnn_gemm_fp4
    cudnn_gemm_fp4_non_override(out, values)


def main() -> int:
    m, n, ld = 2, 4, 8
    expected = [[float(r * 10 + c + 1) for c in range(n)] for r in range(m)]

    # 1. Positive control: unpatched packed write corrupts buf[:, n:] canaries and row 1
    buf_buggy = [CANARY] * (m * ld)
    view_buggy = TensorView2D(buf_buggy, rows=m, cols=n, row_stride=ld)
    assert not view_buggy.is_contiguous
    view_buggy.write_packed_from_base_ptr(expected)
    assert buf_buggy[n] != CANARY, "Positive control failed: expected canary overwrite in buf[0, n:]"
    assert view_buggy.read(1, 0) == CANARY, "Positive control failed: expected row 1 to remain unwritten"

    # 2. Requirement gate checks
    buf_clean = [CANARY] * (m * ld)
    view_strided = TensorView2D(buf_clean, rows=m, cols=n, row_stride=ld)

    raised = False
    try:
        cudnn_gemm_fp4_requirement(view_strided, backend="cudnn", override_shape_available=False)
    except ValueError:
        raised = True
    assert raised, "Explicit backend='cudnn' must raise ValueError without override-shape"

    assert (
        cudnn_gemm_fp4_requirement(view_strided, backend="auto", override_shape_available=False)
        is False
    ), "backend='auto' must skip cuDNN without override-shape"

    assert (
        cudnn_gemm_fp4_requirement(view_strided, backend="cudnn", override_shape_available=True)
        is True
    ), "override-shape path must continue accepting strided out"

    # 3. Override-shape normal path preserves canaries and writes logical view cleanly
    simulate_runner_forward(view_strided, expected, override_shape_available=True, force_tactic_fallback=False)
    for r in range(m):
        for c in range(n):
            assert view_strided.read(r, c) == expected[r][c]
        for tail in range(n, ld):
            assert buf_clean[r * ld + tail] == CANARY, "Canary outside view was modified"

    # 4. Runtime tactic=-1 fallback on cuDNN >= 9.23.1 must still refuse strided out
    fallback_refused = False
    try:
        simulate_runner_forward(view_strided, expected, override_shape_available=True, force_tactic_fallback=True)
    except ValueError:
        fallback_refused = True
    assert fallback_refused, "tactic=-1 fallback must refuse non-contiguous out"

    # 5. Contiguous out passes cleanly on non-override path
    buf_contig = [0.0] * (m * n)
    view_contig = TensorView2D(buf_contig, rows=m, cols=n, row_stride=n)
    assert view_contig.is_contiguous
    simulate_runner_forward(view_contig, expected, override_shape_available=False)
    for r in range(m):
        for c in range(n):
            assert view_contig.read(r, c) == expected[r][c]

    print("PASS: flashinfer#10624 / PR #10784 strided-out corruption, requirement gate, and tactic=-1 fallback guard verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())