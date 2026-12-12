#!/usr/bin/env python3
"""
CASE-022 (flashinfer#10768) - target_hw probe. NOT YET EXECUTED on target hardware.

Requires an SM100 / SM103 / SM107 GPU with torch, flashinfer and
nvidia-cutlass-dsl. Places the block-scale bytes at offsets {0, 4, 8, 16} past
a 256-byte boundary (same idea as #10724's `_at_byte_offset`) for a_descale and
b_descale, across the three entry points that reach
_cutedsl_low_latency_blockscaled_gemm_runner:

  1. mm_fp4(..., backend="cutedsl_low_latency")      NVFP4, 128x4 scales
  2. mm_mxfp8(..., backend="cutedsl_low_latency")    MXFP8, 1D swizzled scales
  3. tgv_gemm_sm100(...)                             NVFP4 block-scaled

Each output is compared bit-for-bit against the same call with the
quantizer's own (allocator-aligned) scale tensors. Offset 0 is the control:
it must be exact, otherwise the kernel is not deterministic and the
comparison is meaningless.

Offset 16 on b_descale is the open question from the static audit: the
caller's b_descale becomes the kernel's sfa_ptr, compiled with
assumed_align=32, so offset 16 passes a `% 16` check but not `% 32`.

Per-case verdicts:
  exact     identical to the aligned call
  MISREAD   ran without error, output differs (silent wrong result)
  REFUSED   ValueError from a requirement gate (expected once a fix lands)
  ERROR     any other exception; a CUDA error stops the probe

Exit codes:
  0   no silent misread observed
  1   at least one MISREAD
  2   control failed (offset 0 not exact) or CUDA error / incomplete run
  77  SKIP - no torch, no CUDA, or not SM100/SM103/SM107
"""

from __future__ import annotations  # keeps annotations lazy when torch is absent

import platform
import sys

EXIT_OK, EXIT_MISREAD, EXIT_INCOMPLETE, EXIT_SKIP = 0, 1, 2, 77

try:
    import torch
except ModuleNotFoundError:
    torch = None


def skip(reason: str) -> int:
    print(f"SKIP: {reason}")
    print("RESULT: not measured (exit 77)")
    return EXIT_SKIP


def at_byte_offset(x: "torch.Tensor", offset: int) -> "torch.Tensor":
    """x's bytes placed `offset` bytes past a 256-byte boundary inside a larger
    buffer: contiguous, with x's shape, dtype and values (as in #10724)."""
    raw = x.contiguous().view(torch.uint8).reshape(-1)
    buf = torch.zeros(raw.numel() + 512, dtype=torch.uint8, device=x.device)
    start = (-buf.data_ptr()) % 256 + offset
    placed = buf[start : start + raw.numel()]
    placed.copy_(raw)
    out = placed.view(x.dtype).view(x.shape)
    assert out.data_ptr() % 256 == offset
    return out


def print_env() -> None:
    import flashinfer

    props = torch.cuda.get_device_properties(0)
    print("environment")
    print(f"  python     : {platform.python_version()}")
    print(f"  torch      : {torch.__version__} (CUDA {torch.version.cuda})")
    print(f"  flashinfer : {getattr(flashinfer, '__version__', 'unknown')}")
    try:
        import cutlass

        print(f"  cutlass-dsl: {getattr(cutlass, '__version__', 'unknown')}")
    except Exception:
        print("  cutlass-dsl: not importable")
    print(f"  gpu        : {props.name} (SM{props.major}{props.minor})")
    print()


def main() -> int:
    if torch is None:
        return skip("torch is not installed")
    if not torch.cuda.is_available():
        return skip("no CUDA device")
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) not in {(10, 0), (10, 3), (10, 7)}:
        return skip(f"requires SM100/SM103/SM107, got SM{major}{minor}")

    from flashinfer import SfLayout, mm_fp4, mm_mxfp8, mxfp8_quantize, nvfp4_quantize
    from flashinfer.gemm import tgv_gemm_sm100

    print_env()

    torch.manual_seed(0)
    m, n, k = 8, 256, 512  # M <= 8, K % 128 == 0 (covers NVFP4 % 64 too)
    a_bf16 = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b_bf16 = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    one = torch.ones(1, device="cuda", dtype=torch.float32)

    # NVFP4 operands; the quantizer returns uint8 data and uint8 scales.
    a_fp4, a_sf4 = nvfp4_quantize(a_bf16, one, sfLayout=SfLayout.layout_128x4, do_shuffle=False)
    b_fp4, b_sf4 = nvfp4_quantize(b_bf16, one, sfLayout=SfLayout.layout_128x4, do_shuffle=False)

    # MXFP8 operands, 1D swizzled 128x4 scales (uint8).
    a_mx8, a_sf8 = mxfp8_quantize(a_bf16, is_sf_swizzled_layout=True)
    b_mx8, b_sf8 = mxfp8_quantize(b_bf16, is_sf_swizzled_layout=True)

    # TGV needs typed operands: FP4 as float4_e2m1fn_x2 and the NVFP4 scales as
    # float8_e4m3fn (gemm_base.py:4577-4581 rejects uint8 scales), as flat
    # contiguous 128x4 buffers (4628).
    fp4_dt = torch.float4_e2m1fn_x2
    a_tgv = a_fp4.view(fp4_dt)
    b_tgv = b_fp4.view(fp4_dt).T  # (K/2, N)
    a_sft = a_sf4.reshape(-1).view(torch.float8_e4m3fn)
    b_sft = b_sf4.reshape(-1).view(torch.float8_e4m3fn)

    def run_mm_fp4(sa, sb):
        return mm_fp4(a_fp4, b_fp4.T, sa, sb.T, one, torch.bfloat16,
                      backend="cutedsl_low_latency")

    def run_mm_mxfp8(sa, sb):
        return mm_mxfp8(a_mx8, b_mx8.T, sa, sb, out_dtype=torch.bfloat16,
                        use_8x4_sf_layout=False, backend="cutedsl_low_latency")

    def run_tgv(sa, sb):
        return tgv_gemm_sm100(a_tgv, b_tgv, bias, a_descale=sa, b_descale=sb)

    ops = [
        ("mm_fp4", run_mm_fp4, a_sf4, b_sf4),
        ("mm_mxfp8", run_mm_mxfp8, a_sf8, b_sf8),
        ("tgv_gemm_sm100", run_tgv, a_sft, b_sft),
    ]

    # Reference = aligned call; run twice to confirm the kernel is deterministic.
    refs = {}
    for name, fn, sa, sb in ops:
        try:
            r1, r2 = fn(sa, sb), fn(sa, sb)
            torch.cuda.synchronize()
        except Exception as exc:  # setup problem, not a finding
            print(f"ERROR: aligned reference call for {name} failed: {type(exc).__name__}: {exc}")
            return EXIT_INCOMPLETE
        if not torch.equal(r1, r2):
            print(f"ERROR: {name} is not deterministic between two aligned calls; "
                  "bit-exact comparison is not possible.")
            return EXIT_INCOMPLETE
        refs[name] = r1

    print(f"{'op':<16} {'scale':<10} {'off':>4} | {'verdict':<8} {'wrong_elems':>13} {'max_abs_diff':>13}")
    print("-" * 74)

    misread = control_failed = False
    for name, fn, sa, sb in ops:
        for which in ("a_descale", "b_descale"):
            for off in (0, 4, 8, 16):
                sa_o = at_byte_offset(sa, off) if which == "a_descale" else sa
                sb_o = at_byte_offset(sb, off) if which == "b_descale" else sb
                try:
                    out = fn(sa_o, sb_o)
                    torch.cuda.synchronize()
                except ValueError as exc:
                    print(f"{name:<16} {which:<10} {off:>4} | {'REFUSED':<8} {str(exc)[:40]}")
                    continue
                except Exception as exc:
                    print(f"{name:<16} {which:<10} {off:>4} | {'ERROR':<8} {type(exc).__name__}: {str(exc)[:60]}")
                    if "CUDA" in str(exc) or "cuda" in type(exc).__name__.lower():
                        print("\nCUDA error - context may be corrupted, stopping. Re-run the remaining "
                              "cases in a fresh process if needed.")
                        return EXIT_INCOMPLETE
                    continue
                diff = (out.float() - refs[name].float()).abs()
                wrong = int((diff > 0).sum())
                verdict = "exact" if wrong == 0 else "MISREAD"
                if wrong and off == 0:
                    control_failed = True
                elif wrong:
                    misread = True
                print(f"{name:<16} {which:<10} {off:>4} | {verdict:<8} "
                      f"{wrong:>6}/{out.numel():<6} {diff.max().item():>13.6g}")

    print()
    if control_failed:
        print("RESULT: control failed - offset 0 differs from the aligned call (exit 2)")
        return EXIT_INCOMPLETE
    if misread:
        print("RESULT: silent misread observed (exit 1)")
        return EXIT_MISREAD
    print("RESULT: no silent misread observed (exit 0)")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
