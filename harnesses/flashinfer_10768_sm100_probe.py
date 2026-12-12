#!/usr/bin/env python3
"""
Target-hardware measurement probe for CASE-022 (flashinfer#10768).
Requires SM100 / SM103 / SM107 GPU with torch, flashinfer, and nvidia-cutlass-dsl.

Probes offsets {4, 8, 16} past a 256-byte boundary on both a_descale and b_descale
across all three affected entry points of _cutedsl_low_latency_blockscaled_gemm_runner:
  1. mm_fp4(..., backend="cutedsl_low_latency")
  2. mm_mxfp8(..., backend="cutedsl_low_latency")
  3. tgv_gemm_sm100(...) with NVFP4 block-scaled operands
Note: offset 16 on b_descale specifically tests kernel sfa_ptr (assumed_align=32).
"""
import sys
try:
    import torch
except ModuleNotFoundError:
    torch = None


def at_byte_offset(x: torch.Tensor, offset: int) -> torch.Tensor:
    raw = x.contiguous().view(torch.uint8).reshape(-1)
    buf = torch.zeros(raw.numel() + 512, dtype=torch.uint8, device=x.device)
    start = (-buf.data_ptr()) % 256 + offset
    placed = buf[start : start + raw.numel()]
    placed.copy_(raw)
    return placed.view(x.dtype).view(x.shape)


def main() -> int:
    if torch is None or not torch.cuda.is_available():
        print("SKIP: CUDA device required (SM100/SM103/SM107).")
        return 0
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) not in {(10, 0), (10, 3), (10, 7)}:
        print(f"SKIP: requires SM100/103/107, got SM{major}{minor}.")
        return 0

    from flashinfer import SfLayout, mm_fp4, mm_mxfp8, mxfp8_quantize, nvfp4_quantize
    from flashinfer.gemm import tgv_gemm_sm100

    torch.manual_seed(0)
    m, n, k = 8, 256, 512
    a_bf16 = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b_bf16 = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)

    # 1. mm_fp4 (NVFP4, 128x4 unshuffled scales)
    one = torch.ones(1, device="cuda", dtype=torch.float32)
    a_fp4, a_sf4 = nvfp4_quantize(a_bf16, one, sfLayout=SfLayout.layout_128x4, do_shuffle=False)
    b_fp4, b_sf4 = nvfp4_quantize(b_bf16, one, sfLayout=SfLayout.layout_128x4, do_shuffle=False)
    ref_fp4 = mm_fp4(a_fp4, b_fp4.T, a_sf4, b_sf4.T, one, torch.bfloat16, backend="cutedsl_low_latency")

    # 2. mm_mxfp8 (1D 128x4 swizzled scales)
    a_mx8, a_sf8 = mxfp8_quantize(a_bf16, is_sf_swizzled_layout=True)
    b_mx8, b_sf8 = mxfp8_quantize(b_bf16, is_sf_swizzled_layout=True)
    ref_mx8 = mm_mxfp8(a_mx8, b_mx8.T, a_sf8, b_sf8, out_dtype=torch.bfloat16, use_8x4_sf_layout=False, backend="cutedsl_low_latency")

    # 3. tgv_gemm_sm100 (NVFP4 1D 128x4 scales, float4_e2m1fn_x2 view)
    fp4_dt = torch.float4_e2m1fn_x2
    a_tgv, b_tgv = a_fp4.view(fp4_dt), b_fp4.view(fp4_dt).T
    a_sft, b_sft = a_sf4.reshape(-1), b_sf4.reshape(-1)
    ref_tgv = tgv_gemm_sm100(a_tgv, b_tgv, bias, a_descale=a_sft, b_descale=b_sft)

    print(f"{'op':<16} {'which':<10} {'off':>4} | {'wrong_elems':>14} {'max_abs_diff':>14}")
    print("-" * 66)
    for which in ("a_descale", "b_descale"):
        for off in (0, 4, 8, 16):
            sa4 = at_byte_offset(a_sf4, off) if which == "a_descale" else a_sf4
            sb4 = at_byte_offset(b_sf4, off) if which == "b_descale" else b_sf4
            out4 = mm_fp4(a_fp4, b_fp4.T, sa4, sb4.T, one, torch.bfloat16, backend="cutedsl_low_latency")
            d4 = (out4.float() - ref_fp4.float()).abs()
            print(f"{'mm_fp4':<16} {which:<10} {off:>4} | {int((d4 > 0).sum()):>7}/{out4.numel():<6} {d4.max().item():>14.6g}")

            sa8 = at_byte_offset(a_sf8, off) if which == "a_descale" else a_sf8
            sb8 = at_byte_offset(b_sf8, off) if which == "b_descale" else b_sf8
            out8 = mm_mxfp8(a_mx8, b_mx8.T, sa8, sb8, out_dtype=torch.bfloat16, use_8x4_sf_layout=False, backend="cutedsl_low_latency")
            d8 = (out8.float() - ref_mx8.float()).abs()
            print(f"{'mm_mxfp8':<16} {which:<10} {off:>4} | {int((d8 > 0).sum()):>7}/{out8.numel():<6} {d8.max().item():>14.6g}")

            sat = at_byte_offset(a_sft, off) if which == "a_descale" else a_sft
            sbt = at_byte_offset(b_sft, off) if which == "b_descale" else b_sft
            outt = tgv_gemm_sm100(a_tgv, b_tgv, bias, a_descale=sat, b_descale=sbt)
            dt = (outt.float() - ref_tgv.float()).abs()
            print(f"{'tgv_gemm_sm100':<16} {which:<10} {off:>4} | {int((dt > 0).sum()):>7}/{outt.numel():<6} {dt.max().item():>14.6g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())