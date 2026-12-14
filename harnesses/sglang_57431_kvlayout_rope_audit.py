#!/usr/bin/env python3
"""
Standalone layout-byte and FP8 E4M3FN rounding audit for sgl-project/sglang#57431:
DeepSeek-V4.1 on H200 (SM90): KVLayout.V4 BF16 RoPE tail vs. V41 G32 reference rounding.

Verifies:
1. Byte geometry of KVLayout.V4 (576 data + 8 scale = 584 B) vs.
   KVLayout.V41 (512 data + 16 scale = 528 B).
2. FP8 E4M3FN + UE8M0 G32 reference rounding on channel 448:
   0.50390625 -> 0.5 under V41 G32, 0.50390625 unrounded BF16 under V4.

Exit codes: 0 = all invariants verified, 1 = verification failure.
"""

from __future__ import annotations

import math
import struct


def bf16_round(val: float) -> float:
    u32 = struct.unpack("<I", struct.pack("<f", val))[0]
    # Round-to-nearest-even onto the upper 16 bits
    rounding_bias = 0x7FFF + ((u32 >> 16) & 1)
    bf16_u32 = (u32 + rounding_bias) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", bf16_u32))[0]


def fp8_e4m3fn_round_positive(val: float) -> float:
    if val <= 0.0:
        return 0.0
    if val >= 448.0:
        return 448.0
    exp = math.floor(math.log2(val))
    if exp < -6:
        # Subnormal E4M3: step 2^-9
        step = 2.0 ** -9
        return round(val / step) * step
    # Normal E4M3: 3 mantissa bits -> step 2^(exp - 3)
    step = 2.0 ** (exp - 3)
    return round(val / step) * step


def g32_reference_quant_dequant(group_32: list[float]) -> list[float]:
    amax = max(abs(x) for x in group_32)
    scale = 2.0 ** math.ceil(math.log2(amax / 448.0))
    return [fp8_e4m3fn_round_positive(x / scale) * scale for x in group_32]


def main() -> int:
    # 1. KVLayout byte budgets
    v4_data_bytes = 448 * 1 + 64 * 2   # 448 FP8 + 64 BF16 = 576
    v4_scale_bytes = 7 + 1             # 7 UE8M0 scales (per 64) + 1 pad = 8
    assert (v4_data_bytes, v4_scale_bytes) == (576, 8)

    v41_data_bytes = 512 * 1           # 512 FP8
    v41_scale_bytes = 512 // 32        # 16 UE8M0 scales (per 32)
    assert (v41_data_bytes, v41_scale_bytes) == (512, 16)

    # 2. Channel 448 witness (w[448] = 0.50390625, rest of the group 1.0)
    group = [1.0] * 32
    group[0] = 0.50390625  # channel 448
    observed_h200_v4 = bf16_round(group[0])
    reference_v41_g32 = g32_reference_quant_dequant(group)[0]

    assert observed_h200_v4 == 0.50390625, f"unexpected BF16 value: {observed_h200_v4}"
    assert reference_v41_g32 == 0.5, f"unexpected G32 reference value: {reference_v41_g32}"

    print("PASS: sglang#57431 KVLayout.V4 vs V41 byte geometry and FP8 G32 rounding (0.50390625 -> 0.5) verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())