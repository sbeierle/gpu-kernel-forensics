# CASE-026: `sgl-project/sglang#57431` - DeepSeek-V4.1 on H200 (`SM90`): `KVLayout.V4` Skips FP8 `G32` Rounding on RoPE Channels

- **Upstream Issue:** https://github.com/sgl-project/sglang/issues/57431
- **Upstream Comment:** https://github.com/sgl-project/sglang/issues/57431#issuecomment-7715241332
- **Code references verified at:** commit `1338c00c09e1e9dc469317c9f407626216a647c5`
- **Hardware / Target:** NVIDIA H200 NVL (`SM90`, Hopper) vs. Blackwell (`SM100` / `SM103`) and AMD CDNA4 (`gfx950`)
- **Cross-Layer Boundary:** Layer 1 (`G32` quantization contract) x Layer 6 (`select_dsv4_kv_layout()` gate) x Layer 7 (`kRopeWarp` / warp 7) x Layer 8 (`KVLayout.V4` vs. `V41`)
- **Standalone Harness:** [`harnesses/sglang_57431_kvlayout_rope_audit.py`](../harnesses/sglang_57431_kvlayout_rope_audit.py)

---

## 1. Root Cause and Verified Code Path

1. **Architecture gate** (`python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py`):
   - Docstring at **L224**: the V4.1 KV layouts exist only in the FlashMLA decode kernels for `SM100` / `SM103` or `gfx950`.
   - `select_dsv4_kv_layout()` (**L238, L259-262**) sets `is_sm100 = current_arch().is_sm(10)`, returns `KVLayout.V4` for `"auto"` on `SM90`, and asserts `is_sm100` when `v41` / `v41_new` is requested.
   - Several pool methods assert `self.kv_layout is KVLayout.V4` (**L369, L508, L1131, L1285, L2201**).
2. **Cache layout contract** (`python/sglang/kernels/ops/attention/dsv4/kv_layout.py`, **L19-22**):
   - `KVLayout.V4`: `448` FP8 NoPE channels (one `UE8M0` scale per 64 values, 7 scales + 1 pad) + `64` unquantized BF16 RoPE channels (`576` data bytes + `8` scale bytes).
   - `KVLayout.V41`: all `512` channels FP8, one `UE8M0` scale per 32 values (`512` data bytes + `16` scale bytes).
3. **CUDA writer** (`python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh`, **L395-425**):
   - `kLayout != KVLayout::V4` rounds, rotates and quantizes all 512 channels, including `kRopeWarp`, via `v41::store_row`.
   - `KVLayout::V4` quantizes warps 0..6 (channels `0..447`) and stores warp 7 (channels `448..511`) as BF16 directly after RoPE.

The divergence is a consequence of the layout gate: no V4.1 cache path exists on `SM90`. Whether the numerical difference is intended is for the maintainers to confirm.

---

## 2. FP8 E4M3FN Witness Arithmetic

For unit-RMS input with `w[448] = 0.50390625` and group max `1.0`:

- scale = 2^ceil(log2(1.0 / 448)) = 2^-8 = 1/256
- scaled value: 0.50390625 x 256 = 129.0
- E4M3FN step in [128, 256) is 16, so 129.0 rounds to 128.0, and 128.0 x 2^-8 = **0.5** (reference). `KVLayout.V4` keeps **0.50390625** in BF16.

*(Static check of commit `1338c00c`; not executed on H200 hardware.)*