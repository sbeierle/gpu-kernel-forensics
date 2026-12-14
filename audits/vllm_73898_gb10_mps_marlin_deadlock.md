# CASE-025: `vllm-project/vllm#73898` - GB10 (`sm_121`) CUDA MPS Cross-Block Spinlock and Core-Dump Register Forensics

- **Upstream Issue:** https://github.com/vllm-project/vllm/issues/73898
- **Upstream Comment:** https://github.com/vllm-project/vllm/issues/73898#issuecomment-7699073755
- **Hardware / Target:** 2x NVIDIA DGX Spark (GB10, `sm_121`, 48 SMs, 128 GB unified memory, `aarch64`), CUDA `13.2`, CUDA MPS active
- **Cross-Layer Boundary:** Layer 5 (CUDA MPS multi-client scheduling) x Layer 7 (`marlin_template.h` split-K barrier) x Layer 8 (register state, `LDG.E.STRONG.GPU` spin loop)
- **Standalone Harness:** [`harnesses/vllm_73898_coredump_lock_audit.py`](../harnesses/vllm_73898_coredump_lock_audit.py)

---

## 1. Symptom and Isolation

When two vLLM servers share one GB10 GPU (48 SMs) via CUDA MPS, both stall within 1-14 s (96% GPU utilization at ~19-20 W). Killing server B with `SIGKILL` does not unblock server A: A stays stuck for 177+ s with **47 of 48 SMs idle** and 1-3 thread blocks spinning in `barrier_acquire` (`marlin_moe_wna16::Marlin`, grid `144 = 48 x 3`; and `humming`, grid `48`).

With 47 of 48 SMs idle after server B is gone, SM starvation is an unlikely explanation. The wait predicate `while (state != count)` (`csrc/moe/marlin_moe_wna16/marlin_template.h`, loop at L159-168, call site L1658) looks permanently unsatisfied rather than slow.

---

## 2. Core-Dump Register Forensics (`skip_global_memory`)

Even when `CUDA_COREDUMP_GENERATION_FLAGS=skip_global_memory` omits unified memory from `.nvcudmp`, thread registers are still in the dump. In the reported SASS spin loop:

```text
LDG.E.STRONG.GPU R6, desc[UR10][R4.64]   ; R6 = last polled lock value, R4/R5 = lock address
ISETP.NE.AND P3, PT, R6, R67, PT         ; R67 = expected count (slice_idx)
```

Comparing `R6` and `R67` in `cuda-gdb` separates two failure classes without a new GPU run:

- **`R6 < R67` (missing release):** a split-K partner block never ran `barrier_release` for this `locks_off`. Hypothesis (untested): under MPS the 144 blocks are not all resident at once; if late blocks read device inputs (`num_tokens_past_padded`, `expert_ids`, ~L345) that are still being written, blocks can disagree on `slice_count` / `slice_idx`.
- **`R6 > R67` (counter overshoot / stale lock):** the lock was non-zero at kernel start or incremented twice; because the loop tests `state != count` rather than `<`, it cannot recover.

```bash
cuda-gdb -batch -nx -ex 'target cudacore core_<host>_<pid>.nvcudmp' \
  -ex 'cuda block 140 thread 0' -ex 'x/6i $pc-0x30' -ex 'info registers'
```

*(Static reading of vLLM v0.35.0 source and the posted dumps; not run on GB10.)*