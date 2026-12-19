# CASE-023: `flashinfer-ai/flashinfer#10821` — One-Shot Lamport AllReduce `-0` Sentinel Deadlock (`#10882`)

- **Upstream Issue:** https://github.com/flashinfer-ai/flashinfer/issues/10821 (confirmed on `v0.7.8rc3` / `e15b869` & `main`)
- **Upstream Fix PR:** https://github.com/flashinfer-ai/flashinfer/pull/10882 (precedent: https://github.com/flashinfer-ai/flashinfer/pull/6630)
- **Hardware / Target:** Multi-GPU Blackwell (`4x B100` `SM100` confirmed 7/7 hang $\rightarrow$ 32/32 pass; `B200` / `GB200` / `GB300`)
- **Cross-Layer Boundary:** Layer 9 (NVLink Peer-to-Peer Mailboxes) × Layer 7/8 (`moefinalize_allreduce_fusion_kernel_oneshot_lamport` `-0.0f` / `0x80000000` Sentinel Protocol) × Layer 4 (Cold JIT Watchdog False Positives)
- **Standalone Harness:** [`harnesses/flashinfer_10821_lamport_slot_audit.py`](../harnesses/flashinfer_10821_lamport_slot_audit.py)

---

## 1. Verified Root Cause (`trtllm_moe_allreduce_fusion.cuh:1413`)

In `moefinalize_allreduce_fusion_kernel_oneshot_lamport` (`include/flashinfer/comm/trtllm_moe_allreduce_fusion.cuh`, line 1413), each rank writes its partial shard into peers' incoming buffers and then **polls `comm.data_bufs[r]` (the remote rank's buffer)** instead of polling its own local incoming mailbox **`comm.data_bufs[params.rank]`**.

1. **Why small shapes (`seq_len=16`) hide the bug:** Slot `r` inside rank `r`'s buffer holds rank `r`'s own written values, so single/short launches with 1 token per cluster read numerically valid data and pass.
2. **Why back-to-back larger launches (`seq_len=128, hidden=7168`, 37 clusters, ~3–4 tokens/cluster) deadlock:** `test_moe_finalize_allreduce_unified_api` issues consecutive launches without a host barrier (`L204–205`, `L225–226`). When a faster rank advances to launch `t + 1`, it clears **its own** buffer to negative zero (`-0.0f`, `0x80000000`) while a slower peer is still polling `comm.data_bufs[r]` for launch `t`. The slower peer sees `-0.0f` and spins forever, while the fast rank stalls in launch `t + 1` waiting for that peer—producing a mutual distributed deadlock.

---

## 2. Maintainer Hardware Confirmation & Cold-JIT Watchdog Distinction

- **4× B100 (`SM100`) Confirmation (`@kahyunnam`):** Reproduced **7 / 7 hangs** (300 s timeout) on `v0.7.8rc3` in `test_moe_finalize_allreduce_unified_api[1.0-128-4-True-dtype1-4]`. Changing line 1413 to poll `comm.data_bufs[params.rank]` (PR `#10882`, merged 2026-12-17) resolved the deadlock completely (**all 32 finalize cases pass in ~15 s warm**).
- **CI Triage Caveat (Cold JIT Build vs. Deadlock):** On `4x B200` and `4x GB200`, cold JIT compilation consumes **~235 s** of pytest's 300 s watchdog even on healthy nodes, raising the identical `AssertionError: ranks did not finish within 300s; possible distributed deadlock` timeout without an actual kernel hang. Distinguishing the two requires checking whether the CI job ran with a cold JIT cache.