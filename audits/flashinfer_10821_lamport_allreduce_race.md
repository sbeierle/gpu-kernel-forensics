# CASE-024: `flashinfer-ai/flashinfer#10821` - One-Shot Lamport AllReduce `-0` Sentinel Race on NVLink 5

- **Upstream Issue:** https://github.com/flashinfer-ai/flashinfer/issues/10821
- **Prior Fix Precedent:** https://github.com/flashinfer-ai/flashinfer/pull/6630 (same slot-indexing bug in two-shot Lamport AllReduce)
- **Hardware / Target:** Multi-GPU NVLink 5 (`SM90` / `SM100`, host-barrier-free Lamport protocol)
- **Cross-Layer Boundary:** Layer 9 (NVLink 5 peer-to-peer memory) x Layer 7/8 (Lamport `-0.0f` / `0x80000000` sentinel protocol)
- **Standalone Harness:** [`harnesses/flashinfer_10821_lamport_slot_audit.py`](../harnesses/flashinfer_10821_lamport_slot_audit.py)

---

## 1. Root Cause

FlashInfer's one-shot Lamport AllReduce avoids host synchronization barriers between consecutive collective launches by encoding empty mailbox slots with negative zero (`-0.0f`, IEEE-754 bit pattern `0x80000000`).

In the one-shot kernel (`csrc/comm/trtllm_mnnvl_allreduce.cuh` / `lamport_allreduce`), each rank writes its local shard to peer mailboxes and polls its own incoming buffer (`comm.data_bufs[params.rank]`) until all peer slots are non-`-0.0f`. During the post-read clear phase, indexing `comm.data_bufs[r]` instead of `comm.data_bufs[params.rank]` allows a fast rank in launch `t + 1` to overwrite a peer's mailbox slot with `-0.0f` while the slower peer in launch `t` is still polling or reading from that buffer.

---

## 2. Failure Modes

1. **Sentinel deadlock:** Launch `t + 1` resets `comm.data_bufs[r]` to `0x80000000` before the slower rank `r` finishes reading launch `t`, so rank `r` spins waiting for a non-sentinel value.
2. **Silent partial-sum corruption:** Overlapping writes between launch `t` and `t + 1` produce mixed-generation reductions without a CUDA runtime error.

---

## 3. Fix Contract

- Restrict buffer clearing to the local rank's own mailbox (`comm.data_bufs[params.rank]`), matching the fix pattern from PR `#6630` for the two-shot path.

*(Static analysis; the harness models the protocol, it does not execute FlashInfer code.)*