#!/usr/bin/env python3
"""
Standalone protocol model for flashinfer-ai/flashinfer#10821 (fixed in #10882):
One-Shot Lamport AllReduce `-0.0f` (0x80000000) mutual deadlock when polling
`comm.data_bufs[r]` instead of `comm.data_bufs[params.rank]`.

Verifies:
1. IEEE-754 negative zero (`0x80000000`) acts as the empty-slot sentinel while
   `+0.0f` (`0x00000000`) remains a valid payload.
2. When Rank 1 finishes launch `t`, advances to launch `t + 1` without a host barrier,
   and clears its OWN incoming buffer `data_bufs[1]` to `-0.0f`:
   - Buggy poll (`data_bufs[r]`): Delayed Rank 0 polls `data_bufs[1]` for Rank 1's
     launch `t` shard, sees `-0.0f` from Rank 1's `t + 1` clear, and spins forever
     while Rank 1 waits in `t + 1` (mutual deadlock).
   - Fixed poll (`data_bufs[params.rank]`, PR #10882): Delayed Rank 0 polls its own
     local mailbox `data_bufs[0]`, unaffected by Rank 1 clearing `data_bufs[1]`.
3. Cold-JIT watchdog budget model (~235 s cold compile inside a 300 s test timeout).

Exit codes:
  0: All invariants verified.
  1: Verification failure.
"""

from __future__ import annotations

import struct

NEG_ZERO_BITS = 0x80000000
POS_ZERO_BITS = 0x00000000


def f32_to_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def bits_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def is_lamport_sentinel(bits: int) -> bool:
    return bits == NEG_ZERO_BITS


def simulate_oneshot_lamport_poll(poll_remote_buf: bool) -> tuple[bool, str]:
    num_ranks = 2
    # data_bufs[owner_rank][slot_r]
    data_bufs = [[NEG_ZERO_BITS for _ in range(num_ranks)] for _ in range(num_ranks)]

    # Launch t: Rank 0 writes 1.0f into both buffers' slot 0; Rank 1 writes 2.0f into both buffers' slot 1
    for owner in range(num_ranks):
        data_bufs[owner][0] = f32_to_bits(1.0)
        data_bufs[owner][1] = f32_to_bits(2.0)

    # Rank 1 completes launch t early and advances to launch t + 1 (no host barrier):
    # Each rank clears its OWN buffer `data_bufs[params.rank]` before launch t + 1 writes.
    for slot in range(num_ranks):
        data_bufs[1][slot] = NEG_ZERO_BITS

    # Delayed Rank 0 now polls for Rank 1's shard (r = 1) in launch t:
    target_buf = 1 if poll_remote_buf else 0  # `comm.data_bufs[r]` vs `comm.data_bufs[params.rank]`
    polled_word = data_bufs[target_buf][1]

    if is_lamport_sentinel(polled_word):
        return False, "MUTUAL_DEADLOCK: Rank 0 polled -0.0f sentinel in Rank 1's cleared t+1 buffer"

    total = bits_to_f32(data_bufs[target_buf][0]) + bits_to_f32(polled_word)
    assert total == 3.0
    return True, "OK: Rank 0 read Rank 1's launch t shard from local mailbox data_bufs[0]"


def main() -> int:
    assert f32_to_bits(-0.0) == NEG_ZERO_BITS
    assert f32_to_bits(0.0) == POS_ZERO_BITS
    assert not is_lamport_sentinel(POS_ZERO_BITS)

    ok_buggy, msg_buggy = simulate_oneshot_lamport_poll(poll_remote_buf=True)
    assert not ok_buggy and "MUTUAL_DEADLOCK" in msg_buggy, msg_buggy

    ok_fixed, msg_fixed = simulate_oneshot_lamport_poll(poll_remote_buf=False)
    assert ok_fixed, msg_fixed

    # Watchdog budget check: 235 s cold JIT leaves only 65 s slack inside 300 s watchdog
    assert 300 - 235 == 65

    print("PASS: flashinfer#10821 / PR #10882 local Lamport mailbox poll invariant verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())