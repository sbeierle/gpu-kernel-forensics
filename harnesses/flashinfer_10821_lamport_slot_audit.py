#!/usr/bin/env python3
"""
Standalone protocol model for flashinfer-ai/flashinfer#10821:
One-shot Lamport AllReduce -0.0f (0x80000000) sentinel race across consecutive launches.

Verifies:
1. IEEE-754 negative zero (0x80000000) distinguishes empty slots from a valid
   +0.0f (0x00000000) payload.
2. Buggy clear indexing (comm.data_bufs[r] for r != params.rank) lets a fast rank
   advancing to launch t + 1 clobber a slower peer's unread launch-t mailbox with -0.0f.
3. Local-rank clear indexing (comm.data_bufs[params.rank]) keeps launches isolated
   without host barriers.

Exit codes: 0 = all invariants verified, 1 = verification failure.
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


def simulate_one_shot_lamport(buggy_clear: bool) -> tuple[bool, str]:
    num_ranks = 2
    # data_bufs[dst_rank][src_rank] holds one 32-bit float word
    data_bufs = [[NEG_ZERO_BITS for _ in range(num_ranks)] for _ in range(num_ranks)]

    # Launch t: every rank publishes payload 1.0f into every mailbox
    payload_t = f32_to_bits(1.0)
    for dst in range(num_ranks):
        for src in range(num_ranks):
            data_bufs[dst][src] = payload_t

    # Rank 1 reads its mailbox early and finishes launch t
    assert not any(is_lamport_sentinel(b) for b in data_bufs[1])
    assert sum(bits_to_f32(b) for b in data_bufs[1]) == 2.0

    # Rank 1 clears before advancing to launch t + 1 (rank 0 still delayed)
    rank = 1
    if buggy_clear:
        # Bug: clears peer buffers data_bufs[r] instead of data_bufs[params.rank]
        for r in range(num_ranks):
            for src in range(num_ranks):
                data_bufs[r][src] = NEG_ZERO_BITS
    else:
        # Fix: clears only its own incoming mailbox
        for src in range(num_ranks):
            data_bufs[rank][src] = NEG_ZERO_BITS

    # Delayed rank 0 now reads its mailbox for launch t
    if any(is_lamport_sentinel(b) for b in data_bufs[0]):
        return False, "DEADLOCK: rank 0 observed -0.0f sentinel clobbered by rank 1"

    assert sum(bits_to_f32(b) for b in data_bufs[0]) == 2.0
    return True, "OK: rank 0 completed launch t without host barrier"


def main() -> int:
    assert f32_to_bits(-0.0) == NEG_ZERO_BITS
    assert f32_to_bits(0.0) == POS_ZERO_BITS
    assert not is_lamport_sentinel(POS_ZERO_BITS), "+0.0f must be a valid payload"

    ok_buggy, msg_buggy = simulate_one_shot_lamport(buggy_clear=True)
    assert not ok_buggy and "DEADLOCK" in msg_buggy, f"expected race on buggy path: {msg_buggy}"

    ok_fixed, msg_fixed = simulate_one_shot_lamport(buggy_clear=False)
    assert ok_fixed, f"expected clean completion on fixed path: {msg_fixed}"

    print("PASS: flashinfer#10821 Lamport -0.0f sentinel race and local-rank clear invariant verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())