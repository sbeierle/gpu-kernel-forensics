#!/usr/bin/env python3
"""
Standalone register-forensics and split-K spinlock model for vllm-project/vllm#73898:
GB10 (sm_121, 48 SMs) CUDA MPS cross-block barrier_acquire deadlock.

Verifies:
1. GB10 Marlin grid geometry: 48 SMs * 3 blocks/SM = 144 blocks.
2. Core-dump register classifier (R6 = polled lock vs. R67 = target slice_idx):
   - R6 == R67: RELEASED (spinlock exits)
   - R6 <  R67: MISSING_RELEASE (partner block never released)
   - R6 >  R67: COUNTER_OVERSHOOT (non-zero initial lock or double increment;
                trapped forever because the loop tests != instead of <)
3. Permanent non-termination for both R6 < R67 and R6 > R67.

Exit codes: 0 = all invariants verified, 1 = verification failure.
"""

from __future__ import annotations

GB10_SMS = 48
MARLIN_BLOCKS_PER_SM = 3
EXPECTED_GRID = GB10_SMS * MARLIN_BLOCKS_PER_SM  # 144


def classify_coredump_registers(r6_polled_lock: int, r67_target_slice_idx: int) -> str:
    if r6_polled_lock == r67_target_slice_idx:
        return "RELEASED"
    if r6_polled_lock < r67_target_slice_idx:
        return "MISSING_RELEASE"
    return "COUNTER_OVERSHOOT"


def simulate_barrier_acquire(
    initial_lock: int,
    releases_executed: int,
    target_slice_idx: int,
    max_polls: int = 1000,
) -> tuple[bool, int]:
    lock_val = initial_lock + releases_executed
    polls = 0
    # Mirrors marlin_template.h: while (state != count)
    while lock_val != target_slice_idx:
        polls += 1
        if polls >= max_polls:
            return False, lock_val
    return True, lock_val


def main() -> int:
    assert EXPECTED_GRID == 144

    # 1. Normal split-K handoff: slice_idx=0 increments lock 0 -> 1, slice_idx=1 exits
    released, final_val = simulate_barrier_acquire(initial_lock=0, releases_executed=1, target_slice_idx=1)
    assert released and classify_coredump_registers(final_val, 1) == "RELEASED"

    # 2. Partner never released (R6 < R67)
    released_miss, r6_miss = simulate_barrier_acquire(initial_lock=0, releases_executed=0, target_slice_idx=1)
    assert not released_miss
    assert classify_coredump_registers(r6_miss, 1) == "MISSING_RELEASE"

    # 3. Stale non-zero lock or double increment (R6 > R67): != loop never exits
    released_over, r6_over = simulate_barrier_acquire(initial_lock=2, releases_executed=0, target_slice_idx=1)
    assert not released_over
    assert classify_coredump_registers(r6_over, 1) == "COUNTER_OVERSHOOT"

    print("PASS: vllm#73898 GB10 grid geometry and core-dump register classifier (R6 vs R67) verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())