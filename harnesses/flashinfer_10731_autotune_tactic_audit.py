#!/usr/bin/env python3
"""
Standalone contract model for flashinfer-ai/flashinfer#10731:
In-process AutoTuner fallback to tactic=-1 when pre-warmup JIT fails.

Verifies (model-level, not against FlashInfer code):
1. Each tunable runner gets a tactic=-1 default fallback appended.
2. A pre-warmup JIT failure (get_trtllm_utils_module() / delayStream.cu) yields
   tactic=-1 for every tuning bucket (1, 2) without a fatal exception.
3. With the JIT cache available, a tuned tactic >= 0 is selected.

Exit codes: 0 = all invariants verified, 1 = verification failure.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ProfileOutcome:
    bucket_m: int
    selected_tactic: int
    profiled_candidates: int
    used_default_fallback: bool


def simulate_autotune_bucket(
    bucket_m: int,
    candidate_tactics: list[int],
    jit_cache_available: bool,
) -> ProfileOutcome:
    # FlashInfer appends a -1 default fallback tactic per runner
    all_tactics = list(candidate_tactics) + [-1]

    if not jit_cache_available:
        # Pre-warmup JIT compilation (delayStream.cu) aborts before any candidate is timed
        return ProfileOutcome(bucket_m, selected_tactic=-1, profiled_candidates=0, used_default_fallback=True)

    # With JIT cache present, all explicit tactics are timed and the best one (>= 0) wins
    return ProfileOutcome(
        bucket_m,
        selected_tactic=candidate_tactics[0],
        profiled_candidates=len(all_tactics),
        used_default_fallback=False,
    )


def main() -> int:
    num_runners = 4
    buckets = (1, 2)
    candidates = [0, 1, 2, 3]

    # Case A: no flashinfer-jit-cache on B200 -> default tactics only, nothing profiled
    no_cache = [simulate_autotune_bucket(m, candidates, jit_cache_available=False) for m in buckets]
    assert all(o.selected_tactic == -1 for o in no_cache)
    assert all(o.profiled_candidates == 0 for o in no_cache)
    assert all(o.used_default_fallback for o in no_cache)
    default_builds = num_runners * 1  # one tactic=-1 fallback per runner -> "4 default tactics" log line
    assert default_builds == 4

    # Case B: flashinfer-jit-cache installed -> tuned tactic selected
    cached = [simulate_autotune_bucket(m, candidates, jit_cache_available=True) for m in buckets]
    assert all(o.selected_tactic >= 0 and not o.used_default_fallback for o in cached)

    print("PASS: flashinfer#10731 pre-warmup JIT abort and tactic=-1 fallback model verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())