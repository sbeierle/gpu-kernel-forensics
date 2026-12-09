# Audit: `<REPO>#<ISSUE>` — `<Short Title>`

- **Target Hardware / Arch:** `<e.g., NVIDIA GB10 (SM121) / AMD MI355X (gfx950)>`
- **Subsystem & Boundary:** `<Layer X -> Layer Y | file.py / kernel.cu>`
- **Upstream Reference:** `<owner/repo#number>`
- **Verification Scope:** `<static_audit | cpu_mirror | local_gpu | target_hw>`

## 1. Symptom & Environment
- Exact commit / tag, runtime versions, and observed failure mode (silent drift, hang, OOM, or crash).

## 2. Abstraction Boundary Hypothesis
- **Upper-layer assumption:** What Python / scheduler / caller expects.
- **Lower-layer reality:** What C++ / PTX / hardware actually executes.

## 3. Code Evidence
- Exact file paths, line ranges, and invariants verified against the target commit.

## 4. Harness Verification & Positive Control
- Command: `python harnesses/<script>.py`
- Positive control result (expected failure confirmed).
- Hypothesis test result (`max_abs_diff`, `atol`/`rtol`, or failure signature).
- Unmeasured surface explicitly stated.

## 5. Minimal Fix Direction
- Exact invariant or guard needed at the boundary (without coupling callers to private kernel internals).
