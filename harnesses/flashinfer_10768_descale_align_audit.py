#!/usr/bin/env python3
"""
CASE-022 - flashinfer#10768 - cpu_mirror harness (zero dependencies, no GPU)

What this harness does
----------------------
It mirrors, on the CPU, the alignment-relevant logic that a static trace of
flashinfer origin/main (22e2fef3a) found around the "cutedsl_low_latency"
block-scaled GEMM runner:

  1. Requirement gates: origin/main vs. the proposed `data_ptr() % 16` refusal.
  2. backend="auto": whether misaligned scales stay in the candidate set.
  3. A model of the read behaviour #10724 reported for backend="cute-dsl"
     (scales read from the address rounded down to 16 bytes), applied to a
     toy block-scaled dot product -> max_abs_diff vs. FP32 reference.
  4. The A/B operand swap in prepare_inputs: which caller tensor ends up as
     the kernel's sfa_ptr (assumed_align=32).
  5. mm_fp8(backend="cutedsl_low_latency"): internal neutral-scale offsets.

What it does NOT prove
----------------------
Scope label: cpu_mirror. Step 3 is a MODEL of the behaviour maintainers
observed for a sibling backend. Whether the low-latency kernel misreads on
real SM100/SM103/SM107 hardware, and whether `% 16` is enough for the
assumed_align=32 side, can only be settled with a target_hw run.

Run:  python flashinfer_10768_descale_align_audit.py
Exit: 0 = all mirror expectations hold, 1 = an expectation failed.
"""

import sys

FI_COMMIT = "22e2fef3a"
UPSTREAM = "https://github.com/flashinfer-ai/flashinfer/issues/10768"
BACKEND = "cutedsl_low_latency"

failures = []


def check(cond, label):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {label}")
    if not cond:
        failures.append(label)


def section(title):
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


# ---------------------------------------------------------------------------
# 1. Requirement gates (only the alignment-relevant part is mirrored; all
#    other conditions - M <= 8, K alignment, layout, strides - assumed met)
# ---------------------------------------------------------------------------

def gate_origin_main(a_ptr, b_ptr, backend):
    """_cutedsl_low_latency_gemm_{mxfp8,fp4}_requirement on origin/main:
    no data_ptr() check at all (gemm_base.py:8093-8121, 10378-10412)."""
    return True


def gate_proposed(a_ptr, b_ptr, backend):
    """Proposed fix, same shape as #10724's _cute_dsl_gemm_fp4_requirement."""
    if a_ptr % 16 or b_ptr % 16:
        if backend != BACKEND:
            return False
        raise ValueError(
            f"{BACKEND} requires 16-byte aligned a_descale and b_descale, "
            f"got data_ptr() % 16 = {a_ptr % 16} and {b_ptr % 16}."
        )
    return True


BASE = 0x7F00_0000_0000  # 256-byte aligned, like _at_byte_offset's anchor


def run_gate(gate, a_off, b_off, backend):
    try:
        return "accept" if gate(BASE + a_off, BASE + b_off, backend) else "skip"
    except ValueError:
        return "ValueError"


section("1. Requirement gates: origin/main vs. proposed % 16 refusal")
print(f"  {'a_off':>5} {'b_off':>5} {'backend':>20} | {'origin/main':>11} | {'proposed':>10}")
cases = [(0, 0), (4, 0), (0, 8), (8, 4), (16, 16)]
for a_off, b_off in cases:
    for be in (BACKEND, "auto"):
        cur = run_gate(gate_origin_main, a_off, b_off, be)
        new = run_gate(gate_proposed, a_off, b_off, be)
        print(f"  {a_off:>5} {b_off:>5} {be:>20} | {cur:>11} | {new:>10}")

check(run_gate(gate_origin_main, 4, 0, BACKEND) == "accept",
      "origin/main accepts a_descale at offset 4 (positive control: gap exists)")
check(run_gate(gate_proposed, 4, 0, BACKEND) == "ValueError",
      "proposed gate raises for explicit backend with offset 4")
check(run_gate(gate_proposed, 0, 8, "auto") == "skip",
      "proposed gate returns False under auto with offset 8")
check(run_gate(gate_proposed, 16, 16, BACKEND) == "accept",
      "proposed gate still accepts 16-byte aligned scales")


# ---------------------------------------------------------------------------
# 2. backend="auto": heuristic appends cutedsl_low_latency as last candidate
#    (_heuristic_func_mm_mxfp8 :9454, _heuristic_func_mm_fp4 :11765)
# ---------------------------------------------------------------------------

def auto_candidates(gate, a_off, b_off, others_eligible):
    cands = ["other_backend"] if others_eligible else []
    if gate(BASE + a_off, BASE + b_off, "auto"):
        cands.append(BACKEND)
    return cands


section("2. backend='auto' candidate set with misaligned scales (offset 4)")
for others in (True, False):
    cur = auto_candidates(gate_origin_main, 4, 0, others)
    new = auto_candidates(gate_proposed, 4, 0, others)
    print(f"  other backends eligible={others!s:5} | origin/main: {cur} | proposed: {new}")

check(BACKEND in auto_candidates(gate_origin_main, 4, 0, False),
      "origin/main: misaligned scales keep cutedsl_low_latency in auto set")
check(BACKEND not in auto_candidates(gate_proposed, 4, 0, False),
      "proposed: misaligned scales drop cutedsl_low_latency from auto set")


# ---------------------------------------------------------------------------
# 3. Model of the #10724-reported read: scales fetched from addr & ~0xF.
#    Toy MXFP8-style dot product: 1 row, K = 32 * n_blocks, E8M0 scales.
# ---------------------------------------------------------------------------

def e8m0(e):
    return 2.0 ** (e - 127)


def toy_dot(scale_bytes, q_a, q_b, b_scales):
    """sum over blocks of (q_a . q_b) * sA[blk] * sB[blk]."""
    acc = 0.0
    for blk in range(len(b_scales)):
        part = sum(q_a[blk * 32 + i] * q_b[blk * 32 + i] for i in range(32))
        acc += part * e8m0(scale_bytes[blk]) * e8m0(b_scales[blk])
    return acc


def place(mem, offset, payload):
    mem[offset:offset + len(payload)] = payload


def read_rounded(mem, offset, n):
    return mem[offset & ~0xF: (offset & ~0xF) + n]


section("3. Read model: scales read from (data_ptr & ~0xF), toy block-scaled dot")
n_blocks = 16
# Deterministic, non-uniform scale exponents so a shifted read is visible.
a_scales = bytes(120 + (i * 7) % 15 for i in range(n_blocks))
b_scales = bytes(125 + (i * 3) % 5 for i in range(n_blocks))
q_a = [((i * 37) % 17) - 8 for i in range(32 * n_blocks)]
q_b = [((i * 11) % 13) - 6 for i in range(32 * n_blocks)]
ref = toy_dot(a_scales, q_a, q_b, b_scales)
ATOL = 0.0  # exact: identical bytes must give identical result

print(f"  FP32 reference = {ref!r}")
print(f"  {'offset':>6} | {'read_from':>9} | {'max_abs_diff':>14} | verdict")
results = {}
for off in (0, 4, 8, 16):
    mem = bytearray(512)
    place(mem, 256 + off, a_scales)
    got_scales = read_rounded(mem, 256 + off, n_blocks)
    out = toy_dot(got_scales, q_a, q_b, b_scales)
    diff = abs(out - ref)
    results[off] = diff
    verdict = "match" if diff <= ATOL else "SILENT MISREAD (model)"
    print(f"  {off:>6} | {((256 + off) & ~0xF) - 256:>9} | {diff:>14.6g} | {verdict}")

check(results[4] > ATOL and results[8] > ATOL,
      "positive control: offsets 4/8 give a wrong result in the read model")
check(results[0] <= ATOL and results[16] <= ATOL,
      "offsets 0/16 give the reference result in the read model")


# ---------------------------------------------------------------------------
# 4. Operand swap: prepare_inputs passes [b.T, a, b_descale, a_descale, ...]
#    so the kernel's sfa_ptr (assumed_align=32) is the CALLER's b_descale.
# ---------------------------------------------------------------------------

section("4. Operand swap -> which caller tensor carries assumed_align=32")
entry_points = [
    ("mm_mxfp8 (7 inputs)", "gemm_base.py:10484-10494"),
    ("mm_fp4 (10 inputs)", "gemm_base.py:10503-10513"),
    ("tgv_gemm_sm100 (pre-swapped)", "gemm_base.py:4757-4761"),
]
kernel_align = {"sfa_ptr": 32, "sfb_ptr": 16}
caller_to_kernel = {"b_descale": "sfa_ptr", "a_descale": "sfb_ptr"}
for name, loc in entry_points:
    print(f"  {name:<30} {loc:<26} b_descale->sfa_ptr(32), a_descale->sfb_ptr(16)")

print()
print(f"  {'caller':>10} {'offset':>6} | {'% 16 gate':>9} | {'assumed_align ok':>16} | status")
open_items = []
for caller in ("b_descale", "a_descale"):
    align = kernel_align[caller_to_kernel[caller]]
    for off in (0, 4, 8, 16, 32):
        gate_ok = off % 16 == 0
        align_ok = off % align == 0
        if gate_ok and not align_ok:
            status = "OPEN - needs target_hw"
            open_items.append((caller, off))
        elif gate_ok:
            status = "ok"
        else:
            status = "refused by fix"
        print(f"  {caller:>10} {off:>6} | {str(gate_ok):>9} | {str(align_ok):>16} | {status}")

check(open_items == [("b_descale", 16)],
      "only b_descale at offset 16 passes % 16 but violates assumed_align=32")


# ---------------------------------------------------------------------------
# 5. mm_fp8(backend="cutedsl_low_latency"): internal neutral scales
#    gemm_base.py:7721-7753 - scale_sizes = ceil(rows/128) * (k/128) * 512
# ---------------------------------------------------------------------------

section("5. mm_fp8 cutedsl_low_latency: internal scale offsets (not user-reachable)")
all_aligned = True
for m, n, k in [(1, 4096, 4096), (8, 7168, 2048), (3, 129, 128), (8, 32000, 8192)]:
    scale_sizes = [((rows + 127) // 128) * (k // 128) * 512 for rows in (n, m)]
    offsets = {"b_descale": 0, "a_descale": scale_sizes[0]}
    ok = all(o % 512 == 0 for o in offsets.values())
    all_aligned &= ok
    print(f"  m={m:<2} n={n:<6} k={k:<5} offsets={offsets} -> %512==0: {ok}")
print("  (assumes the stream cache buffer base is >= 16-byte aligned)")
check(all_aligned, "mm_fp8 internal scale offsets are multiples of 512 bytes")


# ---------------------------------------------------------------------------

section("Summary")
print(f"  target        : flashinfer origin/main {FI_COMMIT}")
print(f"  upstream      : {UPSTREAM}")
print("  scope         : cpu_mirror (gates, auto set, read MODEL, swap, offsets)")
print("  open (hw only): real misread on SM100/103/107; % 16 vs % 32 for b_descale")
if failures:
    print(f"  RESULT        : {len(failures)} expectation(s) FAILED")
    for f in failures:
        print(f"                  - {f}")
    sys.exit(1)
print("  RESULT        : all mirror expectations hold")
sys.exit(0)