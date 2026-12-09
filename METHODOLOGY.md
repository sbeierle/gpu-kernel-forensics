# Forensic Methodology: Abstraction Boundary Analysis

## 1. The 11-Layer Diagnostic Ladder

Every incident is mapped across four vertical zones before proposing a hypothesis or writing a single line of test code:

1. **Model & Serving (Layers 1–3):** Architecture variant (MoE, MLA, GQA, mHC), scheduler batching, KV-cache layout, speculative decoding windows.
2. **Runtime, Driver & FFI (Layers 4–6):** CUDA/HIP Graph capture vs. eager mode, VMM / driver contexts, Python-to-C++ bindings (`TVM-FFI`, `pybind11`), `dtype`/`stride`/`storage_offset` guards.
3. **Kernel, Memory & Fabric (Layers 7–10):** Triton/CUTLASS/TileLang/AITER codegen, PTX/SASS barriers, VGPR/SRAM budgets, NVLink/RoCE/NCCL collectives.
4. **Abstraction Boundary Analysis (Layer 11):** *What does the upper layer assume about physical memory, alignment, or synchronization that the lower layer does not enforce?*

## 2. Standard 4-Step Audit Workflow

1. **Chronological Phase Mapping:** Anchor every log line and stack frame to exact source files and commit SHAs before suspecting individual kernels.
2. **Contract & Ownership Inspection:** Trace tensor lifetimes, buffer sizes, strides, and barrier epochs across the Python/C++ boundary.
3. **Minimal Standalone Harness:** Build a flat, self-contained reproducer (`< 120` lines, zero custom framework imports) with a built-in positive control.
4. **Clean Handoff:** Deliver reproducible evidence, exact file/line coordinates, and the minimal contract invariant to maintainers — leaving large C++/PTX refactors to hardware owners.
