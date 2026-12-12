# Static Audit (`CASE-021`): `flashinfer#10695` — MoE-EP `prims_ts` Post-Autotune Hang & Asymmetric Collective Amplification

- **Case ID:** `CASE-021`
- **Upstream Issue:** https://github.com/flashinfer-ai/flashinfer/issues/10695#issuecomment-HIER_ID_EINSETZEN
- **Upstream Comment:** https://github.com/flashinfer-ai/flashinfer/issues/10695#issuecomment-HIER_ID_EINSETZEN
- **Target Runtime & Commit:** `flashinfer` `fef5cf793` (`main`)
- **Hardware & Workload:** `4x NVIDIA GB200` (`SM100`), `4x GB300` (`SM103`), `4x Vera Rubin` (`SM107`, VR NVL72), `EP=4`, `benchmarks/moe_ep/bench_moe_ep.py --comm nvlink_one_sided --compute prims_ts`
- **Subsystem & Boundary:** Benchmark error recovery (`bench_moe_ep.py` / `ProcessGroupNCCL`) -> `CUDAGraph` capture -> one-sided NVLink kernels (`nvlink_one_sided_alltoall.cu`, `moeAlltoAllKernels.cu`, `moe_alltoall_sentinel.cuh`)
- **Verification Scope:** `static_audit`

## 1. Symptom & Control Baseline

Running `bench_moe_ep.py` in split mode with `--comm nvlink_one_sided --compute prims_ts` fails **only in the process that has just autotuned `prims_ts`**, presenting four seemingly unrelated failure signatures across `GB200`, `GB300`, and `Rubin`:

- **Form A (100% GPU spin + multi-TiB OOM):** All 4 GPUs spin at 100% utilization (~500 W) with no all-to-all timeout output; after 600 s the watchdog/timeout fires, followed by an impossible `262144.00 GiB` or `131072.00 GiB` allocation OOM inside error collection.
- **Form B (Sentinel dispatch timeout + `SIGSEGV`):** ~4–5 minutes after saving tuned tactics, surviving ranks (e.g., ranks 0 and 1) print `Sentinel protocol: rank X timed out waiting for a peer (dispatch)` and crash with `SIGSEGV` in `cuGraphLaunch`.
- **Form C (Fence dispatch flag skew + `SIGSEGV`):** ~4–5 minutes after tuning, rank 0 prints `dispatch: rank 0 timed out waiting for rank 1..3 flag=1 expected=3` (or `885` vs. `887` in an earlier sweep run), followed by `SIGSEGV`.
- **Form D (Immediate capture abort):** Clean benchmark stop reporting `Stopping at ...: rank0..2: AcceleratorError: CUDA error: operation failed due to a previous error during capture`.

**Control invariants from the report:**
1. A fresh process loading the **exact same per-rank `.rank<r>.json` tactic files** via `--autotune_cache` captures and replays cleanly on all three architectures.
2. Sibling compute backends (`--compute trtllm` and `--compute cutedsl`) never hang under the same `--comm nvlink_one_sided` transport and graph wrapper.

## 2. Abstraction Boundary Hypothesis (Two-Bug Split)

Forms A–C are downstream amplifications of **Form D** (`cudaErrorStreamCaptureInvalidated`) hitting a rank-asymmetric exception path:

- **Upper-layer assumption (`bench_moe_ep.py::main`):** The per-step `except (RuntimeError, ValueError, NotImplementedError)` block assumes failures occur identically across all ranks before collective divergence (*"Kernel selection rejects an unsupported configuration identically on every rank"*).
- **Lower-layer reality (`_time_scope` -> `NCCL` -> `MNNVL`):**
  - **Bug 1 (Benchmark — verified in source):** `_time_scope` runs `with torch.cuda.graph(graph): _run_iterations()` -> `sync()` (`torch.cuda.synchronize(); dist.barrier()`) -> `graph.replay()` -> `sync()` with no local `try/except`. When capture raises `AcceleratorError` on a subset of ranks, failing ranks unwind to `main` and invoke `first_error()` -> `dist.all_gather_object()` on the default NCCL group while surviving ranks enter `dist.barrier()`.
  - **Bug 2 (Library — open root trigger):** In-process `prims_ts` autotuning leaves behind process/device state that invalidates the outer global-mode `CUDAGraph` capture on a subset of ranks, even though the selected tactics themselves are capture-safe when loaded from disk.

## 3. Iterative Elimination & Counter-Proofs

Because the visible crash (Layer 7/8 MNNVL kernel trap & driver `SIGSEGV`) sits seven layers below the collective mismatch (Layer 1/2 Python exception handling), intermediate hypotheses were systematically tested against `fef5cf793` and falsified:

| Iteration & Hypothesis | Inspected Location (`fef5cf793`) | Counter-Proof / Why Ruled Out |
| :--- | :--- | :--- |
| **H1a: 4-thread `precompile_tactics` launches on separate default streams and leaks a sticky pre-capture CUDA error into Form D** | `flashinfer/prims_ts/moe/runner.py:1359-1389`, `finalize.py:15-25` | New Python threads in PyTorch default to device stream `0` (only `SM107`'s thread-local `_zero_stream` creates per-thread auxiliary streams). `with ThreadPoolExecutor` joins all workers before `sync()`, and `"operation failed due to a previous error during capture"` is `cudaErrorStreamCaptureInvalidated` (an illegal/failing op *during* capture, not a prior sticky error). |
| **H1b: `PrimsTsRunner` profiles via `profile_individual_graph_calls` and corrupts the live MNNVL combine buffer (`act.output`)** | `flashinfer/autotuner/autotuner.py:4720-4745, 4936`, `fused_moe/shared/tuning.py:199` | `use_cold_l2_cache=True` (`runners.py:8762`) routes `autotuner.py:4936` to `cold_l2_profile` (which still captures a `CUDAGraph`), and `make_moe_tuning_config` allocates an isolated `autotuner_initializer_empty` output buffer during profiling. |
| **H2: Uncoordinated per-rank tuning duration times out inside an open all-to-all round (`flag=1 expected=3` as dispatch count mismatch)** | `moeAlltoAllKernels.cu::round_parity`, `nvlink_one_sided_alltoall.cu` | Dispatch (`2N+1`) and combine (`2N+2`) write into **separate** workspace regions. A tuning-duration stall during Round 0 would time out in **combine** (`expected=2` / sentinel `(combine)`). Seeing `expected=3` / sentinel `(dispatch)` proves all ranks completed Round 0's combine and post-tuning `sync()`. |
| **H3: Running `gc.collect()` before `with torch.cuda.graph(graph):` tests mid-capture GC finalizers** | `torch.cuda.graph.__enter__` | PyTorch already runs `synchronize()`, `gc.collect()`, and `empty_cache()` upon entering `torch.cuda.graph`. Testing cyclic GC finalizers during the 220 captured iterations requires `gc.disable()` around the capture block. |
| **H4: Fixed BF16 bit-pattern derivation for `262144 GiB` OOM & requiring all 4 ranks to fail in Form D** | `moe_ep_bench_utils.py:129-149`, Issue logs (`rank0..2`, `131072 GiB`) | `first_error` enumerates every rank with non-null error (`rank0..2` in Form D), and both `262144 GiB` (`4 * 2^46` B) and `131072 GiB` (`4 * 2^45` B) occur across runs — confirming `world_size * garbage_int64_length` in `all_gather_object`, without a single static bit constant. |

## 4. Verified Code Evidence (`fef5cf793`)

### A. Source-Verified Facts

| Invariant | Source Location (`fef5cf793`) | Verified Behavior |
| :--- | :--- | :--- |
| **Round 0 barrier completion** | `benchmarks/moe_ep/bench_moe_ep.py::_time_layer`, `moe_ep_bench_utils.py:140-142` | One untimed `with autotune(...): layer.forward(...)` runs per step, followed immediately by `sync()` (`torch.cuda.synchronize(); dist.barrier()`). |
| **Dual-increment parity & split flag regions** | `moeAlltoAllKernels.cu::round_parity`, `moeA2APrepareDispatchKernel`, `moeA2APrepareCombineKernel`, `nvlink_one_sided_alltoall.cu::calculateWorkspaceLayout` | `flag_val` increments to `2N+1` at dispatch and `2N+2` at combine, writing into disjoint `DISPATCH_COMPLETION_FLAGS_OFFSET_INDEX` and `COMBINE_COMPLETION_FLAGS_OFFSET_INDEX` arrays. Finished Round 0 leaves dispatch flags at `1`. |
| **Publish-before-wait in fence dispatch** | `moeAlltoAllKernels.cu` (`publish_round_flag` -> `wait_round_flag`) | A rank entering Round 1 dispatch (`expected=3`) publishes `3` to all peers *before* polling peers. Observing `flag=1` proves peers never entered Round 1 dispatch (`graph.replay()`). |
| **300 s peer wait budget & context-losing trap** | `nvlink_one_sided/config.py` (`timeout_sec: int = 300`), `moeAlltoAllKernels.cu::kernel_trap`, `moe_alltoall_sentinel.cuh::report_and_trap` | Peer waits spin for `300 s` at nominal 2 GHz (~4–5 min) before executing `trap;` / `__trap()`, which documents CUDA context loss. |
| **Unguarded `_time_scope` & default-PG mismatch** | `bench_moe_ep.py::_time_scope`, `bench_moe_ep.py::main`, `moe_ep_bench_utils.py:129-149` | `_time_scope` has no `except` around capture; `main` catches `AcceleratorError` (proven by Form D's `rank0: AcceleratorError: ...` matching `f"rank{r}: {error}"`) and calls `dist.all_gather_object` on the default NCCL group while survivors call `dist.barrier()`. Only rank 0 logs (`print_rank0`). |

### B. Inferred Failure Mapping (Forms A–D)

- **Reading 1 (Capture failure on a rank subset -> mismatched NCCL collectives):** NCCL pairs collectives by sequence order rather than type (`dist.barrier()` vs. `dist.all_gather_object()`).
  - *Forms B & C:* `dist.barrier()` returns for surviving rank(s) (ranks 0–1 in B; rank 0 in C); survivors launch `graph.replay()`, wait 300 s at Round 1 dispatch, trap, and `SIGSEGV` in `cuGraphLaunch` while failing peers block silently. (In multi-step sweeps sharing one layer workspace, `885 / 887` reflects the same 1-round gap at a later step — e.g., iteration 0 of step 3 under `1 + 20 + 200 = 221` rounds = `442` increments/step.)
  - *Form A:* Mismatched NCCL kernels spin at 100% GPU load until the 600 s watchdog, after which `all_gather_object` interprets corrupted length bytes as multi-TiB pickle sizes.
- **Reading 2 for Forms B & C (No undefined NCCL behavior required):** All 4 ranks pass capture and the pre-replay `sync()` barrier normally, and failing peers raise afterward during `graph.replay()` or the trailing `sync()` before their first dispatch kernel publishes. Per-rank tracebacks distinguish Reading 1 from Reading 2.

## 5. Minimal Fix Direction & Hardware Discriminators

### Bug 1 Fix (`benchmarks/moe_ep/bench_moe_ep.py`)
Catching exceptions only in `_time_layer` is too late because `_time_scope` executes its own internal `sync()` barriers before returning. Every rank must reach a deterministic `first_error()` collective agreement point **inside `_time_scope`** before the pre-replay `sync()` / `graph.replay()` and after replay (as well as around the eager tuning forward in `_time_layer`).

### Bug 2 Isolation Checklist (`target_hw`: GB200 / GB300 / Rubin)
1. **Per-rank traceback:** Add `traceback.print_exc()` in `main`'s `except` (or run with `torchrun --tee 3`) to expose the exact Python/CUDA frame invalidating capture and separate Reading 1 vs. Reading 2.
2. **Cross-thread capture diagnostic (not a fix):** Test `torch.cuda.graph(graph, capture_error_mode="thread_local")` — if Form D disappears, a background thread is issuing a prohibited CUDA call under default global capture mode.
3. **CUPTI isolation:** Run with CUPTI activity tracing disabled (`cupti-python` is active by default and interacts with graph capture).
4. **Mid-capture cyclic GC isolation:** Wrap `with torch.cuda.graph(graph):` in `gc.disable()` / `gc.enable()` and scan all rank logs for `"Exception ignored in"` (`__del__` finalizers of `cold_l2_profile` graphs/pools or CuTe-DSL objects firing mid-capture).
5. **Autotune bypass control:** Run `--no_autotune` with an empty cache.
6. **Serial precompile control:** Set `max_workers = 1` in `flashinfer/prims_ts/moe/runner.py:1380` (`_PrimsTsMoERunnerMixin.precompile_tactics`).