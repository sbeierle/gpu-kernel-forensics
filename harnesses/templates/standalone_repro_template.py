"""Standalone A/B Forensic Harness Template.

Ground rules:
1. Zero custom framework imports (copy-paste runnable on target machines).
2. Mandatory positive control before trusting any passing check.
3. Explicit FP32 reference and atol/rtol tolerances.
4. Explicit probe_scope label (cpu_mirror | local_gpu | target_hw).
"""

import argparse
import platform
import sys
import torch


def collect_runtime_header(probe_scope: str) -> dict:
    info = {
        "probe_scope": probe_scope,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        info["device"] = props.name
        info["capability"] = f"{props.major}.{props.minor}"
        info["sm_count"] = props.multi_processor_count
    return info


def run_positive_control() -> None:
    """Deliberately inject a known violation; must fail loudly."""
    ref = torch.ones((4, 8), dtype=torch.float32)
    corrupted = ref.clone()
    corrupted[0, 0] += 1.0
    if torch.allclose(corrupted, ref, atol=1e-3, rtol=1e-3):
        raise RuntimeError("Positive control failed: corrupted tensor was not flagged.")


def check_within_tolerance(
    actual: torch.Tensor,
    reference_fp32: torch.Tensor,
    *,
    atol: float = 1e-2,
    rtol: float = 1e-2,
) -> tuple[bool, float]:
    act = actual.detach().to(torch.float32)
    ref = reference_fp32.detach().to(torch.float32)
    max_abs_diff = float((act - ref).abs().max().item())
    ok = bool(torch.allclose(act, ref, atol=atol, rtol=rtol))
    return ok, max_abs_diff


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone kernel/runtime forensic harness")
    ap.add_argument(
        "--probe-scope",
        default="cpu_mirror",
        choices=["cpu_mirror", "local_gpu", "target_hw"],
    )
    args = ap.parse_args()

    meta = collect_runtime_header(args.probe_scope)
    print("RUNTIME:", meta)

    run_positive_control()
    print("POSITIVE_CONTROL: PASS (known corruption flagged)")

    # Replace this block with the isolated boundary experiment:
    x = torch.randn((8, 16), dtype=torch.float32)
    ok, max_diff = check_within_tolerance(x, x.clone(), atol=1e-5, rtol=1e-5)
    print(f"EXPERIMENT: pass={ok} max_abs_diff={max_diff:.6e}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
