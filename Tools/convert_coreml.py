#!/usr/bin/env python3
"""Convert upstream PyTorch weights to Core ML packages for GPU/ANE benchmarking.

Runs on macOS with:  pip install coremltools torch
Requires upstream PyTorch weights (NOT ncnn .param/.bin files):
  - Real-ESRGAN: https://github.com/xinntao/Real-ESRGAN/releases
  - Real-CUGAN : https://github.com/bilibili/ailab/tree/main/Real-CUGAN

This script does NOT fabricate any GPU performance result. Converted packages must be
validated on iPhone 15 Pro with MLComputePlan and Xcode Core ML Instrument.
"""
import argparse
import sys
from pathlib import Path


def convert_torchscript(model_path: Path, out_dir: Path, input_size: tuple[int, int],
                        precision: str, name: str) -> Path:
    import coremltools as ct
    import torch

    torch_model = torch.jit.load(str(model_path), map_location="cpu").eval()
    example = torch.rand(1, 3, input_size[1], input_size[0])
    with torch.no_grad():
        traced = torch.jit.trace(torch_model, example, check_trace=False)

    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="input", shape=(1, 3, input_size[1], input_size[0]))],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS17,
        compute_units=ct.ComputeUnit.ALL,
        precision=precision,
    )
    mlmodel.short_description = f"{name} converted for VEnhance-ZDY GPU/ANE benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}_{precision}.mlpackage"
    mlmodel.save(str(out))
    print(f"Saved {out}")

    try:
        spec = mlmodel.get_spec()
        ops = set()
        for fn in spec.mlprogram.functions.values():
            for op in fn.block.operations:
                ops.add(op.op_type)
        print("MIL ops:", ", ".join(sorted(ops)))
    except Exception as exc:  # noqa: BLE001
        print("MIL op listing unavailable:", exc)
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Path to upstream TorchScript (.pth) weights")
    p.add_argument("--name", required=True, help="Output model base name")
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--out-dir", default="VEnhance-ZDY/Resources/CoreML")
    p.add_argument("--precision", choices=["float16", "float32", "both"], default="both")
    args = p.parse_args()

    try:
        import coremltools  # noqa: F401
        import torch  # noqa: F401
    except ImportError as exc:
        print("coremltools/torch required (macOS only):", exc, file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir)
    if not Path(args.model).exists():
        print(f"Model not found: {args.model}", file=sys.stderr)
        return 1

    precisions = ["float16", "float32"] if args.precision == "both" else [args.precision]
    for prec in precisions:
        convert_torchscript(Path(args.model), out_dir, (args.width, args.height), prec, args.name)
    print("NOTE: Verify actual device placement with MLComputePlan on iPhone 15 Pro (.mlmodelc only).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
