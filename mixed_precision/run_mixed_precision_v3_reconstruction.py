"""Run Mixed Precision v3_70 with the reconstruction baseline flow.

This script mirrors run_mixed_precision_v4_reconstruction.py and only changes
the allocation file and output artifacts for v3_70.
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from mqbench.quant_modules import QuantConv2d, QuantLinear  # noqa: E402
from rtdetr.misc import dist  # noqa: E402
from mixed_precision.mixed_quant import (  # noqa: E402
    EXPECTED_RANGES,
    apply_mixed_precision,
    summarize_model_bits,
)
from mixed_precision.run_mixed_precision import (  # noqa: E402
    DEFAULT_CONFIG,
    DEFAULT_RESUME,
    build_fp32_model_and_solver,
    load_cfg,
)
from mixed_precision.test_int6_reconstruction_smoke import (  # noqa: E402
    build_int6_model,
    calibrate_int6_model,
    run_reconstruction_smoke,
    run_solver_val_with_metrics,
)


DEFAULT_ALLOCATION = "experiments/exp03_mixed_precision/bit_allocation_v3_70.json"
DEFAULT_OUTPUT_DIR = "experiments/exp03_mixed_precision/mixed_v3_70_reconstruction"
DEFAULT_RECON_ITERS = 20000


def load_allocation(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def average_bit_from_allocation(allocation):
    return float(allocation["average_bit"])


def select_layers_by_bit(allocation, bit, count=3, seed=2026):
    layer_names = [
        layer_name
        for layer_name, info in allocation.get("layers", {}).items()
        if int(info["bit"]) == bit
    ]
    rng = random.Random(seed + bit)
    if len(layer_names) <= count:
        return layer_names
    return rng.sample(layer_names, count)


def print_layer_bit_checks(model, allocation, seed):
    modules = dict(model.named_modules())
    for bit in [8, 6, 4]:
        expected_min, expected_max = EXPECTED_RANGES[bit]
        print(f"INT{bit} random checks:")
        for layer_name in select_layers_by_bit(allocation, bit, count=3, seed=seed):
            module = modules[layer_name]
            if not isinstance(module, (QuantConv2d, QuantLinear)):
                raise TypeError(f"{layer_name} is not a quantized Conv/Linear layer.")
            w_range = (int(module.w_quantizer.quant_min), int(module.w_quantizer.quant_max))
            a_range = (int(module.a_quantizer.quant_min), int(module.a_quantizer.quant_max))
            print(f"  {layer_name}")
            print(f"    w_quantizer: quant_min={w_range[0]} quant_max={w_range[1]}")
            print(f"    a_quantizer: quant_min={a_range[0]} quant_max={a_range[1]}")
            if w_range != (expected_min, expected_max) or a_range != (expected_min, expected_max):
                raise ValueError(
                    f"INT{bit} range mismatch for {layer_name}: "
                    f"w={w_range}, a={a_range}, expected={(expected_min, expected_max)}"
                )


def write_result(path, metrics, bit_summary, average_bit, recon_iters, total_seconds):
    with open(path, "w", encoding="utf-8") as file:
        file.write("Model:\n")
        file.write("Mixed Precision v3_70 + Reconstruction\n\n")
        file.write("Allocation:\n")
        file.write(f"INT8={bit_summary['INT8']}\n")
        file.write(f"INT6={bit_summary['INT6']}\n")
        file.write(f"INT4={bit_summary['INT4']}\n\n")
        file.write("Average Bit:\n")
        file.write(f"{average_bit:.4f}\n\n")
        file.write("Reconstruction:\n")
        file.write("Stage One: act_quant=False, weight_quant=True\n")
        file.write("Stage Two: act_quant=True, weight_quant=True\n")
        file.write(f"iters={recon_iters}\n\n")
        file.write("AP:\n")
        file.write(f"{metrics['AP']:.6f}\n\n")
        file.write("AP50:\n")
        file.write(f"{metrics['AP50']:.6f}\n\n")
        file.write("AP75:\n")
        file.write(f"{metrics['AP75']:.6f}\n\n")
        file.write("Runtime:\n")
        file.write(f"total_seconds: {total_seconds:.2f}\n")


def write_command(path, args):
    command = (
        "conda run -n rtdetr python mixed_precision/run_mixed_precision_v3_reconstruction.py"
    )
    if args.config != DEFAULT_CONFIG:
        command += f" --config {args.config}"
    if args.resume != DEFAULT_RESUME:
        command += f" --resume {args.resume}"
    if args.tuning is not None:
        command += f" --tuning {args.tuning}"
    if args.allocation != DEFAULT_ALLOCATION:
        command += f" --allocation {args.allocation}"
    if args.output_dir != DEFAULT_OUTPUT_DIR:
        command += f" --output-dir {args.output_dir}"
    if args.recon_iters != DEFAULT_RECON_ITERS:
        command += f" --recon-iters {args.recon_iters}"

    with open(path, "w", encoding="utf-8") as file:
        file.write(command)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", default=DEFAULT_CONFIG)
    parser.add_argument("--resume", "-r", default=DEFAULT_RESUME)
    parser.add_argument("--tuning", "-t", default=None)
    parser.add_argument("--allocation", default=DEFAULT_ALLOCATION)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--recon-iters", type=int, default=DEFAULT_RECON_ITERS)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    start_time = time.time()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_command(output_dir / "command.txt", args)

    allocation = load_allocation(args.allocation)
    average_bit = average_bit_from_allocation(allocation)

    cfg = load_cfg(args.config, args.resume, args.tuning, args.output_dir)
    fp_model, solver = build_fp32_model_and_solver(cfg)
    q_model = build_int6_model(fp_model)

    apply_mixed_precision(q_model, args.allocation)

    print("[INFO] Bit summary after mixed precision assignment:")
    bit_summary = summarize_model_bits(q_model)
    print(f"Average bit: {average_bit:.4f}")

    calibrate_int6_model(q_model, solver)
    q_model = dist.de_parallel(solver.model)

    print("[INFO] Bit summary before reconstruction:")
    bit_summary = summarize_model_bits(q_model)
    print(f"Average bit: {average_bit:.4f}")
    print_layer_bit_checks(q_model, allocation, args.seed)

    run_reconstruction_smoke(q_model, fp_model, solver, args.recon_iters)
    metrics = run_solver_val_with_metrics(solver)

    total_seconds = time.time() - start_time
    result_path = output_dir / "mixed_v3_70_reconstruction_result.txt"
    write_result(result_path, metrics, bit_summary, average_bit, args.recon_iters, total_seconds)

    print("[OK] Mixed Precision v3_70 + Reconstruction finished")
    print("[OK] Stage One completed")
    print("[OK] Stage Two completed")
    print(f"[OK] eval.pth written to: {output_dir / 'eval.pth'}")
    print(f"[OK] result written to: {result_path}")
    print(f"[OK] command written to: {output_dir / 'command.txt'}")
    print(f"Total time seconds: {total_seconds:.2f}")
    print(f"Average bit: {average_bit:.4f}")
    print(f"AP: {metrics['AP']:.6f}")
    print(f"AP50: {metrics['AP50']:.6f}")
    print(f"AP75: {metrics['AP75']:.6f}")
    print(f"AP gap vs INT6 reconstruction 0.429043: {metrics['AP'] - 0.429043:.6f}")
    print(f"AP gap vs Mixed v4_85 reconstruction 0.400834: {metrics['AP'] - 0.400834:.6f}")


if __name__ == "__main__":
    main()
