"""Evaluate Exp05 task-aware mixed-precision Strategy B on COCO.

Lifecycle:
FP32 checkpoint -> fresh INT6 model -> Strategy B allocation -> calibration
-> enable quantization -> COCO evaluation.

This experiment deliberately does not run reconstruction and does not evaluate
Strategies A or C.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import shlex
import shutil
import sys
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Dict, Mapping

import numpy as np
import torch


SCRIPT_PATH = Path(__file__).resolve()
EXP05_ROOT = SCRIPT_PATH.parents[1]
PROJECT_ROOT = SCRIPT_PATH.parents[3]

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "baseline_int6.yml"
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT / "pre_model" / "rtdetr_r18vd_dec3_6x_coco_from_paddle.pth"
)
DEFAULT_CANDIDATES = EXP05_ROOT / "results" / "allocation_candidates.json"
DEFAULT_OUTPUT = EXP05_ROOT / "results" / "strategy_B"
DEFAULT_SEED = 3

BASELINE = {
    "AP": 0.344633,
    "average_bit": 6.0,
}
EXP03_RESULTS = {
    "v1": {"average_bit": 5.1538, "AP": 0.3575},
    "v2": {"average_bit": 5.3269, "AP": 0.3626},
    "v3": {"average_bit": 5.5962, "AP": 0.3736},
    "v4": {"average_bit": 5.9038, "AP": 0.4008},
}
EXPECTED_STRATEGY_B = {
    "decoder.dec_bbox_head": 8,
    "decoder.decoder.layers.0": 8,
    "decoder.decoder.layers.1": 8,
    "decoder.decoder.layers.2": 6,
    "backbone.P4": 6,
    "backbone.P5": 6,
    "encoder.memory": 4,
    "backbone.P3": 4,
}
QUANT_RANGES = {
    (-8, 7): 4,
    (-32, 31): 6,
    (-128, 127): 8,
}

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import main as baseline_main  # noqa: E402
from mixed_precision.mixed_quant import apply_mixed_precision  # noqa: E402
from mixed_precision.run_mixed_precision import (  # noqa: E402
    build_fp32_model_and_solver,
    calibrate_mixed_model,
    extract_bbox_metrics,
    load_cfg,
    run_coco_evaluation,
)
from mqbench.quant_model import quant_model  # noqa: E402
from mqbench.quant_modules import QuantConv2d, QuantLinear  # noqa: E402
from rtdetr.misc import dist  # noqa: E402


class TeeStream:
    """Mirror experiment output to the console and the persistent log."""

    def __init__(self, console, log_file):
        self.console = console
        self.log_file = log_file

    def write(self, value):
        self.console.write(value)
        self.log_file.write(value)
        self.log_file.flush()
        return len(value)

    def flush(self):
        self.console.flush()
        self.log_file.flush()

    def isatty(self):
        return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Exp05 task-aware mixed-precision Strategy B only."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--allocation-candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate Strategy B JSON without constructing or evaluating a model.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_strategy_b(path: Path) -> Dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    matches = [
        strategy
        for strategy in payload.get("strategies", [])
        if strategy.get("strategy_id") == "B"
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one Strategy B in {path}, found {len(matches)}")

    strategy = matches[0]
    if strategy.get("name") != "balanced":
        raise ValueError(f"Strategy B must be balanced, got {strategy.get('name')!r}")

    module_bits = {
        module["module_name"]: int(module["assigned_bit"])
        for module in strategy.get("modules", [])
    }
    if module_bits != EXPECTED_STRATEGY_B:
        raise ValueError(
            "Strategy B module allocation differs from the approved allocation:\n"
            f"expected={EXPECTED_STRATEGY_B}\nactual={module_bits}"
        )

    layers = strategy.get("layers", {})
    if not layers:
        raise ValueError("Strategy B contains no quantized leaf allocation")
    declared_count = int(strategy.get("total_quantized_layers", -1))
    if declared_count != len(layers):
        raise ValueError(
            f"Strategy B leaf count mismatch: declared={declared_count}, actual={len(layers)}"
        )

    for layer_name, info in layers.items():
        module_name = info.get("module_name")
        bit = int(info["bit"])
        if module_name not in module_bits:
            raise ValueError(f"Unknown module owner for {layer_name}: {module_name}")
        if bit != module_bits[module_name]:
            raise ValueError(
                f"Leaf/module bit mismatch for {layer_name}: leaf={bit}, "
                f"module={module_bits[module_name]}"
            )
    return strategy


def quantizer_bit(quantizer) -> int:
    quant_range = (int(quantizer.quant_min), int(quantizer.quant_max))
    if quant_range not in QUANT_RANGES:
        raise ValueError(f"Unsupported quantizer range: {quant_range}")
    return QUANT_RANGES[quant_range]


def direct_parameter_count(module) -> int:
    return sum(parameter.numel() for parameter in module.parameters(recurse=False))


def verify_allocation(model, strategy: Mapping[str, object]) -> Dict[str, object]:
    named_quant_modules = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, (QuantConv2d, QuantLinear))
    }
    allocated_layers = strategy["layers"]
    missing = set(allocated_layers) - set(named_quant_modules)
    if missing:
        raise KeyError(f"Strategy B layers missing from quantized model: {sorted(missing)}")

    layer_counts = {4: 0, 6: 0, 8: 0}
    parameter_counts = {4: 0, 6: 0, 8: 0}
    actual_layer_bits = {}
    total_parameters = 0
    weighted_bit_parameters = 0

    for layer_name, module in named_quant_modules.items():
        weight_bit = quantizer_bit(module.w_quantizer)
        activation_bit = quantizer_bit(module.a_quantizer)
        if weight_bit != activation_bit:
            raise ValueError(
                f"Weight/activation bit mismatch for {layer_name}: "
                f"weight={weight_bit}, activation={activation_bit}"
            )
        expected_bit = int(allocated_layers.get(layer_name, {"bit": 6})["bit"])
        if weight_bit != expected_bit:
            raise ValueError(
                f"Unexpected bit for {layer_name}: actual={weight_bit}, expected={expected_bit}"
            )

        parameter_count = direct_parameter_count(module)
        layer_counts[weight_bit] += 1
        parameter_counts[weight_bit] += parameter_count
        total_parameters += parameter_count
        weighted_bit_parameters += weight_bit * parameter_count
        actual_layer_bits[layer_name] = weight_bit

    actual_average_bit = (
        weighted_bit_parameters / total_parameters if total_parameters else 0.0
    )
    parameter_percentages = {
        f"INT{bit}": parameter_counts[bit] / total_parameters
        for bit in (8, 6, 4)
    }
    unmapped_names = sorted(set(named_quant_modules) - set(allocated_layers))

    return {
        "strategy_id": "B",
        "strategy_name": "balanced",
        "number_of_INT8_layers": layer_counts[8],
        "number_of_INT6_layers": layer_counts[6],
        "number_of_INT4_layers": layer_counts[4],
        "total_quantized_layers": len(named_quant_modules),
        "INT8_parameter_count": parameter_counts[8],
        "INT6_parameter_count": parameter_counts[6],
        "INT4_parameter_count": parameter_counts[4],
        "total_quantized_parameter_count": total_parameters,
        "parameter_distribution": parameter_percentages,
        "actual_parameter_weighted_average_bit": actual_average_bit,
        "candidate_mapped_average_bit": float(strategy["estimated_average_bit"]),
        "candidate_mapped_quantized_layers": len(allocated_layers),
        "unmapped_INT6_layer_count": len(unmapped_names),
        "unmapped_INT6_layer_names": unmapped_names,
        "module_allocation": [
            {
                "module_name": module["module_name"],
                "assigned_bit": int(module["assigned_bit"]),
                "number_of_quant_layers": int(module["number_of_quant_layers"]),
                "parameter_count": int(module["parameter_count"]),
            }
            for module in strategy["modules"]
        ],
        "allocated_layer_bits": {
            layer_name: actual_layer_bits[layer_name]
            for layer_name in sorted(allocated_layers)
        },
    }


def verification_signature(verification: Mapping[str, object]) -> Dict[str, object]:
    keys = [
        "number_of_INT8_layers",
        "number_of_INT6_layers",
        "number_of_INT4_layers",
        "total_quantized_layers",
        "INT8_parameter_count",
        "INT6_parameter_count",
        "INT4_parameter_count",
        "total_quantized_parameter_count",
        "actual_parameter_weighted_average_bit",
        "allocated_layer_bits",
    ]
    return {key: verification[key] for key in keys}


def build_strategy_b_model(config_path, checkpoint_path, output_dir, strategy, seed):
    set_seed(seed)
    cfg = load_cfg(str(config_path), str(checkpoint_path), None, str(output_dir))
    fp_model, solver = build_fp32_model_and_solver(cfg)

    q_model = copy.deepcopy(fp_model)
    quant_model(q_model, baseline_main.qconfig, baseline_main.preserve_modules)
    apply_mixed_precision(q_model, {"layers": strategy["layers"]})
    q_model.eval()
    return fp_model, q_model, solver


def save_experiment_config(output_dir, config_path, checkpoint_path,
                           allocation_path, seed, strategy) -> None:
    shutil.copyfile(config_path, output_dir / "config.yml")
    experiment_config = {
        "experiment": "exp05_task_aware_mixed_precision",
        "strategy_id": "B",
        "strategy_name": "balanced",
        "seed": seed,
        "baseline_config": str(config_path),
        "checkpoint": str(checkpoint_path),
        "allocation_candidates": str(allocation_path),
        "calibration": True,
        "reconstruction": False,
        "evaluation": "COCO val2017",
        "baseline": BASELINE,
        "module_allocation": [
            {
                "module_name": module["module_name"],
                "assigned_bit": int(module["assigned_bit"]),
            }
            for module in strategy["modules"]
        ],
    }
    (output_dir / "experiment_config.json").write_text(
        json.dumps(experiment_config, indent=2) + "\n", encoding="utf-8"
    )


def write_result(output_dir: Path, metrics: Mapping[str, float],
                 verification: Mapping[str, object], runtime_seconds: float) -> None:
    average_bit = float(verification["actual_parameter_weighted_average_bit"])
    ap_drop = BASELINE["AP"] - float(metrics["AP"])
    bit_reduction = BASELINE["average_bit"] - average_bit
    bit_reduction_percent = bit_reduction / BASELINE["average_bit"] * 100.0
    best_exp03_ap = max(item["AP"] for item in EXP03_RESULTS.values())
    beats_each = {
        name: float(metrics["AP"]) > values["AP"]
        for name, values in EXP03_RESULTS.items()
    }

    lines = [
        "Experiment: Exp05 Task-aware Mixed Precision",
        "Strategy: B Balanced",
        "Reconstruction: disabled",
        "Calibration: enabled",
        "Evaluation: COCO val2017",
        "",
        "COCO metrics:",
        f"AP: {metrics['AP']:.9f}",
        f"AP50: {metrics['AP50']:.9f}",
        f"AP75: {metrics['AP75']:.9f}",
        f"APS: {metrics['APS']:.9f}",
        f"APM: {metrics['APM']:.9f}",
        f"APL: {metrics['APL']:.9f}",
        "",
        "Bit allocation:",
        f"Average Bit: {average_bit:.9f}",
        f"INT8 layers: {verification['number_of_INT8_layers']}",
        f"INT6 layers: {verification['number_of_INT6_layers']}",
        f"INT4 layers: {verification['number_of_INT4_layers']}",
        f"INT8 parameters: {verification['INT8_parameter_count']}",
        f"INT6 parameters: {verification['INT6_parameter_count']}",
        f"INT4 parameters: {verification['INT4_parameter_count']}",
        f"Total quantized parameters: {verification['total_quantized_parameter_count']}",
        "Parameter distribution:",
        f"  INT8: {verification['parameter_distribution']['INT8']:.9f}",
        f"  INT6: {verification['parameter_distribution']['INT6']:.9f}",
        f"  INT4: {verification['parameter_distribution']['INT4']:.9f}",
        "",
        "INT6 PTQ baseline comparison:",
        f"Baseline AP: {BASELINE['AP']:.6f}",
        f"Baseline Average Bit: {BASELINE['average_bit']:.6f}",
        f"AP drop: {ap_drop:.9f}",
        f"Bit reduction: {bit_reduction:.9f}",
        f"Bit reduction percent: {bit_reduction_percent:.6f}%",
        "",
        "Exp03 raw AP comparison:",
    ]
    for name, values in EXP03_RESULTS.items():
        lines.append(
            f"{name}: AP={values['AP']:.4f}, Average Bit={values['average_bit']:.4f}, "
            f"Strategy B higher AP={str(beats_each[name]).lower()}"
        )
    lines.extend(
        [
            f"Best Exp03 AP: {best_exp03_ap:.4f}",
            f"Strategy B beats best Exp03 AP: {str(metrics['AP'] > best_exp03_ap).lower()}",
            "Comparison note: Exp05 Strategy B uses no reconstruction.",
            "",
            f"Runtime seconds: {runtime_seconds:.3f}",
        ]
    )
    (output_dir / "result.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def command_string() -> str:
    return " ".join(shlex.quote(value) for value in [sys.executable, *sys.argv])


def run(args: argparse.Namespace) -> None:
    config_path = args.config.expanduser().resolve()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    allocation_path = args.allocation_candidates.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    for path in (config_path, checkpoint_path, allocation_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    strategy = load_strategy_b(allocation_path)
    if args.validate_only:
        print("[OK] Strategy B allocation JSON validated")
        print("Modules:", len(strategy["modules"]))
        print("Mapped quantized leaves:", len(strategy["layers"]))
        print("No model was constructed or evaluated.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "command.txt").write_text(command_string() + "\n", encoding="utf-8")
    save_experiment_config(
        output_dir, config_path, checkpoint_path, allocation_path, args.seed, strategy
    )

    start_time = time.time()
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    with (output_dir / "log.txt").open("w", encoding="utf-8") as log_file:
        tee_stdout = TeeStream(original_stdout, log_file)
        tee_stderr = TeeStream(original_stderr, log_file)
        with redirect_stdout(tee_stdout), redirect_stderr(tee_stderr):
            print("Command:", command_string())
            print("Strategy: B Balanced only")
            print("Fresh model: enabled")
            print("Calibration: enabled")
            print("Reconstruction: disabled")
            print("Evaluation: COCO val2017")
            print("Seed:", args.seed)

            fp_model, q_model, solver = build_strategy_b_model(
                config_path, checkpoint_path, output_dir, strategy, args.seed
            )
            before = verify_allocation(q_model, strategy)
            print(
                "Allocation before calibration: "
                f"INT8={before['number_of_INT8_layers']} "
                f"INT6={before['number_of_INT6_layers']} "
                f"INT4={before['number_of_INT4_layers']} "
                f"average_bit={before['actual_parameter_weighted_average_bit']:.9f}"
            )

            calibrated_model = calibrate_mixed_model(q_model, solver)
            after = verify_allocation(calibrated_model, strategy)
            if verification_signature(before) != verification_signature(after):
                raise ValueError("Strategy B allocation changed during calibration")

            verification_payload = {
                "before_calibration": before,
                "before_evaluation": after,
            }
            verification_path = output_dir / "quantization_verification.json"
            verification_path.write_text(
                json.dumps(verification_payload, indent=2) + "\n", encoding="utf-8"
            )
            print(
                "Allocation before evaluation verified: "
                f"INT8={after['number_of_INT8_layers']} "
                f"INT6={after['number_of_INT6_layers']} "
                f"INT4={after['number_of_INT4_layers']} "
                f"average_bit={after['actual_parameter_weighted_average_bit']:.9f}"
            )
            print("Quantization verification saved:", verification_path)

            test_stats = run_coco_evaluation(solver, str(output_dir))
            metrics = extract_bbox_metrics(test_stats)
            runtime_seconds = time.time() - start_time
            write_result(output_dir, metrics, after, runtime_seconds)
            (output_dir / "metrics.json").write_text(
                json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
            )
            print(
                f"Strategy B metrics: AP={metrics['AP']:.9f} "
                f"AP50={metrics['AP50']:.9f} AP75={metrics['AP75']:.9f}"
            )
            print(f"Runtime seconds: {runtime_seconds:.3f}")
            print("Result saved:", output_dir / "result.txt")


def main() -> None:
    args = parse_args()
    try:
        run(args)
    except Exception:
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
