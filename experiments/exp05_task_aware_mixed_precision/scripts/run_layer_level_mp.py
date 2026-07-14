"""Evaluate one Exp05-B leaf-level mixed-precision strategy.

Lifecycle:
FP32 checkpoint -> fresh INT6 model -> apply B2 leaf allocation -> calibration
-> enable quantization -> COCO evaluation.

Reconstruction is deliberately excluded. Only the explicitly selected strategy
is loaded and evaluated in each invocation.
"""

from __future__ import annotations

import argparse
import json
import shlex
import shutil
import sys
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Dict, Mapping


SCRIPT_PATH = Path(__file__).resolve()
EXP05_ROOT = SCRIPT_PATH.parents[1]
PROJECT_ROOT = SCRIPT_PATH.parents[3]

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "baseline_int6.yml"
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT / "pre_model" / "rtdetr_r18vd_dec3_6x_coco_from_paddle.pth"
)
DEFAULT_ALLOCATION = (
    EXP05_ROOT
    / "results"
    / "layer_level_allocation"
    / "allocation_candidates_layer.json"
)
DEFAULT_OUTPUT_ROOT = EXP05_ROOT / "results" / "layer_level"
DEFAULT_MODULE_STRATEGY_RESULT = EXP05_ROOT / "results" / "strategy_B" / "metrics.json"
DEFAULT_MODULE_STRATEGY_VERIFICATION = (
    EXP05_ROOT / "results" / "strategy_B" / "quantization_verification.json"
)
DEFAULT_SEED = 3

BASELINE_AP = 0.344633
BASELINE_AVERAGE_BIT = 6.0
EXPECTED_B2_INT4_LAYERS = {
    "backbone.res_layers.3.blocks.0.branch2b.conv",
    "backbone.res_layers.1.blocks.0.branch2b.conv",
}
STRATEGY_SPECS = {
    "B2": {
        "name": "selected_backbone_leaf_int4",
        "counts": {8: 21, 6: 83, 4: 2},
    },
    "B3": {
        "name": "parameter_reduction_with_module_prior",
        "counts": {8: 21, 6: 69, 4: 16},
    },
}
PROTECTED_INT8_GROUPS = {
    "decoder.dec_bbox_head",
    "decoder.decoder.layers.0",
    "decoder.decoder.layers.1",
}

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mixed_precision.run_mixed_precision import (  # noqa: E402
    calibrate_mixed_model,
    extract_bbox_metrics,
    run_coco_evaluation,
)
from rtdetr.misc import dist  # noqa: E402
from run_task_aware_mp import (  # noqa: E402
    TeeStream,
    build_strategy_b_model,
    direct_parameter_count,
    quantizer_bit,
    verification_signature,
)
from mqbench.quant_modules import QuantConv2d, QuantLinear  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one Exp05-B leaf-level strategy."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--allocation", type=Path, default=DEFAULT_ALLOCATION)
    parser.add_argument("--strategy", choices=sorted(STRATEGY_SPECS), default="B2")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate B2 allocation JSON without constructing a model.",
    )
    return parser.parse_args()


def load_strategy(path: Path, strategy_id: str) -> Dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    matches = [
        strategy
        for strategy in payload.get("strategies", [])
        if strategy.get("strategy_id") == strategy_id
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one Strategy {strategy_id} in {path}, found {len(matches)}"
        )
    strategy = matches[0]
    spec = STRATEGY_SPECS[strategy_id]
    if strategy.get("name") != spec["name"]:
        raise ValueError(
            f"Unexpected {strategy_id} name: {strategy.get('name')!r}"
        )

    allocations = strategy.get("layer_allocations", [])
    layers = strategy.get("layers", {})
    if len(allocations) != 106 or len(layers) != 106:
        raise ValueError(
            f"{strategy_id} must cover all 106 quantized leaves: "
            f"allocations={len(allocations)}, layers={len(layers)}"
        )

    observed_counts = {bit: 0 for bit in (8, 6, 4)}
    int4_names = set()
    for row in allocations:
        bit = int(row["assigned_bit"])
        observed_counts[bit] += 1
        if bit == 4:
            int4_names.add(row["layer_name"])
        if row["module_group"] in PROTECTED_INT8_GROUPS and bit != 8:
            raise ValueError(
                f"Protected group leaf is not INT8: {row['layer_name']} -> INT{bit}"
            )
        if (
            row["module_group"] not in PROTECTED_INT8_GROUPS
            and row["layer_name"] not in int4_names
            and bit != 6
        ):
            raise ValueError(
                f"Non-protected/non-INT4 leaf must remain INT6: "
                f"{row['layer_name']} -> INT{bit}"
            )

    expected_counts = spec["counts"]
    if observed_counts != expected_counts:
        raise ValueError(f"Unexpected {strategy_id} bit counts: {observed_counts}")
    declared_int4 = {
        row["layer_name"] for row in strategy.get("top_INT4_candidates", [])
    }
    if int4_names != declared_int4:
        raise ValueError(
            f"{strategy_id} INT4 candidates disagree with layer allocation: "
            f"declared={sorted(declared_int4)}, "
            f"actual={sorted(int4_names)}"
        )
    if strategy_id == "B2" and int4_names != EXPECTED_B2_INT4_LAYERS:
        raise ValueError(
            f"Unexpected B2 INT4 leaves: expected={sorted(EXPECTED_B2_INT4_LAYERS)}, "
            f"actual={sorted(int4_names)}"
        )
    return strategy


def verify_model_allocation(model, strategy: Mapping[str, object]) -> Dict[str, object]:
    strategy_id = str(strategy["strategy_id"])
    expected_counts = STRATEGY_SPECS[strategy_id]["counts"]
    expected_layers = strategy["layers"]
    named_quant_modules = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, (QuantConv2d, QuantLinear))
    }
    if set(named_quant_modules) != set(expected_layers):
        missing = sorted(set(expected_layers) - set(named_quant_modules))
        unexpected = sorted(set(named_quant_modules) - set(expected_layers))
        raise ValueError(
            f"{strategy_id}/model quantized leaf mismatch: "
            f"missing={missing}, unexpected={unexpected}"
        )

    layer_counts = {4: 0, 6: 0, 8: 0}
    parameter_counts = {4: 0, 6: 0, 8: 0}
    total_parameters = 0
    weighted_bit_parameters = 0
    changed_by_bit = {"INT8": [], "INT4": []}
    actual_layer_bits = {}

    for layer_name, module in named_quant_modules.items():
        weight_bit = quantizer_bit(module.w_quantizer)
        activation_bit = quantizer_bit(module.a_quantizer)
        if weight_bit != activation_bit:
            raise ValueError(
                f"Weight/activation mismatch for {layer_name}: "
                f"weight={weight_bit}, activation={activation_bit}"
            )
        expected_bit = int(expected_layers[layer_name]["bit"])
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
        if weight_bit != 6:
            changed_by_bit[f"INT{weight_bit}"].append(layer_name)

    if layer_counts != expected_counts:
        raise ValueError(
            f"Model {strategy_id} bit counts differ from expected: {layer_counts}"
        )
    average_bit = weighted_bit_parameters / total_parameters
    return {
        "strategy_id": strategy_id,
        "number_of_INT8_layers": layer_counts[8],
        "number_of_INT6_layers": layer_counts[6],
        "number_of_INT4_layers": layer_counts[4],
        "total_quantized_layers": len(named_quant_modules),
        "INT8_parameter_count": parameter_counts[8],
        "INT6_parameter_count": parameter_counts[6],
        "INT4_parameter_count": parameter_counts[4],
        "total_quantized_parameter_count": total_parameters,
        "parameter_distribution": {
            f"INT{bit}": parameter_counts[bit] / total_parameters
            for bit in (8, 6, 4)
        },
        "actual_parameter_weighted_average_bit": average_bit,
        "candidate_estimated_average_bit": float(strategy["estimated_average_bit"]),
        "allocated_layer_bits": {
            name: actual_layer_bits[name] for name in sorted(actual_layer_bits)
        },
        "changed_layer_names": {
            key: sorted(value) for key, value in changed_by_bit.items()
        },
        "INT4_layer_names": sorted(changed_by_bit["INT4"]),
    }


def load_module_strategy_comparison() -> Dict[str, float]:
    metrics = json.loads(DEFAULT_MODULE_STRATEGY_RESULT.read_text(encoding="utf-8"))
    verification = json.loads(
        DEFAULT_MODULE_STRATEGY_VERIFICATION.read_text(encoding="utf-8")
    )["before_evaluation"]
    return {
        "AP": float(metrics["AP"]),
        "AP50": float(metrics["AP50"]),
        "AP75": float(metrics["AP75"]),
        "average_bit": float(verification["actual_parameter_weighted_average_bit"]),
    }


def load_b2_comparison() -> Dict[str, float]:
    path = DEFAULT_OUTPUT_ROOT / "B2" / "metrics.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        "AP": float(payload["AP"]),
        "AP50": float(payload["AP50"]),
        "AP75": float(payload["AP75"]),
        "average_bit": float(payload["Average Bit"]),
    }


def save_experiment_metadata(output_dir: Path, args, strategy) -> None:
    shutil.copyfile(args.config.resolve(), output_dir / "config.yml")
    metadata = {
        "experiment": "exp05_b_layer_level_mixed_precision",
        "strategy_id": args.strategy,
        "seed": args.seed,
        "baseline_config": str(args.config.resolve()),
        "checkpoint": str(args.checkpoint.resolve()),
        "allocation": str(args.allocation.resolve()),
        "calibration": True,
        "reconstruction": False,
        "evaluation": "COCO val2017",
        "baseline_AP": BASELINE_AP,
        "baseline_average_bit": BASELINE_AVERAGE_BIT,
        "expected_average_bit": float(strategy["estimated_average_bit"]),
        "expected_counts": {
            f"INT{bit}": count
            for bit, count in STRATEGY_SPECS[args.strategy]["counts"].items()
        },
        "expected_INT4_layers": sorted(
            row["layer_name"] for row in strategy["top_INT4_candidates"]
        ),
    }
    (output_dir / "experiment_config.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


def write_metrics_and_result(
    output_dir: Path,
    strategy_id: str,
    coco_metrics: Mapping[str, float],
    verification: Mapping[str, object],
    module_strategy: Mapping[str, float],
    b2_strategy: Mapping[str, float],
    runtime_seconds: float,
) -> Dict[str, object]:
    average_bit = float(verification["actual_parameter_weighted_average_bit"])
    ap = float(coco_metrics["AP"])
    metrics = {
        "strategy_id": strategy_id,
        "AP": ap,
        "AP50": float(coco_metrics["AP50"]),
        "AP75": float(coco_metrics["AP75"]),
        "Average Bit": average_bit,
        "baseline_AP": BASELINE_AP,
        "baseline_average_bit": BASELINE_AVERAGE_BIT,
        "AP_drop": BASELINE_AP - ap,
        "bit_reduction": BASELINE_AVERAGE_BIT - average_bit,
        "module_strategy_B_AP": module_strategy["AP"],
        "module_strategy_B_average_bit": module_strategy["average_bit"],
        "AP_improvement_over_module_strategy_B": ap - module_strategy["AP"],
        "B2_AP": b2_strategy["AP"],
        "B2_average_bit": b2_strategy["average_bit"],
        "AP_difference_vs_B2": ap - b2_strategy["AP"],
        "bit_reduction_vs_B2": b2_strategy["average_bit"] - average_bit,
        "runtime_seconds": runtime_seconds,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "Experiment: Exp05-B Layer-level Mixed Precision",
        f"Strategy: {strategy_id} only",
        "Calibration: enabled",
        "Reconstruction: disabled",
        "Evaluation: COCO val2017",
        "",
        f"AP: {metrics['AP']:.9f}",
        f"AP50: {metrics['AP50']:.9f}",
        f"AP75: {metrics['AP75']:.9f}",
        f"Average Bit: {metrics['Average Bit']:.9f}",
        f"AP drop vs INT6: {metrics['AP_drop']:.9f}",
        f"Bit reduction vs INT6: {metrics['bit_reduction']:.9f}",
        "",
        "Quantized layer counts:",
        f"INT8: {verification['number_of_INT8_layers']}",
        f"INT6: {verification['number_of_INT6_layers']}",
        f"INT4: {verification['number_of_INT4_layers']}",
        "INT4 changed layers:",
    ]
    lines.extend(f"  - {name}" for name in verification["INT4_layer_names"])
    lines.extend(
        [
            "",
            "Module-level Strategy B comparison:",
            f"Strategy B AP: {module_strategy['AP']:.9f}",
            f"Strategy B Average Bit: {module_strategy['average_bit']:.9f}",
            f"{strategy_id} AP improvement: "
            f"{metrics['AP_improvement_over_module_strategy_B']:.9f}",
            "",
            "B2 comparison:",
            f"B2 AP: {b2_strategy['AP']:.9f}",
            f"B2 AP50: {b2_strategy['AP50']:.9f}",
            f"B2 AP75: {b2_strategy['AP75']:.9f}",
            f"B2 Average Bit: {b2_strategy['average_bit']:.9f}",
            f"{strategy_id} AP difference vs B2: {metrics['AP_difference_vs_B2']:.9f}",
            f"{strategy_id} bit reduction vs B2: {metrics['bit_reduction_vs_B2']:.9f}",
            f"Runtime seconds: {runtime_seconds:.3f}",
        ]
    )
    (output_dir / "result.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return metrics


def command_string() -> str:
    return " ".join(shlex.quote(value) for value in [sys.executable, *sys.argv])


def run(args: argparse.Namespace) -> None:
    config_path = args.config.expanduser().resolve()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    allocation_path = args.allocation.expanduser().resolve()
    output_dir = (
        (DEFAULT_OUTPUT_ROOT / args.strategy)
        if args.output_dir is None
        else args.output_dir.expanduser().resolve()
    )
    for path in (config_path, checkpoint_path, allocation_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    strategy = load_strategy(allocation_path, args.strategy)
    if args.validate_only:
        counts = STRATEGY_SPECS[args.strategy]["counts"]
        print(f"[OK] {args.strategy} allocation JSON validated")
        print("Quantized leaves: 106")
        print(f"INT8={counts[8]} INT6={counts[6]} INT4={counts[4]}")
        print("No model was constructed or evaluated.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "command.txt").write_text(command_string() + "\n", encoding="utf-8")
    args.config = config_path
    args.checkpoint = checkpoint_path
    args.allocation = allocation_path
    save_experiment_metadata(output_dir, args, strategy)
    module_strategy = load_module_strategy_comparison()
    b2_strategy = load_b2_comparison()

    start_time = time.time()
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    with (output_dir / "log.txt").open("w", encoding="utf-8") as log_file:
        tee_stdout = TeeStream(original_stdout, log_file)
        tee_stderr = TeeStream(original_stderr, log_file)
        with redirect_stdout(tee_stdout), redirect_stderr(tee_stderr):
            print("Command:", command_string())
            print(f"Strategy: {args.strategy} only")
            print("Fresh model: enabled")
            print("Calibration: enabled")
            print("Reconstruction: disabled")
            print("Reconstruction: disabled")

            fp_model, q_model, solver = build_strategy_b_model(
                config_path, checkpoint_path, output_dir, strategy, args.seed
            )
            before = verify_model_allocation(q_model, strategy)
            print(
                "Before calibration: "
                f"INT8={before['number_of_INT8_layers']} "
                f"INT6={before['number_of_INT6_layers']} "
                f"INT4={before['number_of_INT4_layers']} "
                f"average_bit={before['actual_parameter_weighted_average_bit']:.9f}"
            )

            calibrated_model = calibrate_mixed_model(q_model, solver)
            after = verify_model_allocation(calibrated_model, strategy)
            if verification_signature(before) != verification_signature(after):
                raise ValueError(f"{args.strategy} allocation changed during calibration")
            verification_path = output_dir / "quantization_verification.json"
            verification_path.write_text(
                json.dumps(
                    {"before_calibration": before, "before_evaluation": after},
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            print("Before evaluation allocation verified:", verification_path)

            test_stats = run_coco_evaluation(solver, str(output_dir))
            coco_metrics = extract_bbox_metrics(test_stats)
            runtime_seconds = time.time() - start_time
            metrics = write_metrics_and_result(
                output_dir,
                args.strategy,
                coco_metrics,
                after,
                module_strategy,
                b2_strategy,
                runtime_seconds,
            )
            print(
                f"{args.strategy} metrics: AP={metrics['AP']:.9f} "
                f"AP50={metrics['AP50']:.9f} AP75={metrics['AP75']:.9f} "
                f"average_bit={metrics['Average Bit']:.9f}"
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
