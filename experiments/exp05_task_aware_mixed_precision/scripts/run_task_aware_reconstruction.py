"""Run Exp05 B3 task-aware mixed precision with existing reconstruction.

Lifecycle:
FP32 checkpoint -> fresh INT6 quantized model -> apply B3 leaf allocation ->
calibration -> enable quantization -> existing two-stage reconstruction ->
COCO evaluation.

This script does not implement a new reconstruction algorithm and does not run
B2 reconstruction.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import sys
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from statistics import fmean
from typing import Dict, Mapping

import yaml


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
DEFAULT_OUTPUT = EXP05_ROOT / "results" / "layer_level" / "B3_reconstruction"
DEFAULT_B3_METRICS = EXP05_ROOT / "results" / "layer_level" / "B3" / "metrics.json"
DEFAULT_RECON_ITERS = 20000
DEFAULT_SEED = 3
BASELINE_AP = 0.344633
BASELINE_AVERAGE_BIT = 6.0

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mixed_precision.test_int6_reconstruction_smoke import (  # noqa: E402
    run_reconstruction_smoke,
    run_solver_val_with_metrics,
)
from run_layer_level_mp import (  # noqa: E402
    load_strategy,
    verify_model_allocation,
)
from run_task_aware_mp import (  # noqa: E402
    TeeStream,
    build_strategy_b_model,
    verification_signature,
)
from mixed_precision.run_mixed_precision import calibrate_mixed_model  # noqa: E402


LOSS_PATTERN = re.compile(r"err:\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Exp05 B3 mixed precision with existing reconstruction."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--allocation", type=Path, default=DEFAULT_ALLOCATION)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--recon-iters", type=int, default=DEFAULT_RECON_ITERS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate B3 inputs without constructing or evaluating a model.",
    )
    return parser.parse_args()


def command_string() -> str:
    return " ".join(shlex.quote(value) for value in [sys.executable, *sys.argv])


def load_b3_reference(path: Path) -> Dict[str, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        "AP": float(payload["AP"]),
        "AP50": float(payload["AP50"]),
        "AP75": float(payload["AP75"]),
        "average_bit": float(payload["Average Bit"]),
    }


def write_reconstruction_config(
    output_dir: Path,
    config_path: Path,
    checkpoint_path: Path,
    allocation_path: Path,
    recon_iters: int,
    seed: int,
) -> None:
    payload = {
        "experiment": "exp05_b3_task_aware_reconstruction",
        "strategy": "B3",
        "seed": seed,
        "model_config": str(config_path),
        "checkpoint": str(checkpoint_path),
        "allocation": str(allocation_path),
        "calibration": {
            "enabled": True,
            "dataset": "baseline calib32",
        },
        "reconstruction": {
            "implementation": (
                "mixed_precision.test_int6_reconstruction_smoke."
                "run_reconstruction_smoke"
            ),
            "algorithm_changed": False,
            "stages": 2,
            "iterations_per_layer_per_stage": recon_iters,
            "optimizer": "Adam",
            "learning_rate": 0.00004,
            "scheduler": "CosineAnnealingLR",
            "loss": "mse",
            "batch_size": 2,
            "asymmetric_cache": True,
            "warmup": 0.2,
            "weight": 0.01,
            "b_range": [20, 2],
            "probability": 1.0,
            "round_mode": "learned_hard_sigmoid",
            "stage_1": {
                "act_quant": False,
                "weight_quant": True,
            },
            "stage_2": {
                "act_quant": True,
                "weight_quant": True,
            },
        },
        "evaluation": "COCO val2017",
    }
    (output_dir / "reconstruction_config.yml").write_text(
        yaml.safe_dump(payload, sort_keys=False), encoding="utf-8"
    )


def parse_stage_losses(log_path: Path) -> Dict[str, object]:
    text = log_path.read_text(encoding="utf-8")
    stage_one_marker = "Stage One, Q-Act, FP-W"
    stage_two_marker = "Stage Two, Q-Act, Q-W"
    if stage_one_marker not in text or stage_two_marker not in text:
        raise ValueError("Reconstruction stage markers not found in log")

    stage_one_text = text.split(stage_one_marker, 1)[1].split(stage_two_marker, 1)[0]
    stage_two_text = text.split(stage_two_marker, 1)[1]
    stage_one = [float(value) for value in LOSS_PATTERN.findall(stage_one_text)]
    stage_two = [float(value) for value in LOSS_PATTERN.findall(stage_two_text)]
    if not stage_one or not stage_two:
        raise ValueError(
            f"No reconstruction losses parsed: stage1={len(stage_one)}, "
            f"stage2={len(stage_two)}"
        )

    def summary(values):
        return {
            "successful_layer_count": len(values),
            "mean_final_layer_mse": fmean(values),
            "last_final_layer_mse": values[-1],
            "minimum_final_layer_mse": min(values),
            "maximum_final_layer_mse": max(values),
        }

    stage_one_summary = summary(stage_one)
    stage_two_summary = summary(stage_two)
    return {
        "definition": (
            "Per-layer final MSE printed by the existing layer_reconstruction; "
            "primary reconstruction_loss is Stage 2 mean final layer MSE."
        ),
        "stage_1": stage_one_summary,
        "stage_2": stage_two_summary,
        "reconstruction_loss": stage_two_summary["mean_final_layer_mse"],
    }


def write_metrics_and_result(
    output_dir: Path,
    coco_metrics: Mapping[str, float],
    verification: Mapping[str, object],
    losses: Mapping[str, object],
    recon_iters: int,
    b3_reference: Mapping[str, float],
    runtime_seconds: float,
) -> None:
    average_bit = float(verification["actual_parameter_weighted_average_bit"])
    ap = float(coco_metrics["AP"])
    stage_one_count = int(losses["stage_1"]["successful_layer_count"])
    stage_two_count = int(losses["stage_2"]["successful_layer_count"])
    total_optimizer_iterations = recon_iters * (stage_one_count + stage_two_count)
    metrics = {
        "strategy_id": "B3_reconstruction",
        "AP": ap,
        "AP50": float(coco_metrics["AP50"]),
        "AP75": float(coco_metrics["AP75"]),
        "Average Bit": average_bit,
        "reconstruction_iterations_per_layer_per_stage": recon_iters,
        "successful_reconstructed_layers_stage_1": stage_one_count,
        "successful_reconstructed_layers_stage_2": stage_two_count,
        "total_optimizer_iterations": total_optimizer_iterations,
        "reconstruction_loss": float(losses["reconstruction_loss"]),
        "reconstruction_loss_summary": losses,
        "baseline_AP": BASELINE_AP,
        "baseline_average_bit": BASELINE_AVERAGE_BIT,
        "AP_difference_vs_INT6_PTQ": ap - BASELINE_AP,
        "bit_reduction_vs_INT6": BASELINE_AVERAGE_BIT - average_bit,
        "B3_PTQ_AP": b3_reference["AP"],
        "B3_PTQ_AP50": b3_reference["AP50"],
        "B3_PTQ_AP75": b3_reference["AP75"],
        "B3_PTQ_average_bit": b3_reference["average_bit"],
        "AP_recovery_vs_B3_PTQ": ap - b3_reference["AP"],
        "runtime_seconds": runtime_seconds,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "Experiment: Exp05 B3 Task-aware Mixed Precision + Reconstruction",
        "Allocation: B3 unchanged",
        "Calibration: enabled",
        "Reconstruction: existing two-stage implementation",
        "Evaluation: COCO val2017",
        "",
        f"AP: {metrics['AP']:.9f}",
        f"AP50: {metrics['AP50']:.9f}",
        f"AP75: {metrics['AP75']:.9f}",
        f"Average Bit: {metrics['Average Bit']:.9f}",
        "",
        f"Reconstruction iterations per layer per stage: {recon_iters}",
        f"Successful layers Stage 1: {stage_one_count}",
        f"Successful layers Stage 2: {stage_two_count}",
        f"Total optimizer iterations: {total_optimizer_iterations}",
        f"Reconstruction loss: {metrics['reconstruction_loss']:.12g}",
        f"Stage 1 mean final layer MSE: "
        f"{losses['stage_1']['mean_final_layer_mse']:.12g}",
        f"Stage 2 mean final layer MSE: "
        f"{losses['stage_2']['mean_final_layer_mse']:.12g}",
        "",
        "Comparison:",
        f"INT6 PTQ: AP={BASELINE_AP:.6f}, Average Bit={BASELINE_AVERAGE_BIT:.6f}",
        f"B3 PTQ: AP={b3_reference['AP']:.9f}, "
        f"Average Bit={b3_reference['average_bit']:.9f}",
        f"B3 + Reconstruction: AP={ap:.9f}, Average Bit={average_bit:.9f}",
        f"AP recovery vs B3 PTQ: {metrics['AP_recovery_vs_B3_PTQ']:.9f}",
        f"AP difference vs INT6 PTQ: {metrics['AP_difference_vs_INT6_PTQ']:.9f}",
        f"Bit reduction vs INT6: {metrics['bit_reduction_vs_INT6']:.9f}",
        "",
        f"Runtime seconds: {runtime_seconds:.3f}",
    ]
    (output_dir / "result.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    config_path = args.config.expanduser().resolve()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    allocation_path = args.allocation.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    for path in (config_path, checkpoint_path, allocation_path, DEFAULT_B3_METRICS):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.recon_iters <= 0:
        raise ValueError("--recon-iters must be positive")

    strategy = load_strategy(allocation_path, "B3")
    if args.validate_only:
        print("[OK] B3 reconstruction inputs validated")
        print(f"Reconstruction iterations per layer per stage: {args.recon_iters}")
        print("No model was constructed, reconstructed, or evaluated.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "command.txt").write_text(command_string() + "\n", encoding="utf-8")
    write_reconstruction_config(
        output_dir,
        config_path,
        checkpoint_path,
        allocation_path,
        args.recon_iters,
        args.seed,
    )
    b3_reference = load_b3_reference(DEFAULT_B3_METRICS)

    start_time = time.time()
    log_path = output_dir / "log.txt"
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    with log_path.open("w", encoding="utf-8") as log_file:
        tee_stdout = TeeStream(original_stdout, log_file)
        tee_stderr = TeeStream(original_stderr, log_file)
        with redirect_stdout(tee_stdout), redirect_stderr(tee_stderr):
            print("Command:", command_string())
            print("Strategy: B3 reconstruction only")
            print("Fresh model: enabled")
            print("Calibration: enabled")
            print("Reconstruction implementation: existing Exp03 two-stage flow")
            print("Reconstruction iterations per layer per stage:", args.recon_iters)

            fp_model, q_model, solver = build_strategy_b_model(
                config_path, checkpoint_path, output_dir, strategy, args.seed
            )
            before_calibration = verify_model_allocation(q_model, strategy)
            print(
                "Before calibration: "
                f"INT8={before_calibration['number_of_INT8_layers']} "
                f"INT6={before_calibration['number_of_INT6_layers']} "
                f"INT4={before_calibration['number_of_INT4_layers']} "
                f"average_bit="
                f"{before_calibration['actual_parameter_weighted_average_bit']:.9f}"
            )

            calibrated_model = calibrate_mixed_model(q_model, solver)
            before_reconstruction = verify_model_allocation(calibrated_model, strategy)
            if verification_signature(before_calibration) != verification_signature(
                before_reconstruction
            ):
                raise ValueError("B3 allocation changed during calibration")

            print("Starting existing two-stage reconstruction")
            reconstruction_start = time.time()
            run_reconstruction_smoke(
                calibrated_model, fp_model, solver, args.recon_iters
            )
            reconstruction_seconds = time.time() - reconstruction_start
            after_reconstruction = verify_model_allocation(calibrated_model, strategy)
            if verification_signature(before_reconstruction) != verification_signature(
                after_reconstruction
            ):
                raise ValueError("B3 allocation changed during reconstruction")
            print(f"Reconstruction runtime seconds: {reconstruction_seconds:.3f}")

            log_file.flush()
            losses = parse_stage_losses(log_path)
            print(
                "Parsed reconstruction loss: "
                f"stage1_count={losses['stage_1']['successful_layer_count']} "
                f"stage2_count={losses['stage_2']['successful_layer_count']} "
                f"stage2_mean={losses['reconstruction_loss']:.12g}"
            )

            verification_path = output_dir / "quantization_verification.json"
            verification_path.write_text(
                json.dumps(
                    {
                        "before_calibration": before_calibration,
                        "before_reconstruction": before_reconstruction,
                        "after_reconstruction": after_reconstruction,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

            coco_metrics = run_solver_val_with_metrics(solver)
            runtime_seconds = time.time() - start_time
            write_metrics_and_result(
                output_dir,
                coco_metrics,
                after_reconstruction,
                losses,
                args.recon_iters,
                b3_reference,
                runtime_seconds,
            )
            print(
                f"B3 reconstruction metrics: AP={coco_metrics['AP']:.9f} "
                f"AP50={coco_metrics['AP50']:.9f} "
                f"AP75={coco_metrics['AP75']:.9f}"
            )
            print(f"Total runtime seconds: {runtime_seconds:.3f}")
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
