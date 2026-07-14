"""Run COCO evaluation for Exp03 mixed precision allocation v1.

The flow is:
FP32 model -> INT6 quant_model -> apply mixed precision -> calibration ->
enable quantization -> COCO evaluation.

This file does not modify MQBench, main.py, or RT-DETR source code.
"""

import argparse
import copy
import json
import os
import sys
from pathlib import Path

import torch
import yaml


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import main as baseline_main  # noqa: E402
from mqbench.quant_model import quant_model  # noqa: E402
from mqbench.utils.state import enable_calibration, enable_quantization  # noqa: E402
from rtdetr.data import get_coco_api_from_dataset  # noqa: E402
from rtdetr.misc import dist  # noqa: E402
from rtdetr.model_solver import config_model, config_solver  # noqa: E402
from rtdetr.utils.det_engine import evaluate  # noqa: E402
from utils.fuse import fuse_model  # noqa: E402
from mixed_precision.mixed_quant import (  # noqa: E402
    apply_mixed_precision,
    summarize_model_bits,
)


DEFAULT_CONFIG = "configs/baseline_int6.yml"
DEFAULT_RESUME = "pre_model/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth"
DEFAULT_ALLOCATION = "experiments/exp03_mixed_precision/bit_allocation_v1.json"
DEFAULT_OUTPUT_DIR = "experiments/exp03_mixed_precision"


def load_cfg(config_path, resume_path, tuning, output_dir):
    _, ext = os.path.splitext(config_path)
    assert ext in [".yml", ".yaml"], "only support yaml files for now"

    with open(config_path, "r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)
    if cfg is None:
        raise ValueError(f"Empty config file: {config_path}")

    cfg["tuning"] = tuning
    cfg["resume"] = resume_path
    cfg["output_dir"] = output_dir
    return cfg


def load_average_bit(allocation_path):
    with open(allocation_path, "r", encoding="utf-8") as file:
        payload = json.load(file)
    return float(payload["average_bit"])


def build_fp32_model_and_solver(cfg):
    model = config_model(cfg)
    solver = config_solver(cfg, model)

    if cfg["resume"]:
        print(f"resume from {cfg['resume']}")
        solver.resume(cfg["resume"])

    fp_model = solver.ema.module if solver.ema else solver.model
    fuse_model(fp_model)
    fp_model.eval()
    return fp_model, solver


def build_mixed_precision_model(fp_model, allocation_path):
    q_model = copy.deepcopy(fp_model)
    quant_model(q_model, baseline_main.qconfig, baseline_main.preserve_modules)
    apply_mixed_precision(q_model, allocation_path)
    q_model.eval()
    return q_model


def calibrate_mixed_model(q_model, solver):
    solver.setup(q_model)
    module = dist.de_parallel(solver.model)
    enable_calibration(module)
    solver.calib()
    enable_quantization(module)
    return module


def run_coco_evaluation(solver, output_dir):
    solver.val_dataloader = dist.warp_loader(
        solver.val_dataloader,
        shuffle=solver.val_dataloader.shuffle,
    )
    base_ds = get_coco_api_from_dataset(solver.val_dataloader.dataset)
    test_stats, coco_evaluator = evaluate(
        solver.model,
        solver.criterion,
        solver.postprocessor,
        solver.val_dataloader,
        base_ds,
        solver.device,
        output_dir,
    )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    if coco_evaluator is not None:
        dist.save_on_master(
            coco_evaluator.coco_eval["bbox"].eval,
            output_path / "eval.pth",
        )
    return test_stats


def extract_bbox_metrics(test_stats):
    stats = test_stats.get("coco_eval_bbox")
    if stats is None:
        raise KeyError("coco_eval_bbox not found in evaluation stats.")
    return {
        "AP": stats[0],
        "AP50": stats[1],
        "AP75": stats[2],
        "APS": stats[3],
        "APM": stats[4],
        "APL": stats[5],
    }


def write_result(path, bit_summary, average_bit, metrics):
    with open(path, "w", encoding="utf-8") as file:
        file.write("Model:\n")
        file.write("Mixed Precision v1\n\n")
        file.write("Allocation:\n")
        file.write(f"INT8={bit_summary['INT8']}\n")
        file.write(f"INT6={bit_summary['INT6']}\n")
        file.write(f"INT4={bit_summary['INT4']}\n\n")
        file.write("Average Bit:\n")
        file.write(f"{average_bit:.4f}\n\n")
        file.write("COCO metrics:\n\n")
        for key in ["AP", "AP50", "AP75", "APS", "APM", "APL"]:
            file.write(f"{key}: {metrics[key]:.6f}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", default=DEFAULT_CONFIG)
    parser.add_argument("--resume", "-r", default=DEFAULT_RESUME)
    parser.add_argument("--tuning", "-t", default=None)
    parser.add_argument("--allocation", default=DEFAULT_ALLOCATION)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    cfg = load_cfg(args.config, args.resume, args.tuning, args.output_dir)
    average_bit = load_average_bit(args.allocation)

    fp_model, solver = build_fp32_model_and_solver(cfg)
    q_model = build_mixed_precision_model(fp_model, args.allocation)

    print("[INFO] Bit summary before calibration:")
    summarize_model_bits(q_model)

    calibrate_mixed_model(q_model, solver)

    print("[INFO] Bit summary after calibration:")
    bit_summary = summarize_model_bits(dist.de_parallel(solver.model))

    test_stats = run_coco_evaluation(solver, args.output_dir)
    metrics = extract_bbox_metrics(test_stats)

    output_path = Path(args.output_dir)
    result_path = output_path / "mixed_v1_result.txt"
    write_result(result_path, bit_summary, average_bit, metrics)

    print("[OK] mixed precision evaluation finished")
    print("[OK] result written to:", result_path)
    print("[OK] eval.pth written to:", output_path / "eval.pth")


if __name__ == "__main__":
    main()
