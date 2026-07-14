"""Evaluate the INT6 baseline with the Exp03 evaluation flow.

This script mirrors mixed_precision/run_mixed_precision.py, except it does not
apply mixed precision. It is used to verify whether the same evaluation path can
reproduce the known INT6 baseline AP around 0.420.
"""

import argparse
import copy
import os
import sys


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import main as baseline_main  # noqa: E402
from mqbench.quant_model import quant_model  # noqa: E402
from mixed_precision.run_mixed_precision import (  # noqa: E402
    DEFAULT_CONFIG,
    DEFAULT_RESUME,
    build_fp32_model_and_solver,
    calibrate_mixed_model,
    extract_bbox_metrics,
    load_cfg,
    run_coco_evaluation,
)


DEFAULT_OUTPUT_DIR = "experiments/exp03_mixed_precision/int6_baseline_eval"


def build_int6_model(fp_model):
    q_model = copy.deepcopy(fp_model)
    quant_model(q_model, baseline_main.qconfig, baseline_main.preserve_modules)
    q_model.eval()
    return q_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", default=DEFAULT_CONFIG)
    parser.add_argument("--resume", "-r", default=DEFAULT_RESUME)
    parser.add_argument("--tuning", "-t", default=None)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    cfg = load_cfg(args.config, args.resume, args.tuning, args.output_dir)

    fp_model, solver = build_fp32_model_and_solver(cfg)
    q_model = build_int6_model(fp_model)

    calibrate_mixed_model(q_model, solver)
    test_stats = run_coco_evaluation(solver, args.output_dir)
    metrics = extract_bbox_metrics(test_stats)

    print("[OK] INT6 baseline evaluation finished")
    print(f"AP: {metrics['AP']:.6f}")


if __name__ == "__main__":
    main()
