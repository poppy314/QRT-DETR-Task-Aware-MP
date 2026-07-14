"""Run the formal INT6 reconstruction baseline evaluation.

This script uses the same flow as test_int6_reconstruction_smoke.py, but changes
the reconstruction iteration count from 10 to 20000 and writes the formal
baseline result file.
"""

import argparse
import os
import sys
import time
from pathlib import Path


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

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


DEFAULT_OUTPUT_DIR = "experiments/exp03_mixed_precision/int6_reconstruction_baseline"
DEFAULT_RECON_ITERS = 20000


def write_result(path, metrics, recon_iters, total_seconds):
    with open(path, "w", encoding="utf-8") as file:
        file.write("Model:\n")
        file.write("INT6 reconstruction baseline\n\n")
        file.write("Reconstruction:\n")
        file.write("Stage One: act_quant=False, weight_quant=True\n")
        file.write("Stage Two: act_quant=True, weight_quant=True\n")
        file.write(f"iters={recon_iters}\n\n")
        file.write("COCO metrics:\n\n")
        for key in ["AP", "AP50", "AP75"]:
            file.write(f"{key}: {metrics[key]:.6f}\n")
        file.write("\n")
        file.write("Runtime:\n")
        file.write(f"total_seconds: {total_seconds:.2f}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", default=DEFAULT_CONFIG)
    parser.add_argument("--resume", "-r", default=DEFAULT_RESUME)
    parser.add_argument("--tuning", "-t", default=None)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--recon-iters", type=int, default=DEFAULT_RECON_ITERS)
    args = parser.parse_args()

    start_time = time.time()

    cfg = load_cfg(args.config, args.resume, args.tuning, args.output_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fp_model, solver = build_fp32_model_and_solver(cfg)
    q_model = build_int6_model(fp_model)

    calibrate_int6_model(q_model, solver)
    run_reconstruction_smoke(q_model, fp_model, solver, args.recon_iters)
    metrics = run_solver_val_with_metrics(solver)

    total_seconds = time.time() - start_time
    result_path = output_dir / "int6_reconstruction_result.txt"
    write_result(result_path, metrics, args.recon_iters, total_seconds)

    print("[OK] INT6 reconstruction baseline evaluation finished")
    print("[OK] Stage One completed")
    print("[OK] Stage Two completed")
    print(f"[OK] eval.pth written to: {output_dir / 'eval.pth'}")
    print(f"[OK] result written to: {result_path}")
    print(f"Total time seconds: {total_seconds:.2f}")
    print(f"AP: {metrics['AP']:.6f}")
    print(f"AP50: {metrics['AP50']:.6f}")
    print(f"AP75: {metrics['AP75']:.6f}")
    print(f"AP gap vs Exp01 0.420: {metrics['AP'] - 0.420:.6f}")


if __name__ == "__main__":
    main()
