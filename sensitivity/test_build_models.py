"""Build FP32 and INT6 QRT-DETR models and run one forward pass.

This script is intentionally limited to model construction smoke testing.
It does not implement hooks or sensitivity metrics.
"""

import argparse
import copy
import os
import sys

import torch
import yaml


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import main as baseline_main  # noqa: E402
from mqbench.quant_model import quant_model  # noqa: E402
from mqbench.utils.state import enable_calibration, enable_quantization  # noqa: E402
from rtdetr.model_solver import config_model, config_solver  # noqa: E402
from rtdetr.misc import dist  # noqa: E402
from utils.fuse import fuse_model  # noqa: E402


def load_cfg(config_path, resume_path, tuning=None):
    _, ext = os.path.splitext(config_path)
    assert ext in [".yml", ".yaml"], "only support yaml files for now"

    with open(config_path, "r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)
    if cfg is None:
        raise ValueError(f"Empty config file: {config_path}")

    cfg["tuning"] = tuning
    cfg["resume"] = resume_path
    return cfg


def build_fp32_model(cfg):
    model = config_model(cfg)
    solver = config_solver(cfg, model)

    if cfg["resume"]:
        print(f"[FP32] resume from {cfg['resume']}")
        solver.resume(cfg["resume"])

    fp32_model = solver.ema.module if solver.ema else solver.model
    fuse_model(fp32_model)
    fp32_model.to(solver.device)
    fp32_model.eval()
    return fp32_model, solver


def calibrate_one_batch(q_model, solver, max_batches=1):
    q_model.eval()
    solver.calib_dataloader = dist.warp_loader(
        solver.calib_dataloader,
        shuffle=solver.calib_dataloader.shuffle,
    )

    with torch.no_grad():
        for batch_idx, (samples, _) in enumerate(solver.calib_dataloader):
            samples = samples.to(solver.device)
            q_model(samples)
            if batch_idx + 1 >= max_batches:
                break


def build_int6_model(fp32_model, solver, max_calib_batches=1):
    int6_model = copy.deepcopy(fp32_model)
    quant_model(
        int6_model,
        baseline_main.qconfig,
        baseline_main.preserve_modules,
    )

    solver.setup(int6_model)
    int6_model = dist.de_parallel(solver.model)
    enable_calibration(int6_model)
    calibrate_one_batch(int6_model, solver, max_batches=max_calib_batches)
    enable_quantization(int6_model)
    int6_model.eval()
    return int6_model


def run_one_forward(fp32_model, int6_model, solver):
    solver.val_dataloader = dist.warp_loader(
        solver.val_dataloader,
        shuffle=solver.val_dataloader.shuffle,
    )
    samples, _ = next(iter(solver.val_dataloader))
    samples = samples.to(solver.device)

    with torch.no_grad():
        fp32_outputs = fp32_model(samples)
        int6_outputs = int6_model(samples)

    return fp32_outputs, int6_outputs


def describe_outputs(outputs):
    if isinstance(outputs, dict):
        return {key: tuple(value.shape) for key, value in outputs.items() if torch.is_tensor(value)}
    if torch.is_tensor(outputs):
        return tuple(outputs.shape)
    return type(outputs).__name__


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", default="configs/baseline_int6.yml")
    parser.add_argument("--resume", "-r", default="pre_model/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth")
    parser.add_argument("--tuning", "-t", default=None)
    parser.add_argument("--calib-batches", type=int, default=1)
    args = parser.parse_args()

    cfg = load_cfg(args.config, args.resume, args.tuning)

    fp32_model, solver = build_fp32_model(cfg)
    int6_model = build_int6_model(fp32_model, solver, max_calib_batches=args.calib_batches)
    fp32_outputs, int6_outputs = run_one_forward(fp32_model, int6_model, solver)

    print("[OK] FP32 model built:", type(fp32_model).__name__)
    print("[OK] INT6 model built:", type(int6_model).__name__)
    print("[OK] FP32 forward output:", describe_outputs(fp32_outputs))
    print("[OK] INT6 forward output:", describe_outputs(int6_outputs))
    print("[SUCCESS] FP32 and INT6 model build test passed.")


if __name__ == "__main__":
    main()
