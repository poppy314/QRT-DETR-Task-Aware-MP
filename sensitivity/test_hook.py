"""Smoke test forward hooks on matched FP32 and INT6 layers."""

import argparse
import os
import sys

import torch


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from rtdetr.misc import dist  # noqa: E402
from sensitivity.layer_matcher import (  # noqa: E402
    build_fp32_model,
    build_int6_model,
    load_cfg,
    match_common_layers,
)
from sensitivity.recorder import ForwardOutputRecorder  # noqa: E402


def run_one_batch(fp32_model, int6_model, solver):
    solver.val_dataloader = dist.warp_loader(
        solver.val_dataloader,
        shuffle=solver.val_dataloader.shuffle,
    )
    samples, _ = next(iter(solver.val_dataloader))
    samples = samples.to(solver.device)

    with torch.no_grad():
        fp32_model(samples)
        int6_model(samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", default="configs/baseline_int6.yml")
    parser.add_argument(
        "--resume",
        "-r",
        default="pre_model/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth",
    )
    parser.add_argument("--tuning", "-t", default=None)
    parser.add_argument("--calib-batches", type=int, default=1)
    args = parser.parse_args()

    cfg = load_cfg(args.config, args.resume, args.tuning)
    fp32_model, solver = build_fp32_model(cfg)
    int6_model = build_int6_model(
        fp32_model,
        solver,
        max_calib_batches=args.calib_batches,
    )

    matched_layers, _, _ = match_common_layers(fp32_model, int6_model)
    layer_names = [item["layer_name"] for item in matched_layers]

    fp32_recorder = ForwardOutputRecorder(fp32_model, layer_names)
    int6_recorder = ForwardOutputRecorder(int6_model, layer_names)

    try:
        fp32_recorder.clear()
        int6_recorder.clear()
        run_one_batch(fp32_model, int6_model, solver)

        print("Matched layers:", len(layer_names))
        print("FP32 captured layers:", len(fp32_recorder.outputs))
        print("INT6 captured layers:", len(int6_recorder.outputs))
        if len(fp32_recorder.outputs) == len(int6_recorder.outputs) == len(layer_names):
            print("[SUCCESS] Hook capture counts match.")
        else:
            print("[WARNING] Hook capture counts do not match.")
    finally:
        fp32_recorder.remove()
        int6_recorder.remove()


if __name__ == "__main__":
    main()
