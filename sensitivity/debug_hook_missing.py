"""Diagnose matched layers that do not trigger forward hooks."""

import argparse
import os
import sys

import torch


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from rtdetr.misc import dist  # noqa: E402
from sensitivity.layer_matcher import build_fp32_model, build_int6_model, load_cfg  # noqa: E402
from sensitivity.recorder import ForwardOutputRecorder  # noqa: E402


def load_matched_layer_names(path):
    layer_names = []
    with open(path, "r", encoding="utf-8") as file:
        header = file.readline()
        for line in file:
            line = line.strip()
            if not line:
                continue
            layer_names.append(line.split(",", 1)[0])
    return layer_names


def get_module_type(model, layer_name):
    module = dict(model.named_modules()).get(layer_name)
    if module is None:
        return "NOT_FOUND"
    return type(module).__name__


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


def print_missing(title, missing_layers, model):
    print(f"{title}:")
    if not missing_layers:
        print("  none")
        return
    for layer_name in missing_layers:
        print(f"  {layer_name} | {get_module_type(model, layer_name)}")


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
    parser.add_argument(
        "--matched-layers",
        default="experiments/exp02_sensitivity/matched_layers.txt",
    )
    args = parser.parse_args()

    layer_names = load_matched_layer_names(args.matched_layers)
    cfg = load_cfg(args.config, args.resume, args.tuning)
    fp32_model, solver = build_fp32_model(cfg)
    int6_model = build_int6_model(
        fp32_model,
        solver,
        max_calib_batches=args.calib_batches,
    )

    fp32_recorder = ForwardOutputRecorder(fp32_model, layer_names)
    int6_recorder = ForwardOutputRecorder(int6_model, layer_names)

    try:
        fp32_recorder.clear()
        int6_recorder.clear()
        run_one_batch(fp32_model, int6_model, solver)

        missing_in_fp32 = sorted(set(layer_names) - set(fp32_recorder.outputs))
        missing_in_int6 = sorted(set(layer_names) - set(int6_recorder.outputs))

        print("matched_layers:", len(layer_names))
        print("fp32_captured:", len(fp32_recorder.outputs))
        print("int6_captured:", len(int6_recorder.outputs))
        print_missing("missing_in_fp32", missing_in_fp32, fp32_model)
        print_missing("missing_in_int6", missing_in_int6, int6_model)
    finally:
        fp32_recorder.remove()
        int6_recorder.remove()


if __name__ == "__main__":
    main()
