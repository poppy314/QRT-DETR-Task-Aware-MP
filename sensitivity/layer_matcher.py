"""Match common FP32 and INT6 Conv/Linear layers.

This script only builds models and writes matched layer names.
It does not register hooks or compute sensitivity metrics.
"""

import argparse
import os
import sys

import torch.nn as nn


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from mqbench.quant_modules import QuantConv2d, QuantLinear  # noqa: E402
from sensitivity.test_build_models import (  # noqa: E402
    build_fp32_model,
    build_int6_model,
    load_cfg,
)


def collect_fp32_layers(model):
    layers = {}
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            layers[name] = type(module).__name__
    return layers


def collect_int6_layers(model):
    layers = {}
    for name, module in model.named_modules():
        if isinstance(module, (QuantConv2d, QuantLinear)):
            layers[name] = type(module).__name__
    return layers


def match_common_layers(fp32_model, int6_model):
    fp32_layers = collect_fp32_layers(fp32_model)
    int6_layers = collect_int6_layers(int6_model)

    matched_names = sorted(set(fp32_layers) & set(int6_layers))
    return [
        {
            "layer_name": name,
            "fp32_type": fp32_layers[name],
            "int6_type": int6_layers[name],
        }
        for name in matched_names
    ], fp32_layers, int6_layers


def write_matched_layers(path, matched_layers):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        file.write("layer_name,fp32_type,int6_type\n")
        for item in matched_layers:
            file.write(
                f"{item['layer_name']},{item['fp32_type']},{item['int6_type']}\n"
            )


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
        "--output",
        "-o",
        default="experiments/exp02_sensitivity/matched_layers.txt",
    )
    args = parser.parse_args()

    cfg = load_cfg(args.config, args.resume, args.tuning)
    fp32_model, solver = build_fp32_model(cfg)
    int6_model = build_int6_model(
        fp32_model,
        solver,
        max_calib_batches=args.calib_batches,
    )

    matched_layers, fp32_layers, int6_layers = match_common_layers(fp32_model, int6_model)
    write_matched_layers(args.output, matched_layers)

    print("[OK] FP32 Conv/Linear layers:", len(fp32_layers))
    print("[OK] INT6 QuantConv/QuantLinear layers:", len(int6_layers))
    print("[OK] Matched common layers:", len(matched_layers))
    print("[OK] matched_layers.txt written to:", args.output)


if __name__ == "__main__":
    main()
