"""Run layer output sensitivity analysis for FP32 and INT6 QRT-DETR."""

import argparse
import csv
import os
import sys
from collections import defaultdict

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
from sensitivity.metrics import normalized_l2_error  # noqa: E402
from sensitivity.recorder import ForwardOutputRecorder  # noqa: E402


def select_dataloader(solver, split):
    if split == "calib":
        solver.calib_dataloader = dist.warp_loader(
            solver.calib_dataloader,
            shuffle=solver.calib_dataloader.shuffle,
        )
        return solver.calib_dataloader
    if split == "val":
        solver.val_dataloader = dist.warp_loader(
            solver.val_dataloader,
            shuffle=solver.val_dataloader.shuffle,
        )
        return solver.val_dataloader
    raise ValueError(f"Unsupported split: {split}")


def output_batch_size(output):
    if torch.is_tensor(output) and output.ndim > 0:
        return int(output.shape[0])
    return 1


def update_layer_stats(stats, layer_name, fp_output, int6_output):
    score = normalized_l2_error(fp_output, int6_output)
    batch_size = output_batch_size(fp_output)

    item = stats[layer_name]
    item["score_sum"] += score * batch_size
    item["fp_abs_sum"] += fp_output.float().abs().mean().item() * batch_size
    item["int6_abs_sum"] += int6_output.float().abs().mean().item() * batch_size
    item["num_samples"] += batch_size


def run_analysis(fp32_model, int6_model, solver, layer_names, split, num_batches):
    fp32_recorder = ForwardOutputRecorder(fp32_model, layer_names)
    int6_recorder = ForwardOutputRecorder(int6_model, layer_names)
    stats = defaultdict(
        lambda: {
            "score_sum": 0.0,
            "fp_abs_sum": 0.0,
            "int6_abs_sum": 0.0,
            "num_samples": 0,
        }
    )

    dataloader = select_dataloader(solver, split)

    try:
        with torch.no_grad():
            for batch_idx, (samples, _) in enumerate(dataloader):
                samples = samples.to(solver.device)
                fp32_recorder.clear()
                int6_recorder.clear()

                fp32_model(samples)
                int6_model(samples)

                active_layers = sorted(
                    set(fp32_recorder.outputs) & set(int6_recorder.outputs)
                )
                for layer_name in active_layers:
                    update_layer_stats(
                        stats,
                        layer_name,
                        fp32_recorder.outputs[layer_name],
                        int6_recorder.outputs[layer_name],
                    )

                if num_batches is not None and batch_idx + 1 >= num_batches:
                    break
    finally:
        fp32_recorder.remove()
        int6_recorder.remove()

    return stats


def build_ranked_rows(stats, module_types):
    rows = []
    for layer_name, item in stats.items():
        num_samples = item["num_samples"]
        if num_samples == 0:
            continue
        rows.append(
            {
                "layer_name": layer_name,
                "module_type": module_types[layer_name],
                "sensitivity_score": item["score_sum"] / num_samples,
                "fp_mean_abs": item["fp_abs_sum"] / num_samples,
                "int6_mean_abs": item["int6_abs_sum"] / num_samples,
                "num_samples": num_samples,
            }
        )

    rows.sort(key=lambda row: row["sensitivity_score"], reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return rows


def save_layer_rank(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = [
        "rank",
        "layer_name",
        "module_type",
        "sensitivity_score",
        "fp_mean_abs",
        "int6_mean_abs",
        "num_samples",
    ]
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "rank": row["rank"],
                    "layer_name": row["layer_name"],
                    "module_type": row["module_type"],
                    "sensitivity_score": f"{row['sensitivity_score']:.8f}",
                    "fp_mean_abs": f"{row['fp_mean_abs']:.8f}",
                    "int6_mean_abs": f"{row['int6_mean_abs']:.8f}",
                    "num_samples": row["num_samples"],
                }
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
    parser.add_argument("--split", choices=["val", "calib"], default="val")
    parser.add_argument("--num-batches", type=int, default=1)
    parser.add_argument(
        "--output",
        "-o",
        default="experiments/exp02_sensitivity/layer_rank.csv",
    )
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
    module_types = {
        item["layer_name"]: f"{item['fp32_type']}->{item['int6_type']}"
        for item in matched_layers
    }

    stats = run_analysis(
        fp32_model,
        int6_model,
        solver,
        layer_names,
        split=args.split,
        num_batches=args.num_batches,
    )
    rows = build_ranked_rows(stats, module_types)
    save_layer_rank(args.output, rows)

    print("[OK] matched layers:", len(layer_names))
    print("[OK] active layers:", len(rows))
    print("[OK] layer_rank.csv written to:", args.output)


if __name__ == "__main__":
    main()
