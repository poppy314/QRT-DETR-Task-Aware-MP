"""Analyze paired FP32/INT6 task tensors collected for Exp04.

The script is intentionally model-independent: it reads the two manifests,
validates every pair, computes feature-drift metrics, and adds detection-task
metrics for the final classification logits and bounding boxes.
"""

import argparse
import csv
import json
import math
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch


EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = EXPERIMENT_DIR / "results"
EPS = 1e-12


def load_manifest(directory):
    manifest = directory / "manifest.csv"
    if not manifest.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest}")
    with manifest.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    keyed = {}
    for row in rows:
        key = (int(row["batch_index"]), row["module_name"])
        if key in keyed:
            raise ValueError(f"Duplicate manifest entry {key} in {manifest}")
        keyed[key] = row
    return manifest, keyed


def load_pair(fp32_dir, int6_dir, fp32_row, int6_row):
    fp32 = torch.load(
        fp32_dir / fp32_row["tensor_file"], map_location="cpu", weights_only=True
    )
    int6 = torch.load(
        int6_dir / int6_row["tensor_file"], map_location="cpu", weights_only=True
    )
    if not torch.is_tensor(fp32) or not torch.is_tensor(int6):
        raise TypeError("All collected outputs must be torch tensors")
    if fp32.shape != int6.shape:
        raise ValueError(
            f"Shape mismatch for {fp32_row['module_name']}: "
            f"FP32 {tuple(fp32.shape)} vs INT6 {tuple(int6.shape)}"
        )
    return fp32.float(), int6.float()


def drift_metrics(reference, candidate):
    ref = reference.reshape(-1)
    cand = candidate.reshape(-1)
    diff = cand - ref
    mse = torch.mean(diff.square()).item()
    mae = torch.mean(diff.abs()).item()
    ref_power = torch.mean(ref.square()).item()
    diff_l2 = torch.linalg.vector_norm(diff).item()
    ref_l2 = torch.linalg.vector_norm(ref).item()
    denom = max(ref_l2, EPS)
    cosine = torch.dot(ref, cand).item() / max(
        ref_l2 * torch.linalg.vector_norm(cand).item(), EPS
    )
    nmse = mse / max(ref_power, EPS)
    return {
        "numel": ref.numel(),
        "mse": mse,
        "rmse": math.sqrt(mse),
        "mae": mae,
        "relative_l2": diff_l2 / denom,
        "nmse": nmse,
        "sqnr_db": -10.0 * math.log10(max(nmse, EPS)),
        "cosine_similarity": max(-1.0, min(1.0, cosine)),
    }


def bernoulli_js_divergence(p, q):
    p = p.clamp(1e-7, 1.0 - 1e-7)
    q = q.clamp(1e-7, 1.0 - 1e-7)
    m = 0.5 * (p + q)
    kl_pm = p * torch.log(p / m) + (1 - p) * torch.log((1 - p) / (1 - m))
    kl_qm = q * torch.log(q / m) + (1 - q) * torch.log((1 - q) / (1 - m))
    return (0.5 * (kl_pm + kl_qm)).mean().item()


def aligned_box_iou(boxes_a, boxes_b):
    def corners(boxes):
        center, size = boxes[..., :2], boxes[..., 2:]
        return torch.cat((center - size / 2, center + size / 2), dim=-1)

    a, b = corners(boxes_a), corners(boxes_b)
    intersection_wh = (torch.minimum(a[..., 2:], b[..., 2:]) -
                       torch.maximum(a[..., :2], b[..., :2])).clamp(min=0)
    intersection = intersection_wh.prod(dim=-1)
    area_a = (a[..., 2:] - a[..., :2]).clamp(min=0).prod(dim=-1)
    area_b = (b[..., 2:] - b[..., :2]).clamp(min=0).prod(dim=-1)
    return (intersection / (area_a + area_b - intersection).clamp(min=EPS)).mean().item()


def analyze(fp32_dir, int6_dir):
    fp32_manifest, fp32_rows = load_manifest(fp32_dir)
    int6_manifest, int6_rows = load_manifest(int6_dir)
    if set(fp32_rows) != set(int6_rows):
        missing_int6 = sorted(set(fp32_rows) - set(int6_rows))
        missing_fp32 = sorted(set(int6_rows) - set(fp32_rows))
        raise ValueError(
            f"Manifest keys differ; missing INT6={missing_int6}, "
            f"missing FP32={missing_fp32}"
        )

    rows = []
    task_metrics = {}
    for batch_index, module_name in sorted(fp32_rows):
        fp32, int6 = load_pair(
            fp32_dir, int6_dir, fp32_rows[(batch_index, module_name)],
            int6_rows[(batch_index, module_name)]
        )
        row = {"batch_index": batch_index, "module_name": module_name}
        row.update(drift_metrics(fp32, int6))
        rows.append(row)

        if module_name == "decoder.pred_logits":
            p, q = torch.sigmoid(fp32), torch.sigmoid(int6)
            batch = task_metrics.setdefault(str(batch_index), {})
            batch.update({
                "classification_probability_mae": torch.mean(torch.abs(p - q)).item(),
                "classification_js_divergence": bernoulli_js_divergence(p, q),
                "top1_class_agreement": torch.mean(
                    (fp32.argmax(-1) == int6.argmax(-1)).float()
                ).item(),
            })
        elif module_name == "decoder.pred_boxes":
            batch = task_metrics.setdefault(str(batch_index), {})
            batch.update({
                "box_l1": torch.mean(torch.abs(fp32 - int6)).item(),
                "aligned_box_iou": aligned_box_iou(fp32, int6),
            })

    for batch in task_metrics.values():
        if "classification_js_divergence" in batch and "box_l1" in batch:
            batch["task_aware_score"] = (
                batch["classification_js_divergence"] + batch["box_l1"]
            )
    return fp32_manifest, int6_manifest, rows, task_metrics


def write_outputs(output_dir, metadata, rows, task_metrics):
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "task_sensitivity.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    json_path = output_dir / "task_sensitivity_summary.json"
    payload = {"metadata": metadata, "task_metrics": task_metrics, "feature_metrics": rows}
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    result_path = output_dir / "result.txt"
    lines = [
        "Experiment: exp04_task_aware_sensitivity",
        "Comparison: paired FP32 vs INT6 collected outputs",
        f"Pairs analyzed: {len(rows)}",
    ]
    for batch_index, metrics in task_metrics.items():
        lines.append(f"Batch {batch_index}: " + ", ".join(
            f"{name}={value:.8g}" for name, value in metrics.items()
        ))
    lines.append("Note: task_aware_score = classification_js_divergence + box_l1")
    result_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    command_path = output_dir / "command.txt"
    command_path.write_text(metadata["command"] + "\n", encoding="utf-8")
    return csv_path, json_path, result_path, command_path


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze Exp04 task-aware sensitivity")
    parser.add_argument("--fp32-dir", type=Path, default=DEFAULT_RESULTS_DIR / "fp32_outputs")
    parser.add_argument("--int6-dir", type=Path, default=DEFAULT_RESULTS_DIR / "int6_outputs")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR / "analysis")
    return parser.parse_args()


def main():
    args = parse_args()
    fp32_dir, int6_dir = args.fp32_dir.resolve(), args.int6_dir.resolve()
    fp32_manifest, int6_manifest, rows, task_metrics = analyze(fp32_dir, int6_dir)
    if not rows:
        raise RuntimeError("No tensor pairs found")
    metadata = {
        "experiment": "exp04_task_aware_sensitivity",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": 3,
        "fp32_manifest": str(fp32_manifest),
        "int6_manifest": str(int6_manifest),
        "fp32_bit_width": 32,
        "int6_bit_width": 6,
        "command": " ".join(shlex.quote(value) for value in [sys.executable, *sys.argv]),
    }
    paths = write_outputs(args.output_dir.resolve(), metadata, rows, task_metrics)
    print(f"[OK] analyzed {len(rows)} paired tensors")
    for path in paths:
        print(f"[OK] wrote {path}")
    for batch_index, metrics in task_metrics.items():
        print(f"[TASK] batch {batch_index}: " + ", ".join(
            f"{name}={value:.8g}" for name, value in metrics.items()
        ))


if __name__ == "__main__":
    main()
