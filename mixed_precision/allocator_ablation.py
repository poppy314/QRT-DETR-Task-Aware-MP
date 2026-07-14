"""Generate INT4-ratio ablation allocations for Exp03.

This script only creates allocation JSON files. It does not run calibration,
reconstruction, or evaluation.
"""

import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


SOURCE_CSV = "experiments/exp02_sensitivity/layer_rank_calib32.csv"
OUTPUT_DIR = Path("experiments/exp03_mixed_precision")
TOP_INT8 = 10
PROTECTED_MODULES = {"decoder", "bbox_head", "score_head"}
INT4_ALLOWED_MODULES = {"backbone", "encoder"}


def classify_module(layer_name):
    if layer_name.startswith("backbone"):
        return "backbone"
    if layer_name.startswith("encoder"):
        return "encoder"
    if layer_name.startswith("decoder.dec_bbox_head"):
        return "bbox_head"
    if layer_name.startswith("decoder.dec_score_head") or layer_name.startswith("decoder.enc_score_head"):
        return "score_head"
    if layer_name.startswith("decoder"):
        return "decoder"
    return "other"


def load_layer_rank(path):
    with open(path, "r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    rows.sort(key=lambda row: int(row["rank"]))
    return rows


def build_allocation(rows, strategy, int4_bottom_ratio):
    total_layers = len(rows)
    int4_target = int(total_layers * int4_bottom_ratio)
    layers = {}

    for row in rows:
        layer_name = row["layer_name"]
        rank = int(row["rank"])
        score = float(row["sensitivity_score"])
        bit = 8 if rank <= TOP_INT8 else 6
        layers[layer_name] = {
            "bit": bit,
            "rank": rank,
            "sensitivity_score": score,
        }

    int4_assigned = 0
    for row in sorted(rows, key=lambda item: int(item["rank"]), reverse=True):
        if int4_assigned >= int4_target:
            break

        layer_name = row["layer_name"]
        rank = int(row["rank"])
        group = classify_module(layer_name)

        if rank <= TOP_INT8:
            continue
        if group in PROTECTED_MODULES:
            continue
        if group not in INT4_ALLOWED_MODULES:
            continue

        layers[layer_name]["bit"] = 4
        int4_assigned += 1

    total_bit = sum(int(info["bit"]) for info in layers.values())
    average_bit = total_bit / total_layers if total_layers else 0.0

    return {
        "strategy": strategy,
        "source": SOURCE_CSV,
        "total_layers": total_layers,
        "average_bit": average_bit,
        "rules": {
            "top10_sensitivity_layers": 8,
            "protected_modules_min_bit": {
                "decoder": 6,
                "bbox_head": 6,
                "score_head": 6,
            },
            "int4_allowed_modules": ["backbone", "encoder"],
            "int4_bottom_ratio": int4_bottom_ratio,
            "int4_target_layers": int4_target,
            "other_default": 6,
        },
        "layers": layers,
    }


def summarize(allocation):
    counts = defaultdict(int)
    for info in allocation["layers"].values():
        counts[int(info["bit"])] += 1
    return counts


def write_json(path, allocation):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(allocation, file, indent=2)
        file.write("\n")


def generate(rows, filename, strategy, int4_bottom_ratio):
    allocation = build_allocation(rows, strategy, int4_bottom_ratio)
    output_path = OUTPUT_DIR / filename
    write_json(output_path, allocation)
    counts = summarize(allocation)

    print(filename)
    print("INT8 count:", counts[8])
    print("INT6 count:", counts[6])
    print("INT4 count:", counts[4])
    print(f"average bit: {allocation['average_bit']:.4f}")
    print()


def main():
    rows = load_layer_rank(SOURCE_CSV)
    generate(
        rows,
        "bit_allocation_v3_70.json",
        "module_protected_bottom30_int4_v3",
        0.30,
    )
    generate(
        rows,
        "bit_allocation_v4_85.json",
        "module_protected_bottom15_int4_v4",
        0.15,
    )


if __name__ == "__main__":
    main()
