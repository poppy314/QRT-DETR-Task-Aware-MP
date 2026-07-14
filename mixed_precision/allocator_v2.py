"""Generate Mixed Precision v2 module-protected bit allocation.

V2 keeps the v1 JSON schema but prevents decoder, bbox_head, and score_head
layers from being assigned INT4. INT4 is only allowed for backbone and encoder.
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
OUTPUT_JSON = "experiments/exp03_mixed_precision/bit_allocation_v2.json"
OUTPUT_ANALYSIS = "experiments/exp03_mixed_precision/v2_allocation_analysis.txt"

TOP_INT8 = 10
MIDDLE_INT6 = 40
PROTECTED_MODULES = {"decoder", "bbox_head", "score_head"}
INT4_ALLOWED_MODULES = {"backbone", "encoder"}
MODULE_GROUPS = ["backbone", "encoder", "decoder", "bbox_head", "score_head", "other"]
BITS = [8, 6, 4]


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
        reader = csv.DictReader(file)
        rows = list(reader)

    rows.sort(key=lambda row: int(row["rank"]))
    return rows


def initial_rank_bit(rank):
    if rank <= TOP_INT8:
        return 8
    if rank <= TOP_INT8 + MIDDLE_INT6:
        return 6
    return 4


def allocate_bit(layer_name, rank):
    group = classify_module(layer_name)
    bit = initial_rank_bit(rank)

    if bit == 4 and group in PROTECTED_MODULES:
        return 6
    if bit == 4 and group not in INT4_ALLOWED_MODULES:
        return 6
    return bit


def build_allocation(rows):
    layers = {}
    total_bit = 0

    for row in rows:
        layer_name = row["layer_name"]
        rank = int(row["rank"])
        score = float(row["sensitivity_score"])
        bit = allocate_bit(layer_name, rank)

        layers[layer_name] = {
            "bit": bit,
            "rank": rank,
            "sensitivity_score": score,
        }
        total_bit += bit

    average_bit = total_bit / len(rows) if rows else 0.0
    return {
        "strategy": "module_protected_sensitivity_v2",
        "source": SOURCE_CSV,
        "total_layers": len(rows),
        "average_bit": average_bit,
        "rules": {
            "top10_sensitivity_layers": 8,
            "rank_11_to_50": 6,
            "rank_51_plus_default": 4,
            "protected_modules_min_bit": {
                "decoder": 6,
                "bbox_head": 6,
                "score_head": 6,
            },
            "int4_allowed_modules": ["backbone", "encoder"],
            "other_default": 6,
        },
        "layers": layers,
    }


def summarize_counts(allocation):
    counts = defaultdict(int)
    module_counts = {
        group: {bit: 0 for bit in BITS}
        for group in MODULE_GROUPS
    }

    for layer_name, info in allocation["layers"].items():
        bit = int(info["bit"])
        group = classify_module(layer_name)
        counts[bit] += 1
        module_counts[group][bit] += 1

    return counts, module_counts


def write_json(path, allocation):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(allocation, file, indent=2)
        file.write("\n")


def write_analysis(path, allocation, counts, module_counts):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        file.write("Mixed Precision v2 Allocation Analysis\n")
        file.write("\n")
        file.write("Strategy:\n")
        file.write("Module-Protected Sensitivity Allocation\n")
        file.write("\n")
        file.write("Source:\n")
        file.write(f"{allocation['source']}\n")
        file.write("\n")
        file.write("Total layers:\n")
        file.write(f"{allocation['total_layers']}\n")
        file.write("\n")
        file.write("Bit summary:\n")
        file.write(f"INT8 layers: {counts[8]}\n")
        file.write(f"INT6 layers: {counts[6]}\n")
        file.write(f"INT4 layers: {counts[4]}\n")
        file.write(f"Average Bit: {allocation['average_bit']:.4f}\n")
        file.write("\n")
        file.write("Module allocation summary:\n")
        file.write("\n")

        for group in ["backbone", "encoder", "decoder", "bbox_head", "score_head"]:
            file.write(f"{group}:\n")
            file.write(f" INT8: {module_counts[group][8]}\n")
            file.write(f" INT6: {module_counts[group][6]}\n")
            file.write(f" INT4: {module_counts[group][4]}\n")
            file.write("\n")


def main():
    rows = load_layer_rank(SOURCE_CSV)
    allocation = build_allocation(rows)
    counts, module_counts = summarize_counts(allocation)

    write_json(OUTPUT_JSON, allocation)
    write_analysis(OUTPUT_ANALYSIS, allocation, counts, module_counts)

    print("INT8 layers:", counts[8])
    print("INT6 layers:", counts[6])
    print("INT4 layers:", counts[4])
    print(f"Average Bit: {allocation['average_bit']:.4f}")
    print("[OK] allocation written to:", OUTPUT_JSON)
    print("[OK] analysis written to:", OUTPUT_ANALYSIS)


if __name__ == "__main__":
    main()
