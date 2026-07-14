"""Analyze Mixed Precision v1 allocation by module group."""

import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


DEFAULT_ALLOCATION = "experiments/exp03_mixed_precision/bit_allocation_v1.json"
DEFAULT_LAYER_RANK = "experiments/exp02_sensitivity/layer_rank_calib32.csv"
DEFAULT_OUTPUT = "experiments/exp03_mixed_precision/v1_allocation_analysis.txt"
MODULE_GROUPS = ["backbone", "encoder", "decoder", "bbox_head", "score_head", "other"]
BITS = [8, 6, 4]
HIGH_SENSITIVITY_GROUPS = {"decoder", "bbox_head", "score_head"}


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


def load_allocation(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_layer_rank(path):
    rows = {}
    with open(path, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            rows[row["layer_name"]] = row
    return rows


def analyze(allocation, layer_rank):
    module_counts = {
        group: {bit: 0 for bit in BITS}
        for group in MODULE_GROUPS
    }
    risky_int4_layers = []

    for layer_name, info in allocation.get("layers", {}).items():
        bit = int(info["bit"])
        group = classify_module(layer_name)
        if group not in module_counts:
            group = "other"
        if bit in module_counts[group]:
            module_counts[group][bit] += 1

        if bit == 4 and group in HIGH_SENSITIVITY_GROUPS:
            rank_info = layer_rank.get(layer_name, {})
            risky_int4_layers.append(
                {
                    "layer_name": layer_name,
                    "rank": rank_info.get("rank", info.get("rank", "")),
                    "sensitivity_score": rank_info.get(
                        "sensitivity_score",
                        info.get("sensitivity_score", ""),
                    ),
                    "bit": bit,
                }
            )

    return module_counts, risky_int4_layers


def write_report(path, allocation_path, layer_rank_path, module_counts, risky_int4_layers):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        file.write("Mixed Precision v1 Allocation Analysis\n")
        file.write("\n")
        file.write("Source allocation:\n")
        file.write(f"{allocation_path}\n")
        file.write("\n")
        file.write("Source layer rank:\n")
        file.write(f"{layer_rank_path}\n")
        file.write("\n")
        file.write("Module allocation summary:\n")
        file.write("\n")

        for group in ["backbone", "encoder", "decoder", "bbox_head", "score_head"]:
            file.write(f"{group}:\n")
            file.write(f" INT8: {module_counts[group][8]}\n")
            file.write(f" INT6: {module_counts[group][6]}\n")
            file.write(f" INT4: {module_counts[group][4]}\n")
            file.write("\n")

        file.write("INT4 layers in high sensitivity modules:\n")
        file.write("layer_name,rank,sensitivity_score,bit\n")
        for item in risky_int4_layers:
            file.write(
                f"{item['layer_name']},{item['rank']},"
                f"{item['sensitivity_score']},{item['bit']}\n"
            )

        file.write("\n")
        if risky_int4_layers:
            file.write("WARNING:\n")
            file.write("high sensitivity module contains INT4 layers\n")
        else:
            file.write("No warning: high sensitivity modules do not contain INT4 layers.\n")


def main():
    allocation = load_allocation(DEFAULT_ALLOCATION)
    layer_rank = load_layer_rank(DEFAULT_LAYER_RANK)
    module_counts, risky_int4_layers = analyze(allocation, layer_rank)
    write_report(
        DEFAULT_OUTPUT,
        DEFAULT_ALLOCATION,
        DEFAULT_LAYER_RANK,
        module_counts,
        risky_int4_layers,
    )

    print("[OK] v1 allocation analysis written to:", DEFAULT_OUTPUT)
    if risky_int4_layers:
        print("WARNING:")
        print("high sensitivity module contains INT4 layers")


if __name__ == "__main__":
    main()
