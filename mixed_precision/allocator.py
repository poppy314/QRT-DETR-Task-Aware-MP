"""Sensitivity-based mixed precision bit allocator.

Step1 only converts Exp02 layer ranking into a bit allocation JSON file.
It does not modify models or replace quantizers.
"""

import argparse
import csv
import json
import os
from collections import Counter


DEFAULT_SOURCE = "experiments/exp02_sensitivity/layer_rank_calib32.csv"
DEFAULT_OUTPUT = "experiments/exp03_mixed_precision/bit_allocation_v1.json"


def read_layer_rank(path):
    layers = []
    with open(path, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            layers.append(
                {
                    "rank": int(row["rank"]),
                    "layer_name": row["layer_name"],
                    "sensitivity_score": float(row["sensitivity_score"]),
                }
            )
    layers.sort(key=lambda item: item["rank"])
    return layers


def assign_bits(layers, top_count=10, middle_count=40, bottom_count=50):
    total_layers = len(layers)
    top_end = min(top_count, total_layers)
    middle_end = min(top_end + middle_count, total_layers)

    allocation = {}
    for index, item in enumerate(layers):
        if index < top_end:
            bit = 8
        elif index < middle_end:
            bit = 6
        else:
            bit = 4

        allocation[item["layer_name"]] = {
            "bit": bit,
            "rank": item["rank"],
            "sensitivity_score": item["sensitivity_score"],
        }
    return allocation


def compute_average_bit(allocation):
    if not allocation:
        return 0.0
    return sum(item["bit"] for item in allocation.values()) / len(allocation)


def build_payload(source, layers, allocation):
    return {
        "strategy": "sensitivity_rank_v1",
        "source": source,
        "total_layers": len(layers),
        "average_bit": compute_average_bit(allocation),
        "rules": {
            "top10_active_layers": 8,
            "middle40_active_layers": 6,
            "bottom50_active_layers": 4,
        },
        "layers": allocation,
    }


def save_json(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
        file.write("\n")


def print_summary(allocation, average_bit):
    counts = Counter(item["bit"] for item in allocation.values())
    print("INT8 layers:", counts[8])
    print("INT6 layers:", counts[6])
    print("INT4 layers:", counts[4])
    print(f"average bit: {average_bit:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    layers = read_layer_rank(args.source)
    allocation = assign_bits(layers)
    payload = build_payload(args.source, layers, allocation)
    save_json(args.output, payload)

    print("[OK] bit allocation written to:", args.output)
    print_summary(allocation, payload["average_bit"])


if __name__ == "__main__":
    main()
