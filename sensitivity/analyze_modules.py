"""Aggregate layer sensitivity scores by module group."""

import argparse
import csv
import os


GROUP_ORDER = ["backbone", "encoder", "decoder", "bbox_head", "score_head", "other"]


def classify_module_group(layer_name):
    if layer_name.startswith("backbone."):
        return "backbone"
    if layer_name.startswith("encoder."):
        return "encoder"
    if "bbox_head" in layer_name:
        return "bbox_head"
    if "score_head" in layer_name:
        return "score_head"
    if layer_name.startswith("decoder."):
        return "decoder"
    return "other"


def read_layer_rank(path):
    rows = []
    with open(path, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            rows.append(
                {
                    "layer_name": row["layer_name"],
                    "sensitivity_score": float(row["sensitivity_score"]),
                }
            )
    return rows


def aggregate_by_group(rows):
    groups = {
        group: {
            "scores": [],
        }
        for group in GROUP_ORDER
    }

    for row in rows:
        group = classify_module_group(row["layer_name"])
        groups[group]["scores"].append(row["sensitivity_score"])

    stats = []
    for group in GROUP_ORDER:
        scores = groups[group]["scores"]
        if scores:
            mean_sensitivity = sum(scores) / len(scores)
            max_sensitivity = max(scores)
        else:
            mean_sensitivity = 0.0
            max_sensitivity = 0.0
        stats.append(
            {
                "module_group": group,
                "layer_count": len(scores),
                "mean_sensitivity": mean_sensitivity,
                "max_sensitivity": max_sensitivity,
            }
        )
    return stats


def save_module_statistics(path, stats):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = [
        "module_group",
        "layer_count",
        "mean_sensitivity",
        "max_sensitivity",
    ]
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in stats:
            writer.writerow(
                {
                    "module_group": row["module_group"],
                    "layer_count": row["layer_count"],
                    "mean_sensitivity": f"{row['mean_sensitivity']:.8f}",
                    "max_sensitivity": f"{row['max_sensitivity']:.8f}",
                }
            )


def print_top_modules(stats):
    ranked = sorted(
        stats,
        key=lambda row: (row["mean_sensitivity"], row["max_sensitivity"]),
        reverse=True,
    )
    print("Top sensitive module groups:")
    for index, row in enumerate(ranked, start=1):
        print(
            f"{index}. {row['module_group']} "
            f"count={row['layer_count']} "
            f"mean={row['mean_sensitivity']:.8f} "
            f"max={row['max_sensitivity']:.8f}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        "-i",
        default="experiments/exp02_sensitivity/layer_rank_calib32.csv",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="experiments/exp02_sensitivity/module_statistics.csv",
    )
    args = parser.parse_args()

    rows = read_layer_rank(args.input)
    stats = aggregate_by_group(rows)
    save_module_statistics(args.output, stats)

    print("[OK] read layer rank:", args.input)
    print("[OK] module statistics written to:", args.output)
    print_top_modules(stats)


if __name__ == "__main__":
    main()
