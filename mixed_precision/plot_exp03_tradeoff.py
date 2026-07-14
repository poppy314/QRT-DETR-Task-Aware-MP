"""Plot Exp03 accuracy-bit trade-off curves.

Run from the project root:
    python mixed_precision/plot_exp03_tradeoff.py
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt


TABLE_PATH = Path("experiments/exp03_mixed_precision/exp03_paper_table.csv")
OUTPUT_DIR = Path("experiments/exp03_mixed_precision")


def load_rows(path):
    with open(path, "r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def main():
    rows = load_rows(TABLE_PATH)
    labels = [row["method"].replace(" + Reconstruction", "") for row in rows]
    average_bits = [float(row["average_bit"]) for row in rows]
    aps = [float(row["ap"]) for row in rows]
    ap50s = [float(row["ap50"]) for row in rows]
    ap75s = [float(row["ap75"]) for row in rows]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(average_bits, aps, marker="o", label="AP")
    plt.plot(average_bits, ap50s, marker="s", label="AP50")
    plt.plot(average_bits, ap75s, marker="^", label="AP75")
    for label, x, y in zip(labels, average_bits, aps):
        plt.annotate(label, (x, y), textcoords="offset points", xytext=(4, 5), fontsize=8)
    plt.xlabel("Average Bit")
    plt.ylabel("COCO Metric")
    plt.title("Exp03 Mixed Precision Accuracy-Bit Trade-off")
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "exp03_accuracy_bit_tradeoff.png", dpi=300)
    plt.savefig(OUTPUT_DIR / "exp03_accuracy_bit_tradeoff.pdf")

    plt.figure(figsize=(7, 4))
    plt.bar(labels, aps)
    plt.ylabel("AP")
    plt.title("Exp03 AP Comparison")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "exp03_ap_comparison.png", dpi=300)
    plt.savefig(OUTPUT_DIR / "exp03_ap_comparison.pdf")

    print("[OK] figures written to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
