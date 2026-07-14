"""Validate Exp04 module ranking with controlled INT6-to-INT4 perturbations.

Each candidate is built from a fresh FP32 checkpoint, quantized to W6A6, has
exactly one mapped module group changed to W4A4, is recalibrated, and is then
evaluated on COCO. Reconstruction is deliberately not used.
"""

import argparse
import copy
import csv
import gc
import json
import logging
import math
import random
import re
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_RANKING = EXPERIMENT_DIR / "results" / "analysis_v3" / "module_task_score.csv"
DEFAULT_MAPPING = EXPERIMENT_DIR / "results" / "module_mapping.json"
DEFAULT_OUTPUT = EXPERIMENT_DIR / "results" / "validation"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "baseline_int6.yml"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "pre_model" / "rtdetr_r18vd_dec3_6x_coco_from_paddle.pth"
DEFAULT_SEED = 3
CSV_FIELDS = [
    "module_name",
    "task_rank",
    "task_score",
    "parameter_count",
    "quant_layer_count",
    "baseline_AP",
    "candidate_AP",
    "AP_drop",
    "baseline_AP50",
    "candidate_AP50",
    "AP50_drop",
    "baseline_AP75",
    "candidate_AP75",
    "AP75_drop",
]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import main as baseline_main  # noqa: E402
from mixed_precision.mixed_quant import (  # noqa: E402
    apply_layer_bit,
    validate_layer_bit,
)
from mixed_precision.run_mixed_precision import (  # noqa: E402
    build_fp32_model_and_solver,
    calibrate_mixed_model,
    extract_bbox_metrics,
    load_cfg,
    run_coco_evaluation,
)
from mqbench.quant_model import quant_model  # noqa: E402
from mqbench.quant_modules import QuantConv2d, QuantLinear  # noqa: E402


def configure_logging(path):
    logger = logging.getLogger("exp04_ap_validation")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler = logging.FileHandler(path, encoding="utf-8")
    stream_handler = logging.StreamHandler(sys.stdout)
    file_handler.setFormatter(formatter)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_ranking(path, top_k):
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    required = {"module_name", "task_score", "rank"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Ranking must contain {sorted(required)}: {path}")
    parsed = [
        {
            "module_name": row["module_name"],
            "task_score": float(row["task_score"]),
            "task_rank": int(row["rank"]),
        }
        for row in rows
    ]
    parsed.sort(key=lambda row: row["task_rank"])
    expected_ranks = list(range(1, len(parsed) + 1))
    if [row["task_rank"] for row in parsed] != expected_ranks:
        raise ValueError("Task ranking must contain consecutive ranks starting at 1")
    if not 1 <= top_k <= len(parsed):
        raise ValueError(f"--top-k must be between 1 and {len(parsed)}")
    return parsed[:top_k]


def load_mapping(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    groups = {}
    for group in payload.get("groups", []):
        name = group["module_group_name"]
        if name in groups:
            raise ValueError(f"Duplicate mapping group: {name}")
        groups[name] = group
    return groups


def safe_name(value):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_")


def apply_group_bit(model, group, bit):
    applied = []
    for layer_name in group["quantized_layer_names"]:
        module = apply_layer_bit(model, layer_name, bit)
        validate_layer_bit(module, bit)
        applied.append(layer_name)
    if len(applied) != int(group["number_of_quant_layers"]):
        raise ValueError(
            f"Mapping count mismatch for {group['module_group_name']}: "
            f"applied={len(applied)}, declared={group['number_of_quant_layers']}"
        )
    return applied


def quantizer_bit(quantizer):
    quant_range = (int(quantizer.quant_min), int(quantizer.quant_max))
    if quant_range == (-8, 7):
        return 4
    if quant_range == (-32, 31):
        return 6
    return None


def verify_quantization(model, target_layers, expected_target_bit):
    target_layers = set(target_layers)
    named_quant_modules = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, (QuantConv2d, QuantLinear))
    }
    missing = target_layers - set(named_quant_modules)
    if missing:
        raise KeyError(f"Mapped target layers missing from quantized model: {sorted(missing)}")

    counts = {4: 0, 6: 0}
    layer_bits = {}
    for name, module in named_quant_modules.items():
        weight_bit = quantizer_bit(module.w_quantizer)
        activation_bit = quantizer_bit(module.a_quantizer)
        if weight_bit is None or weight_bit != activation_bit:
            raise ValueError(
                f"Unsupported or mismatched quantizer bits for {name}: "
                f"weight={weight_bit}, activation={activation_bit}"
            )
        expected = expected_target_bit if name in target_layers else 6
        if weight_bit != expected:
            raise ValueError(f"Unexpected bit for {name}: got {weight_bit}, expected {expected}")
        counts[weight_bit] += 1
        layer_bits[name] = weight_bit

    total = counts[4] + counts[6]
    average_bit = (4 * counts[4] + 6 * counts[6]) / total
    return {
        "number_of_INT4_layers": counts[4],
        "number_of_INT6_layers": counts[6],
        "total_quantized_layers": total,
        "target_layer_names": sorted(target_layers),
        "target_layer_bits": {name: layer_bits[name] for name in sorted(target_layers)},
        "average_bit": average_bit,
    }


def log_verification(logger, label, verification):
    logger.info(
        "%s quantization: INT4=%d INT6=%d average_bit=%.6f",
        label,
        verification["number_of_INT4_layers"],
        verification["number_of_INT6_layers"],
        verification["average_bit"],
    )
    logger.info("%s target layers: %s", label, verification["target_layer_names"])


def build_quantized_experiment(config_path, checkpoint_path, run_dir, seed,
                               group=None, candidate_bit=4):
    set_seed(seed)
    cfg = load_cfg(str(config_path), str(checkpoint_path), None, str(run_dir))
    fp_model, solver = build_fp32_model_and_solver(cfg)
    q_model = copy.deepcopy(fp_model)
    quant_model(q_model, baseline_main.qconfig, baseline_main.preserve_modules)
    target_layers = []
    if group is not None:
        target_layers = apply_group_bit(q_model, group, candidate_bit)
    q_model.eval()
    return fp_model, q_model, solver, target_layers


def run_one_experiment(config_path, checkpoint_path, run_dir, seed, logger,
                       group=None, candidate_bit=4):
    fp_model, q_model, solver, target_layers = build_quantized_experiment(
        config_path, checkpoint_path, run_dir, seed, group, candidate_bit
    )
    label = "baseline" if group is None else group["module_group_name"]
    expected_target_bit = 6 if group is None else candidate_bit
    before = verify_quantization(q_model, target_layers, expected_target_bit)
    log_verification(logger, f"{label} before calibration", before)

    calibrated_model = calibrate_mixed_model(q_model, solver)
    after = verify_quantization(calibrated_model, target_layers, expected_target_bit)
    if before != after:
        raise ValueError(f"Quantization assignment changed during calibration for {label}")
    log_verification(logger, f"{label} before evaluation", after)
    verification = {"before_calibration": before, "before_evaluation": after}
    (run_dir / "quantization_verification.json").write_text(
        json.dumps(verification, indent=2), encoding="utf-8"
    )

    test_stats = run_coco_evaluation(solver, str(run_dir))
    metrics = extract_bbox_metrics(test_stats)
    logger.info(
        "%s metrics: AP=%.6f AP50=%.6f AP75=%.6f",
        label, metrics["AP"], metrics["AP50"], metrics["AP75"]
    )

    del calibrated_model, q_model, fp_model, solver
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics, after


def write_validation_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def average_ranks_descending(values):
    order = sorted(range(len(values)), key=lambda index: values[index], reverse=True)
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        end = position + 1
        while end < len(order) and values[order[end]] == values[order[position]]:
            end += 1
        average_rank = ((position + 1) + end) / 2.0
        for offset in range(position, end):
            ranks[order[offset]] = average_rank
        position = end
    return ranks


def pearson(values_a, values_b):
    mean_a = math.fsum(values_a) / len(values_a)
    mean_b = math.fsum(values_b) / len(values_b)
    centered_a = [value - mean_a for value in values_a]
    centered_b = [value - mean_b for value in values_b]
    denominator = math.sqrt(
        math.fsum(value * value for value in centered_a)
        * math.fsum(value * value for value in centered_b)
    )
    if denominator == 0:
        return None
    return math.fsum(a * b for a, b in zip(centered_a, centered_b)) / denominator


def write_correlation(path, rows):
    task_scores = [float(row["task_score"]) for row in rows]
    ap_drops = [float(row["AP_drop"]) for row in rows]
    task_ranks = average_ranks_descending(task_scores)
    ap_drop_ranks = average_ranks_descending(ap_drops)
    rho = pearson(task_ranks, ap_drop_ranks) if len(rows) >= 2 else None
    lines = [
        "Spearman correlation: task-aware ranking vs AP-drop ranking",
        f"n={len(rows)}",
        f"rho={'undefined' if rho is None else format(rho, '.9g')}",
        "ranking_direction=rank 1 is highest score/drop",
        "",
    ]
    for row, task_rank, ap_rank in zip(rows, task_ranks, ap_drop_ranks):
        lines.append(
            f"{row['module_name']}: task_score={row['task_score']}, "
            f"task_rank={task_rank:.6g}, AP_drop={row['AP_drop']}, "
            f"AP_drop_rank={ap_rank:.6g}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description="Validate Exp04 module task ranking with COCO AP")
    parser.add_argument("--ranking", type=Path, default=DEFAULT_RANKING)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--baseline-bit", type=int, default=6, choices=[6])
    parser.add_argument("--candidate-bit", type=int, default=4, choices=[4])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main():
    args = parse_args()
    ranking_path = args.ranking.expanduser().resolve()
    mapping_path = args.mapping.expanduser().resolve()
    config_path = args.config.expanduser().resolve()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    for path in (ranking_path, mapping_path, config_path, checkpoint_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(output_dir / "log.txt")
    command = " ".join(shlex.quote(value) for value in [sys.executable, *sys.argv])
    (output_dir / "command.txt").write_text(command + "\n", encoding="utf-8")
    logger.info("Command: %s", command)
    logger.info("Reconstruction: disabled")

    selected = load_ranking(ranking_path, args.top_k)
    groups = load_mapping(mapping_path)
    for candidate in selected:
        if candidate["module_name"] not in groups:
            raise KeyError(f"Ranked module missing from mapping: {candidate['module_name']}")

    baseline_dir = output_dir / "baseline"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    baseline_config = {
        "target_module_group": None,
        "quantized_layer_names": [],
        "baseline_bit": args.baseline_bit,
        "candidate_bit": None,
        "seed": args.seed,
        "config": str(config_path),
        "checkpoint": str(checkpoint_path),
        "reconstruction": False,
    }
    (baseline_dir / "candidate_config.json").write_text(
        json.dumps(baseline_config, indent=2), encoding="utf-8"
    )
    start = time.time()
    logger.info("Starting fresh INT6 baseline")
    baseline_metrics, _baseline_verification = run_one_experiment(
        config_path, checkpoint_path, baseline_dir, args.seed, logger
    )
    (baseline_dir / "metrics.json").write_text(
        json.dumps(baseline_metrics, indent=2), encoding="utf-8"
    )

    result_rows = []
    validation_csv = output_dir / "validation_result.csv"
    correlation_path = output_dir / "ranking_correlation.txt"
    for candidate in selected:
        module_name = candidate["module_name"]
        group = groups[module_name]
        candidate_dir = output_dir / "candidates" / safe_name(module_name)
        candidate_dir.mkdir(parents=True, exist_ok=True)
        candidate_config = {
            "target_module_group": module_name,
            "quantized_layer_names": group["quantized_layer_names"],
            "baseline_bit": args.baseline_bit,
            "candidate_bit": args.candidate_bit,
            "seed": args.seed,
            "task_rank": candidate["task_rank"],
            "task_score": candidate["task_score"],
            "config": str(config_path),
            "checkpoint": str(checkpoint_path),
            "reconstruction": False,
        }
        (candidate_dir / "candidate_config.json").write_text(
            json.dumps(candidate_config, indent=2), encoding="utf-8"
        )
        logger.info("Starting fresh candidate: %s", module_name)
        metrics, verification = run_one_experiment(
            config_path,
            checkpoint_path,
            candidate_dir,
            args.seed,
            logger,
            group=group,
            candidate_bit=args.candidate_bit,
        )
        if verification["number_of_INT4_layers"] != int(group["number_of_quant_layers"]):
            raise ValueError(f"INT4 count mismatch after calibration for {module_name}")
        row = {
            "module_name": module_name,
            "task_rank": candidate["task_rank"],
            "task_score": candidate["task_score"],
            "parameter_count": int(group["parameter_count"]),
            "quant_layer_count": int(group["number_of_quant_layers"]),
            "baseline_AP": baseline_metrics["AP"],
            "candidate_AP": metrics["AP"],
            "AP_drop": baseline_metrics["AP"] - metrics["AP"],
            "baseline_AP50": baseline_metrics["AP50"],
            "candidate_AP50": metrics["AP50"],
            "AP50_drop": baseline_metrics["AP50"] - metrics["AP50"],
            "baseline_AP75": baseline_metrics["AP75"],
            "candidate_AP75": metrics["AP75"],
            "AP75_drop": baseline_metrics["AP75"] - metrics["AP75"],
        }
        result_rows.append(row)
        write_validation_csv(validation_csv, result_rows)
        write_correlation(correlation_path, result_rows)
        logger.info("Completed %s: AP_drop=%.6f", module_name, row["AP_drop"])

    logger.info("Validation completed in %.2f seconds", time.time() - start)
    logger.info("Results: %s", validation_csv)
    logger.info("Correlation: %s", correlation_path)


if __name__ == "__main__":
    main()
