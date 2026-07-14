"""Compute Exp04-E task-coupled query sensitivity with rank normalization."""

import argparse
import csv
import json
import logging
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path

from analyze_module_task_score import (
    average,
    bernoulli_js_from_logits,
    load_manifest,
    load_mapping,
    load_tensor_pair,
    validate_manifest_pairs,
)
from analyze_query_aware_score import (
    BBOX_HEAD_GROUP,
    DECODER_GROUPS,
    DEFAULT_COLLECTION,
    DEFAULT_MAPPING,
    FEATURE_GROUPS,
    aligned_iou_degradation,
    flattened_cosine_distance,
    mean_query_cosine_distance,
)


EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = EXPERIMENT_DIR / "results" / "analysis_v5"
CSV_FIELDS = [
    "module_name",
    "feature_score",
    "feature_rank_score",
    "hidden_query_drift",
    "prediction_drift",
    "query_score",
    "query_rank_score",
    "classification_score",
    "classification_rank_score",
    "localization_score",
    "localization_rank_score",
    "final_score",
    "rank",
]


def configure_logging(path):
    logger = logging.getLogger("exp04_task_coupled_query_score")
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


def rank_normalize(values_by_module):
    """Map descending average ranks to [1, 0]; a singleton maps to 1."""
    names = list(values_by_module)
    if len(names) == 1:
        return {names[0]: 1.0}, {names[0]: 1.0}
    order = sorted(names, key=lambda name: (-values_by_module[name], name))
    ranks = {}
    position = 0
    while position < len(order):
        end = position + 1
        while end < len(order) and values_by_module[order[end]] == values_by_module[order[position]]:
            end += 1
        average_rank = ((position + 1) + end) / 2.0
        for offset in range(position, end):
            ranks[order[offset]] = average_rank
        position = end
    denominator = len(names) - 1
    normalized = {
        name: (len(names) - rank) / denominator
        for name, rank in ranks.items()
    }
    return normalized, ranks


def compute_raw_metrics(fp32_dir, int6_dir, fp32_rows, int6_rows, batches):
    feature = {}
    hidden_query = {}
    classification = {}
    localization = {}
    for module_name in FEATURE_GROUPS + DECODER_GROUPS:
        feature[module_name] = average([
            flattened_cosine_distance(*load_tensor_pair(
                fp32_dir, int6_dir, fp32_rows, int6_rows, (batch, module_name)
            ))
            for batch in batches
        ])
    for index, module_name in enumerate(DECODER_GROUPS):
        hidden_query[module_name] = average([
            mean_query_cosine_distance(*load_tensor_pair(
                fp32_dir, int6_dir, fp32_rows, int6_rows, (batch, module_name)
            ))
            for batch in batches
        ])
        logits_name = f"decoder.layer.{index}.logits"
        classification[module_name] = average([
            bernoulli_js_from_logits(*load_tensor_pair(
                fp32_dir, int6_dir, fp32_rows, int6_rows, (batch, logits_name)
            ))
            for batch in batches
        ])
        boxes_name = f"decoder.layer.{index}.boxes"
        localization[module_name] = average([
            aligned_iou_degradation(*load_tensor_pair(
                fp32_dir, int6_dir, fp32_rows, int6_rows, (batch, boxes_name)
            ))
            for batch in batches
        ])
    return feature, hidden_query, classification, localization


def build_rows(feature, hidden_query, classification, localization):
    feature_rank, feature_ranks = rank_normalize(feature)
    hidden_rank, hidden_ranks = rank_normalize(hidden_query)
    classification_rank, classification_ranks = rank_normalize(classification)
    decoder_localization_rank, localization_ranks = rank_normalize(localization)

    prediction_drift = {
        name: 0.5 * classification_rank[name] + 0.5 * decoder_localization_rank[name]
        for name in DECODER_GROUPS
    }
    query_score = {
        name: 0.5 * hidden_rank[name] + 0.5 * prediction_drift[name]
        for name in DECODER_GROUPS
    }
    query_rank, query_ranks = rank_normalize(query_score)

    rows = []
    for module_name in FEATURE_GROUPS:
        rows.append({
            "module_name": module_name,
            "feature_score": feature[module_name],
            "feature_rank_score": feature_rank[module_name],
            "hidden_query_drift": 0.0,
            "prediction_drift": 0.0,
            "query_score": 0.0,
            "query_rank_score": 0.0,
            "classification_score": 0.0,
            "classification_rank_score": 0.0,
            "localization_score": 0.0,
            "localization_rank_score": 0.0,
            "final_score": feature_rank[module_name],
        })
    for module_name in DECODER_GROUPS:
        final = (
            0.2 * feature_rank[module_name]
            + 0.3 * query_rank[module_name]
            + 0.2 * classification_rank[module_name]
            + 0.3 * decoder_localization_rank[module_name]
        )
        rows.append({
            "module_name": module_name,
            "feature_score": feature[module_name],
            "feature_rank_score": feature_rank[module_name],
            "hidden_query_drift": hidden_query[module_name],
            "prediction_drift": prediction_drift[module_name],
            "query_score": query_score[module_name],
            "query_rank_score": query_rank[module_name],
            "classification_score": classification[module_name],
            "classification_rank_score": classification_rank[module_name],
            "localization_score": localization[module_name],
            "localization_rank_score": decoder_localization_rank[module_name],
            "final_score": final,
        })
    rows.append({
        "module_name": BBOX_HEAD_GROUP,
        "feature_score": 0.0,
        "feature_rank_score": 0.0,
        "hidden_query_drift": 0.0,
        "prediction_drift": 0.0,
        "query_score": 0.0,
        "query_rank_score": 0.0,
        "classification_score": 0.0,
        "classification_rank_score": 0.0,
        "localization_score": average(localization.values()),
        "localization_rank_score": 1.0,
        "final_score": 1.0,
    })
    rows.sort(key=lambda row: (-row["final_score"], row["module_name"]))
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    rank_details = {
        "feature": feature_ranks,
        "hidden_query": hidden_ranks,
        "classification": classification_ranks,
        "decoder_localization": localization_ranks,
        "task_coupled_query": query_ranks,
    }
    return rows, rank_details, prediction_drift, query_score


def parse_args():
    parser = argparse.ArgumentParser(description="Compute Exp04-E task-coupled query score v5")
    parser.add_argument("--fp32-dir", type=Path, default=DEFAULT_COLLECTION / "fp32_outputs")
    parser.add_argument("--int6-dir", type=Path, default=DEFAULT_COLLECTION / "int6_outputs")
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main():
    args = parse_args()
    fp32_dir = args.fp32_dir.expanduser().resolve()
    int6_dir = args.int6_dir.expanduser().resolve()
    mapping_path = args.mapping.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(output_dir / "log.txt")
    command = " ".join(shlex.quote(value) for value in [sys.executable, *sys.argv])
    (output_dir / "command.txt").write_text(command + "\n", encoding="utf-8")
    logger.info("Command: %s", command)

    fp32_manifest, fp32_rows = load_manifest(fp32_dir, "fp32")
    int6_manifest, int6_rows = load_manifest(int6_dir, "int6")
    _mapping_payload, groups = load_mapping(mapping_path)
    if BBOX_HEAD_GROUP not in groups:
        raise KeyError(f"Missing mapping group: {BBOX_HEAD_GROUP}")
    batches = validate_manifest_pairs(fp32_rows, int6_rows)
    feature, hidden_query, classification, localization = compute_raw_metrics(
        fp32_dir, int6_dir, fp32_rows, int6_rows, batches
    )
    rows, rank_details, prediction_drift, query_score = build_rows(
        feature, hidden_query, classification, localization
    )

    csv_path = output_dir / "task_coupled_query_score.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "experiment": "exp04_task_coupled_query_sensitivity_v5",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "fp32_manifest": str(fp32_manifest),
        "int6_manifest": str(int6_manifest),
        "module_mapping": str(mapping_path),
        "batches": batches,
        "rank_normalization": "descending average rank; highest=1, lowest=0, singleton=1",
        "metrics": {
            "query_score": "0.5*hidden_query_rank + 0.5*prediction_drift",
            "prediction_drift": "0.5*classification_rank + 0.5*localization_rank",
            "decoder_final": "0.2*feature_rank + 0.3*query_rank + 0.2*classification_rank + 0.3*localization_rank",
            "bbox_head_final": "localization rank score",
            "backbone_encoder_final": "feature rank score",
        },
        "excluded_inactive_module": "decoder.dec_score_head",
        "rank_details": rank_details,
        "raw_feature": feature,
        "raw_hidden_query": hidden_query,
        "raw_classification": classification,
        "raw_localization": localization,
        "prediction_drift": prediction_drift,
        "query_score": query_score,
        "global_outputs_used": False,
        "rows": rows,
    }
    summary_path = output_dir / "task_coupled_query_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    for row in rows:
        logger.info(
            "rank=%d module=%s feature_rank=%.6f query_rank=%.6f "
            "class_rank=%.6f localization_rank=%.6f final=%.6f",
            row["rank"], row["module_name"], row["feature_rank_score"],
            row["query_rank_score"], row["classification_rank_score"],
            row["localization_rank_score"], row["final_score"],
        )
    logger.info("Wrote %s", csv_path)
    logger.info("Wrote %s", summary_path)
    logger.info("No AP evaluation or validation modification was performed")


if __name__ == "__main__":
    main()
