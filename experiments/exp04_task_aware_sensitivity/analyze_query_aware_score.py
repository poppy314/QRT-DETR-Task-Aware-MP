"""Compute Exp04-D query-aware module sensitivity from collection_v2.

No model, dataset, calibration, reconstruction, or AP evaluation is used.
Global final predictions are intentionally excluded from the score.
"""

import argparse
import csv
import json
import logging
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from analyze_module_task_score import (
    average,
    load_manifest,
    load_mapping,
    load_tensor_pair,
    mapped_head_indices,
    min_max_normalize,
    validate_manifest_pairs,
)


EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_COLLECTION = EXPERIMENT_DIR / "results" / "collection_v2"
DEFAULT_MAPPING = EXPERIMENT_DIR / "results" / "module_mapping.json"
DEFAULT_OUTPUT = EXPERIMENT_DIR / "results" / "analysis_v4"
FEATURE_GROUPS = [
    "backbone.P3",
    "backbone.P4",
    "backbone.P5",
    "encoder.memory",
]
DECODER_GROUPS = [f"decoder.decoder.layers.{index}" for index in range(3)]
BBOX_HEAD_GROUP = "decoder.dec_bbox_head"
SCORE_HEAD_GROUP = "decoder.dec_score_head"
DEPTH_WEIGHTS = {
    "decoder.decoder.layers.0": 1.0 / 3.0,
    "decoder.decoder.layers.1": 2.0 / 3.0,
    "decoder.decoder.layers.2": 1.0,
}
CSV_FIELDS = [
    "module_name",
    "feature_score",
    "query_score",
    "classification_score",
    "localization_score",
    "depth_weight",
    "final_score",
    "rank",
]


def configure_logging(path):
    logger = logging.getLogger("exp04_query_aware_score")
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


def flattened_cosine_distance(reference, candidate):
    ref = reference.reshape(-1)
    cand = candidate.reshape(-1)
    denominator = torch.linalg.vector_norm(ref) * torch.linalg.vector_norm(cand)
    if denominator.item() == 0:
        return 0.0 if torch.equal(ref, cand) else 1.0
    cosine = (torch.dot(ref, cand) / denominator).item()
    return 1.0 - max(-1.0, min(1.0, cosine))


def mean_query_cosine_distance(reference, candidate):
    if reference.ndim != 3:
        raise ValueError(
            f"Query hidden state must have shape [B, Q, C], got {tuple(reference.shape)}"
        )
    cosine = torch.nn.functional.cosine_similarity(
        reference, candidate, dim=-1, eps=1e-12
    )
    return torch.mean(1.0 - cosine.clamp(-1.0, 1.0)).item()


def cxcywh_to_xyxy(boxes):
    center = boxes[..., :2]
    half_size = boxes[..., 2:].clamp(min=0) / 2.0
    return torch.cat((center - half_size, center + half_size), dim=-1)


def aligned_iou_degradation(reference_boxes, candidate_boxes):
    if reference_boxes.ndim != 3 or reference_boxes.shape[-1] != 4:
        raise ValueError(
            f"Boxes must have shape [B, Q, 4], got {tuple(reference_boxes.shape)}"
        )
    ref = cxcywh_to_xyxy(reference_boxes)
    cand = cxcywh_to_xyxy(candidate_boxes)
    intersection_wh = (
        torch.minimum(ref[..., 2:], cand[..., 2:])
        - torch.maximum(ref[..., :2], cand[..., :2])
    ).clamp(min=0)
    intersection = intersection_wh.prod(dim=-1)
    ref_area = (ref[..., 2:] - ref[..., :2]).clamp(min=0).prod(dim=-1)
    cand_area = (cand[..., 2:] - cand[..., :2]).clamp(min=0).prod(dim=-1)
    union = ref_area + cand_area - intersection
    iou = torch.where(union > 0, intersection / union.clamp(min=1e-12), torch.zeros_like(union))
    return 1.0 - torch.mean(iou).item()


def compute_raw_components(fp32_dir, int6_dir, fp32_rows, int6_rows, batches,
                           groups):
    raw_feature = {}
    raw_query = {}
    localization = {}

    for module_name in FEATURE_GROUPS + DECODER_GROUPS:
        raw_feature[module_name] = average([
            flattened_cosine_distance(*load_tensor_pair(
                fp32_dir, int6_dir, fp32_rows, int6_rows, (batch, module_name)
            ))
            for batch in batches
        ])

    for index, module_name in enumerate(DECODER_GROUPS):
        raw_query[module_name] = average([
            mean_query_cosine_distance(*load_tensor_pair(
                fp32_dir, int6_dir, fp32_rows, int6_rows, (batch, module_name)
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

    bbox_indices = mapped_head_indices(groups[BBOX_HEAD_GROUP], BBOX_HEAD_GROUP)
    localization[BBOX_HEAD_GROUP] = average([
        aligned_iou_degradation(*load_tensor_pair(
            fp32_dir,
            int6_dir,
            fp32_rows,
            int6_rows,
            (batch, f"decoder.layer.{index}.boxes"),
        ))
        for batch in batches
        for index in bbox_indices
    ])
    return raw_feature, raw_query, localization, bbox_indices


def build_rows(raw_feature, raw_query, localization):
    feature_score, feature_range = min_max_normalize(raw_feature)
    query_score, query_range = min_max_normalize(raw_query)
    rows = []
    for module_name in FEATURE_GROUPS + DECODER_GROUPS + [BBOX_HEAD_GROUP]:
        feature = feature_score.get(module_name, 0.0)
        query = query_score.get(module_name, 0.0)
        classification = 0.0
        local = localization.get(module_name, 0.0)
        depth = DEPTH_WEIGHTS.get(module_name, 0.0)
        if module_name in DECODER_GROUPS:
            final = (
                0.2 * feature
                + 0.2 * query * depth
                + 0.2 * classification
                + 0.4 * local
            )
        elif module_name == BBOX_HEAD_GROUP:
            final = local
        else:
            final = feature
        rows.append({
            "module_name": module_name,
            "feature_score": feature,
            "query_score": query,
            "classification_score": classification,
            "localization_score": local,
            "depth_weight": depth,
            "final_score": final,
        })
    rows.sort(key=lambda row: (-row["final_score"], row["module_name"]))
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    ranges = {"feature_raw": feature_range, "query_raw": query_range}
    return rows, ranges


def write_outputs(output_dir, rows, summary, command):
    csv_path = output_dir / "query_aware_module_score.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary_path = output_dir / "query_score_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "command.txt").write_text(command + "\n", encoding="utf-8")
    return csv_path, summary_path


def parse_args():
    parser = argparse.ArgumentParser(description="Compute Exp04-D query-aware sensitivity v4")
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
    logger.info("Command: %s", command)

    fp32_manifest, fp32_rows = load_manifest(fp32_dir, "fp32")
    int6_manifest, int6_rows = load_manifest(int6_dir, "int6")
    _mapping_payload, groups = load_mapping(mapping_path)
    batches = validate_manifest_pairs(fp32_rows, int6_rows)
    logger.info("Validated paired collection_v2 tensors for batches: %s", batches)

    raw_feature, raw_query, localization, bbox_indices = compute_raw_components(
        fp32_dir, int6_dir, fp32_rows, int6_rows, batches, groups
    )
    rows, normalization_ranges = build_rows(raw_feature, raw_query, localization)
    summary = {
        "experiment": "exp04_query_aware_task_sensitivity_v4",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "fp32_manifest": str(fp32_manifest),
        "int6_manifest": str(int6_manifest),
        "module_mapping": str(mapping_path),
        "batches": batches,
        "metrics": {
            "feature_score": "min-max normalized flattened hidden cosine distance",
            "query_score": "min-max normalized mean per-query hidden cosine distance",
            "classification_score": "0; no runtime-active quantized classification head",
            "localization_score": "1 - mean aligned-query IoU for normalized cxcywh boxes",
            "decoder_formula": "0.2*feature + 0.2*query*depth + 0.2*classification + 0.4*localization",
            "bbox_head_formula": "localization_score",
            "backbone_encoder_formula": "feature_score",
        },
        "runtime_activity": {
            "excluded_module": SCORE_HEAD_GROUP,
            "reason": "heads 0/1 are inactive in eval; active head 2 is preserved FP32",
            "active_quantized_bbox_head_indices": bbox_indices,
        },
        "depth_weights": DEPTH_WEIGHTS,
        "normalization_ranges": normalization_ranges,
        "raw_feature_distance": raw_feature,
        "raw_query_distance": raw_query,
        "global_outputs_used": False,
        "rows": rows,
    }
    paths = write_outputs(output_dir, rows, summary, command)
    for row in rows:
        logger.info(
            "rank=%d module=%s feature=%.6f query=%.6f class=%.6f "
            "localization=%.6f depth=%.6f final=%.6f",
            row["rank"],
            row["module_name"],
            row["feature_score"],
            row["query_score"],
            row["classification_score"],
            row["localization_score"],
            row["depth_weight"],
            row["final_score"],
        )
    for path in paths:
        logger.info("Wrote %s", path)
    logger.info("No AP evaluation, model execution, or global-output scoring was used")


if __name__ == "__main__":
    main()
