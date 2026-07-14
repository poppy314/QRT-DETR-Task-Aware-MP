"""Calculate Exp04 module-level task-aware sensitivity scores.

Only paired tensors from collection_v2 are used. Global pred_logits and
pred_boxes are deliberately excluded from every module score.
"""

import argparse
import csv
import json
import logging
import math
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch


EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_COLLECTION = EXPERIMENT_DIR / "results" / "collection_v2"
DEFAULT_MAPPING = EXPERIMENT_DIR / "results" / "module_mapping.json"
DEFAULT_OUTPUT = EXPERIMENT_DIR / "results" / "analysis_v3"
DECODER_GROUPS = [f"decoder.decoder.layers.{index}" for index in range(3)]
FEATURE_ONLY_GROUPS = ["backbone.P3", "backbone.P4", "backbone.P5", "encoder.memory"]
SCORE_HEAD_GROUP = "decoder.dec_score_head"
BBOX_HEAD_GROUP = "decoder.dec_bbox_head"
EXPECTED_GROUPS = set(FEATURE_ONLY_GROUPS + DECODER_GROUPS + [SCORE_HEAD_GROUP, BBOX_HEAD_GROUP])
CSV_FIELDS = [
    "module_name",
    "feature_score",
    "feature_norm",
    "classification_score",
    "classification_norm",
    "localization_score",
    "localization_norm",
    "task_score",
    "rank",
]


def configure_logging(log_path):
    logger = logging.getLogger("exp04_module_task_score")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    stream_handler = logging.StreamHandler(sys.stdout)
    file_handler.setFormatter(formatter)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def load_manifest(directory, expected_model_type):
    manifest_path = directory / "manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    with manifest_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    keyed = {}
    for row in rows:
        if row["model_type"] != expected_model_type:
            raise ValueError(
                f"Expected model_type={expected_model_type} in {manifest_path}, "
                f"got {row['model_type']}"
            )
        key = (int(row["batch_index"]), row["module_name"])
        if key in keyed:
            raise ValueError(f"Duplicate manifest entry: {key}")
        tensor_path = directory / row["tensor_file"]
        if not tensor_path.is_file():
            raise FileNotFoundError(f"Tensor not found: {tensor_path}")
        keyed[key] = row
    return manifest_path, keyed


def load_mapping(path):
    if not path.is_file():
        raise FileNotFoundError(f"Module mapping not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    groups = {}
    for group in payload.get("groups", []):
        name = group["module_group_name"]
        if name in groups:
            raise ValueError(f"Duplicate module group in mapping: {name}")
        groups[name] = group
    if set(groups) != EXPECTED_GROUPS:
        raise ValueError(
            "module_mapping.json groups do not match Exp04 score groups; "
            f"missing={sorted(EXPECTED_GROUPS - set(groups))}, "
            f"extra={sorted(set(groups) - EXPECTED_GROUPS)}"
        )
    return payload, groups


def required_tensor_names():
    names = set(FEATURE_ONLY_GROUPS + DECODER_GROUPS)
    for index in range(3):
        names.add(f"decoder.layer.{index}.logits")
        names.add(f"decoder.layer.{index}.boxes")
    return names


def validate_manifest_pairs(fp32_rows, int6_rows):
    if set(fp32_rows) != set(int6_rows):
        raise ValueError(
            "FP32 and INT6 manifest keys differ; "
            f"FP32-only={sorted(set(fp32_rows) - set(int6_rows))}, "
            f"INT6-only={sorted(set(int6_rows) - set(fp32_rows))}"
        )
    batches = sorted({batch for batch, _name in fp32_rows})
    required = required_tensor_names()
    for batch in batches:
        available = {name for row_batch, name in fp32_rows if row_batch == batch}
        missing = required - available
        if missing:
            raise ValueError(f"Batch {batch} is missing required tensors: {sorted(missing)}")
    return batches


def load_tensor_pair(fp32_dir, int6_dir, fp32_rows, int6_rows, key):
    fp32_row, int6_row = fp32_rows[key], int6_rows[key]
    declared_fp32_shape = tuple(json.loads(fp32_row["tensor_shape"]))
    declared_int6_shape = tuple(json.loads(int6_row["tensor_shape"]))
    if declared_fp32_shape != declared_int6_shape:
        raise ValueError(
            f"Manifest shape mismatch for {key}: "
            f"FP32={declared_fp32_shape}, INT6={declared_int6_shape}"
        )
    fp32 = torch.load(
        fp32_dir / fp32_row["tensor_file"], map_location="cpu", weights_only=True
    )
    int6 = torch.load(
        int6_dir / int6_row["tensor_file"], map_location="cpu", weights_only=True
    )
    if not torch.is_tensor(fp32) or not torch.is_tensor(int6):
        raise TypeError(f"Expected tensors for {key}")
    if tuple(fp32.shape) != declared_fp32_shape or fp32.shape != int6.shape:
        raise ValueError(
            f"Loaded tensor shape mismatch for {key}: "
            f"declared={declared_fp32_shape}, FP32={tuple(fp32.shape)}, "
            f"INT6={tuple(int6.shape)}"
        )
    return fp32.float(), int6.float()


def cosine_distance(reference, candidate):
    ref = reference.reshape(-1)
    cand = candidate.reshape(-1)
    denominator = torch.linalg.vector_norm(ref) * torch.linalg.vector_norm(cand)
    if denominator.item() == 0:
        return 0.0 if torch.equal(ref, cand) else 1.0
    cosine = (torch.dot(ref, cand) / denominator).item()
    return 1.0 - max(-1.0, min(1.0, cosine))


def bernoulli_js_from_logits(reference_logits, candidate_logits):
    p = torch.sigmoid(reference_logits).clamp(1e-7, 1.0 - 1e-7)
    q = torch.sigmoid(candidate_logits).clamp(1e-7, 1.0 - 1e-7)
    m = 0.5 * (p + q)
    kl_pm = p * torch.log(p / m) + (1 - p) * torch.log((1 - p) / (1 - m))
    kl_qm = q * torch.log(q / m) + (1 - q) * torch.log((1 - q) / (1 - m))
    return (0.5 * (kl_pm + kl_qm)).mean().item()


def mean_l1(reference, candidate):
    return torch.mean(torch.abs(reference - candidate)).item()


def average(values):
    if not values:
        raise ValueError("Cannot average an empty score list")
    return math.fsum(values) / len(values)


def min_max_normalize(values_by_module):
    """Normalize only modules for which the component metric is applicable."""
    minimum = min(values_by_module.values())
    maximum = max(values_by_module.values())
    if maximum == minimum:
        normalized = {name: 0.0 for name in values_by_module}
    else:
        scale = maximum - minimum
        normalized = {
            name: (value - minimum) / scale
            for name, value in values_by_module.items()
        }
    return normalized, {"min": minimum, "max": maximum}


def mapped_head_indices(group, head_prefix):
    indices = set()
    prefix = head_prefix + "."
    for layer_name in group["quantized_layer_names"]:
        if not layer_name.startswith(prefix):
            raise ValueError(
                f"Unexpected layer {layer_name} in mapping group "
                f"{group['module_group_name']}"
            )
        suffix = layer_name[len(prefix):]
        index_text = suffix.split(".", 1)[0]
        if not index_text.isdigit():
            raise ValueError(f"Cannot parse decoder head index from {layer_name}")
        indices.add(int(index_text))
    return sorted(indices)


def component_scores(fp32_dir, int6_dir, fp32_rows, int6_rows, batches):
    feature = {}
    classification = {}
    localization = {}

    for name in FEATURE_ONLY_GROUPS + DECODER_GROUPS:
        feature[name] = average([
            cosine_distance(*load_tensor_pair(
                fp32_dir, int6_dir, fp32_rows, int6_rows, (batch, name)
            ))
            for batch in batches
        ])

    for index, group_name in enumerate(DECODER_GROUPS):
        logits_name = f"decoder.layer.{index}.logits"
        boxes_name = f"decoder.layer.{index}.boxes"
        classification[group_name] = average([
            bernoulli_js_from_logits(*load_tensor_pair(
                fp32_dir, int6_dir, fp32_rows, int6_rows, (batch, logits_name)
            ))
            for batch in batches
        ])
        localization[group_name] = average([
            mean_l1(*load_tensor_pair(
                fp32_dir, int6_dir, fp32_rows, int6_rows, (batch, boxes_name)
            ))
            for batch in batches
        ])
    return feature, classification, localization


def build_rows(groups, feature, classification, localization, fp32_dir,
               int6_dir, fp32_rows, int6_rows, batches):
    score_indices = mapped_head_indices(groups[SCORE_HEAD_GROUP], SCORE_HEAD_GROUP)
    bbox_indices = mapped_head_indices(groups[BBOX_HEAD_GROUP], BBOX_HEAD_GROUP)

    classification[SCORE_HEAD_GROUP] = average([
        bernoulli_js_from_logits(*load_tensor_pair(
            fp32_dir,
            int6_dir,
            fp32_rows,
            int6_rows,
            (batch, f"decoder.layer.{index}.logits"),
        ))
        for batch in batches
        for index in score_indices
    ])
    localization[BBOX_HEAD_GROUP] = average([
        mean_l1(*load_tensor_pair(
            fp32_dir,
            int6_dir,
            fp32_rows,
            int6_rows,
            (batch, f"decoder.layer.{index}.boxes"),
        ))
        for batch in batches
        for index in bbox_indices
    ])

    feature_norm, feature_range = min_max_normalize(feature)
    classification_norm, classification_range = min_max_normalize(classification)
    localization_norm, localization_range = min_max_normalize(localization)

    rows = []
    for module_name in FEATURE_ONLY_GROUPS + DECODER_GROUPS + [SCORE_HEAD_GROUP, BBOX_HEAD_GROUP]:
        feature_score = feature.get(module_name, 0.0)
        classification_score = classification.get(module_name, 0.0)
        localization_score = localization.get(module_name, 0.0)
        normalized_feature = feature_norm.get(module_name, 0.0)
        normalized_classification = classification_norm.get(module_name, 0.0)
        normalized_localization = localization_norm.get(module_name, 0.0)
        if module_name in DECODER_GROUPS:
            task_score = (
                0.2 * normalized_feature
                + 0.4 * normalized_classification
                + 0.4 * normalized_localization
            )
        elif module_name == SCORE_HEAD_GROUP:
            task_score = normalized_classification
        elif module_name == BBOX_HEAD_GROUP:
            task_score = normalized_localization
        else:
            task_score = normalized_feature
        rows.append({
            "module_name": module_name,
            "feature_score": feature_score,
            "feature_norm": normalized_feature,
            "classification_score": classification_score,
            "classification_norm": normalized_classification,
            "localization_score": localization_score,
            "localization_norm": normalized_localization,
            "task_score": task_score,
        })

    rows.sort(key=lambda row: (-row["task_score"], row["module_name"]))
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
        if row["task_score"] < 0:
            raise ValueError(
                f"Negative task score for {row['module_name']}: {row['task_score']}"
            )
    ranges = {
        "feature_score": feature_range,
        "classification_score": classification_range,
        "localization_score": localization_range,
    }
    return rows, score_indices, bbox_indices, ranges


def write_outputs(output_dir, rows, summary, command):
    csv_path = output_dir / "module_task_score.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary_path = output_dir / "task_score_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    command_path = output_dir / "command.txt"
    command_path.write_text(command + "\n", encoding="utf-8")
    return csv_path, summary_path, command_path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Calculate Exp04 module-level task-aware sensitivity scores"
    )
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
    mapping_payload, groups = load_mapping(mapping_path)
    batches = validate_manifest_pairs(fp32_rows, int6_rows)
    logger.info("Validated paired manifests for batches: %s", batches)

    feature, classification, localization = component_scores(
        fp32_dir, int6_dir, fp32_rows, int6_rows, batches
    )
    rows, score_indices, bbox_indices, normalization_ranges = build_rows(
        groups,
        feature,
        classification,
        localization,
        fp32_dir,
        int6_dir,
        fp32_rows,
        int6_rows,
        batches,
    )
    summary = {
        "experiment": "exp04_module_task_aware_sensitivity_v3",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "fp32_manifest": str(fp32_manifest),
        "int6_manifest": str(int6_manifest),
        "module_mapping": str(mapping_path),
        "mapping_metadata": {
            "total_model_quantized_layers": mapping_payload.get("total_model_quantized_layers")
        },
        "batches": batches,
        "metrics": {
            "feature_score": "1 - flattened cosine similarity",
            "classification_score": "mean Bernoulli JS divergence after sigmoid(logits)",
            "localization_score": "mean absolute box difference",
            "normalization": "per-component min-max over applicable modules; zero if no variance",
            "decoder_task_score": "0.2*feature_norm + 0.4*classification_norm + 0.4*localization_norm",
        },
        "normalization_ranges": normalization_ranges,
        "prediction_head_layer_indices": {
            SCORE_HEAD_GROUP: score_indices,
            BBOX_HEAD_GROUP: bbox_indices,
        },
        "global_outputs_used": False,
        "ranking_order": "descending task_score",
        "rows": rows,
    }
    paths = write_outputs(output_dir, rows, summary, command)
    for row in rows:
        logger.info(
            "rank=%d module=%s feature=%.9g/%.9g classification=%.9g/%.9g "
            "localization=%.9g/%.9g task=%.9g",
            row["rank"],
            row["module_name"],
            row["feature_score"],
            row["feature_norm"],
            row["classification_score"],
            row["classification_norm"],
            row["localization_score"],
            row["localization_norm"],
            row["task_score"],
        )
    for path in paths:
        logger.info("Wrote %s", path)
    logger.info("Global pred_logits/pred_boxes were not used for module scores")


if __name__ == "__main__":
    main()
