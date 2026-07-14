"""Generate Exp05-B leaf-layer mixed-precision allocation candidates.

The script constructs the baseline model and performs MQBench module replacement
only so that layer names and direct parameter counts come from the real
QuantConv2d/QuantLinear modules. It does not load a checkpoint, calibrate,
reconstruct, enable quantization, or run COCO evaluation.

Exp04 provides module-level task scores, not leaf-level task scores. Therefore
the partial INT4 selections below use the module score as a prior and parameter
count only as a deterministic cost-reduction tie-breaker. Parameter size is not
reported as measured leaf sensitivity.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shlex
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Set

import yaml


SCRIPT_PATH = Path(__file__).resolve()
EXP05_ROOT = SCRIPT_PATH.parents[1]
PROJECT_ROOT = SCRIPT_PATH.parents[3]

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "baseline_int6.yml"
DEFAULT_MAPPING = (
    PROJECT_ROOT
    / "experiments"
    / "exp04_task_aware_sensitivity"
    / "results"
    / "module_mapping.json"
)
DEFAULT_MODULE_SCORES = (
    PROJECT_ROOT
    / "experiments"
    / "exp04_task_aware_sensitivity"
    / "results"
    / "analysis_v5"
    / "task_coupled_query_score.csv"
)
DEFAULT_OUTPUT_DIR = EXP05_ROOT / "results" / "layer_level_allocation"

PROTECTED_INT8_GROUPS = {
    "decoder.dec_bbox_head",
    "decoder.decoder.layers.0",
    "decoder.decoder.layers.1",
}
LOW_SCORE_GROUPS = {
    "backbone.P3",
    "backbone.P5",
    "encoder.memory",
}
B2_BACKBONE_GROUPS = {"backbone.P3", "backbone.P5"}
B3_FRACTION_PER_LOW_GROUP = 0.25
SUPPORTED_BITS = {4, 6, 8}

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import main as baseline_main  # noqa: E402
from mixed_precision.mixed_quant import apply_layer_bit  # noqa: E402
from mqbench.quant_model import quant_model  # noqa: E402
from mqbench.quant_modules import QuantConv2d, QuantLinear  # noqa: E402
from rtdetr.model_solver import config_model  # noqa: E402
from utils.fuse import fuse_model  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Exp05-B leaf-level allocation candidates only."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--module-mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--module-scores", type=Path, default=DEFAULT_MODULE_SCORES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def load_yaml(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as file:
        payload = yaml.safe_load(file)
    if not payload:
        raise ValueError(f"Empty YAML config: {path}")
    return payload


def load_mapping(path: Path) -> Dict[str, Dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    groups = {}
    for group in payload.get("groups", []):
        name = group["module_group_name"]
        if name in groups:
            raise ValueError(f"Duplicate module mapping group: {name}")
        groups[name] = group
    if not groups:
        raise ValueError(f"No module mapping groups in {path}")
    return groups


def load_module_scores(path: Path) -> Dict[str, Dict[str, float]]:
    with path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    required = {"module_name", "final_score", "rank"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Module score CSV must contain {sorted(required)}: {path}")
    return {
        row["module_name"]: {
            "module_score": float(row["final_score"]),
            "module_rank": int(row["rank"]),
        }
        for row in rows
    }


def build_quantized_model(config_path: Path):
    model = config_model(load_yaml(config_path))
    model.eval()
    fuse_model(model)
    quant_model(model, baseline_main.qconfig, baseline_main.preserve_modules)
    model.eval()
    return model


def direct_parameter_count(module) -> int:
    """Count leaf weight and bias once, excluding quantizer buffers."""
    return sum(parameter.numel() for parameter in module.parameters(recurse=False))


def build_layer_to_group(groups: Mapping[str, Mapping[str, object]]) -> Dict[str, str]:
    owners: Dict[str, str] = {}
    for group_name, group in groups.items():
        for layer_name in group["quantized_layer_names"]:
            if layer_name in owners:
                raise ValueError(
                    f"Quantized leaf {layer_name} is mapped to both "
                    f"{owners[layer_name]} and {group_name}"
                )
            owners[layer_name] = group_name
    return owners


def fallback_group(layer_name: str) -> str:
    if layer_name.startswith("backbone"):
        return "backbone.unmapped"
    if layer_name.startswith("encoder"):
        return "encoder.unmapped"
    if layer_name.startswith("decoder"):
        return "decoder.unmapped"
    return "other.unmapped"


def enumerate_quantized_layers(
    model,
    groups: Mapping[str, Mapping[str, object]],
    module_scores: Mapping[str, Mapping[str, float]],
) -> List[Dict[str, object]]:
    layer_to_group = build_layer_to_group(groups)
    rows: List[Dict[str, object]] = []
    for layer_name, module in model.named_modules():
        if not isinstance(module, (QuantConv2d, QuantLinear)):
            continue
        group_name = layer_to_group.get(layer_name, fallback_group(layer_name))
        score = module_scores.get(group_name)
        rows.append(
            {
                "layer_name": layer_name,
                "quantized_module_type": type(module).__name__,
                "module_group": group_name,
                "module_score": None if score is None else score["module_score"],
                "module_rank": None if score is None else score["module_rank"],
                "parameter_count": direct_parameter_count(module),
                "apply_layer_bit_compatible": True,
            }
        )

    if not rows:
        raise RuntimeError("No QuantConv2d or QuantLinear layers were found")
    if not callable(apply_layer_bit):
        raise TypeError("mixed_precision.mixed_quant.apply_layer_bit is not callable")

    named_modules = dict(model.named_modules())
    incompatible = [
        row["layer_name"]
        for row in rows
        if not isinstance(named_modules[row["layer_name"]], (QuantConv2d, QuantLinear))
    ]
    if incompatible:
        raise TypeError(f"Layers incompatible with apply_layer_bit: {incompatible}")
    return rows


def largest_layers(
    layers: Sequence[Mapping[str, object]], group_name: str, count: int
) -> Set[str]:
    candidates = [row for row in layers if row["module_group"] == group_name]
    candidates.sort(key=lambda row: (-int(row["parameter_count"]), row["layer_name"]))
    if not candidates:
        raise ValueError(f"No quantized leaves found for selection group {group_name}")
    if len(candidates) == 1:
        raise ValueError(f"Cannot partially lower single-leaf group {group_name}")
    safe_count = min(max(1, count), len(candidates) - 1)
    return {row["layer_name"] for row in candidates[:safe_count]}


def b2_int4_selection(layers: Sequence[Mapping[str, object]]) -> Set[str]:
    selected: Set[str] = set()
    for group_name in sorted(B2_BACKBONE_GROUPS):
        selected.update(largest_layers(layers, group_name, 1))
    return selected


def b3_int4_selection(layers: Sequence[Mapping[str, object]]) -> Set[str]:
    selected: Set[str] = set()
    for group_name in sorted(LOW_SCORE_GROUPS):
        group_count = sum(row["module_group"] == group_name for row in layers)
        selected_count = max(1, math.ceil(group_count * B3_FRACTION_PER_LOW_GROUP))
        selected.update(largest_layers(layers, group_name, selected_count))
    return selected


def assigned_bit(layer: Mapping[str, object], int4_names: Set[str]) -> int:
    if layer["module_group"] in PROTECTED_INT8_GROUPS:
        return 8
    if layer["layer_name"] in int4_names:
        return 4
    return 6


def build_strategy(
    strategy_id: str,
    name: str,
    description: str,
    layers: Sequence[Mapping[str, object]],
    int4_names: Set[str],
) -> Dict[str, object]:
    allocations: List[Dict[str, object]] = []
    allocation_map: Dict[str, Dict[str, object]] = {}
    layer_counts = Counter()
    parameter_counts = Counter()
    weighted_sum = 0
    total_parameters = 0

    for source in layers:
        bit = assigned_bit(source, int4_names)
        if bit not in SUPPORTED_BITS:
            raise ValueError(f"Unsupported bit INT{bit} for {source['layer_name']}")
        parameter_count = int(source["parameter_count"])
        row = dict(source)
        row["assigned_bit"] = bit
        allocations.append(row)
        allocation_map[source["layer_name"]] = {
            "bit": bit,
            "module_group": source["module_group"],
            "parameter_count": parameter_count,
        }
        layer_counts[bit] += 1
        parameter_counts[bit] += parameter_count
        weighted_sum += bit * parameter_count
        total_parameters += parameter_count

    average_bit = weighted_sum / total_parameters if total_parameters else 0.0
    int4_candidates = sorted(
        (
            {
                "layer_name": row["layer_name"],
                "module_group": row["module_group"],
                "parameter_count": row["parameter_count"],
                "selection_basis": (
                    "low module-level task score; parameter count used only "
                    "for deterministic reduction priority"
                ),
            }
            for row in allocations
            if row["assigned_bit"] == 4
        ),
        key=lambda row: (-int(row["parameter_count"]), row["layer_name"]),
    )

    return {
        "strategy_id": strategy_id,
        "name": name,
        "description": description,
        "estimated_average_bit": average_bit,
        "average_bit_formula": "sum(bit * parameter_count) / sum(parameter_count)",
        "total_quantized_layers": len(allocations),
        "total_quantized_parameter_count": total_parameters,
        "layer_counts": {
            "INT8": layer_counts[8],
            "INT6": layer_counts[6],
            "INT4": layer_counts[4],
        },
        "parameter_counts": {
            "INT8": parameter_counts[8],
            "INT6": parameter_counts[6],
            "INT4": parameter_counts[4],
        },
        "top_INT4_candidates": int4_candidates,
        "layer_allocations": allocations,
        "layers": allocation_map,
    }


def build_payload(
    config_path: Path,
    mapping_path: Path,
    scores_path: Path,
    layers: Sequence[Mapping[str, object]],
) -> Dict[str, object]:
    b2_int4 = b2_int4_selection(layers)
    b3_int4 = b3_int4_selection(layers)
    strategies = [
        build_strategy(
            "B1",
            "decoder_head_protected",
            "Keep bbox head and decoder layers 0/1 at INT8; all other quantized leaves at INT6.",
            layers,
            set(),
        ),
        build_strategy(
            "B2",
            "selected_backbone_leaf_int4",
            (
                "Keep protected decoder/head groups at INT8; lower only the single "
                "largest-parameter leaf in each low-score backbone group P3 and P5 "
                "to INT4; keep encoder and all remaining leaves at INT6."
            ),
            layers,
            b2_int4,
        ),
        build_strategy(
            "B3",
            "parameter_reduction_with_module_prior",
            (
                "Keep protected decoder/head groups at INT8; within low-score groups "
                "P3, P5, and encoder, lower only the largest-parameter 25% of leaves "
                "to INT4; keep all remaining leaves at INT6."
            ),
            layers,
            b3_int4,
        ),
    ]
    return {
        "experiment": "exp05_task_aware_mixed_precision",
        "stage": "exp05_b_layer_level_allocation",
        "analysis_only": True,
        "model_construction": "baseline structure plus MQBench replacement only",
        "checkpoint_loaded": False,
        "calibration_run": False,
        "reconstruction_run": False,
        "coco_evaluation_run": False,
        "sources": {
            "config": str(config_path),
            "module_mapping": str(mapping_path),
            "module_scores": str(scores_path),
        },
        "score_limitation": (
            "Exp04 supplies module-level scores only. No true leaf-level task score "
            "is claimed; parameter count is a cost-reduction priority within selected "
            "low-score module groups."
        ),
        "protected_INT8_module_groups": sorted(PROTECTED_INT8_GROUPS),
        "strategies": strategies,
    }


def command_text(argv: Iterable[str]) -> str:
    return " ".join(shlex.quote(value) for value in argv) + "\n"


def result_summary(payload: Mapping[str, object]) -> str:
    lines = [
        "Experiment: Exp05-B Layer-level Task-aware Mixed Precision Allocation",
        "Analysis only: no calibration, reconstruction, or COCO evaluation",
        "",
    ]
    for strategy in payload["strategies"]:
        counts = strategy["layer_counts"]
        lines.append(
            f"{strategy['strategy_id']} ({strategy['name']}): "
            f"average_bit={strategy['estimated_average_bit']:.9f}, "
            f"INT8={counts['INT8']}, INT6={counts['INT6']}, INT4={counts['INT4']}"
        )
        for candidate in strategy["top_INT4_candidates"]:
            lines.append(
                f"  INT4 {candidate['layer_name']} | "
                f"group={candidate['module_group']} | "
                f"parameters={candidate['parameter_count']}"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_outputs(output_dir: Path, payload: Mapping[str, object]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "allocation_candidates_layer.json"
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    summary = result_summary(payload)
    (output_dir / "result.txt").write_text(summary, encoding="utf-8")
    (output_dir / "log.txt").write_text(summary, encoding="utf-8")
    (output_dir / "command.txt").write_text(
        command_text([sys.executable, str(SCRIPT_PATH), *sys.argv[1:]]),
        encoding="utf-8",
    )
    config_lines = [
        "experiment: exp05_task_aware_mixed_precision",
        "stage: exp05_b_layer_level_allocation",
        "analysis_only: true",
        "b3_low_group_leaf_fraction: 0.25",
        "protected_int8_groups:",
    ]
    config_lines.extend(f"  - {name}" for name in sorted(PROTECTED_INT8_GROUPS))
    (output_dir / "config.yml").write_text(
        "\n".join(config_lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    config_path = args.config.expanduser().resolve()
    mapping_path = args.module_mapping.expanduser().resolve()
    scores_path = args.module_scores.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    for path in (config_path, mapping_path, scores_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    groups = load_mapping(mapping_path)
    module_scores = load_module_scores(scores_path)
    model = build_quantized_model(config_path)
    layers = enumerate_quantized_layers(model, groups, module_scores)
    payload = build_payload(config_path, mapping_path, scores_path, layers)
    write_outputs(output_dir, payload)

    print(result_summary(payload), end="")
    print("Output:", output_dir / "allocation_candidates_layer.json")


if __name__ == "__main__":
    main()
