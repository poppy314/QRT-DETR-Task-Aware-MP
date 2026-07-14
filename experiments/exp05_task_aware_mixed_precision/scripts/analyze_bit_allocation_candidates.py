"""Generate task-aware module-level bit-allocation candidates for Exp05.

This script performs analysis only. It reads the frozen Exp04 v5 ranking and
module mapping, expands each module decision into the existing leaf-level
allocation schema, and writes reproducible candidate metadata. It does not
build a model, change quantizers, calibrate, reconstruct, or run evaluation.
"""

from __future__ import annotations

import argparse
import csv
import json
import shlex
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping


SCRIPT_PATH = Path(__file__).resolve()
EXP05_ROOT = SCRIPT_PATH.parents[1]
QRT_EXP_ROOT = SCRIPT_PATH.parents[3]

DEFAULT_SCORE_CSV = (
    QRT_EXP_ROOT
    / "experiments"
    / "exp04_task_aware_sensitivity"
    / "results"
    / "analysis_v5"
    / "task_coupled_query_score.csv"
)
DEFAULT_MAPPING_JSON = (
    QRT_EXP_ROOT
    / "experiments"
    / "exp04_task_aware_sensitivity"
    / "results"
    / "module_mapping.json"
)
DEFAULT_OUTPUT = EXP05_ROOT / "results" / "allocation_candidates.json"

EXPECTED_MODULES = {
    "backbone.P3",
    "backbone.P4",
    "backbone.P5",
    "encoder.memory",
    "decoder.decoder.layers.0",
    "decoder.decoder.layers.1",
    "decoder.decoder.layers.2",
    "decoder.dec_bbox_head",
}
EXCLUDED_MODULES = {"decoder.dec_score_head"}
SUPPORTED_BITS = {4, 6, 8}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Exp05 task-aware mixed-precision candidates."
    )
    parser.add_argument("--score-csv", type=Path, default=DEFAULT_SCORE_CSV)
    parser.add_argument("--module-mapping", type=Path, default=DEFAULT_MAPPING_JSON)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def load_scores(path: Path) -> Dict[str, Dict[str, float]]:
    with path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    required_columns = {"module_name", "final_score", "rank"}
    if not rows or not required_columns.issubset(rows[0]):
        raise ValueError(
            f"{path} must contain columns: {sorted(required_columns)}"
        )

    scores: Dict[str, Dict[str, float]] = {}
    for row in rows:
        module_name = row["module_name"]
        scores[module_name] = {
            "task_score": float(row["final_score"]),
            "task_rank": int(row["rank"]),
        }

    missing = EXPECTED_MODULES - scores.keys()
    if missing:
        raise ValueError(f"Missing expected v5 score modules: {sorted(missing)}")
    return scores


def load_mapping(path: Path) -> Dict[str, Dict[str, object]]:
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    groups = {
        group["module_group_name"]: group
        for group in payload.get("groups", [])
    }
    missing = EXPECTED_MODULES - groups.keys()
    if missing:
        raise ValueError(f"Missing expected module mappings: {sorted(missing)}")

    for module_name in EXPECTED_MODULES:
        group = groups[module_name]
        names = group.get("quantized_layer_names", [])
        declared_count = int(group.get("number_of_quant_layers", -1))
        if declared_count != len(names):
            raise ValueError(
                f"Quantized-layer count mismatch for {module_name}: "
                f"declared {declared_count}, found {len(names)} names"
            )
        if int(group.get("parameter_count", 0)) <= 0:
            raise ValueError(f"Non-positive parameter count for {module_name}")

    return groups


def conservative_bit(module_name: str, rank: int) -> int:
    del rank
    if module_name.startswith("decoder.decoder.layers."):
        return 8
    if module_name == "decoder.dec_bbox_head":
        return 8
    return 6


def balanced_bit(module_name: str, rank: int) -> int:
    del module_name
    if rank <= 3:
        return 8
    if rank <= 6:
        return 6
    return 4


def aggressive_bit(module_name: str, rank: int) -> int:
    del rank
    if module_name == "decoder.dec_bbox_head":
        return 8
    if module_name.startswith("decoder.decoder.layers."):
        return 6
    return 4


STRATEGIES = (
    {
        "strategy_id": "A",
        "name": "conservative",
        "description": (
            "Protect all decoder layers and the bbox head with INT8; keep "
            "backbone and encoder groups at the INT6 baseline."
        ),
        "allocator": conservative_bit,
    },
    {
        "strategy_id": "B",
        "name": "balanced",
        "description": (
            "Assign INT8 to v5 ranks 1-3, INT6 to ranks 4-6, and INT4 to "
            "ranks 7-8."
        ),
        "allocator": balanced_bit,
    },
    {
        "strategy_id": "C",
        "name": "aggressive",
        "description": (
            "Protect the bbox head with INT8 and decoder layers with INT6; "
            "lower all mapped backbone and encoder groups to INT4."
        ),
        "allocator": aggressive_bit,
    },
)


def ensure_unique_leaf_mapping(groups: Mapping[str, Mapping[str, object]]) -> None:
    owners: Dict[str, List[str]] = defaultdict(list)
    for module_name in EXPECTED_MODULES:
        for layer_name in groups[module_name]["quantized_layer_names"]:
            owners[str(layer_name)].append(module_name)

    duplicates = {
        layer_name: module_names
        for layer_name, module_names in owners.items()
        if len(module_names) > 1
    }
    if duplicates:
        raise ValueError(f"Quantized leaves occur in multiple groups: {duplicates}")


def build_strategy(
    definition: Mapping[str, object],
    scores: Mapping[str, Mapping[str, float]],
    groups: Mapping[str, Mapping[str, object]],
) -> Dict[str, object]:
    allocator = definition["allocator"]
    module_names = sorted(EXPECTED_MODULES, key=lambda name: scores[name]["task_rank"])
    modules: List[Dict[str, object]] = []
    layers: Dict[str, Dict[str, object]] = {}
    bit_parameter_totals: Counter = Counter()
    bit_layer_totals: Counter = Counter()
    weighted_bit_sum = 0
    total_parameters = 0

    for module_name in module_names:
        score = scores[module_name]
        group = groups[module_name]
        rank = int(score["task_rank"])
        bit = int(allocator(module_name, rank))
        if bit not in SUPPORTED_BITS:
            raise ValueError(f"Unsupported bit INT{bit} for {module_name}")

        parameter_count = int(group["parameter_count"])
        quantized_layer_names = [str(name) for name in group["quantized_layer_names"]]
        quant_layer_count = len(quantized_layer_names)
        weighted_bit_sum += bit * parameter_count
        total_parameters += parameter_count
        bit_parameter_totals[bit] += parameter_count
        bit_layer_totals[bit] += quant_layer_count

        modules.append(
            {
                "module_name": module_name,
                "task_rank": rank,
                "task_score": float(score["task_score"]),
                "assigned_bit": bit,
                "number_of_quant_layers": quant_layer_count,
                "parameter_count": parameter_count,
                "quantized_layer_names": quantized_layer_names,
            }
        )
        for layer_name in quantized_layer_names:
            layers[layer_name] = {
                "bit": bit,
                "module_name": module_name,
                "task_rank": rank,
                "task_score": float(score["task_score"]),
            }

    average_bit = weighted_bit_sum / total_parameters if total_parameters else 0.0
    return {
        "strategy_id": definition["strategy_id"],
        "name": definition["name"],
        "description": definition["description"],
        "estimated_average_bit": average_bit,
        "average_bit_weighting": "quantized_parameter_count",
        "total_quantized_parameter_count": total_parameters,
        "total_quantized_layers": len(layers),
        "bit_parameter_totals": {
            f"INT{bit}": bit_parameter_totals[bit] for bit in (8, 6, 4)
        },
        "bit_layer_totals": {
            f"INT{bit}": bit_layer_totals[bit] for bit in (8, 6, 4)
        },
        "modules": modules,
        "layers": layers,
    }


def relative_to_project(path: Path) -> str:
    try:
        return path.resolve().relative_to(QRT_EXP_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def build_payload(
    score_path: Path,
    mapping_path: Path,
    scores: Mapping[str, Mapping[str, float]],
    groups: Mapping[str, Mapping[str, object]],
) -> Dict[str, object]:
    ensure_unique_leaf_mapping(groups)
    strategies = [build_strategy(item, scores, groups) for item in STRATEGIES]
    return {
        "experiment": "exp05_task_aware_mixed_precision",
        "stage": "allocation_candidate_generation",
        "analysis_only": True,
        "sources": {
            "task_score_csv": relative_to_project(score_path),
            "module_mapping_json": relative_to_project(mapping_path),
        },
        "included_module_groups": len(EXPECTED_MODULES),
        "excluded_module_groups": [
            {
                "module_name": name,
                "reason": "Inactive/preserved classification head is invalid for allocation ranking.",
            }
            for name in sorted(EXCLUDED_MODULES)
        ],
        "average_bit_formula": "sum(assigned_bit * parameter_count) / sum(parameter_count)",
        "strategies": strategies,
    }


def command_text(argv: Iterable[str]) -> str:
    return " ".join(shlex.quote(part) for part in argv) + "\n"


def config_snapshot(payload: Mapping[str, object], output_path: Path) -> str:
    sources = payload["sources"]
    return (
        "experiment: exp05_task_aware_mixed_precision\n"
        "stage: allocation_candidate_generation\n"
        f"score_source: {sources['task_score_csv']}\n"
        f"mapping_source: {sources['module_mapping_json']}\n"
        f"output: {relative_to_project(output_path)}\n"
        "average_bit_weighting: quantized_parameter_count\n"
        "included_module_groups: 8\n"
        "excluded_module_groups:\n"
        "  - decoder.dec_score_head\n"
        "strategies:\n"
        "  A: conservative\n"
        "  B: balanced\n"
        "  C: aggressive\n"
    )


def result_summary(payload: Mapping[str, object]) -> str:
    lines = [
        "Experiment: exp05_task_aware_mixed_precision",
        "Stage: allocation candidate generation (analysis only)",
        "Average-bit weighting: quantized parameter count",
        "",
    ]
    for strategy in payload["strategies"]:
        lines.append(
            f"Strategy {strategy['strategy_id']} ({strategy['name']}): "
            f"estimated_average_bit={strategy['estimated_average_bit']:.6f}"
        )
        for module in strategy["modules"]:
            lines.append(
                f"  rank={module['task_rank']} module={module['module_name']} "
                f"bit={module['assigned_bit']} "
                f"quant_layers={module['number_of_quant_layers']} "
                f"parameters={module['parameter_count']}"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_outputs(output_path: Path, payload: Mapping[str, object]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
        file.write("\n")

    summary = result_summary(payload)
    (output_path.parent / "config.yml").write_text(
        config_snapshot(payload, output_path), encoding="utf-8"
    )
    (output_path.parent / "command.txt").write_text(
        command_text([sys.executable, str(SCRIPT_PATH), *sys.argv[1:]]),
        encoding="utf-8",
    )
    (output_path.parent / "result.txt").write_text(summary, encoding="utf-8")
    (output_path.parent / "log.txt").write_text(summary, encoding="utf-8")


def main() -> None:
    args = parse_args()
    score_path = args.score_csv.resolve()
    mapping_path = args.module_mapping.resolve()
    output_path = args.output.resolve()

    scores = load_scores(score_path)
    groups = load_mapping(mapping_path)
    payload = build_payload(score_path, mapping_path, scores, groups)
    write_outputs(output_path, payload)

    print(result_summary(payload), end="")
    print(f"Allocation candidates: {output_path}")
    print("No model construction, calibration, reconstruction, or evaluation was run.")


if __name__ == "__main__":
    main()
