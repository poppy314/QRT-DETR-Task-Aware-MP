"""Build module-group to MQBench quantized-leaf mapping for Exp04.

This script performs model construction and MQBench module replacement only.
It does not load the detection checkpoint, calibrate, reconstruct, or evaluate.
"""

import argparse
import json
import sys
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "baseline_int6.yml"
DEFAULT_OUTPUT = EXPERIMENT_DIR / "results" / "module_mapping.json"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import main as baseline_main  # noqa: E402
from mixed_precision.mixed_quant import apply_layer_bit  # noqa: E402
from mqbench.quant_model import quant_model  # noqa: E402
from mqbench.quant_modules import QuantConv2d, QuantLinear  # noqa: E402
from rtdetr.model_solver import config_model  # noqa: E402
from utils.fuse import fuse_model  # noqa: E402


QUANTIZED_TYPES = (QuantConv2d, QuantLinear)


def load_config(config_path):
    with config_path.open("r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)
    if cfg is None:
        raise ValueError(f"Empty config file: {config_path}")
    return cfg


def build_quantized_model(config_path):
    """Construct the baseline model and perform the existing MQBench replacement."""
    model = config_model(load_config(config_path))
    model.eval()
    fuse_model(model)
    quant_model(model, baseline_main.qconfig, baseline_main.preserve_modules)
    model.eval()
    return model


def direct_parameter_count(module):
    """Count a leaf's weight and bias once, excluding quantizer buffers."""
    return sum(parameter.numel() for parameter in module.parameters(recurse=False))


def quantized_leaf_modules(model):
    return {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, QUANTIZED_TYPES)
    }


def matching_leaves(quantized_modules, prefix):
    dotted_prefix = prefix + "."
    return sorted(
        name
        for name in quantized_modules
        if name == prefix or name.startswith(dotted_prefix)
    )


def backbone_group_specs(model):
    """Map P3/P4/P5 to their direct PResNet producer stages.

    With the baseline return_idx=[1, 2, 3], these are res_layers.1/.2/.3.
    Earlier stages are upstream dependencies and are deliberately not duplicated
    across output groups.
    """
    return_idx = list(model.backbone.return_idx)
    if len(return_idx) != 3:
        raise ValueError(
            "Exp04 expects exactly three backbone outputs, "
            f"but return_idx is {return_idx}"
        )
    return [
        (f"backbone.P{index + 3}", f"backbone.res_layers.{stage_index}")
        for index, stage_index in enumerate(return_idx)
    ]


def group_specs(model):
    specs = backbone_group_specs(model)
    specs.extend(
        [
            # The collected encoder.memory tensor represents HybridEncoder output.
            ("encoder.memory", "encoder"),
            ("decoder.decoder.layers.0", "decoder.decoder.layers.0"),
            ("decoder.decoder.layers.1", "decoder.decoder.layers.1"),
            ("decoder.decoder.layers.2", "decoder.decoder.layers.2"),
            ("decoder.dec_score_head", "decoder.dec_score_head"),
            ("decoder.dec_bbox_head", "decoder.dec_bbox_head"),
        ]
    )
    return specs


def validate_apply_layer_bit_compatibility(model, layer_names):
    """Mirror apply_layer_bit's input contract without changing any bit width."""
    named_modules = dict(model.named_modules())
    for layer_name in layer_names:
        module = named_modules.get(layer_name)
        if not isinstance(module, QUANTIZED_TYPES):
            raise TypeError(
                f"{layer_name} is not compatible with apply_layer_bit: "
                f"got {type(module).__name__ if module is not None else 'missing'}"
            )
    # Keep the imported public function explicit and fail if its API disappears.
    if not callable(apply_layer_bit):
        raise TypeError("mixed_precision.mixed_quant.apply_layer_bit is not callable")


def build_mapping(model):
    quantized_modules = quantized_leaf_modules(model)
    groups = []
    for group_name, prefix in group_specs(model):
        layer_names = matching_leaves(quantized_modules, prefix)
        if not layer_names:
            raise RuntimeError(
                f"No MQBench quantized leaves found for {group_name} ({prefix})"
            )
        validate_apply_layer_bit_compatibility(model, layer_names)
        groups.append(
            {
                "module_group_name": group_name,
                "quantized_layer_names": layer_names,
                "number_of_quant_layers": len(layer_names),
                "parameter_count": sum(
                    direct_parameter_count(quantized_modules[name])
                    for name in layer_names
                ),
            }
        )
    return groups, len(quantized_modules)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Map Exp04 task-aware module groups to MQBench quantized leaves"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main():
    args = parse_args()
    config_path = args.config.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")

    model = build_quantized_model(config_path)
    groups, total_quantized_layers = build_mapping(model)
    payload = {
        "experiment": "exp04_task_aware_sensitivity",
        "mapping_level": "task-aware module group to quantized leaf layers",
        "config": str(config_path),
        "quantized_leaf_types": ["QuantConv2d", "QuantLinear"],
        "apply_layer_bit_scope": "one quantized leaf per call",
        "total_model_quantized_layers": total_quantized_layers,
        "groups": groups,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[OK] mapped {len(groups)} module groups")
    print(f"[OK] model has {total_quantized_layers} quantized leaf layers")
    for group in groups:
        print(
            f"[GROUP] {group['module_group_name']}: "
            f"layers={group['number_of_quant_layers']}, "
            f"parameters={group['parameter_count']}"
        )
    print(f"[OK] wrote {output_path}")


if __name__ == "__main__":
    main()
