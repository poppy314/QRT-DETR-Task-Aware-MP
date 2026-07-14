"""Layer-wise mixed precision quantizer assignment.

This module only changes quantizer bit configuration on an already quantized
model. It does not run calibration, evaluation, or AP calculation.
"""

import copy
import json
from collections import Counter

from mqbench.quant_model import create_quantizer
from mqbench.quant_modules import QuantConv2d, QuantLinear


SUPPORTED_BITS = {4, 6, 8}
EXPECTED_RANGES = {
    4: (-8, 7),
    6: (-32, 31),
    8: (-128, 127),
}


def build_qconfig(bit):
    """Build a MQBench qconfig for a specific symmetric bit-width."""
    if bit not in SUPPORTED_BITS:
        raise ValueError(f"Unsupported bit-width: {bit}. Expected one of {sorted(SUPPORTED_BITS)}")

    return {
        "w_observer": "EMAMSEObserver",
        "a_observer": "EMAMSEObserver",
        "w_fakequantize": "FixedFakeQuantize",
        "a_fakequantize": "FixedFakeQuantize",
        "w_qscheme": {
            "bit": bit,
            "symmetry": True,
            "per_channel": False,
            "pot_scale": False,
        },
        "a_qscheme": {
            "bit": bit,
            "symmetry": True,
            "per_channel": False,
            "pot_scale": False,
        },
    }


def _build_quantizer_pair(bit):
    w_quantizer, a_quantizer = create_quantizer(build_qconfig(bit))
    return copy.deepcopy(w_quantizer), copy.deepcopy(a_quantizer)


def _get_named_module(model, layer_name):
    modules = dict(model.named_modules())
    if layer_name not in modules:
        raise KeyError(f"Layer not found in model: {layer_name}")
    return modules[layer_name]


def _check_quant_module(module, layer_name):
    if not isinstance(module, (QuantConv2d, QuantLinear)):
        raise TypeError(
            f"Layer {layer_name} is {type(module).__name__}, "
            "expected QuantConv2d or QuantLinear."
        )


def apply_layer_bit(model, layer_name, bit):
    """Replace weight and activation quantizers for one quantized layer."""
    module = _get_named_module(model, layer_name)
    _check_quant_module(module, layer_name)

    w_quantizer, a_quantizer = _build_quantizer_pair(bit)
    module.w_quantizer = w_quantizer
    module.a_quantizer = a_quantizer
    return module


def _load_allocation(allocation_json):
    if isinstance(allocation_json, dict):
        return allocation_json
    with open(allocation_json, "r", encoding="utf-8") as file:
        return json.load(file)


def apply_mixed_precision(model, allocation_json):
    """Apply bit settings from a bit allocation JSON file or payload."""
    payload = _load_allocation(allocation_json)
    layers = payload.get("layers", {})
    applied = {}

    for layer_name, info in layers.items():
        bit = int(info["bit"])
        apply_layer_bit(model, layer_name, bit)
        applied[layer_name] = bit

    return applied


def _bit_from_quantizer(quantizer):
    quant_range = (int(quantizer.quant_min), int(quantizer.quant_max))
    for bit, expected_range in EXPECTED_RANGES.items():
        if quant_range == expected_range:
            return bit
    return None


def _module_bit(module):
    w_bit = _bit_from_quantizer(module.w_quantizer)
    a_bit = _bit_from_quantizer(module.a_quantizer)
    if w_bit is not None and w_bit == a_bit:
        return w_bit
    return None


def validate_layer_bit(module, bit):
    """Validate one layer's weight and activation quantizer integer ranges."""
    expected_min, expected_max = EXPECTED_RANGES[bit]
    checks = [
        ("w_quantizer", module.w_quantizer),
        ("a_quantizer", module.a_quantizer),
    ]
    for name, quantizer in checks:
        quant_min = int(quantizer.quant_min)
        quant_max = int(quantizer.quant_max)
        if (quant_min, quant_max) != (expected_min, expected_max):
            raise ValueError(
                f"{name} range mismatch: got ({quant_min}, {quant_max}), "
                f"expected ({expected_min}, {expected_max}) for INT{bit}."
            )


def summarize_model_bits(model):
    """Print and return INT8/INT6/INT4/other counts for quantized layers."""
    counts = Counter()

    for module in model.modules():
        if not isinstance(module, (QuantConv2d, QuantLinear)):
            continue
        bit = _module_bit(module)
        if bit in SUPPORTED_BITS:
            validate_layer_bit(module, bit)
            counts[bit] += 1
        else:
            counts["other"] += 1

    print("INT8 layers:", counts[8])
    print("INT6 layers:", counts[6])
    print("INT4 layers:", counts[4])
    print("other:", counts["other"])
    return {
        "INT8": counts[8],
        "INT6": counts[6],
        "INT4": counts[4],
        "other": counts["other"],
    }
