"""Layer sensitivity analysis entry points.

This module will compare floating-point and quantized layer outputs, then
produce a ranked sensitivity table for mixed precision allocation.
"""


def compute_quant_error(fp_output, quant_output):
    """Compute relative mean absolute error between two layer outputs."""
    numerator = (fp_output - quant_output).abs().mean()
    denominator = fp_output.abs().mean().clamp_min(1e-8)
    return (numerator / denominator).item()


def rank_layers(layer_errors):
    """Return layers sorted by descending sensitivity score."""
    ranked = sorted(layer_errors.items(), key=lambda item: item[1], reverse=True)
    return [
        {
            "rank": index + 1,
            "layer_name": name,
            "quant_error": score,
            "sensitivity_score": score,
        }
        for index, (name, score) in enumerate(ranked)
    ]
