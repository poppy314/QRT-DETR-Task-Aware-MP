"""Mixed precision allocation utilities.

The allocator will use sensitivity scores to decide which layers keep higher
precision and which layers can be quantized more aggressively.
"""


def allocate_by_rank(ranked_layers, high_precision_ratio=0.2):
    """Assign 8-bit to the most sensitive layers and 4-bit to the rest."""
    cutoff = max(1, int(len(ranked_layers) * high_precision_ratio))
    allocation = {}
    for index, item in enumerate(ranked_layers):
        allocation[item["layer_name"]] = 8 if index < cutoff else 4
    return allocation
