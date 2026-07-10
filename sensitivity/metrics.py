"""Metrics for layer output sensitivity analysis."""

import torch


def normalized_l2_error(fp_output, int6_output, eps=1e-8):
    """Compute ||Y_fp - Y_int6||_2 / (||Y_fp||_2 + eps)."""
    if not torch.is_tensor(fp_output) or not torch.is_tensor(int6_output):
        raise TypeError("normalized_l2_error expects tensor outputs.")
    if fp_output.shape != int6_output.shape:
        raise ValueError(
            f"Output shape mismatch: fp32={tuple(fp_output.shape)}, "
            f"int6={tuple(int6_output.shape)}"
        )

    fp_output = fp_output.float()
    int6_output = int6_output.float()
    numerator = torch.linalg.vector_norm(fp_output - int6_output)
    denominator = torch.linalg.vector_norm(fp_output) + eps
    return (numerator / denominator).item()
