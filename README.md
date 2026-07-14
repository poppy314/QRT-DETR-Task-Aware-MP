# Task-aware Leaf-level Mixed Precision Quantization for RT-DETR

## Overview

RT-DETR is an end-to-end real-time object detector built around a Transformer encoder-decoder pipeline. Applying post-training quantization (PTQ) to this architecture is challenging because the backbone, encoder, decoder queries, and prediction heads do not have uniform sensitivity to reduced precision.

This project studies task-aware mixed precision quantization for RT-DETR-R18 on COCO. The central finding is that coarse module-level sensitivity and static feature error are not sufficient for reliable bit allocation. The final method protects sensitive leaf layers, lowers precision selectively, and uses reconstruction to recover accuracy.

For the complete research record, see [FINAL_REPORT.md](FINAL_REPORT.md) and [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md).

## Key Result

| Method | Average Bit | AP |
|---|---:|---:|
| INT6 Reconstruction baseline | 6.000000 | 0.429043 |
| Task-aware leaf-level mixed precision + reconstruction | **5.366466** | **0.426982** |

The final B3 allocation reduces the parameter-weighted average bit-width by **10.56%**, with an AP difference of **0.002061** relative to the INT6 reconstruction baseline. Average Bit is an analytical parameter-weighted metric, not a measurement of hardware latency, energy, or throughput.

## Method Pipeline

```text
Baseline reproduction
        ↓
Sensitivity analysis
        ↓
Task-aware module analysis
        ↓
Leaf-level mixed precision allocation
        ↓
Reconstruction recovery
```

## Main Contributions

1. Demonstrated that module-level mixed precision is too coarse for RT-DETR because large modules contain leaf layers with heterogeneous quantization sensitivity.
2. Designed a task-aware leaf-level allocation strategy that protects sensitive decoder and bounding-box prediction pathways while selectively assigning lower precision elsewhere.
3. Combined mixed precision allocation with the existing reconstruction pipeline to recover accuracy under a more aggressive average-bit target.

## Experiments

| Experiment | Focus | Main finding |
|---|---|---|
| Exp01 | Baseline reproduction | Established the RT-DETR-R18 quantization and COCO evaluation workflow. |
| Exp02 | Feature-level sensitivity | Feature reconstruction error alone did not represent detection-task importance. |
| Exp03 | Naive mixed precision | Simple sensitivity-ranked allocation did not reliably preserve AP. |
| Exp04 | Task-aware sensitivity | Decoder and bbox pathways were important, but static module-level drift remained an incomplete AP predictor. |
| Exp05 | Leaf-level allocation | Fine-grained allocation and reconstruction produced the final accuracy/bit trade-off. |

## Final Comparison Table

| Method | Average Bit | AP |
|---|---:|---:|
| INT6 PTQ | 6.000000 | 0.344633 |
| INT6 Reconstruction | 6.000000 | 0.429043 |
| Module-level Strategy B | 5.647759 | 0.296328 |
| Layer-level B2 | 5.932125 | 0.414896 |
| Layer-level B3 | 5.366466 | 0.387109 |
| **B3 + Reconstruction** | **5.366466** | **0.426982** |

Detailed AP50/AP75 results and experiment notes are available in [`final_summary.csv`](experiments/exp05_task_aware_mixed_precision/results/final_summary.csv).

## Reproduction

The recorded environment uses:

- Python 3.9
- PyTorch 2.0.1+cu117
- MQBench
- COCO object detection data

Environment metadata is provided in [`rtdetr_environment.yml`](rtdetr_environment.yml). Experiment-specific scripts, allocation files, commands, and compact result summaries are organized under [`experiments/`](experiments/).

COCO images/annotations and pretrained checkpoints are not included in this repository. Download them separately and configure the local paths before running calibration, reconstruction, or evaluation. Reconstruction experiments are computationally expensive; the frozen results use the documented experiment settings and seeds.

## Repository Structure

```text
QRT-DETR-exp/
├── experiments/              # Exp01-Exp05 scripts, allocations, and summaries
├── configs/                  # Baseline and quantization configurations
├── scripts/                  # Project utilities
├── mixed_precision/          # Allocation and mixed-precision execution code
├── rtdetr_environment.yml    # Reproducible environment specification
├── FINAL_REPORT.md           # Complete research report
└── PROJECT_SUMMARY.md        # Concise project summary
```

## Limitations

- No hardware latency benchmark was performed.
- Average Bit is parameter weighted and does not directly represent storage layout or operator cost.
- Reconstruction is computationally expensive.
- Evaluation is limited to RT-DETR-R18; results have not been established for larger detector variants.
- The sensitivity analysis is primarily static and tensor based, so it does not fully predict downstream AP degradation.

## Future Work

- Gradient-aware or task-loss-aware sensitivity estimation
- Hardware-aware bit allocation with measured deployment constraints
- Evaluation on larger RT-DETR variants and additional detection settings
- Extension from PTQ to quantization-aware training (QAT)

## Citation

If this project is useful in your work, please cite it using the placeholder below and replace the author/repository fields as appropriate:

```bibtex
@misc{qrt_detr_task_aware_mp_2026,
  title  = {Task-aware Leaf-level Mixed Precision Quantization for RT-DETR},
  author = {Author Name},
  year   = {2026},
  note   = {Version 1.0 research release},
  url    = {https://github.com/OWNER/REPOSITORY}
}
```
