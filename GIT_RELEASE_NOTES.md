# QRT-DETR Task-aware Mixed Precision Quantization Release

## Version

v1.0

## Final Achievement

**B3 + Reconstruction**

| Metric | Value |
|---|---:|
| Average Bit | 5.366466 |
| AP | 0.426982 |

## Main Contributions

- Task-aware sensitivity analysis for identifying quantization-sensitive RT-DETR pathways.
- Leaf-level mixed precision allocation that protects sensitive decoder and prediction layers while reducing precision selectively.
- Reconstruction recovery that restores accuracy after aggressive mixed precision quantization.

## Experiments Completed

- Exp01: Baseline reproduction
- Exp02: Feature-level sensitivity analysis
- Exp03: Naive mixed precision evaluation
- Exp04: Task-aware and query-aware sensitivity study
- Exp05: Task-aware leaf-level mixed precision quantization and reconstruction recovery

## Limitations

- No real-hardware latency benchmark was performed.
- Average Bit is a parameter-weighted bit-width metric rather than a direct hardware-cost measurement.
- Reconstruction introduces substantial optimization time and computational cost.
- Evaluation is limited to a single detector scale, RT-DETR-R18.
