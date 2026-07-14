# Project Overview

**Project title:** Task-aware Leaf-level Mixed Precision Quantization for RT-DETR

This project studies post-training quantization for RT-DETR-R18 object detection. It develops and evaluates a task-aware mixed-precision workflow that protects detection-critical quantized layers, applies lower precision selectively, and uses reconstruction to recover accuracy.

## Problem

Uniform low-bit PTQ reduces parameter precision and can lower deployment cost, but it also damages detection accuracy. Object detection is especially sensitive because classification confidence, object-query representations, and bounding-box refinement interact throughout the inference pathway.

RT-DETR does not have uniform quantization sensitivity. Different behavior was observed across:

- backbone feature extraction;
- HybridEncoder feature fusion;
- decoder object-query processing; and
- classification and bounding-box prediction heads.

Early experiments showed that feature reconstruction error alone does not reliably predict COCO AP degradation. They also showed that assigning one bit-width to an entire functional module is too coarse because large backbone and encoder groups contain leaf layers with heterogeneous task impact.

## Method Pipeline

```text
Baseline reproduction
        ↓
Sensitivity analysis
        ↓
Task-aware analysis
        ↓
Leaf-level mixed precision allocation
        ↓
Reconstruction recovery
```

The workflow first reproduced the INT6 PTQ and reconstruction baselines. It then analyzed feature, decoder-query, classification, and localization drift under quantization. Controlled perturbation experiments identified the decoder and bounding-box pathway as sensitive, while also revealing the limits of module-level sensitivity rankings.

The final allocation operates on individual MQBench `QuantConv2d` and `QuantLinear` leaves. Sensitive bounding-box and decoder layers use INT8, medium-priority leaves use INT6, and selected lower-priority backbone and encoder leaves use INT4. The existing two-stage reconstruction procedure is applied after calibration to recover low-bit accuracy.

## Final Achievement

**B3 + Reconstruction**

- Average Bit: **5.366466**
- AP: **0.426982**

**INT6 Reconstruction baseline**

- Average Bit: **6.0**
- AP: **0.429043**

**Result**

- Parameter-weighted average-bit reduction: **10.56%**
- AP loss relative to INT6 Reconstruction: **0.002061**

The final result therefore approaches the INT6 reconstruction accuracy while using a lower parameter-weighted average bit-width. The project did not measure hardware latency or energy, so the average-bit reduction should not be interpreted as a directly measured speedup.

## Technical Stack

- PyTorch
- MQBench
- RT-DETR
- COCO
- Post-Training Quantization (PTQ)
- Mixed Precision Quantization
- Layer-wise Reconstruction

## Engineering Contributions

- **Reproducible experiment framework:** Organized Exp01–Exp05 with fixed model, checkpoint, calibration, evaluation, command, configuration, logging, and result artifacts.
- **Tensor collection system:** Captured matched FP32 and INT6 backbone features, encoder memory, decoder hidden states, layer-specific logits, boxes, and final predictions.
- **Module mapping system:** Mapped task-analysis outputs to MQBench quantized leaf names, parameter counts, and `apply_layer_bit()`-compatible groups.
- **Layer-level allocation system:** Enumerated all quantized Conv/Linear leaves, generated parameter-weighted INT8/INT6/INT4 allocations, and verified bit assignments before evaluation.
- **Reconstruction evaluation pipeline:** Reused the existing two-stage reconstruction algorithm with mixed-precision allocation verification, loss extraction, COCO evaluation, and baseline comparison.

## Research Contributions

1. **Demonstrated the limitation of module-level mixed precision.** Lowering complete backbone or encoder groups to INT4 caused severe AP degradation because sensitivity varied among the leaves inside each group.
2. **Proposed task-aware leaf-level allocation for the evaluated RT-DETR-R18 model.** The method protects the decoder and bounding-box pathway while restricting INT4 to selected backbone and encoder leaves.
3. **Combined mixed precision with reconstruction recovery.** Reconstruction increased B3 AP from 0.387109 to 0.426982 without changing its 5.366466 average bit-width.

These contributions are supported by the completed RT-DETR-R18 COCO experiments. Generalization to other architectures, model sizes, datasets, or deployment hardware remains future work.

## Resume Version

- Developed a reproducible PyTorch/MQBench PTQ research pipeline for RT-DETR-R18, covering calibration, COCO evaluation, mixed precision, reconstruction, and experiment tracking.
- Designed task-aware tensor collection and module-to-quantized-leaf mapping to analyze backbone, encoder, decoder-query, classification, and localization sensitivity.
- Implemented leaf-level INT8/INT6/INT4 allocation with parameter-weighted bit accounting and pre-evaluation quantization verification.
- Achieved AP **0.426982** at an average bit-width of **5.366466**, within **0.002061 AP** of the INT6 reconstruction baseline while reducing parameter-weighted average bit-width by **10.56%**.
